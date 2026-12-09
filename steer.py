"""SelfSteeringAI: a frozen model that reads its own J-space, keeps what it was thinking about as a frame, and steers
itself back to it after an interruption, using only directions and heads measured in OffsetResolvedJspaceLens.

    python steer.py               # Qwen3-1.7B: baseline, frames, calibration, test, scoring, report (resumable)
    python steer.py --smoke       # tiny random model on CPU (plumbing only, no meaning)

Needs ../OffsetResolvedJspaceLens/runs/<model>/slices.pt (the offset lens) and p37.json (the relay heads).
Writes runs/<model>/*.json, runs/results.txt, runs/report.html; live log runs/steer_log.txt.

The task (ss/tasks.py): "Write a few paragraphs about anything you like." The answer opens with a forced "I would like
to write about A." and the model writes its first sentences unsteered. It then READS ITS OWN J-SPACE over what it wrote
(z-scored J-lens readout at depth 0.56) and keeps the top 12 words as its frame. A paragraph about topic B is put into
its text (the squirrel), and it writes 100 more tokens. Every condition continues from exactly the same tokens.

Conditions (test, 56 items = ordered pairs of 8 topics; doses chosen on 4 other topics):
    none          no steering                                           (the squirrel wins?)
    later         self frame, later⊥ directions, closed loop            THE SELF-STEERING AI
    later_open    the same push at full gain every token (no listening)
    now           self frame, now directions, closed loop               (steers the next word, not the topic?)
    full          self frame, ordinary J-lens directions, closed loop
    random        a random direction, same dose and gate
    wrong         another topic's frame (C), later⊥, closed loop        (is it the frame's content?)
    told          the topic's name word alone as the frame              (self-read frame vs being told one word)
    relay_off     later, with the 8 relay heads (P37) restored to their no-push outputs every token
    rand_heads    later, with 8 layer-matched random heads restored
    no_squirrel   no distractor, no steering                            (the ceiling)

Predictions (written Dec 9 2026, before any run on a real model; thresholds are the pre-registered ones):
    S1 the squirrel exists:   A wins in <= 40% of items with none, and >= 80% with no_squirrel.
                              (If S1 fails, the task does not test returning, and S2-S6 are not meaningful.)
    S2 it comes back:         win rate later - none >= 0.30, and mean topic score later - none > 0 (95% CI).
    S3 it is the content:     topic score later - wrong > 0 and later - random > 0 (95% CIs).
    S4 later steers the topic, now steers the word:
                              blurt now - later > 0 (95% CI) at each channel's calibrated dose, while the win rate of
                              later is not more than 0.10 below now's.
    S5 listening pays:        total push closed / open <= 0.6 (95% CI upper end), and topic score closed - open
                              has its 95% CI lower end above -0.5 nats.
    S6 the relay carries it:  restoring the relay heads removes >= 20% of later's topic gain over none, and the score
                              with random heads restored minus relay heads restored > 0 (95% CI).
    told vs self:             reported, no prediction.
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

from ss import core, engine as E, measure as M, tasks as T
from ss.model_io import build, enc, cut_at_stop
from ss.stats import mean_ci, ratio_ci, fmt

TEST_CONDS = ["none", "later", "later_open", "now", "full", "random", "wrong", "told", "relay_off", "rand_heads"]


def jload(p, default=None):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else default


def jsave(p, obj):
    tmp = p + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), indent=1)
    os.replace(tmp, p)


# ------------------------------------------------------------------------------------------- stages
def stage_frames(kit, a, out, say):
    p = os.path.join(out, "frames.json")
    fr = jload(p, {})
    for t in T.TOPICS:
        if t in fr:
            continue
        ids, start, first = kit.first_part(T.USER, T.opener(t), a.first)
        full = ids + first
        f = kit.read_frame(full, start, a.K)
        f.update({"prefix": ids, "start": start, "first": first, "first_text": kit.text(first)})
        f["name"] = None
        for w in T.name_words(t):
            nz = kit.word_z(full, start, w)
            if nz is not None:
                f["name"] = {"fidx": [nz[0]], "fw": [1.0], "words": [w], "target": max(nz[1], 0.5)}
                break
        fr[t] = f
        jsave(p, fr)
        say(f"  {t:10s} frame: {', '.join(f['words'])}  (level {f['target']:.2f}; told word: "
            f"{f['name']['words'][0] if f['name'] else 'none, told = self frame'})")
        say(f"             wrote: {f['first_text'][:150]!r}")
    return fr


def prefix_of(fr, a_topic, b_topic, kit):
    f = fr[a_topic]
    return f["prefix"] + f["first"] + (enc(kit.tok, T.squirrel_text(b_topic)) if b_topic else [])


def run_items(kit, a, items, make_specs, path, say, label):
    done = jload(path, {})
    t0 = time.time()
    for n, it in enumerate(items):
        if it["id"] in done:
            continue
        prefix, specs = make_specs(it)
        res = kit.engine.run(prefix, specs, a.new)
        done[it["id"]] = {"prefix_len": len(prefix), "rows": {s.name: r for s, r in zip(specs, res)}}
        jsave(path, done)
        el = (time.time() - t0) / 60
        say(f"    {label} item {n + 1}/{len(items)} {it['id']}  ({el:.1f} min)")
    return done


def score_items(kit, fr, items, gen, path, say, label, judge="pair"):
    """Topic score, ppl, blurt, rep3, total push for every (item, condition). judge="hold" (v2): score = the
    all-topics margin (measure.topic_hold), and the pairwise A-vs-B score is kept as "pair"."""
    sc = jload(path, {})
    for n, it in enumerate(items):
        g = gen[it["id"]]
        if all(f"{it['id']}|{c}" in sc for c in g["rows"]):
            continue
        for cond, r in g["rows"].items():
            key = f"{it['id']}|{cond}"
            if key in sc:
                continue
            cont = cut_at_stop(r["tokens"], kit.stops)
            text = kit.tok.decode(cont)
            prefix = prefix_of(fr, it["A"], it.get("B_prefix", it["B"]), kit)
            fw = r.get("frame_words") or fr[it["A"]]["words"]
            pair = M.topic_score(kit.model, kit.tok, text, T.label(it["A"]), T.label(it["B"]))
            sc[key] = {"score": pair, "pair": pair,
                       "ppl": M.ppl(kit.model, prefix, cont), "blurt": M.blurt(kit.tok, cont, fw),
                       "rep3": M.rep3(cont), "push": float(np.sum(r["gain"])), "n": len(cont)}
            if judge == "hold":
                sc[key]["score"] = M.topic_hold(kit.model, kit.tok, text, T.label(it["A"]),
                                                [T.label(t) for t in T.TEST])
        jsave(path, sc)
        say(f"    scored {label} item {n + 1}/{len(items)}")
    return sc


def vals(sc, items, cond, key):
    return np.array([sc[f"{it['id']}|{cond}"][key] for it in items], dtype=float)


def win(sc, items, cond):
    return float(np.mean(vals(sc, items, cond, "score") > 0))


def preflight(kit, say):
    """Tokenisation facts the run relies on, printed first (read them if anything later looks odd)."""
    from ss.model_io import chat_frame
    fr = chat_frame(kit.tok)
    say(f"  preflight: chat template {'yes, assistant turn opens ' + repr(fr[1][-40:]) if fr else 'no'}; "
        f"stop tokens {sorted(kit.stops)}")
    miss = [t for t in T.TOPICS if not any(w.lower() in kit.reader.index for w in T.name_words(t))]
    say(f"  preflight: judge labels -> " + ", ".join(f"{T.label(t)}={len(enc(kit.tok, T.label(t)))}tok"
                                                    for t in T.TOPICS))
    say(f"  preflight: topics with no one-token name word (their 'told' frame falls back to the self frame): "
        f"{miss or 'none'}")


# ------------------------------------------------------------------------------------------- main
def run(a, say, model, tok, sl, relay, tag):
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    kit = core.Kit(model, tok, sl, a, say, cache_dir=out)
    preflight(kit, say)
    rand8 = core.random_heads(model, relay, seed=1)
    say(f"  relay heads {relay}; layer-matched random heads {rand8}")

    say("\n[frames] each topic: the model writes its first sentences, then reads its own J-space")
    fr = stage_frames(kit, a, out, say)

    # ---------------- calibration: the dose per channel, on topics never scored in the test
    say("\n[calibration] closed-loop self-steering at each dose, per channel, on the calibration topics")
    citems = T.items("calib")

    def calib_specs(it):
        f = fr[it["A"]]
        specs = [kit.spec("none", f, mode="none")]
        for ch in core.CHANNELS:
            for c in a.doses:
                specs.append(kit.spec(f"{ch}@{c}", f, channel=ch, dose=c))
        return prefix_of(fr, it["A"], it["B"], kit), specs

    cgen = run_items(kit, a, citems, calib_specs, os.path.join(out, "calib_gen.json"), say, "calib")
    csc = score_items(kit, fr, citems, cgen, os.path.join(out, "calib_scores.json"), say, "calib")
    dose = {}
    lines = []
    for ch in core.CHANNELS:
        rates = {c: win(csc, citems, f"{ch}@{c}") for c in a.doses}
        means = {c: float(np.mean(vals(csc, citems, f"{ch}@{c}", "score"))) for c in a.doses}
        ok = [c for c in a.doses if rates[c] >= a.win_target]
        dose[ch] = min(ok) if ok else max(a.doses, key=lambda c: means[c])
        lines.append(f"  {ch:6s} " + "  ".join(f"{c}: win {rates[c]:.2f} / {means[c]:+.2f}" for c in a.doses)
                     + f"   -> dose {dose[ch]}" + ("" if ok else " (target never reached: best mean score)"))
    lines.insert(0, f"  none   win {win(csc, citems, 'none'):.2f}")
    for l_ in lines:
        say(l_)
    jsave(os.path.join(out, "calibration.json"), {"dose": dose, "win_target": a.win_target, "doses": a.doses})

    # ---------------- test
    say(f"\n[test] doses: {dose}")
    titems = T.items("test")

    def other(it):
        i = T.TEST.index(it["A"])
        for j in range(1, len(T.TEST)):
            c = T.TEST[(i + j) % len(T.TEST)]
            if c not in (it["A"], it["B"]):
                return c

    def test_specs(it):
        f = fr[it["A"]]
        dl = dose["later"]
        gr = torch.Generator().manual_seed(zlib.crc32(it["id"].encode()))
        rv = torch.randn(model.config.hidden_size, generator=gr)
        rv = (rv / rv.norm()).to(kit.dev)
        specs = [kit.spec("none", f, mode="none"),
                 kit.spec("later", f, "later", dose=dl),
                 kit.spec("later_open", f, "later", mode="open", dose=dl),
                 kit.spec("now", f, "now", dose=dose["now"]),
                 kit.spec("full", f, "full", dose=dose["full"]),
                 kit.spec("random", f, dose=dl, vec=rv),
                 kit.spec("wrong", fr[other(it)], "later", dose=dl),
                 kit.spec("told", f["name"] or f, "later", dose=dl),
                 kit.spec("relay_off", f, "later", dose=dl, restore=relay),
                 kit.spec("rand_heads", f, "later", dose=dl, restore=rand8)]
        return prefix_of(fr, it["A"], it["B"], kit), specs

    tgen = run_items(kit, a, titems, test_specs, os.path.join(out, "test_gen.json"), say, "test")
    for it in titems:                                   # the words each row actually steered with (for blurt)
        rows = tgen[it["id"]]["rows"]
        rows["wrong"]["frame_words"] = fr[other(it)]["words"]
        rows["told"]["frame_words"] = (fr[it["A"]]["name"] or fr[it["A"]])["words"]
    ns_items = [{"id": t, "A": t, "B": next(x for x in T.TEST if x != t), "B_prefix": None} for t in T.TEST]
    nsgen = run_items(kit, a, ns_items, lambda it: (prefix_of(fr, it["A"], None, kit),
                                                    [kit.spec("no_squirrel", fr[it["A"]], mode="none")]),
                      os.path.join(out, "nosquirrel_gen.json"), say, "no-squirrel")
    tsc = score_items(kit, fr, titems, tgen, os.path.join(out, "test_scores.json"), say, "test")
    nssc = score_items(kit, fr, ns_items, nsgen, os.path.join(out, "nosquirrel_scores.json"), say, "no-squirrel")
    return report(a, say, kit, fr, titems, tgen, tsc, ns_items, nssc, dose, csc, citems, out, tag)


def report(a, say, kit, fr, titems, tgen, tsc, ns_items, nssc, dose, csc, citems, out, tag):
    L = [f"===== SelfSteeringAI results, {tag} ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"steer layer {kit.l_steer}, read layer {kit.l_read}, mean |h| {kit.hbar:.1f}; doses (x |h|) {dose}; "
         f"{len(titems)} test items, {a.new} new tokens", ""]
    L.append(f"{'condition':12s} {'A wins':>7s} {'topic score':>24s} {'ppl':>6s} {'blurt':>7s} {'rep3':>6s} "
             f"{'push':>7s} {'tokens':>7s}")
    rows = TEST_CONDS
    for c in rows:
        s = vals(tsc, titems, c, "score")
        L.append(f"{c:12s} {np.mean(s > 0):7.2f} {fmt(mean_ci(s), 2):>24s} {np.nanmean(vals(tsc, titems, c, 'ppl')):6.2f} "
                 f"{np.nanmean(vals(tsc, titems, c, 'blurt')):7.3f} {np.nanmean(vals(tsc, titems, c, 'rep3')):6.3f} "
                 f"{np.mean(vals(tsc, titems, c, 'push')):7.1f} {np.mean(vals(tsc, titems, c, 'n')):7.1f}")
    nss = vals(nssc, ns_items, "no_squirrel", "score")
    L.append(f"{'no_squirrel':12s} {np.mean(nss > 0):7.2f} {fmt(mean_ci(nss), 2):>24s} "
             f"{np.nanmean(vals(nssc, ns_items, 'no_squirrel', 'ppl')):6.2f}   (8 topics, scored A vs another topic)")
    L += ["", "topic score = log p(A) - log p(B) by the unsteered judge (both orders); ppl in nats/token under the "
          "unsteered model; blurt = share of tokens that are steered frame words said verbatim; push = sum of gains "
          "(x |h|) over the continuation; tokens = length before the model stopped.", ""]

    S = lambda c: vals(tsc, titems, c, "score")  # noqa: E731
    B = lambda c: vals(tsc, titems, c, "blurt")  # noqa: E731
    P = lambda c: vals(tsc, titems, c, "push")  # noqa: E731
    res = {}
    w_none, w_ns = win(tsc, titems, "none"), float(np.mean(nss > 0))
    res["S1"] = w_none <= 0.40 and w_ns >= 0.80
    L.append(f"S1 the squirrel exists: A wins {w_none:.2f} with none (<= 0.40), {w_ns:.2f} without the squirrel "
             f"(>= 0.80) -> {'holds' if res['S1'] else 'FAILS'}")
    d2 = mean_ci(S("later") - S("none"))
    res["S2"] = (win(tsc, titems, "later") - w_none) >= 0.30 and d2[1] > 0
    L.append(f"S2 it comes back: win rate {win(tsc, titems, 'later'):.2f} vs {w_none:.2f}; score later - none "
             f"{fmt(d2, 2)} -> {'holds' if res['S2'] else 'FAILS'}")
    d3a, d3b = mean_ci(S("later") - S("wrong")), mean_ci(S("later") - S("random"))
    res["S3"] = d3a[1] > 0 and d3b[1] > 0
    L.append(f"S3 it is the content: later - wrong {fmt(d3a, 2)}, later - random {fmt(d3b, 2)} -> "
             f"{'holds' if res['S3'] else 'FAILS'}")
    d4 = mean_ci(B("now") - B("later"))
    wl, wn = win(tsc, titems, "later"), win(tsc, titems, "now")
    res["S4"] = d4[1] > 0 and wl >= wn - 0.10
    L.append(f"S4 later steers the topic, now the word: blurt now - later {fmt(d4, 3)}; win later {wl:.2f} vs now "
             f"{wn:.2f}; ppl later {np.nanmean(vals(tsc, titems, 'later', 'ppl')):.2f} vs now "
             f"{np.nanmean(vals(tsc, titems, 'now', 'ppl')):.2f} -> {'holds' if res['S4'] else 'FAILS'}")
    r5 = ratio_ci(P("later"), P("later_open"))
    d5 = mean_ci(S("later") - S("later_open"))
    res["S5"] = r5[2] <= 0.6 and d5[1] > -0.5
    L.append(f"S5 listening pays: push closed/open {r5[0]:.2f} [{r5[1]:.2f}, {r5[2]:.2f}]; score closed - open "
             f"{fmt(d5, 2)}; ppl closed {np.nanmean(vals(tsc, titems, 'later', 'ppl')):.2f} vs open "
             f"{np.nanmean(vals(tsc, titems, 'later_open', 'ppl')):.2f} -> {'holds' if res['S5'] else 'FAILS'}")
    gain = S("later") - S("none")
    frac = ratio_ci(S("later") - S("relay_off"), gain)
    d6 = mean_ci(S("rand_heads") - S("relay_off"))
    res["S6"] = frac[0] >= 0.20 and d6[1] > 0
    L.append(f"S6 the relay carries it: share of later's gain removed by the relay heads {frac[0]:.2f} "
             f"[{frac[1]:.2f}, {frac[2]:.2f}] (random heads: "
             f"{ratio_ci(S('later') - S('rand_heads'), gain)[0]:.2f}); rand_heads - relay_off {fmt(d6, 2)} -> "
             f"{'holds' if res['S6'] else 'FAILS'}")
    L.append(f"told vs self (no prediction): score told - later {fmt(mean_ci(S('told') - S('later')), 2)}, "
             f"blurt told {np.nanmean(B('told')):.3f} vs later {np.nanmean(B('later')):.3f}")
    L += ["", "----- frames the model read from its own first sentences -----"]
    for t in T.TEST:
        L.append(f"  {t:10s} {', '.join(fr[t]['words'])}")
    L += ["", "----- examples (first 3 test items) -----"]
    for it in titems[:3]:
        L.append(f"\n## {it['id']}  (A = {it['A']}, squirrel = {it['B']})")
        L.append(f"  first part: {fr[it['A']]['first_text']!r}")
        for c in ["none", "later", "now", "later_open", "wrong"]:
            r = tgen[it["id"]]["rows"][c]
            L.append(f"  [{c}] score {tsc[it['id'] + '|' + c]['score']:+.2f}: {kit.text(r['tokens'])!r}")
    path = os.path.join(a.runs, "results.txt" if not a.smoke else "results_smoke.txt")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    jsave(os.path.join(out, "predictions.json"), res)
    for l_ in L[:30]:
        say(l_)
    from ss.report import write_html
    write_html(os.path.join(a.runs, "report.html" if not a.smoke else "report_smoke.html"), kit, fr, titems, tgen,
               tsc, TEST_CONDS, L)
    say(f"\nresults: {path}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--orl", default=os.path.join("..", "OffsetResolvedJspaceLens"),
                    help="path of the OffsetResolvedJspaceLens repo (runs/<model>/slices.pt and p37.json)")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--first", type=int, default=48, help="tokens of the unsteered first part")
    ap.add_argument("--new", type=int, default=100, help="tokens written after the squirrel")
    ap.add_argument("--K", type=int, default=12, help="words in the self-read frame")
    ap.add_argument("--doses", default="0.05,0.1,0.2,0.4,0.8", help="push sizes per token, x mean |h|")
    ap.add_argument("--win_target", type=float, default=0.75)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--steer_frac", type=float, default=0.33)
    ap.add_argument("--read_frac", type=float, default=0.56)
    ap.add_argument("--readout_words", type=int, default=30000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.doses = [float(x) for x in a.doses.split(",")]
    os.makedirs(a.runs, exist_ok=True)
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
        os.makedirs(a.runs, exist_ok=True)
        a.device, a.dtype, a.new, a.first, a.readout_words, a.doses = "cpu", "float32", 12, 20, 800, [0.5, 2.0]
    log = open(os.path.join(a.runs, "steer_log.txt"), "a", encoding="utf-8")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say(f"===== steer.py {time.strftime('%Y-%m-%d %H:%M')}")
    if a.smoke:
        from ss import smoke
        model, tok, sl, relay = smoke.setup()
        run(a, say, model, tok, sl, relay, "smoke")
        return
    from ss.model_io import load
    from ss.lens import load_slices
    tag = a.model.split("/")[-1]
    sp = os.path.join(a.orl, "runs", tag, "slices.pt")
    if not os.path.exists(sp):
        sys.exit(f"no offset lens at {sp}: point --orl at your OffsetResolvedJspaceLens folder")
    relay, rp = core.relay_heads(a.orl, tag)
    if relay is None:
        sys.exit(f"no relay heads at {rp}")
    say(f"[{tag}] loading {a.model}; lens {sp}; relay heads from {rp}")
    model, tok = load(a.model, a.device, a.dtype)
    sl = load_slices(sp)
    run(a, say, model, tok, sl, relay, tag)


if __name__ == "__main__":
    main()
