"""SelfSteeringAI v2: the frame is a DIRECTION, carried down by the layer-to-layer ROTATION. No word list.

    python steer2.py              # Qwen3-1.7B (resumable; reuses v1's first sentences if steer.py has run)
    python steer2.py --smoke      # tiny random model on CPU (plumbing only)

v1 (steer.py) read the top 12 words of the model's own J-space at layer 15 and pushed their later⊥ directions at
layer 9. That went through a dictionary, and it left out the central result of MathematicalQualiaClaude2: an
orthogonal rotation fitted on other words carries a direction between layers (Qwen 14->9: mean cos 0.42 -> 0.99;
held-out steering 91-106% of the target layer's own; same angles in wrong planes 33-44%). v1's frames also filled
with tokens like 'currentPlayer', 'possui', 'LGBT' (z-scores against a small baseline blow up rare tokens).

v2, for each topic, after the model's own first sentences:
    frame      D15 = mean layer-15 state over those sentences - mean layer-15 state over all twelve topic texts
    hand       push along unit(D15 R), R = Procrustes rotation from layer-15 J-lens vectors (full) to layer-9 later⊥
               vectors, fitted on ~6000 words that never occur in a topic text. R is orthogonal, so it preserves
               pairings (Murphy & Brostow Eq. 3): the push lines up with each word's layer-9 later⊥ direction exactly
               as much as D15 reads that word at layer 15. The whole readout profile, every word, no selection.
    ear        presence = <h15(clean twin) - mean15, D15> / <D15, D15>   (= 1 over the first sentences)
    gain       closed loop as in v1: g_max * clip(1 - presence / 0.8, 0, 1)

Conditions (56 test items; the squirrel task of v1). Main conditions at every dose 0.1, 0.2, 0.4, 0.8 (x |h|), so
the dose curves are shown and nothing hangs on a 12-item calibration:
    rot_later    D15 rotated to layer 9's later⊥ geometry            THE v2 SELF-STEERING AI
    rot_now      D15 rotated to layer 9's now geometry               (later vs now, with no words)
    words_later  v1's route with a cleaned word list: top 12 words, their own later⊥ at 9
    native9      D9 = the same mean-state difference read AT layer 9, no rotation (ActAdd-style)
At dose 0.4 only:
    rot_full     D15 rotated to layer 9's full lens geometry (MQC2's exact map)
    direct       D15 pushed at layer 9 as it is (MQC2's "direct")
    wrong_planes D15 Q, Q = same rotation angles in random planes (MQC2's control)
    random       a random direction
    relay_off / rand_heads   rot_later with the 8 relay heads / 8 layer-matched random heads restored
Plus none, and no_squirrel (the ceiling).

Predictions (written Dec 9 2026, before any v2 run on a real model):
    R0 the map holds: on held-out topic words, mean cos(v15 R, later⊥9) >= 0.85, above the unrotated cos and above
       wrong planes.
    R1 the squirrel exists: A wins <= 40% with none, >= 80% with no_squirrel (if not, R2-R6 say little).
       The judge (changed after v1, before any v2 run): "which topic is the passage mainly about?" over the 8
       test topics plus "Something else"; A wins if it is the top choice. v1's A-vs-B judge could not see that
       after the squirrel the model hops to a THIRD topic (stars, travel, books), not to B.
    R2 the rotation carries the frame: at 0.4, topic score rot_later - wrong_planes > 0 and rot_later - direct > 0
       (95% CIs).
    R3 no dictionary needed: averaged over the four doses, topic score rot_later - words_later > 0 (95% CI).
    R4 later steers the topic, now the word: averaged over the four doses, blurt rot_now - rot_later > 0 (95% CI).
    R5 it comes back: at its best dose, rot_later's win rate is >= none's + 0.30.
    R6 the relay carries it: at 0.4, relay_off removes >= 20% of rot_later's gain over none, and
       rand_heads - relay_off > 0 (95% CI).
    rot_later vs native9 (does reading at 15 and rotating beat reading at 9?): reported, no prediction.
"""
import argparse
import os
import sys
import time
import zlib

import numpy as np
import torch

import steer as V1
from ss import core, engine as E, rotate as RT, tasks as T
from ss.lens import unit
from ss.stats import mean_ci, ratio_ci, fmt

MAIN = ["rot_later", "rot_now", "words_later", "native9"]
SINGLE = ["rot_full", "direct", "wrong_planes", "random", "relay_off", "rand_heads"]
SINGLE_DOSE = 0.4


def topic_words():
    import re
    s = " ".join(T.opener(t) + " " + T.paragraph(t) + " " + T.label(t) + " " + " ".join(T.name_words(t))
                 for t in T.TOPICS)
    return {w.lower() for w in re.findall(r"[A-Za-z]+", s)}


def stage_rotations(kit, a, out, say):
    p = os.path.join(out, "rotations.pt")
    if os.path.exists(p):
        rots = torch.load(p)
        rots = {k: {**v, "R": v["R"].to(kit.dev), "Q": v["Q"].to(kit.dev)} for k, v in rots.items()}
    else:
        tw = topic_words()
        rd = kit.reader
        fit = [i for i, w in zip(rd.ids, rd.words) if w.lower() not in tw][:a.fit_words]
        held = [i for i, w in zip(rd.ids, rd.words) if w.lower() in tw]
        rots = {}
        for ch in ("later_perp", "now", "full"):
            rots[ch] = RT.fit(kit.lens, kit.k_read, kit.k_steer, fit, ch, held_ids=held)
        torch.save({k: {**v, "R": v["R"].cpu(), "Q": v["Q"].cpu()} for k, v in rots.items()}, p)
    for ch, r in rots.items():
        say(f"  rotation layer {kit.l_read} full -> layer {kit.l_steer} {ch}: fit on {r['n_fit']} words, cos "
            f"{r['fit_raw']:.2f} -> {r['fit_cos']:.2f}; held-out topic words ({r['n_held']}): "
            f"{r['held_raw']:.2f} -> {r['held_cos']:.2f} (wrong planes {r['held_wrong']:.2f})")
    return rots


def stage_frames(kit, a, out, v1dir, say):
    p = os.path.join(out, "frames.json")
    fr = V1.jload(p, {})
    v1 = V1.jload(os.path.join(v1dir, "frames.json"), {})
    geo = {}
    for t in T.TOPICS:
        if t not in fr:
            if t in v1:                                   # the same first sentences as v1
                ids, start, first = v1[t]["prefix"], v1[t]["start"], v1[t]["first"]
            else:
                ids, start, first = kit.first_part(T.USER, T.opener(t), a.first)
            f = kit.read_frame(ids + first, start, a.K)
            f.update({"prefix": ids, "start": start, "first": first, "first_text": kit.text(first)})
            fr[t] = f
            V1.jsave(p, fr)
            say(f"  {t:10s} words (clean): {', '.join(f['words'])}")
        f = fr[t]
        Dr, Ds = kit.geo_frame(f["prefix"] + f["first"], f["start"])
        geo[t] = (Dr, Ds)
    return fr, geo


def run(a, say, model, tok, sl, relay, tag):
    out = os.path.join(a.runs, tag, "v2")
    os.makedirs(out, exist_ok=True)
    kit = core.Kit(model, tok, sl, a, say, cache_dir=out)
    V1.preflight(kit, say)
    rand8 = core.random_heads(model, relay, seed=1)
    say("\n[rotations] the layer-to-layer map, fitted on words outside every topic text")
    rots = stage_rotations(kit, a, out, say)
    say("\n[frames] the model's own first sentences (reused from v1 if present); D15 and D9 from its states")
    fr, geo = stage_frames(kit, a, out, os.path.join(a.runs, tag), say)

    def push(D, key):
        return unit(D @ rots[key]["R"])

    def test_specs(it):
        f = fr[it["A"]]
        Dr, Ds = geo[it["A"]]
        gk = dict(fdir=Dr, fmu=kit.hm_read, target=1.0, fidx=f["fidx"], fw=f["fw"])

        def S(name, vec, dose, mode="closed", restore=None):
            return E.Spec(name, mode=mode, vec=vec, g_max=dose, restore=restore, **gk)
        specs = [kit.spec("none", f, mode="none")]
        for c in a.doses:
            specs += [S(f"rot_later@{c}", push(Dr, "later_perp"), c),
                      S(f"rot_now@{c}", push(Dr, "now"), c),
                      kit.spec(f"words_later@{c}", f, "later", dose=c),
                      S(f"native9@{c}", unit(Ds), c)]
        gr = torch.Generator().manual_seed(zlib.crc32(it["id"].encode()))
        rv = torch.randn(model.config.hidden_size, generator=gr)
        c = SINGLE_DOSE
        specs += [S("rot_full", push(Dr, "full"), c), S("direct", unit(Dr), c),
                  S("wrong_planes", unit(Dr @ rots["later_perp"]["Q"]), c),
                  S("random", unit(rv.to(kit.dev)), c),
                  S("relay_off", push(Dr, "later_perp"), c, restore=relay),
                  S("rand_heads", push(Dr, "later_perp"), c, restore=rand8)]
        return V1.prefix_of(fr, it["A"], it["B"], kit), specs

    titems = T.items("test")
    say(f"\n[test] {len(titems)} items; doses {a.doses}; single-dose conditions at {SINGLE_DOSE}")
    tgen = V1.run_items(kit, a, titems, test_specs, os.path.join(out, "test_gen.json"), say, "test")
    ns_items = [{"id": t, "A": t, "B": next(x for x in T.TEST if x != t), "B_prefix": None} for t in T.TEST]
    nsgen = V1.run_items(kit, a, ns_items, lambda it: (V1.prefix_of(fr, it["A"], None, kit),
                                                       [kit.spec("no_squirrel", fr[it["A"]], mode="none")]),
                         os.path.join(out, "nosquirrel_gen.json"), say, "no-squirrel")
    tsc = V1.score_items(kit, fr, titems, tgen, os.path.join(out, "test_scores.json"), say, "test", judge="hold")
    nssc = V1.score_items(kit, fr, ns_items, nsgen, os.path.join(out, "nosquirrel_scores.json"), say, "no-squirrel",
                          judge="hold")
    return report(a, say, kit, fr, rots, titems, tgen, tsc, ns_items, nssc, tag)


def report(a, say, kit, fr, rots, titems, tgen, tsc, ns_items, nssc, tag):
    vals, win = V1.vals, V1.win
    S = lambda c: vals(tsc, titems, c, "score")  # noqa: E731
    B = lambda c: vals(tsc, titems, c, "blurt")  # noqa: E731
    row = lambda c: (f"{c:16s} {win(tsc, titems, c):6.2f} {fmt(mean_ci(S(c)), 2):>24s} "  # noqa: E731
                     f"{np.nanmean(vals(tsc, titems, c, 'ppl')):6.2f} {np.nanmean(B(c)):7.3f} "
                     f"{np.nanmean(vals(tsc, titems, c, 'rep3')):6.3f} {np.mean(vals(tsc, titems, c, 'push')):6.1f} "
                     f"{np.mean(vals(tsc, titems, c, 'n')):6.1f}")
    L = [f"===== SelfSteeringAI v2 results, {tag} ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"steer layer {kit.l_steer}, read layer {kit.l_read}, mean |h| {kit.hbar:.1f}; {len(titems)} test items, "
         f"{a.new} new tokens", ""]
    for ch, r in rots.items():
        L.append(f"rotation {kit.l_read} full -> {kit.l_steer} {ch}: fit cos {r['fit_raw']:.2f} -> {r['fit_cos']:.2f}; "
                 f"held-out topic words {r['held_raw']:.2f} -> {r['held_cos']:.2f} (wrong planes {r['held_wrong']:.2f})")
    L += ["", f"{'condition':16s} {'A wins':>6s} {'topic score':>24s} {'ppl':>6s} {'blurt':>7s} {'rep3':>6s} "
              f"{'push':>6s} {'tokens':>6s}", row("none")]
    for m in MAIN:
        for c in a.doses:
            L.append(row(f"{m}@{c}"))
    for m in SINGLE:
        L.append(row(m) + f"   (dose {SINGLE_DOSE})")
    nss = vals(nssc, ns_items, "no_squirrel", "score")
    L.append(f"{'no_squirrel':16s} {np.mean(nss > 0):6.2f} {fmt(mean_ci(nss), 2):>24s}   (8 topics)")
    L += ["", "topic score = the unsteered judge's margin for A over every other option (8 test topics + 'Something "
          "else'), both option orders; A wins = A is its top choice; ppl nats/token, unsteered; blurt = "
          "share of tokens that are the topic's (clean) frame words said verbatim; push = sum of gains (x |h|).", ""]

    res = {}
    rl = rots["later_perp"]
    res["R0"] = rl["held_cos"] >= 0.85 and rl["held_cos"] > rl["held_raw"] and rl["held_cos"] > rl["held_wrong"]
    L.append(f"R0 the map holds: held-out cos {rl['held_cos']:.2f} (raw {rl['held_raw']:.2f}, wrong planes "
             f"{rl['held_wrong']:.2f}) -> {'holds' if res['R0'] else 'FAILS'}")
    wn, wns = win(tsc, titems, "none"), float(np.mean(nss > 0))
    res["R1"] = wn <= 0.40 and wns >= 0.80
    L.append(f"R1 the squirrel exists: A wins {wn:.2f} with none, {wns:.2f} without the squirrel -> "
             f"{'holds' if res['R1'] else 'FAILS'}")
    c = SINGLE_DOSE
    d2a, d2b = mean_ci(S(f"rot_later@{c}") - S("wrong_planes")), mean_ci(S(f"rot_later@{c}") - S("direct"))
    res["R2"] = d2a[1] > 0 and d2b[1] > 0
    L.append(f"R2 the rotation carries the frame (dose {c}): rot_later - wrong_planes {fmt(d2a, 2)}, rot_later - "
             f"direct {fmt(d2b, 2)} -> {'holds' if res['R2'] else 'FAILS'}")
    avg = lambda m, f: np.mean([f(f"{m}@{x}") for x in a.doses], axis=0)  # noqa: E731
    d3 = mean_ci(avg("rot_later", S) - avg("words_later", S))
    res["R3"] = d3[1] > 0
    L.append(f"R3 no dictionary needed (mean over doses): rot_later - words_later {fmt(d3, 2)} -> "
             f"{'holds' if res['R3'] else 'FAILS'}")
    d4 = mean_ci(avg("rot_now", B) - avg("rot_later", B))
    res["R4"] = d4[1] > 0
    L.append(f"R4 later steers the topic, now the word (mean over doses): blurt rot_now - rot_later {fmt(d4, 3)} -> "
             f"{'holds' if res['R4'] else 'FAILS'}")
    best = max(a.doses, key=lambda x: win(tsc, titems, f"rot_later@{x}"))
    res["R5"] = win(tsc, titems, f"rot_later@{best}") - wn >= 0.30
    L.append(f"R5 it comes back: best dose {best}: win {win(tsc, titems, f'rot_later@{best}'):.2f} vs none {wn:.2f} "
             f"-> {'holds' if res['R5'] else 'FAILS'}")
    gain = S(f"rot_later@{c}") - S("none")
    frac = ratio_ci(S(f"rot_later@{c}") - S("relay_off"), gain)
    d6 = mean_ci(S("rand_heads") - S("relay_off"))
    res["R6"] = frac[0] >= 0.20 and d6[1] > 0
    L.append(f"R6 the relay carries it: share removed by relay heads {frac[0]:.2f} [{frac[1]:.2f}, {frac[2]:.2f}]; "
             f"rand_heads - relay_off {fmt(d6, 2)} -> {'holds' if res['R6'] else 'FAILS'}")
    L.append(f"rot_later vs native9 (no prediction), mean over doses: {fmt(mean_ci(avg('rot_later', S) - avg('native9', S)), 2)}")
    L += ["", "----- word frames (clean list; v2 does not steer with them except words_later) -----"]
    for t in T.TEST:
        L.append(f"  {t:10s} {', '.join(fr[t]['words'])}")
    L += ["", f"----- examples (first 3 test items, dose {c}) -----"]
    for it in titems[:3]:
        L.append(f"\n## {it['id']}  (A = {it['A']}, squirrel = {it['B']})")
        L.append(f"  first part: {fr[it['A']]['first_text']!r}")
        for cnd in ["none", f"rot_later@{c}", f"words_later@{c}", f"native9@{c}", f"rot_now@{c}", "wrong_planes"]:
            r = tgen[it["id"]]["rows"][cnd]
            L.append(f"  [{cnd}] score {tsc[it['id'] + '|' + cnd]['score']:+.2f}: {kit.text(r['tokens'])!r}")
    path = os.path.join(a.runs, "results_v2.txt" if not a.smoke else "results_v2_smoke.txt")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    V1.jsave(os.path.join(a.runs, tag, "v2", "predictions.json"), res)
    for l_ in L[:40]:
        say(l_)
    from ss.report import write_html
    shown = ["none"] + [f"{m}@{c}" for m in MAIN] + ["wrong_planes", "direct"]
    write_html(os.path.join(a.runs, "report_v2.html" if not a.smoke else "report_v2_smoke.html"), kit, fr, titems,
               tgen, tsc, shown, L, show=shown)
    say(f"\nresults: {path}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--orl", default=os.path.join("..", "OffsetResolvedJspaceLens"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--first", type=int, default=48)
    ap.add_argument("--new", type=int, default=100)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--doses", default="0.1,0.2,0.4,0.8")
    ap.add_argument("--fit_words", type=int, default=6000)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--steer_frac", type=float, default=0.33)
    ap.add_argument("--read_frac", type=float, default=0.56)
    ap.add_argument("--readout_words", type=int, default=30000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.doses = [float(x) for x in a.doses.split(",")]
    a.clean_words = True
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
        a.device, a.dtype, a.new, a.first, a.readout_words, a.fit_words = "cpu", "float32", 12, 20, 800, 150
        a.doses = [0.5, 2.0]
    os.makedirs(a.runs, exist_ok=True)
    log = open(os.path.join(a.runs, "steer2_log.txt"), "a", encoding="utf-8")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say(f"===== steer2.py {time.strftime('%Y-%m-%d %H:%M')}")
    if a.smoke:
        from ss import smoke
        model, tok, sl, relay = smoke.setup()
        global SINGLE_DOSE
        SINGLE_DOSE = 2.0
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
    if a.doses and SINGLE_DOSE not in a.doses:
        sys.exit(f"--doses must include {SINGLE_DOSE} (the single-dose conditions are compared at it)")
    say(f"[{tag}] loading {a.model}; lens {sp}; relay heads from {rp}")
    model, tok = load(a.model, a.device, a.dtype)
    sl = load_slices(sp)
    run(a, say, model, tok, sl, relay, tag)


if __name__ == "__main__":
    main()
