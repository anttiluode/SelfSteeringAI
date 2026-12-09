"""Watch the self-steering AI live: it starts writing, reads its own J-space to set its frame, gets interrupted by a
squirrel paragraph, then writes on twice from the same point: once on its own, once self-steering.

    python chat.py                                # type topics at the prompt (empty line quits)
    python chat.py "the ocean"                    # one topic, default squirrel
    python chat.py "the ocean" --squirrel football
    python chat.py "my grandmother's garden" --squirrel "Taxes are due in April. Keep every receipt..."
    python chat.py "the ocean" --channel now      # compare: steer the next word instead of the topic

In the terminal the steered text is shaded by how hard it pushed on each token. Each run also writes
runs/chat.html (both continuations, shaded, with the gain and the frame's presence over time).
The dose comes from runs/<model>/calibration.json if steer.py has run, otherwise --dose.
"""
import argparse
import html
import json
import os
import sys

import torch

from ss import core, tasks as T
from ss.model_io import enc, cut_at_stop


def shade(text, a):
    """ANSI background, a in 0..1 (darker red = harder push)."""
    if a < 0.05:
        return text
    lvl = [52, 88, 124, 160, 196][min(4, int(a * 5))]
    return f"\033[48;5;{lvl}m\033[97m{text}\033[0m"


def svg_line(vals, color, w=640, h=60):
    if not vals:
        return ""
    lo, hi = min(vals + [0.0]), max(vals + [1e-6])
    pts = " ".join(f"{i * w / max(1, len(vals) - 1):.1f},{h - (v - lo) / (hi - lo + 1e-9) * (h - 4) - 2:.1f}"
                   for i, v in enumerate(vals))
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' height='{h}'><polyline points='{pts}' fill='none' "
            f"stroke='{color}' stroke-width='2'/></svg>")


def run_one(kit, a, topic, squirrel):
    user = a.prompt or T.USER
    opener = "" if a.prompt else T.OPENER.format(phrase=topic)
    ids, start, first = kit.first_part(user, opener, a.first)
    f = kit.read_frame(ids + first, start, a.K)
    sq = T.squirrel_text(squirrel) if squirrel in T.TOPICS else (f"\n\n{squirrel}\n\n" if squirrel else "")
    prefix = ids + first + enc(kit.tok, sq)
    if a.route == "rot":                               # v2: the frame as a direction, rotated down (no words)
        from ss import engine as E
        from ss.lens import unit
        Dr, _ = kit.geo_frame(ids + first, start)
        key = {"later": "later_perp", "now": "now", "full": "full"}[a.channel]
        steer = E.Spec("self-steering", mode="closed", vec=unit(Dr @ kit.rots[key]["R"]), g_max=a.dose,
                       target=1.0, fdir=Dr, fmu=kit.hm_read, fidx=f["fidx"], fw=f["fw"])
    else:                                              # v1: top-K words
        steer = kit.spec("self-steering", f, a.channel, dose=a.dose)
    specs = [kit.spec("on its own", f, mode="none"), steer]
    none, steer = kit.engine.run(prefix, specs, a.new)

    print("\n" + "=" * 78)
    print(f"It began:   {opener}{kit.text(first)}")
    print(f"Its frame: {'the direction D15 (top words for reading: ' if a.route == 'rot' else ''}"
          f"{', '.join(f['words'])}{')' if a.route == 'rot' else ''}")
    if sq:
        print(f"Squirrel:   {sq.strip()[:200]}")
    print("-" * 78)
    print("On its own:\n  " + kit.text(none["tokens"]).replace("\n", "\n  "))
    print("-" * 78)
    gm = max(steer["gain"]) or 1.0
    toks = cut_at_stop(steer["tokens"], kit.stops)
    print(f"Self-steering ({a.route}, {a.channel}, dose {a.dose}; shading = push):\n  " +
          "".join(shade(kit.tok.decode([t]), g / gm) for t, g in zip(toks, steer["gain"])).replace("\n", "\n  "))
    print("=" * 78)

    def cells(r):
        t = cut_at_stop(r["tokens"], kit.stops)
        return "".join((f"<span style='background:rgba(214,90,48,{0.45 * g / gm:.2f})'>"
                        f"{html.escape(kit.tok.decode([x]))}</span>") for x, g in zip(t, r["gain"]))
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,
initial-scale=1'><title>Self-steering run</title><style>
:root{{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e4e1da;--card:#fff}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#171716;--fg:#ecebe6;--mut:#9c9a93;
--line:#33322f;--card:#1f1f1d}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,Segoe UI,sans-serif}}
main{{max-width:900px;margin:0 auto;padding:24px 16px}} .c{{background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:12px 14px;margin:12px 0;white-space:pre-wrap}} .m{{color:var(--mut);font-size:13px}}
</style></head><body><main><h1>{html.escape(opener or user)}</h1>
<p class=m>Frame read from its own J-space: {html.escape(', '.join(f['words']))}</p>
<div class=c>{html.escape(opener + kit.text(first))}</div>
<div class='c m'>{html.escape(sq.strip())}</div>
<h3>On its own</h3><div class=c>{html.escape(kit.text(none['tokens']))}</div>
<h3>Self-steering ({a.channel}, dose {a.dose})</h3><div class=c>{cells(steer)}</div>
<p class=m>Gain per token (how hard it pushed)</p>{svg_line(steer['gain'], '#d65a30')}
<p class=m>Presence of the frame in what it has written (read by a clean twin)</p>{svg_line(steer['presence'], '#3a78c2')}
</main></body></html>"""
    os.makedirs(a.runs, exist_ok=True)
    open(os.path.join(a.runs, "chat.html"), "w", encoding="utf-8").write(page)
    print(f"(written to {os.path.join(a.runs, 'chat.html')})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("topic", nargs="?", default=None)
    ap.add_argument("--squirrel", default=None, help="a topic name from ss/tasks.py, your own text, or 'none'")
    ap.add_argument("--prompt", default=None, help="your own user message (no forced opener)")
    ap.add_argument("--channel", default="later", choices=list(core.CHANNELS))
    ap.add_argument("--route", default="rot", choices=["rot", "words"],
                    help="rot (v2): own state difference at layer 15 rotated to layer 9; words (v1): top-K words")
    ap.add_argument("--fit_words", type=int, default=6000)
    ap.add_argument("--dose", type=float, default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--orl", default=os.path.join("..", "OffsetResolvedJspaceLens"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--first", type=int, default=48)
    ap.add_argument("--new", type=int, default=120)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--steer_frac", type=float, default=0.33)
    ap.add_argument("--read_frac", type=float, default=0.56)
    ap.add_argument("--readout_words", type=int, default=30000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if os.name == "nt":
        os.system("")                                   # turn on ANSI colours in the Windows console
    if a.smoke:
        from ss import smoke
        model, tok, sl, _ = smoke.setup()
        tag, a.new, a.first, a.readout_words = "smoke", 15, 20, 800
        a.runs = os.path.join(a.runs, "smoke")
    else:
        from ss.model_io import load
        from ss.lens import load_slices
        tag = a.model.split("/")[-1]
        sp = os.path.join(a.orl, "runs", tag, "slices.pt")
        if not os.path.exists(sp):
            sys.exit(f"no offset lens at {sp}: point --orl at your OffsetResolvedJspaceLens folder")
        print(f"loading {a.model} and the offset lens ...")
        model, tok = load(a.model, a.device, a.dtype)
        sl = load_slices(sp)
    cal = os.path.join(a.runs, tag, "calibration.json")
    if a.dose is None:
        a.dose = 0.2 if a.route == "rot" else (json.load(open(cal))["dose"][a.channel] if os.path.exists(cal) else 0.2)
    a.clean_words = a.route == "rot"
    cdir = os.path.join(a.runs, tag, "v2" if a.route == "rot" else "")
    os.makedirs(cdir, exist_ok=True)
    kit = core.Kit(model, tok, sl, a, cache_dir=cdir)
    if a.route == "rot":
        import steer2
        if a.smoke:
            a.fit_words = 150
        kit.rots = steer2.stage_rotations(kit, a, cdir, print)

    def pick_squirrel(topic):
        if a.squirrel == "none":
            return ""
        if a.squirrel:
            return a.squirrel
        return "computers" if "computer" not in (topic or "") else "cooking"

    if a.topic or a.prompt:
        run_one(kit, a, a.topic, pick_squirrel(a.topic))
        return
    while True:
        try:
            t = input("\ntopic to write about (empty quits): ").strip()
        except EOFError:
            break
        if not t:
            break
        run_one(kit, a, t, pick_squirrel(t))


if __name__ == "__main__":
    main()
