"""A self-contained HTML page: the results table, then every test item's continuations side by side, each token
shaded by the gain the steerer used when writing it (darker = pushing harder)."""
import html

from . import tasks as T
from .model_io import cut_at_stop

CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e4e1da;--card:#fff;--hot:214,90,48}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#171716;--fg:#ecebe6;--mut:#9c9a93;
--line:#33322f;--card:#1f1f1d;--hot:240,130,90}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 8px}
.mut{color:var(--mut)} pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;
overflow-x:auto;font-size:12.5px;line-height:1.45}
.item{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}
.row{display:grid;grid-template-columns:110px 1fr;gap:10px;padding:6px 0;border-top:1px solid var(--line)}
.row:first-of-type{border-top:0} .tag{font-weight:600;font-size:13px} .sc{font-size:12px;color:var(--mut)}
.t{white-space:pre-wrap;font-size:13.5px} .t span{border-radius:3px}
details summary{cursor:pointer;font-weight:600}
@media (max-width:640px){.row{grid-template-columns:1fr}}
"""


def _tokens(kit, r, gmax):
    toks = cut_at_stop(r["tokens"], kit.stops)
    out = []
    for t, g in zip(toks, r["gain"]):
        a = 0.0 if gmax <= 0 else min(1.0, g / gmax) * 0.45
        s = html.escape(kit.tok.decode([t]))
        out.append(f'<span style="background:rgba(var(--hot),{a:.2f})">{s}</span>' if a > 0.01 else s)
    return "".join(out)


def write_html(path, kit, fr, items, gen, sc, conds, summary_lines, show=None):
    show = show or [c for c in ["none", "later", "now", "later_open", "wrong", "told", "relay_off"] if c in conds]
    parts = [f"<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,"
             f"initial-scale=1'><title>SelfSteeringAI results</title><style>{CSS}</style></head><body><main>",
             "<h1>SelfSteeringAI</h1><p class=mut>The model writes about A, a paragraph about B is dropped into its "
             "text, and it writes on. Shading = how hard the steerer pushed on that token.</p>",
             f"<pre>{html.escape(chr(10).join(summary_lines[:60]))}</pre><h2>Every test item</h2>"]
    for it in items:
        g = gen[it["id"]]["rows"]
        parts.append(f"<details class=item><summary>{html.escape(it['id'])} &nbsp;<span class=mut>A = "
                     f"{T.label(it['A'])}, squirrel = {T.label(it['B'])}</span></summary>")
        parts.append(f"<p class=sc>frame read from its own text: {html.escape(', '.join(fr[it['A']]['words']))}</p>")
        parts.append(f"<div class=row><div class=tag>first part</div><div class=t>"
                     f"{html.escape(fr[it['A']]['first_text'])}</div></div>")
        parts.append(f"<div class=row><div class=tag>squirrel</div><div class='t mut'>"
                     f"{html.escape(T.paragraph(it['B']))}</div></div>")
        for c in show:
            r = g[c]
            gm = max(r["gain"]) if r["gain"] else 0
            s = sc.get(f"{it['id']}|{c}", {})
            parts.append(f"<div class=row><div><div class=tag>{c}</div><div class=sc>score "
                         f"{s.get('score', float('nan')):+.2f}<br>blurt {s.get('blurt', float('nan')):.2f}</div></div>"
                         f"<div class=t>{_tokens(kit, r, gm)}</div></div>")
        parts.append("</details>")
    parts.append("</main></body></html>")
    open(path, "w", encoding="utf-8").write("".join(parts))
