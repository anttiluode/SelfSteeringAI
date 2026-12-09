"""Exact checks of the steering loop on a tiny random Qwen3 in float64 (CPU, seconds). Each is an identity that must
hold if the engine does what steer.py assumes.
    python tests/test_engine.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ss import smoke, engine as E, lens as LZ  # noqa: E402
from ss.model_io import parts, resid_module, out_tensor, replace_out  # noqa: E402

model, tok, sl, relay = smoke.setup()
model = model.double()
d = model.config.hidden_size
lens = LZ.Lens(model, sl, "cpu")
ids, words = LZ.readout_words(tok, 500)
reader = LZ.Reader(lens, 6, ids, words)
reader.V = reader.V.double()
L_STEER, L_READ = 3, 5
eng = E.Engine(model, reader, L_STEER, L_READ, hbar=4.0)
g = torch.Generator().manual_seed(1)
prefix = torch.randint(0, 900, (30,), generator=g).tolist()
v = LZ.unit(torch.randn(d, generator=g, dtype=torch.float64))
fidx, fw = [1, 5, 9], [0.5, 0.3, 0.2]
N = 12


def spec(name, mode="open", gm=0.6, vec=v, restore=None):
    return E.Spec(name, mode=mode, vec=vec, g_max=gm, fidx=fidx, fw=fw, target=0.5, restore=restore)


def logits_full(x, pushes, start):
    """Full forward of x (1, T) with pushes[j] added to h_L_STEER at position start + j."""
    def hk(m, i, o):
        h = out_tensor(o).clone()
        for j, p in enumerate(pushes):
            h[:, start + j] += p
        return replace_out(o, h)
    handle = resid_module(model, L_STEER).register_forward_hook(hk)
    try:
        return model(input_ids=x, use_cache=False).logits[0]
    finally:
        handle.remove()


with torch.no_grad():
    # 1. zero gain = no steering, and twins copy their partner's tokens
    o = eng.run(prefix, [E.Spec("none", fidx=fidx, fw=fw), spec("zero", gm=0.0), spec("closed0", "closed", 0.0)], N)
    assert o[0]["tokens"] == o[1]["tokens"] == o[2]["tokens"]
    print("1. zero gain (open and closed) gives exactly the unsteered text: ok")

    # 2. rows do not leak into each other: a steered row in a batch = the same row alone
    a = eng.run(prefix, [E.Spec("none"), spec("s", gm=2.0), spec("c", "closed", 2.0)], N)
    b = eng.run(prefix, [spec("s", gm=2.0)], N)
    c = eng.run(prefix, [spec("c", "closed", 2.0)], N)
    assert a[1]["tokens"] == b[0]["tokens"] and a[1]["gain"] == b[0]["gain"]
    assert a[2]["tokens"] == c[0]["tokens"]
    assert max(abs(x - y) for x, y in zip(a[2]["gain"], c[0]["gain"])) < 1e-9
    print(f"2. batch rows are independent (steered text differs from unsteered: "
          f"{a[1]['tokens'] != a[0]['tokens']}): ok")

    # 3. cached generation = a full forward with the same pushes at the same positions
    for s in (spec("open", gm=2.0), spec("closed", "closed", 2.0)):
        r = eng.run(prefix, [s], N)[0]
        T = len(prefix)
        x = torch.tensor([prefix + r["tokens"][:-1]])
        pushes = [gg * eng.hbar * v for gg in r["gain"]]
        lg = logits_full(x, pushes, T - 1)
        pred = lg[T - 1:].argmax(-1).tolist()
        assert pred == r["tokens"], (pred, r["tokens"])
    print("3. cached generation equals a full forward with the recorded pushes (open and closed gain): ok")

    # 4. the ear is clean: presence read from the twin = presence of an unpushed full forward on the same tokens
    r = eng.run(prefix, [spec("closed", "closed", 2.0)], N)[0]
    T = len(prefix)
    full = prefix + r["tokens"][:-1]
    H = E.states(model, full, L_READ)                    # (len, d)
    z = reader.z_sub(H[T - 2:T - 2 + N], torch.tensor([fidx] * N))
    pres = (z * torch.tensor(fw, dtype=z.dtype)).sum(1)
    assert torch.allclose(pres, torch.tensor(r["presence"], dtype=pres.dtype), atol=1e-8)
    print("4. presence is read from an unpushed reading of the written text (the clean twin): ok")

    # 5. restoring heads BELOW the steer layer changes nothing (the push has not reached them)
    early = [(1, 0), (2, 1), (2, 3)]
    a = eng.run(prefix, [spec("s", gm=2.0)], N)[0]
    b = eng.run(prefix, [spec("s", gm=2.0, restore=early)], N)[0]
    assert a["tokens"] == b["tokens"]
    #    and restoring heads at and after it does something (it is wired up)
    late = [(m, h) for m in range(L_STEER, 8) for h in range(4)]
    seen = []
    hk = model.get_output_embeddings().register_forward_hook(lambda m, i, o: seen.append(o[0, -1].clone()))
    eng.run(prefix, [spec("s", gm=3.0)], 4)
    eng.run(prefix, [spec("s", gm=3.0, restore=late)], 4)
    hk.remove()
    moved = float((torch.stack(seen[1:5]) - torch.stack(seen[6:10])).abs().max())
    assert moved > 1e-6, moved
    print(f"5. restoring heads before the steer layer is a no-op; restoring the later heads moves the logits "
          f"({moved:.2e}): ok")

    # 6. the readout's word directions: later_perp is orthogonal to now, full = now + later
    D = lens.dirs(4, ids[:20])
    assert torch.allclose((LZ.unit(D["now"]) * D["later_perp"]).sum(-1), torch.zeros(20, dtype=torch.float32),
                          atol=1e-4)
    assert torch.allclose(D["full"], D["now"] + D["later"])
    print("6. later_perp is orthogonal to now; full = now + later: ok")
    # 7. the geometric ear (v2): presence = <h_clean - mu, D> / <D, D>, and a closed gain with it is reproducible
    Dg = torch.randn(d, generator=g, dtype=torch.float64)
    mu = torch.randn(d, generator=g, dtype=torch.float64)
    sg = E.Spec("geo", mode="closed", vec=v, g_max=2.0, target=1.0, fdir=Dg, fmu=mu)
    r = eng.run(prefix, [E.Spec("none"), sg, spec("closed", "closed", 2.0)], N)
    full = prefix + r[1]["tokens"][:-1]
    H = E.states(model, full, L_READ)[T - 2:T - 2 + N]
    pg = ((H - mu) @ Dg) / (Dg @ Dg)
    assert torch.allclose(pg, torch.tensor(r[1]["presence"], dtype=pg.dtype), atol=1e-8)
    r2 = eng.run(prefix, [spec("closed", "closed", 2.0)], N)[0]
    assert r2["tokens"] == r[2]["tokens"]                 # a word-frame row next to a geometric row is unaffected
    print("7. geometric presence is the clean twin's projection on the frame direction; mixed batches ok: ok")

    # 8. the rotation: orthogonal, and it preserves the pairing <D R, v R> = <D, v> (Murphy & Brostow Eq. 3)
    from ss import rotate as RT
    rot = RT.fit(lens, 6, 3, ids[:200], "later_perp", held_ids=ids[200:260])
    Rm = rot["R"].double()
    assert torch.allclose(Rm @ Rm.T, torch.eye(d, dtype=torch.float64), atol=1e-4)
    Qm = rot["Q"].double()
    assert torch.allclose(Qm @ Qm.T, torch.eye(d, dtype=torch.float64), atol=1e-4)
    vv = torch.randn(d, dtype=torch.float64)
    assert abs(float((Dg @ Rm) @ (vv @ Rm)) - float(Dg @ vv)) < 1e-3 * float(Dg.norm() * vv.norm())
    print(f"8. rotation orthogonal, pairings preserved; tiny-model fit cos {rot['fit_raw']:.2f} -> {rot['fit_cos']:.2f}, "
          f"held-out {rot['held_raw']:.2f} -> {rot['held_cos']:.2f} (wrong planes {rot['held_wrong']:.2f}): ok")
    # 9. the batched judge (right padding) gives each answer exactly what scoring it alone gives
    from ss import measure as Ms
    pr = prefix[:20]
    answers = [[5], [7, 8, 9], [11, 12]]
    batched = Ms._lp_answers(model, pr, answers, pad=0)
    alone = [Ms._lp_answer(model, pr, x) for x in answers]
    assert max(abs(x - y) for x, y in zip(batched, alone)) < 1e-8, (batched, alone)
    print("9. batched judge scoring equals one-at-a-time scoring: ok")
print("all engine checks pass")
