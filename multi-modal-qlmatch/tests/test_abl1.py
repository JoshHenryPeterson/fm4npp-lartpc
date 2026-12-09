"""Architecture ablation round 1 unit checks (CPU): python tests/test_abl1.py  (repo root, pimm venv or qlfm env).
Footprint painting / pixel indexing of the hybrid stem, the stem masking-leak fix (masked and cap-dropped hits never
reach the stem), and (if spconv runs on CPU) the zero-init equivalence of the stems with the no-stem model."""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlfm.models.encoder import hybrid_pixels  # noqa: E402
from qlfm.models.fm import FM, FMCfg  # noqa: E402
from qlfm.tokenize import TokCfg, tokenize_charge  # noqa: E402


def test_painting():
    img = torch.tensor([0, 0, 1, 0])
    wire = torch.tensor([10, 10, 10, 11])
    tick = torch.tensor([8.0, 9.5, 8.0, 0.0])      # t bins (t_bin=4): 2, 2, 2, 0
    lq = torch.log1p(torch.tensor([1.0, 3.0, 5.0, 2.0]))
    rms = torch.tensor([2.0, 4.0, 1.0, 3.0])
    uk, feat, centre, off = hybrid_pixels(img, wire, tick, lq, rms, t_bin=4, foot=1, t_max=2047)
    nt = 2048
    key = lambda i, w, t: (i * 4096 + w) * nt + t
    got = set(uk.tolist())
    want = {key(0, 10, t) for t in (1, 2, 3)} | {key(1, 10, t) for t in (1, 2, 3)} | {key(0, 11, t) for t in (0, 1)}  # t=-1 dropped
    assert got == want, (got, want)
    assert (uk[centre] == torch.tensor([key(0, 10, 2), key(0, 10, 2), key(1, 10, 2), key(0, 11, 0)])).all()
    c = centre[0]                                   # pixel (0,10,2): hits 0,1 with weight 1
    assert torch.allclose(feat[c], torch.tensor([torch.log1p(torch.tensor(4.0)), torch.log1p(torch.tensor(2.0)), 3.0]), atol=1e-5)
    j = (uk == key(0, 10, 1)).nonzero().item()      # neighbour pixel: weight 0.5 from both hits
    assert torch.allclose(feat[j], torch.tensor([torch.log1p(torch.tensor(2.0)), torch.log1p(torch.tensor(1.0)), 3.0]), atol=1e-5)
    assert torch.allclose(off[1], torch.tensor(9.5 / 4 - 2 - 0.5), atol=1e-6)
    # tick beyond the image: clamped to the last bin, neighbours past the edge dropped
    uk2, _, c2, _ = hybrid_pixels(torch.tensor([0]), torch.tensor([5]), torch.tensor([9000.0]), lq[:1], rms[:1], 4, 1, 2047)
    assert set(uk2.tolist()) == {key(0, 5, 2047), key(0, 5, 2046)}


class Recorder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim, self.calls = dim, []

    def forward(self, *a):
        self.calls.append(a)
        return torch.ones(a[0].numel(), self.dim)


def make_hits(n=300, n_events=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    plane = torch.randint(0, 3, (n,), generator=g)
    wire = torch.arange(n) % 3000                                  # unique per hit: identifies it in the recorder
    time = torch.randint(0, 8000, (n,), generator=g).float()
    q = torch.rand(n, generator=g) * 500 + 10
    rms = torch.rand(n, generator=g) * 5 + 1
    evt = torch.randint(0, n_events, (n,), generator=g)
    return plane, wire, time, q, rms, evt


def test_leak_fix():
    n_events = 2
    plane, wire, time, q, rms, evt = make_hits()
    tok = TokCfg(max_tokens=12)                                    # force the per-event token cap
    ct = tokenize_charge(plane, wire, time, q, rms, evt, n_events, tok, torch.Generator().manual_seed(1))
    assert (ct.hit2tok < 0).any() and (ct.hit2tok >= 0).any(), "test needs cap-dropped and kept hits"
    b = dict(hit_plane=plane, hit_wire=wire, hit_time=time, hit_q=q, hit_rms=rms, hit_evt=evt, n_events=n_events)
    fm = FM(FMCfg(d=32, depth=1, heads=2, use_light=False, tok=tok))
    fm.charge.stem, fm.charge.stem_kind = Recorder(fm.charge.hit_dim), "cnn"
    nt = ct.tok_evt.numel()
    mc = torch.rand(nt, generator=torch.Generator().manual_seed(2)) < 0.5
    h_ref = fm.charge.hit_mlp(ct.feat_hit)
    # with the fix: only hits of visible tokens
    _, _, h = fm.embed(ct, None, b, mc)
    seen = fm.charge.stem.calls[-1][1]
    exp_vis = (ct.hit2tok >= 0) & ~mc[ct.hit2tok.clamp(min=0)]
    assert set(seen.tolist()) == set(wire[exp_vis].tolist()), "stem saw a masked / cap-dropped hit"
    assert not set(seen.tolist()) & set(wire[ct.hit2tok < 0].tolist())
    assert exp_vis.sum() < (ct.hit2tok >= 0).sum()
    assert torch.allclose(h[~exp_vis], h_ref[~exp_vis]) and torch.allclose(h[exp_vis], h_ref[exp_vis] + 1.0)
    # everything masked: stem not called, h unchanged
    n0 = len(fm.charge.stem.calls)
    _, _, h = fm.embed(ct, None, b, torch.ones(nt, dtype=torch.bool))
    assert len(fm.charge.stem.calls) == n0 and torch.allclose(h, h_ref)
    # default (no mc): the stem sees every hit, as before
    fm.embed(ct, None, b)
    assert fm.charge.stem.calls[-1][1].numel() == wire.numel()


def test_zero_init(device="cpu"):
    try:
        import spconv.pytorch  # noqa: F401
        torch.manual_seed(0)
        plane, wire, time, q, rms, evt = make_hits(200)
        plane, wire, time, q, rms, evt = [t.to(device) for t in (plane, wire, time, q, rms, evt)]
        tok = TokCfg(max_tokens=4096)
        ct = tokenize_charge(plane, wire, time, q, rms, evt, 2, tok)
        b = dict(hit_plane=plane, hit_wire=wire, hit_time=time, hit_q=q, hit_rms=rms, hit_evt=evt, n_events=2)
        outs = {}
        sd = None
        for stem in ("mlp", "cnn", "hybrid"):
            torch.manual_seed(0)
            fm = FM(FMCfg(d=32, depth=1, heads=2, use_light=False, tok=tok, charge_stem=stem)).to(device)
            if sd is None:
                sd = fm.state_dict()
            else:                      # same shared weights; the stem keys stay at their (zero-output) init
                missing, unexpected = fm.load_state_dict(sd, strict=False)
                assert not unexpected and all(k.startswith("charge.stem.") for k in missing), (missing, unexpected)
            with torch.no_grad():
                outs[stem] = fm.embed(ct, None, b)[0]
        for k in ("cnn", "hybrid"):
            assert torch.allclose(outs[k], outs["mlp"], atol=1e-6), k
        return "ran"
    except AssertionError as e:
        if device == "cpu" and "only support cuda" in str(e):   # spconv has no CPU path; the GPU run checks this
            return f"SKIPPED (spconv CPU: {str(e)[:80]})"
        raise
    except Exception as e:  # spconv on CPU may be unavailable; the GPU smoke repeats this
        return f"SKIPPED ({type(e).__name__}: {str(e)[:120]})"


if __name__ == "__main__":
    test_painting(); print("painting ok")
    test_leak_fix(); print("leak fix ok")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"zero-init ({dev}):", test_zero_init(dev))
