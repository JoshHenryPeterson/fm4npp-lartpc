"""Light-token ablation (ablt) unit checks (CPU): pytest tests/test_ablt.py  (SBND geometry is forced below)."""
import os
import sys
import types

os.environ.setdefault("QLFM_DETECTOR", "sbnd")      # qlfm.geometry reads this at import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402
import torch  # noqa: E402

from qlfm import geometry as G  # noqa: E402
from qlfm.models.fm import FM, FMCfg  # noqa: E402
from qlfm.tokenize import TokCfg, tokenize_flash, tokenize_light  # noqa: E402

W = os.environ.get("QLFM_WORK", "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work")
sbnd = pytest.mark.skipif(G.N_PMT != 120, reason="needs QLFM_DETECTOR=sbnd")


def _events():
    n = G.N_PMT
    pmt = torch.zeros(2, n)
    pmt[1, :5] = torch.tensor([3.0, 0.0, 10.0, 100.0, 387.0])
    return pmt, torch.tensor([-1.0, 1.2]), torch.tensor([0.0, 500.0])


@pytest.mark.parametrize("sentinel", [-1.0, -1e4])
def test_no_flash(sentinel):
    pmt, t, pe = _events()
    t[0] = sentinel
    n = G.N_PMT
    f = tokenize_flash(pmt, t, pe, "flash").feat
    assert f.shape == (2, n + 3)
    assert (f[0] == 0).all()                                  # has, time, PE all zero
    p = tokenize_flash(pmt, t, pe, "pmt_flash").feat
    assert p.shape == (2 * n, 3)
    assert (p[:n] == 0).all()


def test_no_flash_pe_zeroed_even_if_nonzero_input():
    pmt, t, pe = _events()
    pmt[0, :3] = 7.0
    t[0], pe[0] = -1.0, 0.0
    assert (tokenize_flash(pmt, t, pe, "flash").feat[0] == 0).all()
    assert (tokenize_flash(pmt, t, pe, "pmt_flash").feat[:G.N_PMT] == 0).all()


def test_real_flash_unchanged():
    pmt, t, pe = _events()
    n = G.N_PMT
    f = tokenize_flash(pmt, t, pe, "flash").feat[1]
    assert torch.allclose(f[:n], torch.log1p(pmt[1]))
    assert torch.allclose(f[n], torch.tensor(1.2 / 3.0))
    assert torch.allclose(f[n + 1], torch.log1p(torch.tensor(500.0)))
    assert f[n + 2] == 1
    p = tokenize_flash(pmt, t, pe, "pmt_flash")
    q = p.feat[n:]
    assert torch.allclose(q[:, 0], torch.log1p(pmt[1]))
    assert torch.allclose(q[:, 1], torch.log1p(torch.tensor(500.0)).expand(n))
    assert (q[:, 2] == 1).all()
    assert (p.evt == torch.arange(2).repeat_interleave(n)).all() and (p.pmt == torch.arange(n).repeat(2)).all()


@sbnd
def test_flash_dims():
    pmt, t, pe = _events()
    assert tokenize_flash(pmt, t, pe, "flash").feat.shape == (2, 123)
    assert tokenize_flash(pmt, t, pe, "pmt_flash").feat.shape == (240, 3)


@sbnd
def test_tokenize_light_frozen():
    g = torch.Generator().manual_seed(0)
    n = 200
    ch = torch.randint(0, G.N_PMT, (n,), generator=g)
    t = torch.rand(n, generator=g) * 25 - 1
    pe = torch.rand(n, generator=g) * 50
    evt = torch.randint(0, 2, (n,), generator=g)
    lt = tokenize_light(ch, t, pe, evt, 2, TokCfg())
    assert lt.feat.shape == (240, 17)
    assert lt.feat.sum().item() == pytest.approx(CHECKSUM, rel=1e-5)
    assert (lt.feat * torch.arange(1, 241)[:, None]).sum().item() == pytest.approx(CHECKSUM_W, rel=1e-5)


CHECKSUM = 911.1472778320312   # frozen from the pre-change tokenize_light
CHECKSUM_W = 110194.5859375


@sbnd
@pytest.mark.parametrize("lt,dim", [("pmt", 17), ("flash", 123), ("pmt_flash", 3)])
def test_fm_builds(lt, dim):
    fm = FM(FMCfg(d=32, depth=1, heads=2, light_tok=lt))
    assert fm.light_feat == dim


@sbnd
@pytest.mark.parametrize("ckpt", [f"{W}/abl1/pre/abl1_nostem/fm.pt",
                                  "/lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work/sbnd_full/pre/m_cl/fm.pt"])
def test_strict_load(ckpt):
    if not os.path.exists(ckpt):
        pytest.skip(f"{ckpt} absent")
    from qlfm.ref.qlfm_backbone import build
    try:
        bb = build("qlfm", types.SimpleNamespace(max_tokens=None), ckpt)   # asserts / strict loads inside
    except Exception as e:
        if "spconv" in str(e) or "cuda" in str(e).lower():
            pytest.skip(f"needs spconv/GPU: {e}")
        raise
    assert bb is not None
