"""Architecture ablation round 1: smoke checks run by scripts/pbs/abl1_smoke.pbs.
  --stage gpu      zero-init equality of the stems on GPU, old checkpoints load strictly, loader skips blob arrays with blobs=False
  --stage results  --smoke DIR: smoke pretrain / fine-tune outputs are finite and complete; writes DIR/throughput.txt"""
import argparse
import json
import math
import os
import statistics
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
ARMS = ("abl1_nostem", "abl1_hwstem", "abl1_hybrid")
STEMS = {"abl1_nostem": "mlp", "abl1_hwstem": "cnn", "abl1_hybrid": "hybrid"}
W = os.environ.get("QLFM_WORK", "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work")
Y = os.environ.get("QLFM_REF_WORK", "/lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work")


def gpu():
    import torch
    from test_abl1 import test_zero_init
    assert torch.cuda.is_available(), "no GPU"
    r = test_zero_init("cuda")
    assert r == "ran", f"zero-init check on GPU: {r}"
    print("zero-init equality on GPU (mlp = cnn = hybrid): ok", flush=True)
    from qlfm.ref.qlfm_backbone import build
    bb = build("qlfm", types.SimpleNamespace(max_tokens=None), f"{Y}/sbnd_full/pre/m_cl/fm.pt")   # strict unless detector-specific
    print("old checkpoint (M CL) loads strictly: ok", type(bb).__name__, flush=True)
    from qlfm.data.dataset import Corpus, EventDataset, collate
    c = Corpus(",".join(f"{W}/cache/sbnd_m/{d}" for d in ("bnb", "nuecc", "ncdr")))
    off = EventDataset(c, [0, 1, 2], truth=True, blobs=False)
    bad = [k for k in off[0] if k.startswith(("blob_", "hb_"))]
    assert not bad, f"blobs=False still loads {bad}"
    bo = collate([off[i] for i in range(3)])
    assert not [k for k in bo if k.startswith(("blob_", "hb_"))], "collate: blob arrays present"
    print("loader blobs=False: no blob_* / hb_* arrays; hit_txyz present:", "hit_txyz" in bo, flush=True)
    on = EventDataset(c, [0, 1, 2], truth=True)
    print("loader default (blobs=True): blob arrays present:", any(k.startswith("blob_") for k in on[0]), flush=True)


def results(smoke):
    lines = []
    for a in ARMS:
        d = f"{smoke}/pre/{a}"
        recs = [json.loads(x) for x in open(f"{d}/log.jsonl") if x.strip()]
        losses = [r[k] for r in recs for k in ("loss", "loss_c", "val_loss", "val_loss_c", "val_loss_l") if k in r]
        assert losses and all(math.isfinite(v) for v in losses), f"{a}: non-finite or missing pretrain losses"
        assert any("val_loss_c" in r for r in recs), f"{a}: no validation record"
        args = json.load(open(f"{d}/args.json"))
        assert args["charge_stem"] == STEMS[a] and args["pmt_pos"] == "v2" and args["blobs"] == 0 and args["pos3d"] == 0 \
            and args["aux3d_weight"] == 0 and args["stem_visible_only"] == (0 if STEMS[a] == "mlp" else 1), (a, args)
        ev = [r["ev_per_s"] for r in recs if "ev_per_s" in r and r.get("step", 0) >= 100]
        assert ev, f"{a}: no throughput records"
        r = statistics.median(ev)
        proj = 34000 * args["bs"] * args["world"] / r / 3600
        assert proj < 12.0, f"{a}: projected {proj:.1f} node-h for 34000 steps (> 12)"
        lines.append(f"{a} ev_per_s={r:.1f} projected_pretrain_node_h={proj:.2f}")
        m = json.load(open(f"{smoke}/down/{a}_finetune_s0/metrics.json"))
        for t, k in (("hit", "f1_q"), ("evt_nu", "auc"), ("flavor", "macro_f1"), ("energy", "resolution"), ("light", "mse")):
            assert math.isfinite(m["test"][t][k]), f"{a}: fine-tune test {t}.{k} not finite"
    open(f"{smoke}/throughput.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gpu", "results"])
    ap.add_argument("--smoke")
    a = ap.parse_args()
    gpu() if a.stage == "gpu" else results(a.smoke)
    print("OK")
