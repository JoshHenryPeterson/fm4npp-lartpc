"""Light-tokenizer ablation: smoke checks run by scripts/pbs/ablt_smoke.pbs (plan section 4, gates 2-5).
  --stage loader  --smoke DIR [--abl DIR]   CPU: smoke batch carries fl_pmt/fl_t/fl_pe and no blob_* / hb_* arrays; has-flash
                                            fraction of train/val/test from the cache (ev_fl_n); end-to-end has=0 check with
                                            tokenize_flash on an enriched batch; writes DIR/has_flash.json
  --stage results --smoke DIR               smoke pretrain / fine-tune outputs: finite losses, fine-tuned backbone light_tok and
                                            light_feat, projected pretrain time, fairness vs abl1_nostem args.json, light-loss
                                            diagnostic (non-blocking); writes DIR/{throughput.txt,loss_ratio.json}"""
import argparse
import json
import math
import os
import statistics
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QLFM_DETECTOR", "sbnd")
ARMS = {"abl_lt_flash": ("flash", 123), "abl_lt_pmtflash": ("pmt_flash", 3)}      # smoke arms: dir -> (light_tok, light_feat)
W = os.environ.get("QLFM_WORK", "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work")
L0 = f"{W}/abl1/pre/abl1_nostem"
CORPUS = ",".join(f"{W}/cache/sbnd_m/{d}" for d in ("bnb", "nuecc", "ncdr"))
SPLITS = f"{W}/cache/splits_sbnd_full.npz"
# args.json keys that may differ between a smoke pretrain and abl1_nostem (plan section 1, gate 3):
ALLOWED = {"light_tok", "seed", "out", "n_params", "time_limit"}
ALLOWED |= {"job_id", "jobid", "pbs_jobid"}                         # job-id stdout key, if the trainer records one
SMOKE_ONLY = {"splits", "subset", "steps", "warmup_steps", "val_every", "n_val", "log_every", "n_train"}   # explicit smoke overrides
SMOKE_VALUES = {"steps": 200, "val_every": 100, "n_val": 256, "log_every": 20, "subset": "pre_smoke"}


def loader(smoke):
    import numpy as np
    import torch
    from qlfm.data.dataset import Corpus, EventDataset, collate
    from qlfm.tokenize import tokenize_flash
    c = Corpus(CORPUS)
    fl_n = c.ev_array("fl_n")
    assert len(fl_n) == c.n
    sp = np.load(SPLITS)
    out = {"n_events": int(c.n), "all": float((fl_n > 0).mean()),
           "no_flash_fraction": {k: float((fl_n[sp[k]] == 0).mean()) for k in ("train", "val", "test")},
           "no_flash_count": {k: int((fl_n[sp[k]] == 0).sum()) for k in ("train", "val", "test")}}
    print("fraction of events with ev_fl_n == 0:", json.dumps(out["no_flash_fraction"]), flush=True)
    s = np.load(f"{smoke}/splits_smoke.npz")
    # batch as in training (blobs=0): fl_* present, no blob / hit-blob arrays
    idx = np.asarray(s["val"][:8])
    ds = EventDataset(c, idx, truth=False, blobs=False)
    bad = [k for k in ds[0] if k.startswith(("blob_", "hb_"))]
    assert not bad, f"blobs=False still loads {bad}"
    b = collate([ds[i] for i in range(len(idx))])
    assert all(k in b for k in ("fl_pmt", "fl_t", "fl_pe")), f"batch lacks flash arrays: {sorted(b)}"
    assert not [k for k in b if k.startswith(("blob_", "hb_"))], "collate: blob arrays present"
    from qlfm import geometry as G
    assert b["fl_pmt"].shape[1] == G.N_PMT == 120, (b["fl_pmt"].shape, G.N_PMT)
    print("batch: fl_pmt/fl_t/fl_pe present, no blob_*/hb_* arrays", flush=True)
    # end-to-end has-flash check on an enriched batch (the 2% no-flash events are rare in a random batch)
    rng = np.random.default_rng(0)
    pool = np.sort(np.concatenate([sp["val"], sp["test"]]))
    no, yes = pool[fl_n[pool] == 0], pool[fl_n[pool] > 0]
    idx = np.sort(np.concatenate([rng.permutation(no)[:128], rng.permutation(yes)[:128]]))
    b = collate([EventDataset(c, idx, blobs=False)[i] for i in range(len(idx))])
    want = (fl_n[idx] == 0)
    for mode, col in (("flash", -1), ("pmt_flash", 2)):
        tk = tokenize_flash(b["fl_pmt"], b["fl_t"], b["fl_pe"], mode)
        has = tk.feat[:, col].numpy()
        if mode == "pmt_flash":
            has = has.reshape(len(idx), -1)
            assert (has == has[:, :1]).all(), "has-flash differs between the PMT tokens of one event"
            has = has[:, 0]
        frac_tok = float((has == 0).mean())
        assert ((has == 0) == want).all(), f"{mode}: has=0 tokens != events with ev_fl_n == 0"
        assert abs(frac_tok - float(want.mean())) < 1e-9, (mode, frac_tok, float(want.mean()))
        if mode == "flash":
            f = tk.feat[torch.from_numpy(want)]
            assert float(f.abs().sum()) == 0.0, "no-flash tokens have non-zero features"
        out[f"e2e_{mode}"] = dict(n=int(len(idx)), frac_has0_tokens=frac_tok, frac_ev_fl_n0=float(want.mean()))
    print("end-to-end has=0 check: ok", json.dumps({k: v for k, v in out.items() if k.startswith("e2e")}), flush=True)
    json.dump(out, open(f"{smoke}/has_flash.json", "w"), indent=1)


def results(smoke):
    lines, ratio = [], {}
    a0 = json.load(open(f"{L0}/args.json"))
    l0 = [json.loads(x) for x in open(f"{L0}/log.jsonl") if x.strip()]
    l0_tr = next((r for r in l0 if r.get("step") == 4000 and "loss_c" in r), None)
    l0_val = next((r for r in l0 if r.get("step") == 4000 and "val_loss_c" in r), None)
    ratio["L0_step4000"] = dict(train=l0_tr and dict(loss_l=l0_tr["loss_l"], loss_l_all=l0_tr["loss_l_all"], loss_c=l0_tr["loss_c"]),
                                val=l0_val)
    if l0_tr:
        ratio["L0_step4000"]["loss_l_over_loss_c"] = l0_tr["loss_l"] / l0_tr["loss_c"]
        ratio["L0_step4000"]["loss_l_all_over_loss_c"] = l0_tr["loss_l_all"] / l0_tr["loss_c"]
    from qlfm.ref.qlfm_backbone import build
    for a, (tok, nfeat) in ARMS.items():
        d = f"{smoke}/pre/{a}"
        recs = [json.loads(x) for x in open(f"{d}/log.jsonl") if x.strip()]
        losses = [r[k] for r in recs for k in ("loss", "loss_c", "loss_l", "loss_l_all", "val_loss", "val_loss_c", "val_loss_l") if k in r]
        assert losses and all(math.isfinite(v) for v in losses), f"{a}: non-finite or missing pretrain losses"
        assert any("val_loss_c" in r for r in recs), f"{a}: no validation record"
        args = json.load(open(f"{d}/args.json"))
        assert args["light_tok"] == tok and args["pmt_pos"] == "v2" and args["charge_stem"] == "mlp" and args["blobs"] == 0 \
            and args["pos3d"] == 0 and args["aux3d_weight"] == 0 and args["stem_visible_only"] == 0 and args["seed"] == 0, (a, args)
        # fairness (gate 3): only the allowed keys differ from abl1_nostem
        diff = {k for k in set(args) | set(a0) if args.get(k) != a0.get(k)}
        extra = diff - ALLOWED - SMOKE_ONLY
        assert not extra, f"{a}: args differ from abl1_nostem in {sorted(extra)}: " + str({k: (args.get(k), a0.get(k)) for k in extra})
        for k, v in SMOKE_VALUES.items():
            assert args[k] == v, f"{a}: smoke override {k}={args[k]} (expected {v})"
        # light_feat / light_tok of the pretrained and of the fine-tuned backbone
        bb = build("qlfm", types.SimpleNamespace(max_tokens=None), f"{d}/fm.pt")
        assert bb.fm.cfg.light_tok == tok and bb.fm.light_feat == nfeat, (a, bb.fm.cfg.light_tok, bb.fm.light_feat)
        m = json.load(open(f"{smoke}/down/{a}_finetune_s0/metrics.json"))
        # metrics.json records train_multitask's own CLI args; with --fm, light_tok/pmt_pos/charge_stem come from fm.pt
        # (qlfm_backbone.build), so its "light_tok" is the unused default "pmt". Check the fm path and the weights instead.
        import torch
        assert m["fm"].endswith(f"/pre/{a}/fm.pt"), (a, m["fm"])
        sd = torch.load(f"{smoke}/down/{a}_finetune_s0/best.pt", map_location="cpu", weights_only=False)
        sd = sd.get("model", sd)
        nin = {tuple(v.shape)[1] for k, v in sd.items() if k.startswith("backbone.fm.light.") and v.ndim == 2}
        assert nfeat in nin, (a, "fine-tuned light input dims", sorted(nin), "expected", nfeat)
        for t, k in (("hit", "f1_q"), ("evt_nu", "auc"), ("flavor", "macro_f1"), ("energy", "resolution"), ("light", "mse")):
            assert math.isfinite(m["test"][t][k]), f"{a}: fine-tune test {t}.{k} not finite"
        assert all(math.isfinite(v) for r in m["val_log"] for k, v in r.items() if k.startswith("loss_")), f"{a}: fine-tune losses not finite"
        ev = [r["ev_per_s"] for r in recs if "ev_per_s" in r and r.get("step", 0) >= 100]
        assert ev, f"{a}: no throughput records"
        r = statistics.median(ev)
        proj = 34000 * args["bs"] * args["world"] / r / 3600
        assert proj < 12.0, f"{a}: projected {proj:.1f} node-h for 34000 steps (> 12)"
        lines.append(f"{a} light_tok={tok} light_feat={nfeat} ev_per_s={r:.1f} projected_pretrain_node_h={proj:.2f}")
        # non-blocking diagnostic: light / charge loss ratio at step 200 (smoke) vs L0 at step 4000
        tr = [x for x in recs if "loss_c" in x and "loss_l" in x]
        last = tr[-1] if tr else None
        ratio[a] = dict(step=last and last.get("step"), loss_c=last and last["loss_c"], loss_l=last and last["loss_l"],
                        loss_l_all=last and last.get("loss_l_all"),
                        loss_l_over_loss_c=last and last["loss_l"] / last["loss_c"],
                        loss_l_all_over_loss_c=last and last.get("loss_l_all", float("nan")) / last["loss_c"])
        print(f"{a}: loss_l/loss_c={ratio[a]['loss_l_over_loss_c']:.3f} loss_l_all/loss_c={ratio[a]['loss_l_all_over_loss_c']:.3f}"
              f" (step {ratio[a]['step']}); L0 step 4000: {ratio['L0_step4000'].get('loss_l_over_loss_c')}", flush=True)
    open(f"{smoke}/throughput.txt", "w").write("\n".join(lines) + "\n")
    json.dump(ratio, open(f"{smoke}/loss_ratio.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["loader", "results"])
    ap.add_argument("--smoke", required=True)
    a = ap.parse_args()
    loader(a.smoke) if a.stage == "loader" else results(a.smoke)
    print("OK")
