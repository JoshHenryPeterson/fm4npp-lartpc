"""Acceptance checks for the C runs (plan §3.1 / §3.2).
python a1r2add_check.py train RUN [RUN...]        # §3.1: metrics.json + model has no light
python a1r2add_check.py smoke EVAL_OUT TRAIN_RUN  # §3.2: smoke eval vs training-time test score
Exit 0 only if every hard check passes."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
fails = []


def check(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)
    if not cond:
        fails.append(name)


def train(run):
    mp = os.path.join(run, "metrics.json")
    check(f"{run}: metrics.json", os.path.exists(mp))
    if not os.path.exists(mp):
        return
    a = json.load(open(mp))
    check("late_light == 0", a.get("late_light") == 0, str(a.get("late_light")))
    check("tasks without light", "light" not in a["tasks"] and set(a["tasks"]) == {"hit", "evt_nu", "flavor", "energy"}, str(a["tasks"]))
    check("fm path m_c_f0.90", a["fm"].rstrip("/").endswith("pre/m_c_f0.90/fm.pt"), a["fm"])
    check("not truncated", a.get("truncated") is False, str(a.get("truncated")))
    for t in ("hit", "evt_nu"):
        s = a["test"][t]["score"]
        check(f"test {t} score finite", math.isfinite(s), f"{s:.4f}")
    import torch
    from qlfm.eval_perturb import load_run
    _, _, model, _ = load_run(run, torch.device("cpu"))
    check("model.light is None and model.fusion is None", model.light is None and model.fusion is None)
    bad = [n for n, _ in model.named_parameters() if any(w in n.lower() for w in ("light", "fusion", "light_on"))]
    check("no light/fusion parameters", not bad, str(bad[:5]))
    sd = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
    bad = [k for k in sd if any(w in k.lower() for w in ("light", "fusion"))]
    check("no light/fusion keys in best.pt", not bad, str(bad[:5]))
    check("backbone light_on False", not getattr(model.backbone, "light_on", False))


def smoke(out, run):
    m = json.load(open(os.path.join(out, "metrics.json")))
    tr = json.load(open(os.path.join(run, "metrics.json")))
    h, e = m["results"]["hit"], m["results"]["evt_nu"]
    for t, r in (("hit", h), ("evt_nu", e)):
        d = abs(r["nominal"]["score"] - tr["test"][t]["score"])
        check(f"{t} nominal == training-time test score", d < 1e-3, f"({r['nominal']['score']:.5f} vs {tr['test'][t]['score']:.5f})")
        check(f"{t} w_meas3d finite", math.isfinite(r["w_meas3d"]["score"]) and math.isfinite(r["w_meas3d"]["delta"]), f"d={r['w_meas3d']['delta']:+.4f}")
    check("n_boot 200", m.get("n_boot") == 200)
    check("late_light 0 in eval", m.get("late_light") == 0)
    from qlfm import paper_metrics as PM
    for v in ("nominal", "w_meas3d"):
        p = os.path.join(out, f"preds_{v}.npz")
        check(f"preds_{v}.npz exists", os.path.exists(p))
        if os.path.exists(p):
            g = PM.t1(np.load(p))
            check(f"{v} npz f1_q == in-run", abs(g["f1_q"] - h[v]["score"]) < 2e-3, f"({g['f1_q']:.5f} vs {h[v]['score']:.5f}); evt-med {g['f1_evt_med']:.4f}")
    check("no light metrics in results", "light" not in m["results"])


if __name__ == "__main__":
    if sys.argv[1] == "train":
        for r in sys.argv[2:]:
            train(r)
    else:
        smoke(sys.argv[2], sys.argv[3])
    print("CHECKS " + ("FAILED: " + "; ".join(fails) if fails else "PASSED"))
    sys.exit(1 if fails else 0)
