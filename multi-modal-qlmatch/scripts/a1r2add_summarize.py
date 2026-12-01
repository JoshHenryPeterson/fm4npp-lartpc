"""A1 round-2 addendum summary: python a1r2add_summarize.py [--c-dir DIR]  ->  W/a1r2add/full/summary.{md,json}.
CL and C+XF are read from W/a1r2/full (round 2, unchanged); C from W/a1r2add/full. Per-event-median T1 comes from the saved
preds npz via the round-2 code path (a1r2_summarize.npz_stats -> paper_metrics.t1, cached in t1_npz.json).
Missing runs are reported (summary.json 'missing'), not fatal."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1r2_summarize as R2

W = os.environ.get("QLFM_WORK", "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work")
DIRS = {"qlfm_M_CL": W + "/a1r2/full", "qlfm_M_C_xf": W + "/a1r2/full", "qlfm_M_C": W + "/a1r2add/full"}
NAMES = {"qlfm_M_CL": "CL", "qlfm_M_C_xf": "C+XF", "qlfm_M_C": "C"}
SEEDS = [0, 1, 2]


def load():
    out, missing = {}, []
    for m, base in DIRS.items():
        out[m] = {}
        for s in SEEDS:
            d = os.path.join(base, R2.tag(m, s))
            if not os.path.exists(os.path.join(d, "metrics.json")):
                missing.append(f"{m} s{s}"); continue
            res = json.load(open(os.path.join(d, "metrics.json")))["results"]
            R2.errors.clear()
            npz = R2.npz_stats(d)
            if R2.errors or set(npz) != {"nominal", "w_meas3d"}:
                missing.append(f"{m} s{s} npz: {R2.errors}"); continue
            h, e = res["hit"], res["evt_nu"]
            out[m][s] = dict(
                t1q=dict(nom=h["nominal"]["score"], var=h["w_meas3d"]["score"], delta=h["w_meas3d"]["delta"], ci=h["w_meas3d"]["delta_ci95"]),
                t1e=dict(nom=npz["nominal"]["all"]["evt_med"], var=npz["w_meas3d"]["all"]["evt_med"],
                         delta=npz["w_meas3d"]["all"]["evt_med"] - npz["nominal"]["all"]["evt_med"], ci=None),
                t2=dict(nom=e["nominal"]["score"], var=e["w_meas3d"]["score"], delta=e["w_meas3d"]["delta"], ci=e["w_meas3d"]["delta_ci95"]))
    return out, missing


def agg(per_seed, key, f):
    x = [per_seed[s][key][f] for s in sorted(per_seed)]
    return dict(mean=float(np.mean(x)), sd=float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, n=len(x), per_seed=x)


def summarize():
    runs, missing = load()
    S = {"missing": missing, "models": {}}
    for m, ps in runs.items():
        if not ps:
            continue
        S["models"][m] = {"name": NAMES[m], "seeds": sorted(ps),
                          **{k: {f: agg(ps, k, f) for f in ("nom", "var", "delta")} for k in ("t1q", "t1e", "t2")},
                          "ci": {k: {str(s): ps[s][k]["ci"] for s in sorted(ps)} for k in ("t1q", "t2")}}
    return S


def main():
    S = summarize()
    full = W + "/a1r2add/full"
    os.makedirs(full, exist_ok=True)
    json.dump(S, open(full + "/summary.json.tmp", "w"), indent=1); os.replace(full + "/summary.json.tmp", full + "/summary.json")
    L = ["# A1 round-2 addendum summary", "", "Mean ± seed SD (ddof=1). Delta = w_meas3d - nominal.", "",
         "| model | n seeds | T1 qwtd nominal | T1 qwtd Δ | T1 evt-med nominal | T1 evt-med Δ | T2 nominal | T2 Δ |", "|---|---|---|---|---|---|---|---|"]
    f = lambda a, p="{:.4f}": (p + " ± " + p.replace("+", "")).format(a["mean"], a["sd"])
    for m, d in S["models"].items():
        L.append(f"| {d['name']} | {len(d['seeds'])} | {f(d['t1q']['nom'])} | {f(d['t1q']['delta'], '{:+.4f}')} | {f(d['t1e']['nom'])} | "
                 f"{f(d['t1e']['delta'], '{:+.4f}')} | {f(d['t2']['nom'])} | {f(d['t2']['delta'], '{:+.4f}')} |")
    if missing := S["missing"]:
        L += ["", "Missing: " + "; ".join(missing)]
    open(full + "/summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if "qlfm_M_C" in S["models"] and len(S["models"]["qlfm_M_C"]["seeds"]) == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
