"""A1 round-4 gates 2-5 on the stage-0 smoke outputs (plan sec. 4): python a1r4_check_smoke.py A1R4_DIR [--w1 W]
Reads A1R4/smoke/eval_{cl,cxf}/ (eval_perturb --max-events, slopes on, preds saved for nominal and w_meas3d),
A1R4/smoke/eval_cl_noslope/ (width-only job for the timing ratio) and A1R4/smoke/bdt/ (20-event dump).
Hard checks (exit 1): width reproduction vs the round-2 predictions restricted to the same events (gate 2, 1e-3);
PE-ratio definitions of the light variants (gate 3); angle diagnostics present (gate 4); dump column checks (gate 5).
Soft checks (logged, WARN only): cathode-bin w_angle factor vs F_MEAS_3D_V2 within 0.10, eval slowdown <= 1.5 (gate 4)."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlfm import eval_perturb as E  # noqa: E402

WORK = os.environ.get("QLFM_WORK", "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work")
TAGS = {"cl": "s3_mt_qlfm_M_CL_finetune_f0.01_s0", "cxf": "s3_mt_qlfm_M_C_xf_finetune_f0.01_s0"}
fails, warns = [], []


def check(name, cond, info="", soft=False):
    print(f"{'PASS' if cond else ('WARN' if soft else 'FAIL')}  {name} {info}", flush=True)
    if not cond:
        (warns if soft else fails).append(name)


def f1_restricted(path, gidx):
    z = np.load(path)
    he = z["hit_evt"]
    m = np.isin(he, gidx)
    q = z["hit_q"][m].clip(min=0).astype(np.float64)
    s, t = z["pred"][m] > 0.5, z["hit_tgt"][m].astype(bool)
    tp, tt, ss = (q * (s & t)).sum(), (q * t).sum(), (q * s).sum()
    eff, pur = tp / max(tt, 1e-9), tp / max(ss, 1e-9)
    return float(2 * eff * pur / max(eff + pur, 1e-9)), int(len(np.unique(he[m])))


def pe_ratio(d, v):
    p = d["light_diag"]["pe_by_variant"][v]
    return {c: np.array(p[c]["after"]) / np.maximum(np.array(p[c]["before"]), 1e-30) for c in ("dim", "bright")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a1r4")
    a = ap.parse_args()
    sm = os.path.join(a.a1r4, "smoke")
    for k, tag in TAGS.items():
        d = os.path.join(sm, f"eval_{k}")
        mp = os.path.join(d, "metrics.json")
        check(f"exists {mp}", os.path.exists(mp))
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp))
        # gate 2: nominal and w_meas3d vs the round-2 full-run predictions restricted to the same events
        for v in ("nominal", "w_meas3d"):
            z = np.load(os.path.join(d, f"preds_{v}.npz"))
            gidx = z["gidx"]
            ref, nev = f1_restricted(os.path.join(WORK, "a1r2", "full", tag, f"preds_{v}.npz"), gidx)
            got, _ = f1_restricted(os.path.join(d, f"preds_{v}.npz"), gidx)       # both sides from fp16-stored predictions
            check(f"gate2 {k} {v} T1 vs round 2 on the same {nev} events", abs(ref - got) < 1e-3 and nev == len(gidx),
                  f"(smoke {got:.5f}, round-2 restricted {ref:.5f}, in-run score {m['results']['hit'][v]['score']:.5f})")
        # gate 3: PE-ratio definitions (windows dt: [-0.25,0.5) [0.5,3) [3,8) [8,inf))
        for v, scale in (("l_slow_v2", 1.0), ("l_comb80_v2", 0.8)):
            r = pe_ratio(m, v)
            ok = abs(r["dim"][0] - scale) < 1e-6 and abs(r["bright"][0] - scale) < 1e-6 and abs(r["dim"][2] - 1) < 1e-6 \
                and abs(r["bright"][2] - 1) < 1e-6 and abs(r["dim"][3] - 1) < 1e-6 and abs(r["bright"][3] - (0.37 if v == "l_comb80_v2" else 1.0)) < 1e-6
            for c, tab in (("dim", E.SLOW_DIM_V2), ("bright", E.SLOW_BRIGHT_V2)):   # mixed window: between the extreme factors
                ok &= scale * min(tab) - 1e-6 <= r[c][1] <= scale * max(tab) + 1e-6
            check(f"gate3 {k} PE ratios of {v} match the definitions", bool(ok), f"(dim {np.round(r['dim'], 4).tolist()} bright {np.round(r['bright'], 4).tolist()})")
        for v in ("l_slow", "l_comb80"):       # old factors unchanged
            r = pe_ratio(m, v)
            check(f"gate3 {k} {v} outer windows", abs(r["dim"][2] - 1) < 1e-6 and abs(r["bright"][3] - (0.37 if v == "l_comb80" else 1.0)) < 1e-6)
        # gate 4: angle diagnostics
        ad = m.get("angle_diag")
        check(f"gate4 {k} angle diagnostics reported", ad is not None and ad["n_nu_hits"] > 0)
        if ad:
            print(f"      n_nu_hits {ad['n_nu_hits']}  frac(n_nb<5) {ad['frac_nnb_lt5']:.3f}  frac_floor {ad['frac_floor']:.4f}  "
                  f"frac_broadened {ad['frac_broadened']:.3f}  s quantiles {ad['s_quantiles']}", flush=True)
            for p, pn in enumerate("UVY"):
                f, n = ad["mean_factor_all_classes"][p][5], ad["n_hits_all_classes"][p][5]
                ref = E.F_MEAS_3D_V2[p][5]
                check(f"gate4 {k} cathode-bin mean w_angle factor plane {pn} within 0.10 of F_MEAS_3D_V2", n > 0 and abs(f - ref) < 0.10,
                      f"({f:.3f} vs {ref:.3f}, n={int(n)})", soft=True)
        for v in ("w_angle", "w_angle_L", "w_angle_Y", "w_angle_UV", "w_meas3dv2"):
            check(f"{k} {v} evaluated", v in m["results"]["hit"])
    # slowdown (soft)
    try:
        ta = json.load(open(os.path.join(sm, "eval_cl", "metrics.json")))["timing_s"]
        tb = json.load(open(os.path.join(sm, "eval_cl_noslope", "metrics.json")))["timing_s"]
        r = ta["w_meas3d"] / tb["w_meas3d"]
        print(f"      eval slowdown with slopes: {r:.2f}x ({ta['w_meas3d']:.0f} s vs {tb['w_meas3d']:.0f} s per pass)", flush=True)
        open(os.path.join(sm, "slowdown.txt"), "w").write(f"{r:.3f}\n")
        check("gate4 eval slowdown <= 1.5x", r <= 1.5, f"({r:.2f})", soft=True)
    except Exception as e:  # noqa: BLE001
        check("gate4 slowdown measured", False, repr(e), soft=True)
    # gate 5: dump columns
    bd = os.path.join(sm, "bdt")
    for s in ("beam_on", "ext", "bnb_overlay"):
        p = os.path.join(bd, f"hits_{s}.npz")
        check(f"exists {p}", os.path.exists(p))
        if not os.path.exists(p):
            continue
        z = np.load(p)
        need = {"integral", "rms", "rms_fm3d", "rms_angle", "plane", "wire", "tick", "is_sim_nu", "wc_nu", "nnb", "s", "gidx", "run", "subrun", "event", "part"}
        check(f"gate5 {s} columns", need <= set(z.files), f"(missing {need - set(z.files)})")
        n = len(z["rms"])
        check(f"gate5 {s} equal lengths", all(len(z[k]) == n for k in need & set(z.files)))
        if s == "bnb_overlay":
            sim, wc = z["is_sim_nu"], z["wc_nu"]
            check("gate5 bnb_overlay is_sim_nu (truth) present and differs from wc_nu", sim.any() and wc.any() and (sim != wc).any(),
                  f"(sim {int(sim.sum())}, wc {int(wc.sum())}, differ {int((sim != wc).sum())})")
            check("gate5 corrected widths differ only on sim-nu hits", np.array_equal(z["rms_fm3d"][~sim], z["rms"][~sim])
                  and np.array_equal(z["rms_angle"][~sim], z["rms"][~sim]) and (z["rms_fm3d"][sim] != z["rms"][sim]).any()
                  and (z["rms_angle"][sim] != z["rms"][sim]).any())
        else:
            check(f"gate5 {s} real-data widths unchanged", np.array_equal(z["rms_fm3d"], z["rms"]) and np.array_equal(z["rms_angle"], z["rms"]) and not z["is_sim_nu"].any())
        key = z["run"].astype(np.int64) * 10**6 + z["subrun"]
        ok = all(len(np.unique(z["part"][key == k])) == 1 for k in np.unique(key))
        check(f"gate5 {s} no subrun shared between parts", ok)
    print("GATE 2-5 smoke checks " + ("FAILED: " + "; ".join(fails) if fails else "PASSED" + (f" (warnings: {'; '.join(warns)})" if warns else "")), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
