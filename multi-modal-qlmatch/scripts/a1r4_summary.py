"""A1 round-4 summaries (plan sec. 1.3, 2.4, 4 gates 2/3 full checks):
python a1r4_summary.py --a1r4 DIR [--part 1|2|all] [--check-full]
Reads DIR/eval/<run>/metrics.json (+ preds_*.npz for per-plane per-event-median T1) and writes DIR/part1/summary.{md,json},
DIR/part2/summary.{md,json}; --check-full compares nominal / w_meas3d with a1r2/full and nominal / l_slow / l_comb80 / l_tail
with a1l1/full (T1 within 0.002, T2 within 0.001) -> DIR/part1/gate_full.txt (exit 1 on mismatch; the caller treats it as a warning).
Mean +- seed SD (ddof 1) over the 3 seeds present; per-seed bootstrap CIs in appendix tables."""
import argparse
import json
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlfm import eval_perturb as E  # noqa: E402

WORK = os.environ.get("QLFM_WORK", "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work")
MODELS = {"qlfm_M_CL": "qlfm-M CL", "qlfm_M_C_xf": "qlfm-M C + XF"}
SEEDS = [0, 1, 2]
PL = "UVY"
NPZ_VARS = ["nominal", "w_meas3dv2", "w_meas3dv2_Y", "w_meas3dv2_UV", "w_angle", "w_angle_Y", "w_angle_UV", "l_comb80_v2"]
errors = []


def tag(m, s):
    return f"s3_mt_{m}_finetune_f0.01_s{s}"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def ms(x, f="{:+.4f}"):
    x = [a for a in x if a is not None and np.isfinite(a)]
    if not x:
        return "n/a"
    return (f + " ± " + f.replace("+", "")).format(np.mean(x), np.std(x, ddof=1) if len(x) > 1 else 0.0)


def ci(x):
    return "[" + ", ".join(f"{a[0]:+.3f},{a[1]:+.3f}" for a in x) + "]" if x else ""


def npz_stats(d):
    """Per-event-median / charge-weighted T1, overall and per plane, for each saved variant (cached in t1_npz.json)."""
    cache = os.path.join(d, "t1_npz.json")
    out = load(cache) or {}
    from qlfm import paper_metrics as PM
    changed = False
    for v in NPZ_VARS:
        p = os.path.join(d, f"preds_{v}.npz")
        if v in out or not os.path.exists(p):
            continue
        z = np.load(p)
        g, bp = PM.t1(z), PM.t1_by_plane(z)
        out[v] = dict(all=dict(evt_med=g["f1_evt_med"], f1_q=g["f1_q"]),
                      by_plane={k: dict(evt_med=x["f1_evt_med"], f1_q=x["f1_q"]) for k, x in bp.items()})
        changed = True
        print(f"  {os.path.basename(d)} {v}: evt-med {g['f1_evt_med']:.4f}", flush=True)
    if changed:
        json.dump(out, open(cache + ".tmp", "w"), indent=1)
        os.replace(cache + ".tmp", cache)
    return out


def collect(a1r4, with_npz=True):
    runs = {}
    for m in MODELS:
        for s in SEEDS:
            d = os.path.join(a1r4, "eval", tag(m, s))
            r = load(os.path.join(d, "metrics.json"))
            if r is None:
                errors.append(f"missing metrics.json: {tag(m, s)}")
                continue
            npz = {}
            if with_npz:
                try:
                    npz = npz_stats(d)
                except Exception:
                    errors.append(f"npz postprocessing failed for {tag(m, s)}:\n{traceback.format_exc()}")
            runs[m, s] = dict(m=r, npz=npz)
    return runs


def get(rs, task, v, key, sub=None):
    out = []
    for r in rs:
        x = r["m"]["results"][task].get(v)
        if x is None:
            continue
        if sub:
            x = x.get(sub)
            if x is None:
                continue
        out.append(x[key])
    return out


def delta_table(rs, rows, L, with_cis=True):
    """Main Delta table: T1 charge-wtd, T1 evt-median (in-run bootstrap), T2 all, T2 bright."""
    L += ["| variant | T1 charge-wtd | T1 evt-median | T2 all | T2 bright (pe_win >= 200) | per-seed 95% CI of Δ (T1, T2) |", "|---|---|---|---|---|---|"]
    for v in rows:
        if not all(v in r["m"]["results"]["hit"] for r in rs):
            L.append(f"| {v} | not available | | | | |")
            continue
        if v == "nominal":
            c = [ms(get(rs, "hit", v, "score"), "{:.4f}"), ms([r["m"]["results"]["hit"][v]["evt_med"]["score"] for r in rs], "{:.4f}"),
                 ms(get(rs, "evt_nu", v, "score"), "{:.4f}"), ms(get(rs, "evt_nu", v, "score", "bright"), "{:.4f}"), ""]
        else:
            c = [ms(get(rs, "hit", v, "delta")), ms([r["m"]["results"]["hit"][v]["evt_med"]["delta"] for r in rs]),
                 ms(get(rs, "evt_nu", v, "delta")), ms(get(rs, "evt_nu", v, "delta", "bright")),
                 ci(get(rs, "hit", v, "delta_ci95")) + " " + ci(get(rs, "evt_nu", v, "delta_ci95"))]
        L.append(f"| {v} | " + " | ".join(c) + " |")


def paired(rs, va, vb, task="hit", sub=None):
    """per-seed delta(va) - delta(vb)."""
    a, b = get(rs, task, va, "delta", sub), get(rs, task, vb, "delta", sub)
    return [x - y for x, y in zip(a, b)] if len(a) == len(b) else []


def additivity(rs, vy, vuv, vall, L):
    dy, duv, da = (get(rs, "hit", v, "delta") for v in (vy, vuv, vall))
    if dy and len(dy) == len(duv) == len(da):
        add = [a + b for a, b in zip(dy, duv)]
        L += ["", f"Additivity (T1 charge-wtd), `{vall}`: ΔY + ΔUV = {ms(add)} vs Δall = {ms(da)}; per seed ΔY+ΔUV-Δall = "
              + ", ".join(f"{a - c:+.4f}" for a, c in zip(add, da))]


def per_plane(rs, vars_, L):
    L += ["", "### Per-plane T1 (seed-averaged)", "", "Charge-weighted (in-run; Δ vs nominal on the same plane):", "",
          "| plane | nominal | " + " | ".join(f"{v} Δ" for v in vars_) + " |", "|---|---|" + "---|" * len(vars_)]
    for p in PL:
        g = lambda v, k: [r["m"]["results"]["hit"][v]["by_plane"][p][k] for r in rs if v in r["m"]["results"]["hit"] and "by_plane" in r["m"]["results"]["hit"][v]]
        L.append(f"| {p} | {ms(g('nominal', 'score'), '{:.4f}')} | " + " | ".join(ms(g(v, "delta")) for v in vars_) + " |")
    pv = [v for v in vars_ if v in NPZ_VARS]
    L += ["", "Per-event median F1 (npz; paper definition; Δ vs nominal):", "", "| plane | nominal | " + " | ".join(f"{v} Δ" for v in pv) + " |", "|---|---|" + "---|" * len(pv)]
    for p in PL:
        nom = [r["npz"]["nominal"]["by_plane"][p]["evt_med"] for r in rs if "nominal" in r["npz"]]
        cells = []
        for v in pv:
            x = [r["npz"][v]["by_plane"][p]["evt_med"] - r["npz"]["nominal"]["by_plane"][p]["evt_med"] for r in rs if v in r["npz"] and "nominal" in r["npz"]]
            cells.append(ms(x))
        L.append(f"| {p} | {ms(nom, '{:.4f}')} | " + " | ".join(cells) + " |")


def part1(a1r4):
    runs = collect(a1r4)
    out = dict(models={})
    L = ["# A1 round 4, Part 1: bug-fixed corrections (inference only)", "",
         f"Source: `{a1r4}/eval`. Mean ± seed SD (ddof 1) over the seeds present; Δ vs the nominal pass of the same job (paired). "
         "`w_meas3d`, `l_slow`, `l_comb80` use the OLD tables (round 2); `*_v2` the bug-fixed ones. `l_tail` is not rerun (its factor 0.37 is unchanged); "
         "its round-2 row is quoted from `a1l1/full`.", ""]
    l1 = {}
    for m in MODELS:
        l1[m] = [load(os.path.join(WORK, "a1l1", "full", tag(m, s), "metrics.json")) for s in SEEDS]
    for m, name in MODELS.items():
        rs = [runs[m, s] for s in SEEDS if (m, s) in runs]
        if not rs:
            continue
        L += [f"## {name} ({len(rs)} seeds)", "", "### Width (cf. round-2 Table 2.2; nominal row = absolute score)", ""]
        delta_table(rs, ["nominal", "w_meas3d", "w_meas3dv2", "w_meas3d_Y", "w_meas3dv2_Y", "w_meas3d_UV", "w_meas3dv2_UV"], L)
        for old, new in (("w_meas3d", "w_meas3dv2"), ("w_meas3d_Y", "w_meas3dv2_Y"), ("w_meas3d_UV", "w_meas3dv2_UV")):
            L.append("")
            L.append(f"New − old `{new}` − `{old}` (T1 charge-wtd, per seed paired): {ms(paired(rs, new, old))}; T2: {ms(paired(rs, new, old, 'evt_nu'))}")
        additivity(rs, "w_meas3dv2_Y", "w_meas3dv2_UV", "w_meas3dv2", L)
        per_plane(rs, ["w_meas3dv2", "w_meas3dv2_Y", "w_meas3dv2_UV"], L)
        L += ["", "### Light (cf. round-2 Table 3.2)", ""]
        delta_table(rs, ["nominal", "l_slow", "l_slow_v2", "l_comb80", "l_comb80_v2"], L)
        for old, new in (("l_slow", "l_slow_v2"), ("l_comb80", "l_comb80_v2")):
            L += ["", f"New − old `{new}` − `{old}`: T1 {ms(paired(rs, new, old))}; T2 {ms(paired(rs, new, old, 'evt_nu'))}; T2 bright {ms(paired(rs, new, old, 'evt_nu', 'bright'))}"]
        tail = [x["results"]["hit"]["l_tail"] for x in l1[m] if x] ; tail2 = [x["results"]["evt_nu"]["l_tail"] for x in l1[m] if x]
        if tail:
            L += ["", f"`l_tail` (round 2, not rerun, from `a1l1/full`): T1 Δ {ms([x['delta'] for x in tail])}, T2 Δ {ms([x['delta'] for x in tail2])}, "
                  f"T2 bright Δ {ms([x['bright']['delta'] for x in tail2])}"]
        L += ["", "T2 by native P_b class (Δ vs nominal):", "", "| variant | P_b < 600 PE | P_b >= 600 PE |", "|---|---|---|"]
        for v in ("l_slow", "l_slow_v2", "l_comb80", "l_comb80_v2"):
            L.append(f"| {v} | {ms(get(rs, 'evt_nu', v, 'delta', 'pb_lt600'))} | {ms(get(rs, 'evt_nu', v, 'delta', 'pb_ge600'))} |")
        L += ["", "PE ratio after/before by P_b class and dt window (first seed; windows dt = t - t_b: [-0.25,0.5) [0.5,3) [3,8) [8,inf) us):", "",
              "| variant | dim | bright |", "|---|---|---|"]
        for v in ("l_slow", "l_slow_v2", "l_comb80", "l_comb80_v2"):
            p = rs[0]["m"]["light_diag"]["pe_by_variant"].get(v)
            if p:
                f = lambda c: np.round(np.array(p[c]["after"]) / np.maximum(np.array(p[c]["before"]), 1e-30), 4).tolist()
                L.append(f"| {v} | {f('dim')} | {f('bright')} |")
        L += ["", "### Appendix: per-seed numbers (T1 charge-wtd Δ, 95% CI)", "", "| variant | " + " | ".join(f"s{s}" for s in SEEDS) + " |", "|---|---|---|---|"]
        for v in ("w_meas3d", "w_meas3dv2", "w_meas3dv2_Y", "w_meas3dv2_UV", "l_slow", "l_slow_v2", "l_comb80", "l_comb80_v2"):
            cells = []
            for s in SEEDS:
                x = runs.get((m, s))
                y = x["m"]["results"]["hit"].get(v) if x else None
                cells.append(f"{y['delta']:+.4f} [{y['delta_ci95'][0]:+.4f},{y['delta_ci95'][1]:+.4f}]" if y else "n/a")
            L.append(f"| {v} | " + " | ".join(cells) + " |")
        L.append("")
        out["models"][m] = {v: dict(hit_delta=get(rs, "hit", v, "delta"), hit_score=get(rs, "hit", v, "score"), t2_delta=get(rs, "evt_nu", v, "delta"),
                                    t2_bright_delta=get(rs, "evt_nu", v, "delta", "bright"),
                                    hit_by_plane_delta={p: [r["m"]["results"]["hit"][v]["by_plane"][p]["delta"] for r in rs if v in r["m"]["results"]["hit"]] for p in PL})
                            for v in rs[0]["m"]["results"]["hit"] if all(v in r["m"]["results"]["hit"] for r in rs)}
    L += _errors()
    write("part1", a1r4, L, out)


def _errors():
    if not errors:
        return []
    print("ERRORS:\n" + "\n".join(errors), file=sys.stderr)
    return ["## ERRORS / missing inputs", ""] + [f"- {e}" for e in errors] + [""]


def write(part, a1r4, L, js):
    d = os.path.join(a1r4, part)
    os.makedirs(d, exist_ok=True)
    for name, text in (("summary.md", "\n".join(L)), ("summary.json", json.dumps(js, indent=1))):
        open(os.path.join(d, name + ".tmp"), "w").write(text)
        os.replace(os.path.join(d, name + ".tmp"), os.path.join(d, name))
    print(f"wrote {d}/summary.md ({len(errors)} errors)")


def part2(a1r4):
    runs = collect(a1r4)
    out = dict(models={})
    L = ["# A1 round 4, Part 2: angle- and drift-dependent width correction (inference only)", "",
         f"Source: `{a1r4}/eval`. Mean ± seed SD over the seeds present; Δ vs nominal of the same job. `w_angle` = full correction; "
         "`w_angle_L` = along-drift term only (k = 0); `_Y` / `_UV` = plane subsets; `w_meas3dv2` = bug-fixed F_MEAS_3D (Part 1).", ""]
    diag = None
    for m, name in MODELS.items():
        rs = [runs[m, s] for s in SEEDS if (m, s) in runs]
        if not rs:
            continue
        L += [f"## {name} ({len(rs)} seeds)", "", "### Main table", ""]
        delta_table(rs, ["nominal", "w_angle", "w_angle_L", "w_angle_Y", "w_angle_UV", "w_meas3dv2", "w_meas3dv2_Y", "w_meas3dv2_UV"], L)
        L += ["", f"`w_angle` − `w_meas3dv2` (per seed paired Δ difference): T1 charge-wtd {ms(paired(rs, 'w_angle', 'w_meas3dv2'))}; "
              f"T2 {ms(paired(rs, 'w_angle', 'w_meas3dv2', 'evt_nu'))}; T2 bright {ms(paired(rs, 'w_angle', 'w_meas3dv2', 'evt_nu', 'bright'))}"]
        additivity(rs, "w_angle_Y", "w_angle_UV", "w_angle", L)
        per_plane(rs, ["w_angle", "w_angle_Y", "w_angle_UV", "w_meas3dv2"], L)
        L += ["", "### Appendix: per-seed T1 Δ (95% CI)", "", "| variant | " + " | ".join(f"s{s}" for s in SEEDS) + " |", "|---|---|---|---|"]
        for v in ("w_angle", "w_angle_L", "w_angle_Y", "w_angle_UV"):
            cells = []
            for s in SEEDS:
                x = runs.get((m, s))
                y = x["m"]["results"]["hit"].get(v) if x else None
                cells.append(f"{y['delta']:+.4f} [{y['delta_ci95'][0]:+.4f},{y['delta_ci95'][1]:+.4f}]" if y else "n/a")
            L.append(f"| {v} | " + " | ".join(cells) + " |")
        L.append("")
        diag = diag or rs[0]["m"].get("angle_diag")
        out["models"][m] = {v: dict(hit_delta=get(rs, "hit", v, "delta"), t2_delta=get(rs, "evt_nu", v, "delta"), t2_bright_delta=get(rs, "evt_nu", v, "delta", "bright"),
                                    hit_by_plane_delta={p: [r["m"]["results"]["hit"][v]["by_plane"][p]["delta"] for r in rs if v in r["m"]["results"]["hit"]] for p in PL})
                            for v in ("w_angle", "w_angle_L", "w_angle_Y", "w_angle_UV", "w_meas3dv2", "w_meas3dv2_Y", "w_meas3dv2_UV")
                            if all(v in r["m"]["results"]["hit"] for r in rs)}
    if diag:
        out["angle_diag"] = diag
        L += ["## Correction diagnostics (simulated-nu hits of the test events; identical in every job)", "",
              f"- simulated-nu hits with finite rms: {diag['n_nu_hits']}",
              f"- fraction with fewer than 5 neighbours (s undefined, k = 0): {diag['frac_nnb_lt5']:.4f}",
              f"- fraction at the rms/2 floor: {diag['frac_floor']:.4f}; broadened (negative excess): {diag['frac_broadened']:.4f}; s at the cap (50): {diag['frac_s_cap']}",
              "- s quantiles (finite s): " + ", ".join(f"{k}: {v:.3g}" for k, v in diag["s_quantiles"].items()),
              "- per plane (U V Y) floor fraction " + str(np.round(diag["frac_floor_by_plane"], 4).tolist()) + ", broadened fraction " + str(np.round(diag["frac_broadened_by_plane"], 4).tolist()), "",
              "Mean `rms_new/rms` per plane and drift bin against the F_MEAS_3D_V2 table (all slope classes):", "",
              "| plane | " + " | ".join(f"bin {i} (d={int(c)})" for i, c in enumerate(E.D_C)) + " |", "|---|" + "---|" * 6]
        for p, pn in enumerate(PL):
            L.append(f"| {pn} w_angle | " + " | ".join(f"{x:.3f}" for x in diag["mean_factor_all_classes"][p]) + " |")
            L.append(f"| {pn} F_MEAS_3D_V2 | " + " | ".join(f"{x:.3f}" for x in E.F_MEAS_3D_V2[p]) + " |")
        L += ["", "Same factor by slope class (|s| < 0.5 along the drift; 0.5-2; > 2 along the wire; undefined), with hit counts:", ""]
        for p, pn in enumerate(PL):
            L += [f"Plane {pn}:", "", "| class | " + " | ".join(f"bin {i}" for i in range(6)) + " |", "|---|" + "---|" * 6]
            for c, cn in enumerate(diag["slope_classes"]):
                L.append(f"| {cn} | " + " | ".join("n/a" if diag["mean_factor"][p][i][c] is None else f"{diag['mean_factor'][p][i][c]:.3f} (n={int(diag['n_hits'][p][i][c])})" for i in range(6)) + " |")
            L.append("")
    L += _errors()
    write("part2", a1r4, L, out)


def check_full(a1r4):
    """Gates 2 / 3 on the full runs: nominal / w_meas3d vs a1r2/full, nominal / l_slow / l_comb80 / l_tail vs a1l1/full."""
    lines, bad = [], 0
    for m in MODELS:
        for s in SEEDS:
            new = load(os.path.join(a1r4, "eval", tag(m, s), "metrics.json"))
            for ref_dir, vs in (("a1r2", ("nominal", "w_meas3d")), ("a1l1", ("nominal", "l_slow", "l_comb80"))):
                ref = load(os.path.join(WORK, ref_dir, "full", tag(m, s), "metrics.json"))
                if new is None or ref is None:
                    lines.append(f"FAIL {tag(m, s)} {ref_dir}: missing metrics.json"); bad += 1
                    continue
                for v in vs:
                    for task, tol in (("hit", 0.002), ("evt_nu", 0.001)):
                        try:
                            a, b = new["results"][task][v]["score"], ref["results"][task][v]["score"]
                        except KeyError:
                            lines.append(f"FAIL {tag(m, s)} {task} {v}: variant missing"); bad += 1
                            continue
                        ok = abs(a - b) <= tol
                        bad += not ok
                        lines.append(f"{'PASS' if ok else 'FAIL'} {tag(m, s)} {task} {v} vs {ref_dir}/full: {a:.5f} vs {b:.5f} (tol {tol})")
    os.makedirs(os.path.join(a1r4, "part1"), exist_ok=True)
    open(os.path.join(a1r4, "part1", "gate_full.txt"), "w").write("\n".join(lines) + f"\n{'FULL CHECKS FAILED: %d' % bad if bad else 'FULL CHECKS PASSED'}\n")
    print("\n".join(lines[-6:]), f"\n{'FAILED %d' % bad if bad else 'PASSED'}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1r4", required=True)
    ap.add_argument("--part", default="all")
    ap.add_argument("--check-full", action="store_true")
    ap.add_argument("--npz-run", default=None, help="only compute the per-event-median T1 statistics (t1_npz.json) of this eval run dir")
    a = ap.parse_args()
    if a.npz_run:
        npz_stats(a.npz_run)
        return 0
    rc = 0
    if a.part in ("1", "all"):
        part1(a.a1r4)
    if a.part in ("2", "all"):
        part2(a.a1r4)
    if a.check_full:
        rc = check_full(a.a1r4)
    return rc or (1 if errors else 0)


if __name__ == "__main__":
    sys.exit(main())
