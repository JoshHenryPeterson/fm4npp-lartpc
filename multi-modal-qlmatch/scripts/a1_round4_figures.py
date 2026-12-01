#!/usr/bin/env python
"""Figures for the A1 round-4 technote (plan sec. 5), from $A1R4/part1/summary.json, part2/summary.json, bdt/*/metrics.json.
Style of a1_round3_figures.py (vector PDFs, mean over seeds, error bars = seed SD ddof 1). Usage: a1_round4_figures.py A1R4_DIR
Missing inputs skip the corresponding figure (reported at the end); exit 0 unless nothing could be plotted."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlfm import eval_perturb as E  # noqa: E402

A = sys.argv[1] if len(sys.argv) > 1 else "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4"
OUT = os.path.join(A, "figures")
os.makedirs(OUT, exist_ok=True)
C_CL, C_XF, C_NEW, C_OLD = "#2a78d6", "#eb6834", "#1f9e6e", "#8a8a85"
INK, INK2 = "#1f1f1e", "#5f5e5a"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "pdf.fonttype": 42})
MODELS = [("qlfm_M_CL", "CL", C_CL), ("qlfm_M_C_xf", "C+XF", C_XF)]
PL = "UVY"
done, skipped = [], []


def load(p):
    return json.load(open(os.path.join(A, p))) if os.path.exists(os.path.join(A, p)) else None


def msd(x):
    x = np.asarray(x, float)
    return (float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0) if len(x) else (np.nan, 0.0)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=110)
    plt.close(fig)
    done.append(name)


def grouped(ax, groups, series, ylabel):
    """groups: list of labels; series: list of (label, color, [(mean, sd)] per group)."""
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, (lab, col, vals) in enumerate(series):
        ax.bar(x + (i - (n - 1) / 2) * w, [v[0] for v in vals], w, yerr=[v[1] for v in vals], color=col, label=lab, capsize=2, linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8)


def delta_fig(js, name, pairs, title):
    """pairs: [(label, old_variant, new_variant)] ; T1 (charge-wtd) and T2 deltas, per model."""
    if js is None:
        skipped.append(name); return
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, key, yl in ((axs[0], "hit_delta", "ΔT1 (charge-wtd F1)"), (axs[1], "t2_delta", "ΔT2 (AUC)")):
        series = []
        for m, mn, col in MODELS:
            for tag, var_i, hatch in (("old", 1, C_OLD), ("new", 2, col)):
                vals = []
                for p in pairs:
                    v = p[var_i]
                    d = js["models"].get(m, {}).get(v) if v else None
                    vals.append(msd(d[key]) if d else (np.nan, 0.0))
                series.append((f"{mn} {tag}", hatch if tag == "old" else col, vals))
        grouped(ax, [p[0] for p in pairs], series, yl)
    fig.suptitle(title, fontsize=10)
    save(fig, name)


def delta_plane_fig(js, name, variants, labels, title):
    if js is None:
        skipped.append(name); return
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, (m, mn, col) in zip(axs, MODELS):
        series = []
        for v, lab, c in zip(variants, labels, (C_OLD, C_NEW, "#8e44ad", "#d4a017")):
            d = js["models"].get(m, {}).get(v)
            series.append((lab, c, [msd(d["hit_by_plane_delta"][p]) if d else (np.nan, 0.0) for p in PL]))
        grouped(ax, [f"plane {p}" for p in PL], series, "per-plane ΔT1 (charge-wtd)")
        ax.set_title(mn)
    fig.suptitle(title, fontsize=10)
    save(fig, name)


def part12():
    p1, p2 = load("part1/summary.json"), load("part2/summary.json")
    delta_fig(p1, "p1_width", [("all planes", "w_meas3d", "w_meas3dv2"), ("collection (Y)", "w_meas3d_Y", "w_meas3dv2_Y"),
                               ("induction (UV)", "w_meas3d_UV", "w_meas3dv2_UV")], "Part 1: width test, old (grey) vs bug-fixed F_MEAS_3D")
    delta_fig(p1, "p1_light", [("l_slow", "l_slow", "l_slow_v2"), ("l_comb80", "l_comb80", "l_comb80_v2")],
              "Part 1: light test, old (grey) vs bug-fixed slow-light factors")
    delta_plane_fig(p1, "p1_width_plane", ["w_meas3dv2_Y", "w_meas3dv2_UV", "w_meas3dv2"], ["Y only", "UV only", "all"], "Part 1: per-plane ΔT1, bug-fixed F_MEAS_3D")
    if p2 is None:
        skipped.append("part2 figures"); return
    delta_fig(p2, "p2_angle_vs_meas", [("all planes", "w_meas3dv2", "w_angle"), ("collection (Y)", "w_meas3dv2_Y", "w_angle_Y"),
                                       ("induction (UV)", "w_meas3dv2_UV", "w_angle_UV")], "Part 2: w_angle (colour) vs bug-fixed F_MEAS_3D (grey)")
    delta_plane_fig(p2, "p2_angle_plane", ["w_meas3dv2", "w_angle"], ["w_meas3dv2", "w_angle"], "Part 2: per-plane ΔT1, w_angle vs w_meas3dv2")
    ad = p2.get("angle_diag")
    if ad:
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
        cls_col = ["#2a78d6", "#1f9e6e", "#d4a017"]
        for p, ax in enumerate(axs):
            ax.plot(E.D_C, E.F_MEAS_3D_V2[p], "k-o", lw=1.5, ms=4, label="F_MEAS_3D_V2")
            ax.plot(E.D_C, ad["mean_factor_all_classes"][p], "--s", color=C_NEW, ms=4, label="w_angle, all")
            for c, (cn, col) in enumerate(zip(ad["slope_classes"][:3], cls_col)):
                y = [np.nan if ad["mean_factor"][p][i][c] is None else ad["mean_factor"][p][i][c] for i in range(6)]
                ax.plot(E.D_C, y, ":", color=col, marker="^", ms=3, label=f"|s| {cn}")
            ax.set_title(f"plane {PL[p]}")
            ax.set_xlabel("drift (ticks)")
        axs[0].set_ylabel("mean rms_new / rms")
        axs[0].legend(frameon=False, fontsize=7)
        fig.suptitle("Part 2: mean w_angle factor vs drift (simulated-nu hits)", fontsize=10)
        save(fig, "p2_factor_vs_drift")
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        h = np.array(ad["s_hist"], float)
        ax.bar(np.arange(len(h)) + 0.5, h / h.sum(), width=1.0, color=C_CL)
        ax.set_yscale("log"); ax.set_xlabel("local slope |s| (capped at 50)"); ax.set_ylabel("fraction of nu hits with s defined")
        save(fig, "p2_slope_hist")


def part3():
    W = load("bdt/wcnu/metrics.json")
    C = load("bdt/cosmic/metrics.json")
    if W is None:
        skipped.append("part3 figures"); return
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for key, lab, col in (("config1", "1: real vs open", C_OLD), ("config2", "2: real vs open_fm3d", C_NEW), ("config3", "3: real vs open_angle", C_XF)):
        z = np.load(os.path.join(A, "bdt/wcnu", f"roc_{key}.npz"))
        ax.plot(z["fpr"], z["tpr"], color=col, label=f"{lab} (AUC {float(z['auc']):.3f})")
    if os.path.exists(os.path.join(A, "bdt/cosmic/roc_config1.npz")):
        z = np.load(os.path.join(A, "bdt/cosmic/roc_config1.npz"))
        ax.plot(z["fpr"], z["tpr"], "k--", label=f"cosmic control (AUC {float(z['auc']):.3f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.5)
    ax.set_xlabel("false positive rate (open)"); ax.set_ylabel("true positive rate (real)"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("Part 3: ROC, Wire-Cell nu hits", fontsize=9)
    save(fig, "p3_roc")
    # score distributions: config 1 (real, open), 4, 5 on one panel; BDTs 2 and 3 on their own samples
    def sc(name):
        return np.load(os.path.join(A, "bdt/wcnu", name))
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    z1, z4, z5 = sc("scores_config1.npz"), sc("scores_config4.npz"), sc("scores_config5.npz")
    mid = 0.5 * (z1["edges"][1:] + z1["edges"][:-1])
    ls = lambda h: h / max(h.sum(), 1)
    axs[0].step(mid, ls(z1["real"]), where="mid", color="k", label="real")
    axs[0].step(mid, ls(z1["open"]), where="mid", color=C_OLD, label="open (config 1)")
    axs[0].step(mid, ls(z4["open_fm3d"]), where="mid", color=C_NEW, label="open_fm3d (config 4)")
    axs[0].step(mid, ls(z5["open_angle"]), where="mid", color=C_XF, label="open_angle (config 5)")
    axs[0].set_title("BDT 1")
    for ax, key, ver, col in ((axs[1], "config2", "open_fm3d", C_NEW), (axs[2], "config3", "open_angle", C_XF)):
        z = sc(f"scores_{key}.npz")
        ax.step(mid, ls(z["real"]), where="mid", color="k", label="real")
        ax.step(mid, ls(z[ver]), where="mid", color=col, label=ver)
        ax.set_title(f"BDT {key[-1]}")
    for ax in axs:
        ax.set_yscale("log"); ax.set_xlabel("BDT score P(real)"); ax.legend(frameon=False, fontsize=7)
    axs[0].set_ylabel("fraction of hits")
    save(fig, "p3_scores")
    wt = W["extras"]["width_table"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for p, ax in enumerate(axs):
        for v, col, lab in (("real", "k", "real"), ("open", C_OLD, "open"), ("open_fm3d", C_NEW, "open_fm3d"), ("open_angle", C_XF, "open_angle")):
            y = [wt[v][f"{PL[p]}{b}"]["mean"] if wt[v][f"{PL[p]}{b}"]["mean"] is not None else np.nan for b in range(6)]
            ax.plot(E.D_C, y, "-o", color=col, ms=3, label=lab)
        ax.set_title(f"plane {PL[p]}"); ax.set_xlabel("drift (ticks)")
    axs[0].set_ylabel("mean hit rms (ticks), Wire-Cell nu hits"); axs[0].legend(frameon=False, fontsize=7)
    save(fig, "p3_rms_vs_drift")


if __name__ == "__main__":
    for f in (part12, part3):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            skipped.append(f"{f.__name__}: {e!r}")
    print("figures written:", done)
    if skipped:
        print("skipped:", skipped)
    sys.exit(0 if done else 1)
