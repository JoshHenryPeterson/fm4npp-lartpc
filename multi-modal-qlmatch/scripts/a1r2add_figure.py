#!/usr/bin/env python
"""Addendum figures (plan §4): grouped bars nominal / w_meas3d for CL, C+XF, C (charge-only, no light).
python a1r2add_figure.py [--allow-missing-c] [--out DIR] [--summary summary.json]
CL and C+XF values are asserted against the round-2 tech note §2.2 (rounded to 4 dp) within 2e-4.
Third colour #7b3fa0 (purple): distinct hue from blue #2a78d6 / orange #eb6834 and much darker than both, so it stays
separable under deuteranopia/protanopia; every bar also carries its numeric label."""
import argparse, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1r2add_summarize as S

W = S.W
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"
COL = {"qlfm_M_CL": "#2a78d6", "qlfm_M_C_xf": "#eb6834", "qlfm_M_C": "#7b3fa0"}
LAB = {"qlfm_M_CL": "CL", "qlfm_M_C_xf": "C + XF", "qlfm_M_C": "C (charge-only)"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "pdf.fonttype": 42})
# round-2 tech note §2.2: (nominal, delta w_meas3d) per metric
REF = {"qlfm_M_CL": {"t1q": (0.9185, -0.2877), "t1e": (0.9217, -0.3278), "t2": (0.9932, -0.0554)},
       "qlfm_M_C_xf": {"t1q": (0.8593, -0.0375), "t1e": (0.8622, -0.0458), "t2": (0.9899, -0.0035)}}
PANELS = [("t1q", "a1r2add_width_T1_qwtd_abs.pdf", "T1 (charge-weighted F1)", "T1 (charge-weighted F1): nominal vs w_meas3d"),
          ("t1e", "a1r2add_width_T1_evtmed_abs.pdf", "T1 (per-event median F1)", "T1 (per-event median F1): nominal vs w_meas3d"),
          ("t2", "a1r2add_width_T2_abs.pdf", "T2 (AUC)", "T2 (AUC): nominal vs w_meas3d")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing-c", action="store_true")
    ap.add_argument("--out", default=W + "/a1_round2/figures")
    a = ap.parse_args()
    Sm = S.summarize()["models"]
    for m, ref in REF.items():
        if m not in Sm or len(Sm[m]["seeds"]) != 3:
            raise SystemExit(f"CROSS-CHECK: {m} needs 3 seeds")
        for k, (nom, dl) in ref.items():
            for got, want, nm in ((Sm[m][k]["nom"]["mean"], nom, "nominal"), (Sm[m][k]["delta"]["mean"], dl, "delta")):
                if abs(got - want) >= 2e-4:
                    raise SystemExit(f"CROSS-CHECK FAILED {m} {k} {nm}: {got:.5f} vs round-2 {want}")
    models = [m for m in COL if m in Sm]
    if "qlfm_M_C" not in Sm or len(Sm["qlfm_M_C"]["seeds"]) < 3:
        if not a.allow_missing_c:
            raise SystemExit("C missing/incomplete (use --allow-missing-c)")
        print("WARNING: C absent or incomplete; plotted with what exists", Sm.get("qlfm_M_C", {}).get("seeds"))
    os.makedirs(a.out, exist_ok=True)
    data = {"models": {m: {k: Sm[m][k] for k in ("t1q", "t1e", "t2")} for m in models}, "note": "mean over seeds, SD ddof=1; delta = w_meas3d - nominal"}
    for k, fn, ylab, ttl in PANELS:
        fig, ax = plt.subplots(figsize=(7.0, 3.8))
        n, w = len(models), 0.26
        for i, m in enumerate(models):
            for g, f in enumerate(("nom", "var")):
                x = g + (i - (n - 1) / 2) * (w + 0.02)
                v, e = Sm[m][k][f]["mean"], Sm[m][k][f]["sd"]
                ax.bar(x, v, width=w, color=COL[m], linewidth=0, zorder=2, label=LAB[m] if g == 0 else None)
                ax.errorbar(x, v, yerr=e, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=4)
                ax.text(x, v + e + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
                if g == 1:
                    d = Sm[m][k]["delta"]["mean"]
                    ax.text(x, 0.03, f"Δ {d:+.3f}".replace("-", "−"), ha="center", va="bottom", fontsize=7.5, color="white", rotation=90, zorder=5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["nominal", "w_meas3d"], family="monospace", fontsize=9)
        ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 1.0); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.set_ylabel(ylab)
        ax.set_axisbelow(True); ax.yaxis.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(0.6)
        ax.tick_params(length=2.5)
        fig.subplots_adjust(top=0.76)
        h = [plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in models]
        fig.legend(h, [LAB[m] for m in models], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99), handlelength=1.2)
        ax.set_title(ttl, fontsize=10, pad=6)
        fig.text(0.01, -0.04, "Mean over seeds (n=%s); error bars = seed SD (ddof=1). Δ = w_meas3d − nominal. Source: per-run metrics.json / preds npz."
                 % "/".join(str(len(Sm[m]["seeds"])) for m in models), fontsize=7.5, color=INK2, ha="left", va="top")
        fig.savefig(os.path.join(a.out, fn), bbox_inches="tight"); plt.close(fig)
        print("wrote", os.path.join(a.out, fn))
    json.dump(data, open(os.path.join(a.out, "a1r2add_figure_data.json"), "w"), indent=1)
    print("CROSS-CHECK vs round-2 §2.2 passed (CL, C+XF within 2e-4)")


if __name__ == "__main__":
    main()
