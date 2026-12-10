"""Figures for docs/architecture_ablation_round_1.md.
Reads W/abl1/summary.json, W/ablt/summary.json (and the reference rows of W/abl1/summary.md) and writes figure PDFs.
Error bars = min-max over fine-tune seeds. Usage: arch_abl_r1_figures.py [OUTDIR]"""
import json, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work"
R = "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch"
OUT = sys.argv[1] if len(sys.argv) > 1 else R + "/docs/architecture_ablation_round_1-tex"
a1 = json.load(open(W + "/abl1/summary.json"))["arms"]
lt = json.load(open(W + "/ablt/summary.json"))
md = open(W + "/abl1/summary.md").read()

TASKS = [("T1 hit F1", "T1 hit F1 (charge-weighted)", False), ("T2 AUC", "T2 ν event AUC", False),
         ("T3 macro-F1", "T3 flavour macro-F1", False), ("T4 energy resolution (lower is better)", "T4 energy resolution", True),
         ("T5 light MSE (lower is better)", "T5 light MSE from charge", True)]
LKEY = {"T2 AUC": "T2 AUC (all events)"}
# Okabe-Ito
C = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "L0": "#0072B2", "L1": "#D55E00", "L2": "#CC79A7"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

def refs():
    out = {}
    for key, tag in (("sbnd_pre", "reference: SBND-pre"), ("p3", "reference: P3")):
        line = [l for l in md.split("\n") if tag in l][0]
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")][1:6]
        out[key] = [tuple(map(float, c.split("-"))) for c in cells]
    wc = [l for l in md.split("\n") if "reference: Wire-Cell" in l][0]
    out["wc"] = float([c.strip().strip("*") for c in wc.strip().strip("|").split("|")][1])
    return out
REF = refs()

def bar(ax, x, v, color, marker="o", ms=5, dx=0.0, label=None):
    v = np.asarray(v, float)
    ax.errorbar([x + dx], [v.mean()], yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt=marker, color=color,
                ms=ms, capsize=3, lw=1.3, label=label, zorder=3)
    ax.plot([x + dx] * len(v), v, ".", color="k", ms=3, alpha=0.6, zorder=4)

def panels(fig_w=11.5):
    fig, axs = plt.subplots(2, 3, figsize=(8.5, 5.6))
    axs = axs.ravel(); axs[5].axis("off")
    axs = axs[:5]
    for ax, (k, t, low) in zip(axs, TASKS):
        ax.set_title(t + ("\n(lower is better)" if low else "\n(higher is better)"), fontsize=8)
    return fig, axs

def refbands(ax, i):
    lo, hi = REF["sbnd_pre"][i]; ax.axhspan(lo, hi, color="0.75", alpha=0.6, lw=0, zorder=0)
    lo, hi = REF["p3"][i]; ax.axhspan(lo, hi, color="0.35", alpha=0.25, lw=0, zorder=0)
    if i == 0: ax.axhline(REF["wc"], color="k", ls="--", lw=0.8, zorder=1)

# (a) charge round
fig, axs = panels()
arms = [("abl1_nostem", "A", "A\nno stem"), ("abl1_hwstem", "B", "B\nHaiwang\nstem"), ("abl1_hybrid", "C", "C\nhybrid")]
for i, (ax, (k, t, low)) in enumerate(zip(axs, TASKS)):
    refbands(ax, i)
    for j, (d, c, lab) in enumerate(arms):
        bar(ax, j, a1[d]["test"][k], C[c])
    ax.set_xticks(range(3)); ax.set_xticklabels([a[2] for a in arms], fontsize=7); ax.set_xlim(-0.6, 2.6)
    vals = np.concatenate([a1[d]["test"][k] for d, _, _ in arms]); lo, hi = REF["p3"][i]
    ax.set_ylim(min(vals.min(), REF["sbnd_pre"][i][0]) - 0.15 * np.ptp(vals) - 0.002, max(vals.max(), hi if i in (0, 1, 2) else vals.max()) + 0.15 * np.ptp(vals) + 0.002)
axs[0].set_ylabel("test metric, 1% labels")
fig.text(0.5, 0.0, "Colour dots = single fine-tune runs; bars = min–max over seeds 0–2. Light grey band = SBND-pre M CL, dark grey band = P3,\ndashed line = Wire-Cell (T1).", ha="left", va="center", fontsize=7, wrap=True)
fig.tight_layout(); fig.savefig(OUT + "/fig_charge_round.pdf", bbox_inches="tight"); plt.close(fig)

# (b) light round
fig, axs = panels()
la = lt["arms"]; pooled = lt["pooled"]
groups = [("L0", ["L0", "L0p1"], "L0\nper-PMT"), ("L1", ["L1"], "L1\nflash"), ("L2", ["L2", "L2p1"], "L2\nper-PMT flash")]
for i, (ax, (k, t, low)) in enumerate(zip(axs, TASKS)):
    lk = LKEY.get(k, k)
    for j, (g, keys, lab) in enumerate(groups):
        for n, key in enumerate(keys):
            bar(ax, j, la[key]["test"][lk], C[g], marker=["o", "s"][n], ms=5, dx=-0.17 + 0.34 * n if len(keys) > 1 else 0)
        if len(keys) > 1:
            pv = np.array(pooled[g][lk]); ax.plot([j - 0.32, j + 0.32], [pv.mean()] * 2, color="k", lw=1.6, zorder=5)
    ax.set_xticks(range(3)); ax.set_xticklabels([g[2] for g in groups], fontsize=7); ax.set_xlim(-0.6, 2.6)
axs[0].set_ylabel("test metric, 1% labels")
fig.text(0.5, 0.0, "Circle = pretraining seed 0, square = pretraining seed 1 (bars = min–max over 3 fine-tune seeds). Black line = pooled mean over both pretraining seeds. Seed 1 exists for L0 and L2 only.", ha="center", va="top", fontsize=7, wrap=True)
fig.tight_layout(); fig.savefig(OUT + "/fig_light_round.pdf", bbox_inches="tight"); plt.close(fig)

# (c) bright / dim T2 AUC
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=False)
for ax, key, ttl in zip(axs, ("auc_bright", "auc_dim"), ("bright-flash events", "dim-flash events")):
    for j, (g, keys, lab) in enumerate(groups):
        for n, k in enumerate(keys):
            bar(ax, j, [r[key] for r in lt["t2"][k]], C[g], marker=["o", "s"][n], dx=-0.17 + 0.34 * n if len(keys) > 1 else 0)
    ax.set_xticks(range(3)); ax.set_xticklabels([g[2] for g in groups], fontsize=7); ax.set_xlim(-0.6, 2.6)
    ax.set_title("T2 AUC, " + ttl, fontsize=8); ax.set_ylabel("AUC")
fig.text(0.5, -0.03, "Bright = window (0–3 µs) PE ≥ 5000 (fraction bright 0.7745). Circle/square = pretraining seed 0/1; bars = min–max over fine-tune seeds.", ha="center", va="top", fontsize=7, wrap=True)
fig.tight_layout(); fig.savefig(OUT + "/fig_t2_bright_dim.pdf", bbox_inches="tight"); plt.close(fig)

# (d) per-run dots by pretraining seed
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0))
for ax, (g, keys) in zip(axs, (("L0", ["L0", "L0p1"]), ("L2", ["L2", "L2p1"]))):
    for n, k in enumerate(keys):
        v = la[k]["test"]["T1 hit F1"]
        ax.plot([n] * 3 + np.array([-0.06, 0, 0.06]), v, ["o", "s"][n], color=C[g], ms=6)
        ax.hlines(np.mean(v), n - 0.2, n + 0.2, color="k", lw=1.2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pretrain seed 0", "pretrain seed 1"]); ax.set_xlim(-0.6, 1.6)
    m = [np.mean(la[k]["test"]["T1 hit F1"]) for k in keys]
    ax.set_title("%s: T1 hit F1, per fine-tune run (seed-mean difference %.4f)" % (g, m[0] - m[1]), fontsize=8)
    ax.set_ylabel("T1 hit F1")
fig.text(0.5, -0.03, "Dots = single fine-tune runs (seeds 0–2); black line = mean of the three.", ha="center", va="top", fontsize=7, wrap=True)
fig.tight_layout(); fig.savefig(OUT + "/fig_pretrain_seed_noise.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote figures to", OUT)
