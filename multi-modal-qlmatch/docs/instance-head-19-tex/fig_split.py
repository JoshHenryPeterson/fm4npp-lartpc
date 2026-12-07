"""#19 deck figure: split objects on beam-on data vs simulated T1 F1, per model + smoothing (means of seeds 0-2,
numbers from $L/inst/report_inst.txt / experiments-live slide 5e)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [  # label, family, split per 1k beam-on events, sim T1 F1
    ("F1, none", "sim", 506, 0.925),
    ("F1i, none", "simi", 278, 0.926),
    ("F1i, own embedding", "simi", 119, 0.930),
    ("R1rw, none", "r1", 103, 0.936),
    ("R1rwi, none", "r1i", 94, 0.940),
    ("R1rwi, own embedding", "r1i", 51, 0.933),
    ("R1rw, WC-cluster vote", "r1", 0, 0.944),
    ("R1rwi, WC-cluster vote", "r1i", 0, 0.945),
]
col = {"sim": "#9AA0A6", "simi": "#7FA7D9", "r1": "#5F6368", "r1i": "#1A5FB4"}
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.06))
y = list(range(len(rows)))[::-1]
for yi, (lab, fam, s, f1) in zip(y, rows):
    a.barh(yi, s, height=0.62, color=col[fam])
    a.text(s + 8, yi, f"{s}", va="center", fontsize=9, color="#202124")
    b.plot([0.92, f1], [yi, yi], color="#DADCE0", lw=1, zorder=1)
    b.scatter([f1], [yi], s=46, color=col[fam], zorder=2, edgecolor="white", linewidth=1.5)
    b.text(f1 + 0.0012, yi, f"{f1:.3f}", va="center", fontsize=9, color="#202124")
a.set_yticks(y, [r[0] for r in rows], fontsize=9)
a.set_xlim(0, 600); b.set_xlim(0.92, 0.952)
a.set_xticks(range(0, 501, 100)); b.set_xticks([0.925, 0.93, 0.935, 0.94, 0.945, 0.95])
a.set_title("split Wire-Cell clusters per 1,000 beam-on events", fontsize=10, loc="left")
b.set_title("simulation T1 F1 (charge-weighted)", fontsize=10, loc="left")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=8, colors="#5F6368")
    ax.grid(axis="x", color="#ECEDEF", lw=0.8); ax.set_axisbelow(True)
b.tick_params(axis="y", length=0)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=col[k], label=l) for k, l in
                    (("sim", "F1: sim fine-tune"), ("simi", "F1i: + instance head"),
                     ("r1", "R1rw: + real-data FT"), ("r1i", "R1rwi: + instance head"))],
           loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.55, -0.02))
fig.subplots_adjust(left=0.2, right=0.97, top=0.9, bottom=0.2)
fig.savefig(__import__("sys").argv[1], dpi=200)
