"""Builds docs/technote_a1_round4.md from note_template.md: fills {{...}} placeholders with tables read from the
round-4 result files (summary.md, metrics.json). Input: A1R4 result dir. Usage: make_note.py TEMPLATE OUT"""
import json, re, sys, numpy as np
W = "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work"
A = W + "/a1r4"
MODELS = ["CL", "C_xf"]
MN = {"CL": "qlfm-M CL", "C_xf": "qlfm-M C + XF"}
J = lambda p: json.load(open(p))
run = lambda m, s: f"s3_mt_qlfm_M_{m}_finetune_f0.01_s{s}"

def minus(t):
    return re.sub(r"(?<![A-Za-z0-9_])-(?=\d)", "−", t)

p1 = open(A + "/part1/summary.md").read()
p2 = open(A + "/part2/summary.md").read()
bw = open(A + "/bdt/wcnu/summary.md").read()

def model_block(text, i):
    parts = re.split(r"^## ", text, flags=re.M)
    blocks = [p for p in parts if p.startswith("qlfm-M")]
    return blocks[i]

def sect(block, head):
    m = re.search(r"^### " + re.escape(head) + r".*?\n(.*?)(?=^### |\Z)", block, flags=re.M | re.S)
    return m.group(1).strip("\n")

def drop_last_col(tbl):
    out = []
    for ln in tbl.split("\n"):
        if ln.startswith("|") and "per-seed 95% CI" in ln or (ln.startswith("|") and out and "per-seed 95% CI" in out[0] and out[-1].startswith("|")):
            pass
        out.append(ln)
    res = []
    hdr_has = False
    for ln in out:
        if ln.startswith("|"):
            cells = ln.strip().strip("|").split("|")
            if "per-seed 95% CI" in ln: hdr_has = True
            if hdr_has: cells = cells[:-1]
            if "not available" in ln: continue
            res.append("| " + " | ".join(c.strip() for c in cells) + " |")
        else:
            hdr_has = False; res.append(ln)
    return "\n".join(res)

def table_part(s):   # only the first markdown table + following non-table lines are returned as is
    return s

def ci_free(s):
    return minus(drop_last_col(s))

def lines_matching(s, pat):
    return "\n\n".join(l for l in s.split("\n") if re.search(pat, l))

R = {}
for i, m in enumerate(MODELS):
    b1, b2 = model_block(p1, i), model_block(p2, i)
    w = sect(b1, "Width")
    # width table = up to the first blank line
    wt = w.split("\n\n")[0]
    R[f"P1_WIDTH_{m}"] = ci_free(wt)
    R[f"P1_NEWOLD_{m}"] = minus("\n\n".join(l for l in w.split("\n") if l.startswith("New − old `w_meas3dv2` − `w_meas3d`") or l.startswith("Additivity")))
    R[f"P1_PLANE_{m}"] = minus(sect(b1, "Per-plane T1 (seed-averaged)"))
    lt = sect(b1, "Light")
    R[f"P1_LIGHT_{m}"] = ci_free(lt.split("\n\n")[0])
    R[f"P1_LIGHTNOTES_{m}"] = minus("\n\n".join(l for l in lt.split("\n") if l.startswith("New − old") or l.startswith("`l_tail`")))
    m2 = lt.split("T2 by native P_b class (Δ vs nominal):")[1].split("PE ratio")[0].strip()
    R[f"P1_PB_{m}"] = minus(m2)
    mt = sect(b2, "Main table")
    R[f"P2_MAIN_{m}"] = ci_free(mt.split("\n\n")[0])
    R[f"P2_NOTES_{m}"] = minus("\n\n".join(l for l in mt.split("\n") if l.startswith("`w_angle` −") or l.startswith("Additivity")))
    R[f"P2_PLANE_{m}"] = minus(sect(b2, "Per-plane T1 (seed-averaged)"))
# PE ratio (first model block)
b1 = model_block(p1, 0)
pe = sect(b1, "Light").split("PE ratio after/before by P_b class and dt window")[1]
R["P1_PE"] = "\n".join(l for l in pe.split("\n") if l.startswith("|"))
# diagnostics
dg = p2.split("## Correction diagnostics")[1]
R["P2_DIAG_BULLETS"] = re.sub(r"\d\.\d{6,}", lambda m: f"{float(m.group(0)):.4f}", "\n".join(l for l in dg.split("\n") if l.startswith("- ")))
dm = dg.split("against the F_MEAS_3D_V2 table (all slope classes):")[1].split("Same factor by slope class")[0].strip()
R["P2_DIAG_FACTOR"] = dm.replace(" (d=", " (").replace("bin ", "b").replace(" F_MEAS_3D_V2", " table").replace(" w_angle", " w_angle")
sc = dg.split("Same factor by slope class")[1]
sc = sc.split("\n", 1)[1]
R["P2_DIAG_CLASS"] = sc.strip()

# old vs new Y/UV table (old from a1r2/full)
def oldnew(m):
    rows = ["| subset | T1 charge-wtd old | T1 new | T1 new − old | T2 all old | T2 new | T2 new − old |", "|---|---|---|---|---|---|---|"]
    for lab, vo, vn in (("all planes", "w_meas3d", "w_meas3dv2"), ("Y only", "w_meas3d_Y", "w_meas3dv2_Y"), ("U, V only", "w_meas3d_UV", "w_meas3dv2_UV")):
        cells = [lab]
        for t in ("hit", "evt_nu"):
            o = np.array([J(f"{W}/a1r2/full/{run(m,s)}/metrics.json")["results"][t][vo]["delta"] for s in range(3)])
            n = np.array([J(f"{A}/eval/{run(m,s)}/metrics.json")["results"][t][vn]["delta"] for s in range(3)])
            d = n - o
            f = lambda x: f"{x.mean():+.4f} ± {x.std(ddof=1):.4f}"
            cells += [f(o), f(n), f(d)]
        rows.append("| " + " | ".join(cells) + " |")
    return minus("\n".join(rows))
for m in MODELS: R[f"P1_OLDNEW_{m}"] = oldnew(m)

# per-plane evt-median old vs new
def pp_evt(m):
    rows = ["| plane | T1 charge-wtd Δ old | new | T1 evt-median Δ old | new |", "|---|---|---|---|---|"]
    for p in "UVY":
        cells = [p]
        res = {}
        for tag, (src, v) in {"old": ("a1r2/full", "w_meas3d"), "new": ("a1r4/eval", "w_meas3dv2")}.items():
            q, e = [], []
            for s in range(3):
                d = f"{W}/{src}/{run(m,s)}"
                q.append(J(d + "/metrics.json")["results"]["hit"][v]["by_plane"][p]["delta"])
                t = J(d + "/t1_npz.json")
                e.append(t[v]["by_plane"][p]["evt_med"] - t["nominal"]["by_plane"][p]["evt_med"])
            res[tag] = (np.array(q), np.array(e))
        f = lambda x: f"{x.mean():+.4f} ± {x.std(ddof=1):.4f}"
        cells += [f(res["old"][0]), f(res["new"][0]), f(res["old"][1]), f(res["new"][1])]
        rows.append("| " + " | ".join(cells) + " |")
    return minus("\n".join(rows))
for m in MODELS: R[f"P1_PPEVT_{m}"] = pp_evt(m)

# reproduction tables
def repro():
    out = {}
    for t, tn in (("hit", "T1"), ("evt_nu", "T2")):
        rows = [f"| run | nominal vs a1r2 | `w_meas3d` vs a1r2 | nominal vs a1l1 | `l_slow` vs a1l1 | `l_comb80` vs a1l1 |", "|---|---|---|---|---|---|"]
        mx = np.zeros(5)
        for m in MODELS:
            for s in range(3):
                n = J(f"{A}/eval/{run(m,s)}/metrics.json")["results"][t]
                a = J(f"{W}/a1r2/full/{run(m,s)}/metrics.json")["results"][t]
                l = J(f"{W}/a1l1/full/{run(m,s)}/metrics.json")["results"][t]
                d = [n["nominal"]["score"] - a["nominal"]["score"], n["w_meas3d"]["score"] - a["w_meas3d"]["score"],
                     n["nominal"]["score"] - l["nominal"]["score"], n["l_slow"]["score"] - l["l_slow"]["score"],
                     n["l_comb80"]["score"] - l["l_comb80"]["score"]]
                mx = np.maximum(mx, np.abs(d))
                rows.append(f"| {MN[m].replace('qlfm-M ','')} s{s} | " + " | ".join(f"{x*1e5:+.1f}" for x in d) + " |")
        rows.append("| **max abs** | " + " | ".join(f"**{x*1e5:.1f}**" for x in mx) + " |")
        rows.append(f"| tolerance | " + " | ".join([("200" if t == "hit" else "100")] * 5) + " |")
        out[tn] = minus("\n".join(rows))
    return out
rp = repro()
R["REPRO_T1"], R["REPRO_T2"] = rp["T1"], rp["T2"]

# appendix: per-seed bootstrap CIs
VAR = ["w_meas3d", "w_meas3dv2", "w_meas3dv2_Y", "w_meas3dv2_UV", "w_angle", "w_angle_L", "w_angle_Y", "w_angle_UV", "l_slow", "l_slow_v2", "l_comb80", "l_comb80_v2"]
for m in MODELS:
    for t, tn in (("hit", "T1"), ("evt_nu", "T2")):
        rows = ["| variant | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|"]
        for v in VAR:
            c = [f"`{v}`"]
            for s in range(3):
                r = J(f"{A}/eval/{run(m,s)}/metrics.json")["results"][t][v]
                lo, hi = r["delta_ci95"]
                c.append(f"{r['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            rows.append("| " + " | ".join(c) + " |")
        R[f"APP_{tn}_{m}"] = minus("\n".join(rows))

# Part 3 tables
M3 = J(A + "/bdt/wcnu/metrics.json"); C3 = J(A + "/bdt/cosmic/metrics.json")
def ci(x): return f"[{x[0]:.3f}, {x[1]:.3f}]"
rows = ["| config | BDT | samples | AUC | 68% CI | 95% CI | AUC(1) − AUC(this), 68% CI | AUC(1) − AUC(this), 95% CI |", "|---|---|---|---|---|---|---|---|"]
for k in ("config1", "config2", "config3"):
    c = M3["configs"][k]; d = c.get("auc_diff_vs_config1")
    rows.append(f"| {k} | {c['bdt']} | {c['samples']} | {c['auc']:.4f} | {ci(c['ci68'])} | {ci(c['ci95'])} | " +
                (f"{d['point']:+.4f} {ci(d['ci68'])} | {ci(d['ci95'])}" if d else " | ") + " |")
c = M3["configs"]["bdt1prime_nopos"]
rows.append(f"| BDT 1′ (no wire, tick) | 1′ | real vs open | {c['auc']:.4f} | {ci(c['ci68'])} | {ci(c['ci95'])} | | |")
c = C3["configs"]["config1"]
rows.append(f"| `cosmic` control | 1 | ext vs overlay non-ν | {c['auc']:.4f} | {ci(c['ci68'])} | {ci(c['ci95'])} | | |")
R["P3_AUC"] = minus("\n".join(rows))
rows = ["| config | samples | fixed-BDT 1 AUC | 68% CI | 95% CI | AUC(1) − this, 68% CI | mean score | frac > 0.5 | KS vs real |", "|---|---|---|---|---|---|---|---|---|"]
rows = rows[:2]
# use score summaries of BDT 1 from summary.md lines
sc = [l for l in bw.split("\n") if l.startswith("| config4") or l.startswith("| config5") or l.startswith("| config1 (")]
for k in ("config4", "config5"):
    c = M3["configs"][k]; f = c["fixed_classifier_auc_real_vs_this"]; d = f["diff_ref_minus_this"]; s = c["score"]
    rows.append(f"| {k} | {c['samples'].replace(' (score distribution)','')} | {f['auc']:.4f} | {ci(f['ci68'])} | {ci(f['ci95'])} | {d['point']:+.4f} {ci(d['ci68'])} | {s['mean']:.4f} | {s['frac_gt_0p5']:.4f} | {s['ks_vs_real']:.4f} |")
# BDT 1 real and open
c1 = M3["configs"]["config1"]["score"]
rows.insert(2, f"| config1 (real) | BDT 1, real test hits | | | | | {c1['real']['mean']:.4f} | {c1['real']['frac_gt_0p5']:.4f} | 0 |")
rows.insert(3, f"| config1 (open) | BDT 1, open test hits | {M3['configs']['config1']['auc']:.4f} | {ci(M3['configs']['config1']['ci68'])} | {ci(M3['configs']['config1']['ci95'])} | | {c1['open']['mean']:.4f} | {c1['open']['frac_gt_0p5']:.4f} | {c1['open']['ks_vs_real']:.4f} |")
R["P3_FIXED"] = minus("\n".join(rows))
rows = ["| plane | config1 AUC [95% CI] | config2 AUC [95% CI] | config3 AUC [95% CI] |", "|---|---|---|---|"]
for p in "UVY":
    rows.append(f"| {p} | " + " | ".join(f"{M3['extras'][f'per_plane_auc_config{c}'][p]['auc']:.4f} {ci(M3['extras'][f'per_plane_auc_config{c}'][p]['ci95'])}" for c in (1, 2, 3)) + " |")
R["P3_PLANE"] = minus("\n".join(rows))
rows = ["| BDT | base AUC | integral | rms | plane | wire | tick |", "|---|---|---|---|---|---|---|"]
for b in (1, 2, 3):
    e = M3["extras"][f"bdt{b}_perm_importance"]
    rows.append(f"| {b} | {e['base_auc']:.4f} | " + " | ".join(f"{e['drop'][k]['mean']:+.4f}" for k in ("integral", "rms", "plane", "wire", "tick")) + " |")
R["P3_PERM"] = minus("\n".join(rows))
rows = ["| version | AUC real vs open sim-ν hits | 68% CI | mean score | frac > 0.5 | n hits |", "|---|---|---|---|---|---|"]
for v, x in M3["extras"]["simnu_only_bdt1"].items():
    rows.append(f"| {v} | {x['auc_real_vs_open_simnu']:.4f} | {ci(x['ci68'])} | {x['mean_score']:.4f} | {x['frac_gt_0p5']:.4f} | {x['n_hits']} |")
R["P3_SIMNU"] = minus("\n".join(rows))
wt = bw.split("n hits real:")[1].strip()
R["P3_RMS"] = "\n".join(l for l in wt.split("\n") if l.startswith("|"))
rows = ["| selection | training iterations kept | validation log-loss at 50, 100, 150 iterations |", "|---|---|---|"]
for nm, mm in (("`wcnu`", M3), ("`cosmic`", C3)):
    for b in ([1, 2, 3, "1p"] if mm is M3 else [1]):
        t = mm["extras"][f"bdt{b}_training"]
        rows.append(f"| {nm} BDT {b if b!='1p' else '1′'} | {t['best_iter']} | " + ", ".join(f"{v:.4f}" for _, v in t["val_curve"]) + " |")
R["P3_TRAIN"] = "\n".join(rows)

# sample counts
import numpy as np
bdt = A + "/bdt"
sp = np.load(bdt + "/splits.npz")
rows = ["| sample | events | hits | WC ν hits | events with ≥ 1 WC ν hit | train / val / test events | train / val / test events with WC ν hits |", "|---|---|---|---|---|---|---|"]
for s, nm in (("beam_on", "`beam_on` (real)"), ("ext", "`ext` (real)"), ("bnb_overlay", "`bnb_overlay` (open)")):
    z = np.load(f"{bdt}/hits_{s}.npz"); g = z["gidx"]; wc = z["wc_nu"]
    evw = set(np.unique(g[wc]).tolist()); gi = sp[f"{s}_gidx"]; part = sp[f"{s}_part"]
    ne = [int((part == p).sum()) for p in range(3)]
    nw = [len(set(gi[part == p].tolist()) & evw) for p in range(3)]
    rows.append(f"| {nm} | {len(gi):,} | {len(g):,} | {int(wc.sum()):,} | {len(evw)} | {ne[0]} / {ne[1]} / {ne[2]} | {nw[0]} / {nw[1]} / {nw[2]} |")
    if s == "bnb_overlay":
        simev = len(np.unique(g[z["is_sim_nu"]])); nsim = int(z["is_sim_nu"].sum())
        R["OVERLAY_SIM"] = f"{simev} events with simulated-ν hits and {nsim:,} simulated-ν hits"
R["P3_SAMPLES"] = "\n".join(rows)

tpl = open(sys.argv[1]).read()
def fill(m):
    k = m.group(1)
    if k not in R: raise KeyError(k)
    return R[k]
out = re.sub(r"\{\{(\w+)\}\}", fill, tpl)
open(sys.argv[2], "w").write(out)
print("ok", len(R), "placeholders available")
