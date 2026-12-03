"""A1 round 4, Part 3: data / corrected-MC BDTs (plan sec. 3.2-3.4). CPU only.

python scripts/a1r4_bdt.py --dump A1R4/bdt --selection wcnu|cosmic|all [--seeds 1] [--n-boot 1000] [--smoke]

Input: hits_{beam_on,ext,bnb_overlay}.npz and splits from a1r4_bdt_dump.py. Selections (neutrino hits only):
  wcnu    real = beam_on hits with wc_nu; open = bnb_overlay hits with wc_nu, widths native / w_meas3dv2 / w_angle.
          BDT 1 (real vs open), BDT 2 (real vs open_fm3d), BDT 3 (real vs open_angle), configurations 1-5, extras.
  cosmic  control: real = all ext hits, open = bnb_overlay hits with is_sim_nu = 0 (corrections do not change them);
          only BDT 1 (config 1).
Writes DIR/<selection>/metrics.json, roc_*.npz, scores_*.npz, summary.md. Features integral, rms, plane, wire, tick.
Classifier HistGradientBoostingClassifier (500 iterations max, lr 0.1, 63 leaves, plane categorical), early stopping on
the validation part (patience 100 iterations, chunks of 50, best iteration used for scoring), class-balanced weights.
AUC uncertainties: bootstrap over TEST EVENTS (hits kept together; real and open events resampled independently,
the same resamples for every configuration, so differences are paired); scores are binned into 1000 equal-count bins
for the bootstrap (the point AUC is exact)."""
import argparse
import itertools
import json
import os
import time

import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

FEATS = ["integral", "rms", "plane", "wire", "tick"]
NOPOS = [0, 1, 2]                      # BDT 1': integral, rms, plane
ANODE, D_C = 830.0, [388.0, 1165.0, 1941.0, 2718.0, 3494.0, 4271.0]
DEDGES = [(a + b) / 2 for a, b in zip(D_C[:-1], D_C[1:])]
VERS = {"open": "rms", "open_fm3d": "rms_fm3d", "open_angle": "rms_angle"}
CAP = 2_000_000
PL = "UVY"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(dump, sample):
    z = np.load(os.path.join(dump, f"hits_{sample}.npz"))
    return {k: z[k] for k in z.files}


def feats(d, m, rms_col="rms"):
    cols = {"integral": d["integral"], "rms": d[rms_col], "plane": d["plane"], "wire": d["wire"], "tick": d["tick"]}
    return np.stack([cols[k][m].astype(np.float32) for k in FEATS], 1)


class Side:
    """Hits of one side (real or open) of a selection, one part (train/val/test), features per width version."""

    def __init__(self, d, mask, part, versions, rng, cap):
        m = mask & (d["part"] == part)
        idx = np.flatnonzero(m)
        if len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        mm = np.zeros(len(mask), bool)
        mm[idx] = True
        self.n = len(idx)
        self.evt = d["gidx"][idx]
        self.plane = d["plane"][idx]
        self.is_sim = d["is_sim_nu"][idx]
        self.X = {v: feats(d, mm, c) for v, c in versions.items()}
        self.rms = {v: d[c][idx] for v, c in versions.items()}
        self.tick = d["tick"][idx]


def fit_bdt(Xtr, ytr, Xva, yva, cols, seed, log_name):
    """Warm-started HistGradientBoosting with early stopping on the validation part. Returns (model, best_iter, curve)."""
    def bal(y):
        w = np.empty(len(y)); n1 = max(int(y.sum()), 1); n0 = max(int((1 - y).sum()), 1)
        w[y == 1], w[y == 0] = len(y) / (2 * n1), len(y) / (2 * n0)
        return w
    names = [FEATS[c] for c in cols]
    catmask = np.array([n == "plane" for n in names])
    clf = HistGradientBoostingClassifier(max_iter=50, learning_rate=0.1, max_leaf_nodes=63, warm_start=True,
                                         early_stopping=False, categorical_features=catmask if catmask.any() else None,
                                         random_state=seed)
    wtr, wva = bal(ytr), bal(yva)
    Xtr, Xva = Xtr[:, cols], Xva[:, cols]
    curve, best, best_loss, it = [], 0, np.inf, 0
    while it < 500:
        it += 50
        clf.max_iter = it
        clf.fit(Xtr, ytr, sample_weight=wtr)
        p = np.clip(clf.predict_proba(Xva)[:, 1], 1e-7, 1 - 1e-7)
        loss = float(-(wva * (yva * np.log(p) + (1 - yva) * np.log(1 - p))).sum() / wva.sum())
        curve.append((it, loss))
        log(f"  {log_name}: iter {it} val loss {loss:.5f}")
        if loss < best_loss - 1e-5:
            best, best_loss = it, loss
        elif it - best >= 100:
            break
    return clf, best, curve


def score(clf, best, X, cols):
    """P(real) at the best iteration."""
    X = X[:, cols]
    if best >= clf.n_iter_:
        return clf.predict_proba(X)[:, 1]
    return next(itertools.islice(clf.staged_predict_proba(X), best - 1, None))[:, 1]


class Boot:
    """Event bootstrap of AUC(real vs open) on binned scores; the resampling weights are shared by every call."""

    def __init__(self, ev_real, ev_open, n_boot, seed=0):
        self.er, self.ir = np.unique(ev_real, return_inverse=True)
        self.eo, self.io = np.unique(ev_open, return_inverse=True)
        rng = np.random.default_rng(seed)
        self.n_boot = n_boot
        nr, no = len(self.er), len(self.eo)
        self.Wr = np.stack([np.bincount(rng.integers(0, nr, nr), minlength=nr) for _ in range(n_boot)]).astype(np.float64)
        self.Wo = np.stack([np.bincount(rng.integers(0, no, no), minlength=no) for _ in range(n_boot)]).astype(np.float64)

    def auc(self, sr, so, mr=None, mo=None):
        """Point AUC (exact) and bootstrap samples; mr/mo: optional hit masks (e.g. one plane, or sim-nu hits)."""
        mr = np.ones(len(sr), bool) if mr is None else mr
        mo = np.ones(len(so), bool) if mo is None else mo
        sr, so, ir, io = sr[mr], so[mo], self.ir[mr], self.io[mo]
        if len(sr) == 0 or len(so) == 0:
            return float("nan"), np.full(self.n_boot, np.nan)
        pt = float(roc_auc_score(np.r_[np.ones(len(sr)), np.zeros(len(so))], np.r_[sr, so]))
        pool = np.r_[sr, so]
        if len(pool) > 2_000_000:
            pool = np.random.default_rng(1).choice(pool, 2_000_000, replace=False)
        edges = np.unique(np.quantile(pool, np.linspace(0, 1, 1001)[1:-1]))
        nb = len(edges) + 1
        cr = np.bincount(ir * nb + np.searchsorted(edges, sr), minlength=len(self.er) * nb).reshape(len(self.er), nb)
        co = np.bincount(io * nb + np.searchsorted(edges, so), minlength=len(self.eo) * nb).reshape(len(self.eo), nb)
        P, N = self.Wr @ cr, self.Wo @ co
        below = np.cumsum(N, 1) - N
        bs = (P * (below + 0.5 * N)).sum(1) / np.maximum(P.sum(1) * N.sum(1), 1e-12)
        return pt, bs


def q(a, lo, hi):
    a = a[np.isfinite(a)]
    return [float(np.quantile(a, lo)), float(np.quantile(a, hi))] if len(a) else [float("nan")] * 2


def auc_entry(boot, sr, so, mr=None, mo=None, ref=None):
    """dict(auc, ci68, ci95, sd_boot, [diff vs ref: paired]). ref = (point, boot samples) of the reference AUC."""
    pt, bs = boot.auc(sr, so, mr, mo)
    e = dict(auc=pt, ci68=q(bs, .16, .84), ci95=q(bs, .025, .975), sd_boot=float(np.nanstd(bs)))
    if ref is not None:
        d = ref[1] - bs
        e["diff_ref_minus_this"] = dict(point=float(ref[0] - pt), ci68=q(d, .16, .84), ci95=q(d, .025, .975), sd_boot=float(np.nanstd(d)))
    return e, (pt, bs)


def roc_thin(sr, so, n=600, cap=1_000_000):
    rng = np.random.default_rng(2)
    sr = rng.choice(sr, cap, replace=False) if len(sr) > cap else sr
    so = rng.choice(so, cap, replace=False) if len(so) > cap else so
    f, t, _ = roc_curve(np.r_[np.ones(len(sr)), np.zeros(len(so))], np.r_[sr, so])
    i = np.unique(np.linspace(0, len(f) - 1, n).astype(int))
    return f[i], t[i]


def score_summary(s, real_s, cap=500_000):
    rng = np.random.default_rng(3)
    a = rng.choice(s, cap, replace=False) if len(s) > cap else s
    b = rng.choice(real_s, cap, replace=False) if len(real_s) > cap else real_s
    return dict(n=int(len(s)), mean=float(s.mean()), frac_gt_0p5=float((s > 0.5).mean()), ks_vs_real=float(ks_2samp(a, b).statistic))


def hist(s, nb=100):
    return np.histogram(s, bins=nb, range=(0, 1))[0]


def width_table(real, opens):
    """Mean / median rms per plane and drift bin for real and each open version (all parts, selection hits)."""
    out = {}
    def tab(rms, plane, tick):
        db = np.searchsorted(DEDGES, np.clip(tick - ANODE, 0, None))
        t = {}
        for p, name in enumerate(PL):
            for b in range(6):
                m = (plane == p) & (db == b) & np.isfinite(rms)
                t[f"{name}{b}"] = dict(n=int(m.sum()), mean=float(rms[m].mean()) if m.any() else None,
                                       median=float(np.median(rms[m])) if m.any() else None)
        return t
    out["real"] = tab(*real)
    for v, x in opens.items():
        out[v] = tab(*x)
    return out


def perm_importance(clf, best, X, y, cols, rng, n=200_000, rep=3):
    """Drop in AUC when one feature is shuffled (test hits, subsample)."""
    i = rng.choice(len(y), min(n, len(y)), replace=False)
    X, y = X[i], y[i]
    base = roc_auc_score(y, score(clf, best, X, cols))
    out = {}
    for c in cols:
        d = []
        for _ in range(rep):
            Xp = X.copy(); Xp[:, c] = rng.permutation(Xp[:, c])
            d.append(base - roc_auc_score(y, score(clf, best, Xp, cols)))
        out[FEATS[c]] = dict(mean=float(np.mean(d)), sd=float(np.std(d)))
    return dict(base_auc=float(base), drop=out)


def run_selection(name, dump, out_dir, seed, n_boot, cap, smoke):
    rng = np.random.default_rng(100 + seed)
    bn, ex, bo = (load(dump, s) for s in ("beam_on", "ext", "bnb_overlay"))
    if name == "wcnu":
        real_d, real_m = bn, bn["wc_nu"]
        open_m = bo["wc_nu"]
        versions = VERS
    else:
        real_d, real_m = ex, np.ones(len(ex["rms"]), bool)
        open_m = ~bo["is_sim_nu"]
        versions = {"open": "rms"}
    capf = cap if seed == 0 else int(0.8 * cap)            # seeds > 0: random 80% / smaller training subsample
    R = {p: Side(real_d, real_m, i, {"real": "rms"}, rng, cap if p == "test" else capf) for i, p in enumerate(("train", "val", "test"))}
    O = {p: Side(bo, open_m, i, versions, rng, cap if p == "test" else capf) for i, p in enumerate(("train", "val", "test"))}
    log(f"[{name}] hits train/val/test real {[R[p].n for p in R]} open {[O[p].n for p in O]}; test events real "
        f"{len(np.unique(R['test'].evt))} open {len(np.unique(O['test'].evt))}")
    res = dict(selection=name, seed=seed, n_hits={p: dict(real=R[p].n, open=O[p].n) for p in R},
               n_test_events=dict(real=int(len(np.unique(R["test"].evt))), open=int(len(np.unique(O["test"].evt)))),
               configs={}, extras={})
    assert R["test"].n and O["test"].n and R["train"].n and O["train"].n, "empty split"
    boot = Boot(R["test"].evt, O["test"].evt, n_boot)
    allc = list(range(len(FEATS)))
    bdts, saved = {}, {}
    todo = [(1, "open", allc)] + ([(2, "open_fm3d", allc), (3, "open_angle", allc)] if name == "wcnu" else [])
    if name == "wcnu":
        todo.append(("1p", "open", NOPOS))
    for tag, ver, cols in todo:
        def stack(p):
            X = np.concatenate([R[p].X["real"], O[p].X[ver]]); y = np.r_[np.ones(R[p].n), np.zeros(O[p].n)]
            return X, y
        Xtr, ytr = stack("train"); Xva, yva = stack("val")
        clf, best, curve = fit_bdt(Xtr, ytr, Xva, yva, cols, seed, f"BDT{tag}")
        bdts[tag] = (clf, best, cols)
        res["extras"][f"bdt{tag}_training"] = dict(best_iter=int(best), val_curve=curve, features=[FEATS[c] for c in cols])
        sr = score(clf, best, R["test"].X["real"], cols)
        so = score(clf, best, O["test"].X[ver], cols)
        e, ref = auc_entry(boot, sr, so)
        key = f"config{tag}" if tag != "1p" else "bdt1prime_nopos"
        res["configs"][key] = dict(bdt=tag, samples=f"real vs {ver}", **e)
        saved[tag] = dict(real=sr, **{ver: so})
        f, t = roc_thin(sr, so)
        np.savez(os.path.join(out_dir, f"roc_{key}.npz"), fpr=f, tpr=t, auc=e["auc"])
        np.savez(os.path.join(out_dir, f"scores_{key}.npz"), real=hist(sr), **{ver: hist(so)}, edges=np.linspace(0, 1, 101))
        if tag == 1:
            ref1 = ref
            res["extras"]["bdt1_perm_importance"] = perm_importance(clf, best, np.concatenate([R["test"].X["real"], O["test"].X[ver]]),
                                                                    np.r_[np.ones(R["test"].n), np.zeros(O["test"].n)], cols, rng)
            res["extras"]["per_plane_auc_config1"] = {}
            for p, pn in enumerate(PL):
                res["extras"]["per_plane_auc_config1"][pn] = auc_entry(boot, sr, so, R["test"].plane == p, O["test"].plane == p)[0]
        elif tag in (2, 3):
            res["configs"][key]["auc_diff_vs_config1"] = auc_entry(boot, sr, so, ref=ref1)[0]["diff_ref_minus_this"]
            res["extras"][f"per_plane_auc_config{tag}"] = {pn: auc_entry(boot, sr, so, R["test"].plane == p, O["test"].plane == p)[0]
                                                           for p, pn in enumerate(PL)}
            res["extras"][f"bdt{tag}_perm_importance"] = perm_importance(clf, best, np.concatenate([R["test"].X["real"], O["test"].X[ver]]),
                                                                         np.r_[np.ones(R["test"].n), np.zeros(O["test"].n)], cols, rng)
        log(f"[{name}] BDT{tag} real vs {ver}: AUC {e['auc']:.4f} ci68 {e['ci68']}")
    if name == "wcnu":
        clf, best, cols = bdts[1]
        sr1 = saved[1]["real"]
        for tag, ver in ((4, "open_fm3d"), (5, "open_angle")):                 # BDT 1 applied to the corrected open data
            so = score(clf, best, O["test"].X[ver], cols)
            saved.setdefault("b1", {})[ver] = so
            e, _ = auc_entry(boot, sr1, so, ref=ref1)
            res["configs"][f"config{tag}"] = dict(bdt=1, samples=f"{ver} (score distribution)", score=score_summary(so, sr1),
                                                  fixed_classifier_auc_real_vs_this=e)
            np.savez(os.path.join(out_dir, f"scores_config{tag}.npz"), real=hist(sr1), **{ver: hist(so)}, edges=np.linspace(0, 1, 101))
            f, t = roc_thin(sr1, so)
            np.savez(os.path.join(out_dir, f"roc_fixed_bdt1_{ver}.npz"), fpr=f, tpr=t, auc=e["auc"])
        so1 = saved[1]["open"]
        res["configs"]["config1"]["score"] = dict(real=score_summary(sr1, sr1), open=score_summary(so1, sr1))
        for k in (2, 3):
            ver = "open_fm3d" if k == 2 else "open_angle"
            res["configs"][f"config{k}"]["score"] = dict(real=score_summary(saved[k]["real"], saved[k]["real"]),
                                                         open=score_summary(saved[k][ver], saved[k]["real"]))
        # cross-check: BDT 1 scores restricted to open hits with truth is_sim_nu = 1
        sim = O["test"].is_sim
        res["extras"]["simnu_only_bdt1"] = {}
        for ver, so in (("open", so1), ("open_fm3d", saved["b1"]["open_fm3d"]), ("open_angle", saved["b1"]["open_angle"])):
            e, _ = auc_entry(boot, sr1, so, None, sim)
            res["extras"]["simnu_only_bdt1"][ver] = dict(auc_real_vs_open_simnu=e["auc"], ci68=e["ci68"], n_hits=int(sim.sum()),
                                                        frac_gt_0p5=float((so[sim] > 0.5).mean()) if sim.any() else None,
                                                        mean_score=float(so[sim].mean()) if sim.any() else None)
        # direct width comparison (all parts)
        allr = (real_d["rms"][real_m], real_d["plane"][real_m], real_d["tick"][real_m])
        res["extras"]["width_table"] = width_table(allr, {v: (bo[c][open_m], bo["plane"][open_m], bo["tick"][open_m]) for v, c in VERS.items()})
    else:
        res["configs"]["config1"]["score"] = dict(real=score_summary(saved[1]["real"], saved[1]["real"]),
                                                  open=score_summary(saved[1]["open"], saved[1]["real"]))
    json.dump(res, open(os.path.join(out_dir, f"metrics{'' if seed == 0 else f'_seed{seed}'}.json"), "w"), indent=1)
    return res


def write_summary(name, out_dir, res, extra_seeds):
    L = [f"# A1 round 4, Part 3: BDT results, selection `{name}`", "",
         f"Test events: real {res['n_test_events']['real']}, open {res['n_test_events']['open']}. Hits train/val/test: "
         + ", ".join(f"{p} real {v['real']} open {v['open']}" for p, v in res["n_hits"].items()) + ".", "",
         "AUC = P(score of a real hit > score of an open hit); bracket = bootstrap 68% interval over test events.", "",
         "| config | BDT | samples | AUC | 68% CI | 95% CI | AUC(1) - AUC(this), 68% CI |", "|---|---|---|---|---|---|---|"]
    for k, c in res["configs"].items():
        if "auc" in c:
            d = c.get("auc_diff_vs_config1")
            L.append(f"| {k} | {c['bdt']} | {c['samples']} | {c['auc']:.4f} | [{c['ci68'][0]:.4f}, {c['ci68'][1]:.4f}] | "
                     f"[{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}] | " + (f"{d['point']:+.4f} [{d['ci68'][0]:+.4f}, {d['ci68'][1]:+.4f}]" if d else "") + " |")
    if name == "wcnu":
        L += ["", "Configurations 4 and 5 (BDT 1 on the corrected open data): fixed-classifier AUC against the same real test hits "
              "and score-distribution summaries (KS = Kolmogorov-Smirnov distance to the real-data score distribution of BDT 1).", "",
              "| config | samples | fixed-BDT1 AUC (real vs this) | 68% CI | mean score | frac > 0.5 | KS vs real |", "|---|---|---|---|---|---|---|"]
        for k in ("config4", "config5"):
            c = res["configs"][k]; a = c["fixed_classifier_auc_real_vs_this"]; s = c["score"]
            L.append(f"| {k} | {c['samples']} | {a['auc']:.4f} | [{a['ci68'][0]:.4f}, {a['ci68'][1]:.4f}] | {s['mean']:.4f} | {s['frac_gt_0p5']:.4f} | {s['ks_vs_real']:.4f} |")
        c1 = res["configs"]["config1"]["score"]
        L += [f"| config1 (real) | BDT 1 real test hits | | | {c1['real']['mean']:.4f} | {c1['real']['frac_gt_0p5']:.4f} | 0 |",
              f"| config1 (open) | BDT 1 open test hits | | | {c1['open']['mean']:.4f} | {c1['open']['frac_gt_0p5']:.4f} | {c1['open']['ks_vs_real']:.4f} |", ""]
        L += ["Per-plane AUC (configs 1-3):", "", "| plane | " + " | ".join(f"config{k}" for k in (1, 2, 3)) + " |", "|---|---|---|---|"]
        for pn in PL:
            L.append(f"| {pn} | " + " | ".join(f"{res['extras'][f'per_plane_auc_config{k}'][pn]['auc']:.4f}" for k in (1, 2, 3)) + " |")
        L += ["", f"BDT 1' (no wire/tick; integral, rms, plane): AUC {res['configs']['bdt1prime_nopos']['auc']:.4f} "
              f"[{res['configs']['bdt1prime_nopos']['ci68'][0]:.4f}, {res['configs']['bdt1prime_nopos']['ci68'][1]:.4f}]", "",
              "Cross-check: BDT 1 on open hits with truth is_sim_nu = 1 only:", "", "| version | AUC real vs open sim-nu | mean score | frac > 0.5 | n hits |", "|---|---|---|---|---|"]
        for v, x in res["extras"]["simnu_only_bdt1"].items():
            L.append(f"| {v} | {x['auc_real_vs_open_simnu']:.4f} | {x['mean_score']} | {x['frac_gt_0p5']} | {x['n_hits']} |")
        L += ["", "Permutation importance (AUC drop):", ""]
        for k in (1, 2, 3):
            pi = res["extras"][f"bdt{k}_perm_importance"]
            L.append(f"- BDT {k} (base AUC {pi['base_auc']:.4f}): " + ", ".join(f"{f} {v['mean']:+.4f}" for f, v in pi["drop"].items()))
        L += ["", "Mean rms (ticks) per plane and drift bin (real | open | open_fm3d | open_angle), n hits real:", "",
              "| plane/bin | n real | real | open | fm3d | angle | open/real | fm3d/real | angle/real |", "|---|---|---|---|---|---|---|---|---|"]
        wt = res["extras"]["width_table"]
        for k, r in wt["real"].items():
            if r["mean"] is None:
                continue
            m = [wt[v][k]["mean"] for v in ("open", "open_fm3d", "open_angle")]
            if None in m:
                continue
            L.append(f"| {k} | {r['n']} | {r['mean']:.3f} | " + " | ".join(f"{x:.3f}" for x in m) + " | " + " | ".join(f"{x / r['mean']:.3f}" for x in m) + " |")
    else:
        c = res["configs"]["config1"]
        L += ["", f"Control: both sides are real data; the floor set by run period, channel status and trigger is AUC = {c['auc']:.4f}."]
    if extra_seeds:
        L += ["", "Extra training seeds (80% subsample of the training hits, other random_state):", ""]
        for k in sorted(extra_seeds[0]["configs"]):
            a = [r["configs"][k]["auc"] for r in [res] + extra_seeds if "auc" in r["configs"].get(k, {})]
            if a:
                L.append(f"- {k}: AUC {np.mean(a):.4f} +- {np.std(a, ddof=1):.4f} over {len(a)} seeds ({', '.join(f'{x:.4f}' for x in a)})")
    p = os.path.join(out_dir, "summary.md")
    open(p + ".tmp", "w").write("\n".join(L) + "\n")
    os.replace(p + ".tmp", p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="directory with hits_*.npz (bdt/)")
    ap.add_argument("--selection", default="all")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--auto-seeds", action="store_true", help="train 2 more seeds if AUC differences are within 2x their bootstrap error")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--out", default=None, help="output root (default: --dump)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    root = args.out or args.dump
    sels = ["wcnu", "cosmic"] if args.selection == "all" else args.selection.split(",")
    for name in sels:
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, "DONE")) and not args.smoke:
            log(f"[{name}] already done"); continue
        res = run_selection(name, args.dump, d, 0, args.n_boot, args.cap, args.smoke)
        nseeds = args.seeds
        if args.auto_seeds and name == "wcnu" and nseeds == 1:
            diffs = [res["configs"][f"config{k}"]["auc_diff_vs_config1"] for k in (2, 3)]
            if any(abs(x["point"]) < 2 * x["sd_boot"] for x in diffs):
                log("[wcnu] AUC differences within 2x bootstrap error: training 2 more seeds")
                nseeds = 3
        extra = [run_selection(name, args.dump, d, s, max(100, args.n_boot // 5), args.cap, args.smoke) for s in range(1, nseeds)]
        write_summary(name, d, res, extra)
        open(os.path.join(d, "DONE"), "w").write(time.strftime("%F_%T") + "\n")
    log("bdt done")


if __name__ == "__main__":
    main()
