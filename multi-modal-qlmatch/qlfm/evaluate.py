"""Task metrics. Each returns a dict with a 'score' used for model selection (higher is better)."""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def _eff_at_rej(y, s, rej):
    thr = np.quantile(s[y == 0], rej)
    return float((s[y == 1] > thr).mean())


def hit_metrics(r, thr=0.5):
    p, t, q = r["pred"], r["hit_tgt"].astype(bool), r["hit_q"].clip(min=0)
    sel = p > thr
    tp = (q * (sel & t)).sum()
    eff = tp / max((q * t).sum(), 1e-9)
    pur = tp / max((q * sel).sum(), 1e-9)
    f1 = 2 * eff * pur / max(eff + pur, 1e-9)
    rng = np.random.default_rng(0)
    k = rng.choice(len(p), size=min(len(p), 2_000_000), replace=False)
    auc = roc_auc_score(t[k], p[k]) if t[k].any() and (~t[k]).any() else float("nan")
    out = dict(score=float(f1), eff_q=float(eff), pur_q=float(pur), f1_q=float(f1), auc=float(auc))
    if "hit_pnd" in r:
        ps = r["hit_pnd"] > 0.5
        tp = (q * (ps & t)).sum()
        pe, pp = tp / max((q * t).sum(), 1e-9), tp / max((q * ps).sum(), 1e-9)
        out.update(pandora_eff_q=float(pe), pandora_pur_q=float(pp), pandora_f1_q=float(2 * pe * pp / max(pe + pp, 1e-9)))
    return out


def _softmax(logits):
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def evt_nu_metrics(r):
    """3-class: 0 no-nu charge, 1 visible in-AV nu, 2 out-of-AV nu with charge.
    Headline (score) = AUC of in-AV nu vs no-nu events, using p(in-AV nu)."""
    y, logits = r["y"].astype(int), r["pred"]
    p = _softmax(logits)
    m01 = y != 2
    y01, s = (y[m01] == 1).astype(int), p[m01, 1]
    auc = roc_auc_score(y01, s)
    m12 = y != 0
    auc_av = roc_auc_score(y[m12] == 1, p[m12, 1]) if (y == 2).any() else float("nan")
    pred = logits.argmax(1)
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, pred), 1)
    mf1 = f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)
    return dict(score=float(auc), auc=float(auc), eff_at_rej95=_eff_at_rej(y01, s, 0.95),
                eff_at_rej99=_eff_at_rej(y01, s, 0.99), auc_inav_vs_outav=float(auc_av),
                macro_f1=float(mf1), eff=(cm.diagonal() / np.maximum(cm.sum(1), 1)).tolist(),
                confusion=cm.tolist(), n_class=np.bincount(y, minlength=3).tolist())


def flavor_metrics(r):
    y, logits = r["y"].astype(int), r["pred"]
    pred = logits.argmax(1)
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, pred), 1)
    eff = cm.diagonal() / np.maximum(cm.sum(1), 1)
    pur = cm.diagonal() / np.maximum(cm.sum(0), 1)
    mf1 = f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)
    # nue-CC efficiency at 50% purity-free operating point: AUC of nue score
    pe = _softmax(logits)
    auc_e = roc_auc_score(y == 1, pe[:, 1]) if (y == 1).any() and (y != 1).any() else float("nan")
    return dict(score=float(mf1), macro_f1=float(mf1), acc=float((pred == y).mean()),
                eff=eff.tolist(), pur=pur.tolist(), auc_nue=float(auc_e), confusion=cm.tolist())


def energy_metrics(r):
    y, p = r["y"], r["pred"].reshape(-1)
    rel = np.exp(p - y) - 1
    q16, q50, q84 = np.quantile(rel, [0.16, 0.5, 0.84])
    res = (q84 - q16) / 2
    return dict(score=float(-res), resolution=float(res), bias=float(q50),
                rms_log=float(np.sqrt(np.mean((p - y) ** 2))))


LIGHT_LARGE_PE = 200.0     # round-4 large-light cut (scripts/r4_light_stats.py), on the summed PMT total


def light_metrics(r, large_pe=LIGHT_LARGE_PE):
    """T5 charge -> light. pred / light_tgt: [n_events, 32, 17] log1p features (16 time bins + total).
    score = -MSE over all features. Physics summaries on the per-PMT totals: total-PE resolution / bias and the
    PMT-pattern distance (0.5 sum |f_pred - f_meas| of the PE fractions) on events with >= large_pe measured PE;
    the fraction of events whose predicted and measured totals fall on the same side of large_pe."""
    p, t = r["pred"].astype(np.float32), r["light_tgt"].astype(np.float32)
    mse = float(((p - t) ** 2).mean())
    mse_tot = float(((p[..., -1] - t[..., -1]) ** 2).mean())
    pe_p, pe_t = np.expm1(p[..., -1]).clip(min=0), np.expm1(t[..., -1]).clip(min=0)
    tp, tt = pe_p.sum(1), pe_t.sum(1)
    big = tt >= large_pe
    out = dict(score=-mse, mse=mse, mse_total=mse_tot, n_events=int(len(tt)), frac_large=float(big.mean()),
               corr_log_total=float(np.corrcoef(np.log1p(tp), np.log1p(tt))[0, 1]),
               large_agree=float(((tp >= large_pe) == big).mean()))
    if big.sum() > 10:
        rel = tp[big] / tt[big] - 1
        q16, q50, q84 = np.quantile(rel, [0.16, 0.5, 0.84])
        fp, ft = pe_p[big] / np.maximum(tp[big, None], 1e-9), pe_t[big] / tt[big, None]
        tv = 0.5 * np.abs(fp - ft).sum(1)
        out.update(tot_resolution=float((q84 - q16) / 2), tot_bias=float(q50), pattern_tv_med=float(np.median(tv)),
                   pattern_tv_mean=float(tv.mean()))
    return out


def inst_metrics(r):
    """T6 instance embedding (#19), on the sampled hits of each event (pred: embeddings, inst: instance, hit_evt):
    pair AUC of -distance for same vs different instance (within events), and the share of pairs on the right side of
    the clustering radius INST_DD (same instance closer, different instances farther)."""
    from qlfm.data.labels import INST_DD
    e, y, ev = r["pred"].astype(np.float32), r["inst"], r["hit_evt"]
    rng = np.random.default_rng(0)
    d_all, s_all = [], []
    evs = np.unique(ev)
    order = np.argsort(ev, kind="stable")
    bounds = np.searchsorted(ev[order], evs)
    for n_, g in enumerate(rng.permutation(len(evs))[:2000]):      # <= 2000 events x 100 hits
        lo, hi = bounds[g], bounds[g + 1] if g + 1 < len(evs) else len(ev)
        k = order[lo:hi]
        if len(k) < 2:
            continue
        k = k[rng.permutation(len(k))[:100]]
        i, j = np.triu_indices(len(k), 1)
        d_all.append(np.linalg.norm(e[k[i]] - e[k[j]], axis=1))
        s_all.append(y[k[i]] == y[k[j]])
    d, s = np.concatenate(d_all), np.concatenate(s_all)
    auc = roc_auc_score(s, -d) if s.any() and (~s).any() else float("nan")
    acc_same = float((d[s] < INST_DD).mean()) if s.any() else float("nan")
    acc_diff = float((d[~s] >= INST_DD).mean()) if (~s).any() else float("nan")
    return dict(score=float(auc), pair_auc=float(auc), same_within_r=acc_same, diff_beyond_r=acc_diff,
                n_pairs=int(len(d)), frac_same=float(s.mean()))


def metrics_for(task, r):
    return {"hit": hit_metrics, "evt_nu": evt_nu_metrics, "flavor": flavor_metrics,
            "energy": energy_metrics, "light": light_metrics, "inst": inst_metrics}[task](r)
