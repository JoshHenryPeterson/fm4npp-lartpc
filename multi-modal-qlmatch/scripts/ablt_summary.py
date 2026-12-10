"""Light-tokenizer ablation summary (docs/light_tok_ablation_plan.md section 5).
python scripts/ablt_summary.py --abl W/ablt --pass 1 [--allow-partial] [--no-hit-split]   first pass (L0, L1, L2): summary_pass1.{md,json},
                                                                                         decision_seed2.json (second-seed rule, section 3)
python scripts/ablt_summary.py --abl W/ablt --final [--allow-partial]                    every required arm: summary.{md,json}, COMPLETE
L0 (abl1_nostem, pretrain seed 0) is read from $QLFM_WORK/abl1 (read-only, --l0-root); every other arm from --abl.
The bright-flash T2 AUC uses qlfm.paper_metrics.t2 with QLFM_PAPER_TRUTH=ABL/paper/truth.npz (set here before the import).
--no-hit-split skips the T1 split by has-flash (it reads the ~3 GB hit predictions of every run; results are cached in ABL/summary_cache)."""
import argparse
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QLFM_DETECTOR", "sbnd")
import numpy as np

W = os.environ.get("QLFM_WORK", "/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work")
SEEDS = (0, 1, 2)
# short id, arm dir name, pretraining seed, group (arms with two pretraining seeds are pooled), label
ARMDEFS = [("L0", "abl1_nostem", 0, "L0", "L0 per-PMT tokens (`pmt`)"), ("L0p1", "abl1_nostem_ps1", 1, "L0", "L0 per-PMT tokens (`pmt`)"),
           ("L1", "abl_lt_flash", 0, "L1", "L1 one flash token (`flash`)"), ("L1p1", "abl_lt_flash_ps1", 1, "L1", "L1 one flash token (`flash`)"),
           ("L2", "abl_lt_pmtflash", 0, "L2", "L2 flash on 120 PMT tokens (`pmt_flash`)"),
           ("L2p1", "abl_lt_pmtflash_ps1", 1, "L2", "L2 flash on 120 PMT tokens (`pmt_flash`)")]
GROUPS = ["L0", "L1", "L2"]
TASKS = [("T1 hit F1", "hit", "f1_q"), ("T2 AUC (all events)", "evt_nu", "auc"), ("T3 macro-F1", "flavor", "macro_f1"),
         ("T4 energy resolution (lower is better)", "energy", "resolution"), ("T5 light MSE (lower is better)", "light", "mse")]
LOWER_BETTER = {"T4 energy resolution (lower is better)", "T5 light MSE (lower is better)"}
REFS = [("*reference: SBND-pre M CL (v1 PMT positions, no stem)*", ["0.920-0.922", "0.994-0.997", "0.766-0.772", "0.218-0.219", "0.623-0.624"]),
        ("*reference: P3 (CNN stem + all 3D components)*", ["0.964-0.966", "0.997-0.998", "0.796-0.801", "0.200-0.203", "0.567-0.576"]),
        ("*reference: Wire-Cell*", ["0.931", "", "", "", ""])]
RULE = ("Second-seed rule (plan section 3): compare L1 and L2 on mean T1 (hit F1) and mean T2 (all-event AUC) over the 3 fine-tune seeds. "
        "A metric is tied when the min-max seed ranges overlap. Both tied: run both L1' and L2'. Otherwise take the arm that wins every "
        "non-tied metric; if the arms win different metrics, run both.")


def rd(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def mm(v):
    v = [x for x in v if x is not None and x == x]
    return (statistics.mean(v), min(v), max(v), len(v)) if v else None


def fmt(v, nd=4):
    s = mm(v)
    return "n/a" if s is None else f"{s[0]:.{nd}f} ({s[1]:.{nd}f}-{s[2]:.{nd}f}, n={s[3]})"


def f4(x):
    return "n/a" if x is None or x != x else f"{x:.4f}"


class Ctx:
    def __init__(self, abl, l0root):
        self.abl, self.l0 = abl, l0root

    def pre(self, dname):
        return f"{self.l0}/pre/{dname}" if dname == "abl1_nostem" else f"{self.abl}/pre/{dname}"

    def down(self, dname, s):
        return f"{self.l0}/down/{dname}_finetune_s{s}" if dname == "abl1_nostem" else f"{self.abl}/down/{dname}_finetune_s{s}"


def log_stats(d):
    """Final validation losses, median throughput (steps >= 200), training node-hours (sum of segment wall_min)."""
    recs = []
    try:
        recs = [json.loads(x) for x in open(f"{d}/log.jsonl") if x.strip()]
    except Exception:
        pass
    val = [r for r in recs if "val_loss_c" in r]
    ev = [r["ev_per_s"] for r in recs if "ev_per_s" in r and r.get("step", 0) >= 200]
    seg, last = 0.0, None
    for r in recs:                      # wall_min restarts at every resume (per process)
        if "wall_min" in r:
            if last is not None and r["wall_min"] < last:
                seg += last
            last = r["wall_min"]
    if last is not None:
        seg += last
    return (val[-1] if val else None), (statistics.median(ev) if ev else None), seg / 60.0, (recs[-1].get("step") if recs else None)


def job_node_hours(abl):
    """Sum of 'ended after N min (1 node)' / 'segment ended after N min' STATUS lines per (arm, stage); stage T has arm ''."""
    out = {}
    try:
        for ln in open(f"{abl}/STATUS"):
            m = re.match(r"\S+ \S+ stage(\w) (?:(\S+) )?(?:segment )?ended after (\d+) min", ln)
            if m:
                k = (m.group(2) or "", m.group(1))
                out[k] = out.get(k, 0.0) + int(m.group(3)) / 60.0
    except Exception:
        pass
    return out


# ---- per-run post-hoc metrics from the saved test predictions ---------------------------------------------------------------
def auc(y01, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y01, p)) if len(y01) and y01.any() and (~y01).any() else None


def t1_split(path, hasf):
    """T1 on hit predictions split by has-flash. hasf: bool per gidx order of the preds' gidx. Returns per group (flash / noflash):
    n_events, f1_q (charge-weighted, as the headline), f1_evt_med (per-event unweighted median); plus the all-event f1_q (cross-check)."""
    from concurrent.futures import ThreadPoolExecutor
    z = np.load(path)
    gidx = np.asarray(z["gidx"])
    order = np.argsort(gidx)
    with ThreadPoolExecutor(4) as ex:      # npz columns are zlib-compressed (GIL released): decompress them in parallel
        he, pred, q, tgt = ex.map(lambda k: np.asarray(np.load(path)[k]), ("hit_evt", "pred", "hit_q", "hit_tgt"))
    n = len(gidx)
    st = np.concatenate([[0], np.flatnonzero(he[1:] != he[:-1]) + 1])          # hits are stored event by event: run-length blocks
    if len(st) <= 2 * n:
        ln = np.diff(np.concatenate([st, [len(he)]]))
        e = np.repeat(order[np.searchsorted(gidx[order], he[st])].astype(np.int32), ln)
    else:
        e = order[np.searchsorted(gidx[order], he)].astype(np.int32)
    del he
    sel = pred > 0.5
    t = tgt.astype(bool)
    q = q.clip(min=0)
    tp, nt, ns = (np.bincount(e, w, n) for w in (sel & t, t, sel))
    tpq, ntq, nsq = (np.bincount(e, q * w, n) for w in (sel & t, t, sel))
    out = {}
    for name, g in (("flash", hasf), ("noflash", ~hasf), ("all", np.ones(n, bool))):
        eff, pur = tpq[g].sum() / max(ntq[g].sum(), 1e-9), tpq[g].sum() / max(nsq[g].sum(), 1e-9)
        ok = g & (nt + ns > 0)
        f1 = 2 * tp[ok] / (nt[ok] + ns[ok])
        out[name] = dict(n_events=int(g.sum()), f1_q=float(2 * eff * pur / max(eff + pur, 1e-9)),
                         f1_evt_med=float(np.median(f1)) if len(f1) else None)
    return out


def _fstamp(p):
    """[path, mtime, size] so a regenerated input invalidates a cache entry."""
    if not p or not os.path.exists(p):
        return [p, None, None]
    st = os.stat(p)
    return [p, st.st_mtime, st.st_size]


def post_hoc(cache_dir, run_dir, fl_n, hit_split):
    """T2 bright/dim/all AUC (paper_metrics.t2), T2 and T1 by has-flash for one fine-tune run; cached by (path, mtime)."""
    pe = f"{run_dir}/evt_nu/preds_test.npz"
    ph = f"{run_dir}/hit/preds_test.npz"
    if not os.path.exists(pe):
        return None
    key = f"{cache_dir}/{os.path.basename(run_dir)}.json"
    stamp = [os.path.getmtime(pe), os.path.getmtime(ph) if os.path.exists(ph) else 0, _fstamp(os.environ.get("QLFM_PAPER_TRUTH")), bool(hit_split), fl_n is not None]
    c = rd(key)
    if c and c.get("stamp") == stamp:
        return c["res"]
    from qlfm import paper_metrics as pm
    z = np.load(pe)
    r = dict(gidx=np.asarray(z["gidx"]), pred=np.asarray(z["pred"]), y=np.asarray(z["y"]))
    res = {}
    try:
        res["t2"] = pm.t2(r)
    except Exception as ex:   # no truth.npz yet / SBND truth missing
        res["t2_error"] = f"{type(ex).__name__}: {ex}"[:200]
    if fl_n is not None:
        hasf = fl_n[r["gidx"]] > 0
        y, p = r["y"].astype(int), pm._softmax(r["pred"])[:, 1]
        m = y != 2
        res["has_flash"] = dict(n_flash=int(hasf.sum()), n_noflash=int((~hasf).sum()),
                                t2_auc_flash=auc(y[m & hasf] == 1, p[m & hasf]), t2_auc_noflash=auc(y[m & ~hasf] == 1, p[m & ~hasf]),
                                n_t2_noflash_class=np.bincount(y[m & ~hasf], minlength=2).tolist())
        if hit_split and os.path.exists(ph):
            res["has_flash"]["t1"] = t1_split(ph, hasf)
    os.makedirs(cache_dir, exist_ok=True)
    json.dump(dict(stamp=stamp, res=res), open(key, "w"))
    return res


# ---- second-seed decision ------------------------------------------------------------------------------------------------
def decide(vals):
    """vals: {"L1": {"T1": [..], "T2": [..]}, "L2": ...}. Returns the decision dict (plan section 3)."""
    d, win = {}, {}
    for m in ("T1", "T2"):
        a, b = mm(vals["L1"][m]), mm(vals["L2"][m])
        tied = not (a[1] > b[2] or b[1] > a[2])      # ranges overlap
        d[m] = dict(L1=dict(mean=a[0], min=a[1], max=a[2], n=a[3]), L2=dict(mean=b[0], min=b[1], max=b[2], n=b[3]), tied=tied,
                    winner=None if tied else ("L1" if a[0] > b[0] else "L2"))
        if not tied:
            win[m] = d[m]["winner"]
    ws = set(win.values())
    choice = "both" if (not ws or len(ws) > 1) else next(iter(ws))
    d["choice"] = choice
    d["arms"] = {"L1": ["abl_lt_flash_ps1"], "L2": ["abl_lt_pmtflash_ps1"], "both": ["abl_lt_flash_ps1", "abl_lt_pmtflash_ps1"]}[choice]
    d["reason"] = ("both metrics tied -> both" if not ws else "arms win different metrics -> both" if len(ws) > 1
                   else f"{choice} wins every non-tied metric ({win})")
    d["rule"] = RULE
    return d


def significance(rows, tasks):
    """rows: {group: {task name: [values of all runs of the group]}}; pairwise differences with the plan's rule."""
    out = {}
    for a, b in (("L1", "L0"), ("L2", "L0"), ("L2", "L1")):
        if a not in rows or b not in rows:
            continue
        r = {}
        for name, _, _ in tasks:
            x, y = mm(rows[a][name]), mm(rows[b][name])
            if x is None or y is None:
                continue
            spread = statistics.mean([x[2] - x[1], y[2] - y[1]])
            overlap = not (x[1] > y[2] or y[1] > x[2])
            d = x[0] - y[0]
            r[name] = dict(diff=d, overlap=overlap, typical_range=spread, real=(not overlap) and abs(d) > 2 * spread)
        out[f"{a} - {b}"] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abl", required=True)
    ap.add_argument("--l0-root", default=f"{W}/abl1")
    ap.add_argument("--pass", dest="pass1", type=int, choices=[1])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--no-hit-split", action="store_true")
    a = ap.parse_args()
    assert bool(a.pass1) != a.final, "give exactly one of --pass 1 / --final"
    abl, ctx = a.abl, Ctx(a.abl, a.l0_root)
    os.environ["QLFM_PAPER_TRUTH"] = f"{abl}/paper/truth.npz"          # never the MicroBooNE $W/paper/truth.npz
    assert os.path.realpath(os.environ["QLFM_PAPER_TRUTH"]) != os.path.realpath(f"{W}/paper/truth.npz")
    s2 = [x.strip() for x in open(f"{abl}/seed2_arms")] if os.path.exists(f"{abl}/seed2_arms") else []
    s2 = [x for x in s2 if x]
    if a.final and not s2 and rd(f"{abl}/decision_seed2.json"):
        s2 = rd(f"{abl}/decision_seed2.json")["arms"]
    use = {"L0", "L1", "L2"} | ({"L0p1"} | {i for i, d, *_ in ARMDEFS if d in s2} if a.final or os.path.exists(f"{abl}/pre/abl1_nostem_ps1") else set())
    arms = [x for x in ARMDEFS if x[0] in use]
    if a.pass1:     # first pass: show L0p1 / second-seed arms only if they happen to exist
        arms = [x for x in ARMDEFS if x[0] in {"L0", "L1", "L2"} or any(os.path.exists(ctx.down(x[1], s) + "/metrics.json") for s in SEEDS)]
    required = [x for x in arms if x[0] in ({"L0", "L1", "L2"} if a.pass1 else {"L0", "L1", "L2", "L0p1"} | {i for i, d, *_ in ARMDEFS if d in s2})]
    truth_ok = os.path.exists(f"{abl}/paper/truth.npz")
    cache_dir = f"{abl}/summary_cache"

    # ---- metrics, post-hoc quantities ----
    fl_n = None
    try:
        from qlfm.data.dataset import Corpus
        corpus = Corpus(",".join(f"{W}/cache/sbnd_m/{d}" for d in ("bnb", "nuecc", "ncdr")))
        fl_n = corpus.ev_array("fl_n")
        sp = np.load(f"{W}/cache/splits_sbnd_full.npz")
    except Exception as ex:
        print("has-flash: corpus unavailable:", ex)
        sp = None
    from concurrent.futures import ThreadPoolExecutor
    from qlfm import paper_metrics    # noqa: F401  (import once, before the worker threads)
    M, P, n_runs, jobs = {}, {}, 0, []
    for aid, dname, ps, grp, label in arms:
        M[aid], P[aid] = {}, {}
        for s in SEEDS:
            m = rd(ctx.down(dname, s) + "/metrics.json")
            for name, t, k in TASKS:
                M[aid].setdefault(name, []).append(m["test"][t][k] if m and "test" in m else None)
            if m:
                n_runs += 1
                jobs.append((aid, s, ctx.down(dname, s)))
    with ThreadPoolExecutor(int(os.environ.get("ABLT_SUMMARY_WORKERS", "4"))) as ex:    # the ~3 GB hit predictions dominate the run time
        for (aid, s, _), res in zip(jobs, ex.map(lambda j: post_hoc(cache_dir, j[2], fl_n, not a.no_hit_split), jobs)):
            P[aid][s] = res
    complete = all(all(v is not None for t in M[x[0]].values() for v in t) for x in required) and truth_ok
    complete = complete and all(os.path.exists(ctx.pre(x[1]) + "/done") for x in required)

    # ---- group rows (pretraining seeds separately, pooled over both) ----
    gv = {g: {n: [v for x in arms if x[3] == g for v in M[x[0]][n]] for n, _, _ in TASKS} for g in GROUPS}
    L = ["# Light-tokenizer ablation: OpFlash vs per-PMT light tokens (SBND simulation, 1% labels, 3 fine-tune seeds)" +
         (" -- first pass" if a.pass1 else ""), "",
         "qlfm-M CL models (charge MLP stem, `--pmt-pos v2`, native widths, no Wire-Cell 3D); they differ only in the light tokenizer. "
         "Cells: mean (min-max over fine-tune seeds, n = number of runs). L0 is reused from the charge-stem round. "
         "L1/L2 use the has-flash fix (`has = (fl_t > -1e3) & (fl_pe > 0)`).", "",
         "## 1. Main table", "",
         "| | " + " | ".join(t[0] for t in TASKS) + " |", "|---|" + "---|" * len(TASKS)]
    J = {"arms": {}, "mode": "pass1" if a.pass1 else "final", "complete": bool(complete)}
    for g in GROUPS:
        ga = [x for x in arms if x[3] == g]
        if not ga:
            continue
        for x in ga:
            L.append(f"| {x[4]}, pretrain seed {x[2]} | " + " | ".join(fmt(M[x[0]][n]) for n, _, _ in TASKS) + " |")
        if len(ga) > 1:
            L.append(f"| **{g} pooled over pretraining seeds** | " + " | ".join(fmt(gv[g][n]) for n, _, _ in TASKS) + " |")
    for label, vals in REFS:
        L.append(f"| {label} | " + " | ".join(f"*{v}*" if v else "" for v in vals) + " |")
    for x in arms:
        J["arms"][x[0]] = dict(dir=x[1], pretrain_seed=x[2], test=M[x[0]])
    J["pooled"] = gv

    # ---- T2 bright-flash ----
    L += ["", "## 2. T2 bright-flash AUC (SBND truth, val-chosen cut)", ""]
    tj = rd(f"{abl}/paper/t2_cut.json")
    if tj:
        L.append(f"Cut: beam window {tj['beam_window_us']} us, bright = window PE >= {tj['cut_pe']:g} (val best {tj['val_best_unsnapped_pe']:g} PE, "
                 f"snapped to {tj['grid']}; val balanced accuracy {tj['val_balanced_acc']:.4f}).")
    else:
        L.append("`paper/t2_cut.json` missing (stage T not done): bright-flash AUC not available.")
    L += ["", "| run | bright AUC | dim AUC | all-event AUC | fraction bright |", "|---|---|---|---|---|"]
    J["t2"] = {}
    for x in arms:
        rs = [P[x[0]].get(s) for s in SEEDS]
        t2 = [r.get("t2") if r else None for r in rs]
        J["t2"][x[0]] = t2
        if any(t2):
            g = lambda k: [t[k] if t else None for t in t2]
            L.append(f"| {x[4]}, pretrain seed {x[2]} | {fmt(g('auc_bright'))} | {fmt(g('auc_dim'))} | {fmt(g('auc_all'))} | "
                     f"{f4(mm(g('frac_bright'))[0]) if mm(g('frac_bright')) else 'n/a'} |")
        else:
            err = next((r.get("t2_error") for r in rs if r and r.get("t2_error")), "no predictions")
            L.append(f"| {x[4]}, pretrain seed {x[2]} | n/a ({err}) | | | |")

    # ---- has-flash ----
    L += ["", "## 3. Has-flash events", ""]
    hf = {}
    if fl_n is not None and sp is not None:
        for k in ("train", "val", "test"):
            hf[k] = dict(n=int(len(sp[k])), no_flash=int((fl_n[sp[k]] == 0).sum()), fraction_no_flash=float((fl_n[sp[k]] == 0).mean()))
        L.append("Fraction of events with no flash (`ev_fl_n == 0`): " + ", ".join(
            f"{k} {100 * v['fraction_no_flash']:.2f}% ({v['no_flash']}/{v['n']})" for k, v in hf.items()) +
            ". The has-flash = 0 group is small (mostly BNB cosmics): read its numbers with the counts, not alone.")
    J["has_flash_fraction"] = hf
    L += ["", "| run | events flash / no flash | T1 F1 flash | T1 F1 no flash | T1 per-event median flash / no flash | T2 AUC flash | T2 AUC no flash |",
          "|---|---|---|---|---|---|---|"]
    J["has_flash"] = {}
    for x in arms:
        hs = [(P[x[0]].get(s) or {}).get("has_flash") for s in SEEDS]
        J["has_flash"][x[0]] = hs
        h0 = next((h for h in hs if h), None)
        if not h0:
            L.append(f"| {x[4]}, pretrain seed {x[2]} | n/a | | | | | |")
            continue
        t1 = [h.get("t1") if h else None for h in hs]
        g1 = lambda grp, k: [t[grp][k] if t else None for t in t1]
        med = f"{f4(mm(g1('flash', 'f1_evt_med'))[0]) if mm(g1('flash', 'f1_evt_med')) else 'n/a'} / {f4(mm(g1('noflash', 'f1_evt_med'))[0]) if mm(g1('noflash', 'f1_evt_med')) else 'n/a'}"
        L.append(f"| {x[4]}, pretrain seed {x[2]} | {h0['n_flash']} / {h0['n_noflash']} (T2 no-flash classes {h0['n_t2_noflash_class']}) | "
                 f"{fmt(g1('flash', 'f1_q'))} | {fmt(g1('noflash', 'f1_q'))} | {med} | "
                 f"{fmt([h['t2_auc_flash'] if h else None for h in hs])} | {fmt([h['t2_auc_noflash'] if h else None for h in hs])} |")
    if a.no_hit_split:
        L.append("\n(T1 split by has-flash skipped: `--no-hit-split`.)")

    # ---- pretraining validation losses, throughput, node-hours ----
    L += ["", "## 4. Pretraining validation losses (2048 val events, identical masks)", "",
          "`val_loss_c` is comparable across arms. `val_loss_l` and `val_loss_l_all` are each on their own target "
          "(17 / 123 / 3 features) and are NOT comparable; the light/charge ratio shows the effective light weight in pretraining.", "",
          "| arm | pretrain seed | step | masked charge | masked light | light from charge only | light / charge | light(all) / charge | events/s (node) | train node-h |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    jn = job_node_hours(abl)
    J["pretrain"] = {}
    for x in arms:
        v, r, nh, step = log_stats(ctx.pre(x[1]))
        g = lambda k: v.get(k) if v else None
        ratio = lambda k: (g(k) / g("val_loss_c")) if v and g(k) is not None and g("val_loss_c") else None
        L.append(f"| {x[4]} | {x[2]} | {step} | {f4(g('val_loss_c'))} | {f4(g('val_loss_l'))} | {f4(g('val_loss_l_all'))} | "
                 f"{f4(ratio('val_loss_l'))} | {f4(ratio('val_loss_l_all'))} | {'n/a' if r is None else f'{r:.1f}'} | {nh:.2f} |")
        J["pretrain"][x[0]] = dict(val=v, ev_per_s=r, train_node_h=nh, step=step, done=os.path.exists(ctx.pre(x[1]) + "/done"),
                                   light_over_charge=ratio("val_loss_l"), light_all_over_charge=ratio("val_loss_l_all"))
    L += ["", "## 5. Throughput and node-hours", "",
          "Job wall time from STATUS `ended after N min` lines (1 node per job; preempted segments are not logged; "
          "the smoke stage 0 is not included). L0 ran in the charge-stem round and is not in this ledger.", "",
          "| arm | pretrain node-h | fine-tune node-h |", "|---|---|---|"]
    tot = 0.0
    for x in arms:
        if x[0] == "L0":
            continue
        p, f = jn.get((x[1], "1"), 0.0), jn.get((x[1], "2"), 0.0)
        tot += p + f
        L.append(f"| {x[4]}, pretrain seed {x[2]} | {p:.2f} | {f:.2f} |")
    tot += jn.get(("", "T"), 0.0)
    L.append(f"| stage T (SBND light stats + truth) | {jn.get(('', 'T'), 0.0):.2f} | |")
    L += ["", f"Total over the stages above: {tot:.2f} node-h."]
    J["node_h"] = {f"{k[0]}|{k[1]}": v for k, v in jn.items()}

    # ---- significance ----
    rows = {g: gv[g] for g in GROUPS if any(any(v is not None for v in gv[g][n]) for n, _, _ in TASKS)}
    sig = significance(rows, TASKS)
    J["significance"] = sig
    L += ["", "## 6. Significance", "",
          "A difference is *real* when the min-max ranges (pooled over both pretraining seeds where they exist) do not overlap and the "
          "means differ by more than twice the typical range (mean of the two arms' ranges; about 0.004 in T1 for M CL). Differences are "
          "first minus second; for T4 and T5 lower is better.", "",
          "| difference | " + " | ".join(t[0].split(" (")[0] for t in TASKS) + " |", "|---|" + "---|" * len(TASKS)]
    for pair, r in sig.items():
        L.append(f"| {pair} | " + " | ".join((f"{r[n]['diff']:+.4f} " + ("**real**" if r[n]["real"] else "not real")) if n in r else "n/a" for n, _, _ in TASKS) + " |")
    L += ["", "Caveats: the flash token is the brightest flash in the -3 to 21 us window (often cosmic), not necessarily the beam flash; the light "
          "loss scale differs per arm; L2's partial-mask light task is partly trivial; an arm with one pretraining seed has fine-tune noise only."]

    # ---- second-seed decision (pass 1) ----
    dec = None
    if a.pass1 and all(all(v is not None for v in M[i]["T1 hit F1"]) and all(v is not None for v in M[i]["T2 AUC (all events)"]) for i in ("L1", "L2")):
        dec = decide({i: {"T1": M[i]["T1 hit F1"], "T2": M[i]["T2 AUC (all events)"]} for i in ("L1", "L2")})
        dec["seed2_mode"] = os.environ.get("SEED2", "auto")
        L += ["", "## 7. Second pretraining seed", "", RULE, "", f"Decision: **{dec['choice']}** ({dec['reason']}). Arms: {', '.join(dec['arms'])}. "
              f"SEED2={dec['seed2_mode']}."]
        for m in ("T1", "T2"):
            L.append(f"- {m}: L1 {dec[m]['L1']['mean']:.4f} ({dec[m]['L1']['min']:.4f}-{dec[m]['L1']['max']:.4f}), "
                     f"L2 {dec[m]['L2']['mean']:.4f} ({dec[m]['L2']['min']:.4f}-{dec[m]['L2']['max']:.4f}); "
                     f"{'tied' if dec[m]['tied'] else 'winner ' + dec[m]['winner']}")
        J["decision_seed2"] = dec
    L += ["", f"Required runs complete: {'yes' if complete else 'no'} ({n_runs} fine-tune runs found). Stage T truth: {'yes' if truth_ok else 'no'}.",
          "", "STATUS COMPLETE" if (complete and a.final) else ("STATUS PASS 1 COMPLETE" if complete else "STATUS INCOMPLETE")]
    stem = "summary_pass1" if a.pass1 else "summary"
    if not complete:
        stem += ".partial"   # never the names that stage_complete 3 / the chain look for
    os.makedirs(abl, exist_ok=True)
    open(f"{abl}/{stem}.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(f"{abl}/{stem}.json", "w"), indent=1, default=lambda o: None if o != o else str(o))
    print("\n".join(L))
    if not complete:   # no decision_seed2.json, no COMPLETE, whatever --allow-partial says
        if a.allow_partial:
            print(f"partial outputs only: {abl}/{stem}.{{md,json}}")
        else:
            raise SystemExit("incomplete")
        return
    if dec is not None:
        json.dump(dec, open(f"{abl}/decision_seed2.json", "w"), indent=1)
        with open(f"{abl}/STATUS", "a") as f:
            f.write(f"{time.strftime('%F_%T')} {os.environ.get('PBS_JOBID', 'login').split('.')[0]} stage3 decision seed2: {dec['choice']} "
                    f"({dec['reason']}) arms={','.join(dec['arms'])}\n")
    if a.final:
        open(f"{abl}/COMPLETE", "w").write("1\n")


if __name__ == "__main__":
    main()
