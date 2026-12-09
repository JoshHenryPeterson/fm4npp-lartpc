"""Architecture ablation round 1 summary (plan section 8): W/abl1/summary.md and summary.json; COMPLETE if everything exists.
python scripts/abl1_summary.py --abl W/abl1 [--allow-partial]"""
import argparse
import json
import os
import re
import statistics

ARMS = [("abl1_nostem", "A: no stem"), ("abl1_hwstem", "B: Haiwang's stem (leak fixed)"), ("abl1_hybrid", "C: hybrid stem")]
SEEDS = (0, 1, 2)
TASKS = [("T1 hit F1", "hit", "f1_q"), ("T2 AUC", "evt_nu", "auc"), ("T3 macro-F1", "flavor", "macro_f1"),
         ("T4 energy resolution (lower is better)", "energy", "resolution"), ("T5 light MSE (lower is better)", "light", "mse")]
REFS = [("*reference: SBND-pre M CL (v1 PMT positions, no stem)*", ["0.920-0.922", "0.994-0.997", "0.766-0.772", "0.218-0.219", "0.623-0.624"]),
        ("*reference: P3 (all 3D components)*", ["0.964-0.966", "0.997-0.998", "0.796-0.801", "0.200-0.203", "0.567-0.576"]),
        ("*reference: Wire-Cell*", ["0.931", "", "", "", ""])]


def rd(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def fmt(v, mean=True):
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{statistics.mean(v):.4f} ({min(v):.4f}-{max(v):.4f}, n={len(v)})"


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


def run_accum(abl, arm, s):
    """--accum of a fine-tune run: the first JSON line of its run.log carries vars(args)."""
    try:
        for ln in open(f"{abl}/down/{arm}_finetune_s{s}/run.log"):
            if ln.startswith("{") and '"accum"' in ln:
                return json.loads(ln).get("accum")
    except Exception:
        pass
    return None


def deviations(abl):
    ac = {arm: [run_accum(abl, arm, s) for s in SEEDS] for arm, _ in ARMS}
    f = lambda v: ", ".join("n/a" if x is None else str(x) for x in v)
    return ["## Deviations and issues", "",
            "- **Hybrid fine-tunes ran out of GPU memory** on the 40 GB A100 at batch size 32 (first attempt 2026-12-05, all 3 seeds, "
            "`torch.OutOfMemoryError` within seconds; fine-tuning encodes all tokens, pretraining only the visible 40%). The chain stalled "
            "after 4 empty retries (the run queue skipped the seeds after 2 failures each) until 2026-12-07.",
            "- **Fix:** hybrid fine-tunes use `--accum 2` (two micro-batches of 16, effective batch 32, same learning rate and steps) plus "
            "`PYTORCH_ALLOC_CONF=expandable_segments:True`. nostem and hwstem ran at batch size 32 without accumulation. "
            "Accum recorded in the runs' run.log (seeds 0,1,2): " + "; ".join(f"{l.split(':')[0]}: {f(ac[a])}" for a, l in ARMS) + ".",
            "- **Consequence:** the per-hit loss is averaged within each micro-batch of 16 before the two are combined (and the running loss "
            "scale EMA is updated per micro-batch), a slight difference in loss weighting vs the other arms. Hybrid fine-tune memory is the "
            "binding constraint.",
            "- Earlier issues: stage-0 GATE_FAIL from a CPU-only test of the spconv zero-init check (fixed in commit 1981887); the hybrid "
            "pretrain was preempted about 4 times and resumed from its checkpoints.",
            "- The fine-tune command adds `--corpus W/cache/sbnd_m/{bnb,nuecc,ncdr}` (the plan's command omitted it; the train_multitask "
            "default is the MicroBooNE cache).", ""]


def job_node_hours(abl):
    """Sum of 'ended after N min (1 node)' / 'segment ended after N min' STATUS lines per arm and stage (job wall time)."""
    out = {}
    try:
        for ln in open(f"{abl}/STATUS"):
            m = re.match(r"\S+ \S+ stage(\d) (abl1_\w+) (?:segment )?ended after (\d+) min", ln)
            if m:
                k = (m.group(2), int(m.group(1)))
                out[k] = out.get(k, 0.0) + int(m.group(3)) / 60.0
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abl", required=True)
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    abl = a.abl
    L = ["# Architecture ablation round 1: CNN charge stem (SBND simulation, 1% labels, 3 seeds)", "",
         "Fine-tuned qlfm-M CL models (charge + light pretraining, `--pmt-pos v2`, no Wire-Cell 3D information). "
         "Cells: mean (min-max over seeds, n = number of seeds).", "",
         "| | " + " | ".join(t[0] for t in TASKS) + " |", "|---|" + "---|" * len(TASKS)]
    J, n_ft, n_done = {"arms": {}}, 0, 0
    for arm, label in ARMS:
        cells, per = [], {}
        for name, t, k in TASKS:
            vals = []
            for s in SEEDS:
                m = rd(f"{abl}/down/{arm}_finetune_s{s}/metrics.json")
                vals.append(m["test"][t][k] if m and "test" in m else None)
            n_ft += sum(v is not None for v in vals)
            cells.append(fmt(vals))
            per[name] = vals
        L.append(f"| {label} | " + " | ".join(cells) + " |")
        J["arms"][arm] = {"test": per}
    for label, vals in REFS:
        L.append(f"| {label} | " + " | ".join(f"*{v}*" if v else "" for v in vals) + " |")
    L += ["", "## Final pretraining validation losses (2048 val events, identical masks)", "",
          "| arm | step | masked charge | masked light | light from charge only | events/s (node) | train node-h | job node-h (pretrain / fine-tune) |",
          "|---|---|---|---|---|---|---|---|"]
    jn = job_node_hours(abl)
    for arm, label in ARMS:
        v, r, nh, step = log_stats(f"{abl}/pre/{arm}")
        n_done += os.path.exists(f"{abl}/pre/{arm}/done")
        f = lambda x: "n/a" if x is None else f"{x:.4f}"
        ft_h = sum((rd(f"{abl}/down/{arm}_finetune_s{s}/metrics.json") or {}).get("minutes", 0) for s in SEEDS) / 60 / 4
        L.append(f"| {label} | {step} | {f(v and v.get('val_loss_c'))} | {f(v and v.get('val_loss_l'))} | "
                 f"{f(v and v.get('val_loss_l_all'))} | {'n/a' if r is None else f'{r:.1f}'} | {nh:.2f} | "
                 f"{jn.get((arm, 1), 0):.2f} / {jn.get((arm, 2), 0):.2f} (runs' GPU time / 4: {ft_h:.2f}) |")
        J["arms"][arm]["pretrain"] = dict(val=v, ev_per_s=r, train_node_h=nh, step=step,
                                         job_node_h_pretrain=jn.get((arm, 1)), job_node_h_finetune=jn.get((arm, 2)))
    tot = sum(v for v in jn.values()) + jn.get(("", 0), 0)
    L += ["", f"Job wall time summed over stage-1 and stage-2 jobs (1 node each): {tot:.2f} node-h "
              "(preempted segments are not logged; the smoke stage is not included).", "",
          "The masked-charge losses of B and C are comparable with A (no arm leaks) but NOT with P3's 0.241 "
          "(stem leak and blob leak in P3).", "",
          f"Pretrains done: {n_done}/3. Fine-tune runs done: {n_ft // len(TASKS)}/9."]
    complete = n_done == 3 and n_ft == 9 * len(TASKS)
    L += [""] + deviations(abl)
    L += ["", "STATUS COMPLETE" if complete else "STATUS INCOMPLETE"]
    open(f"{abl}/summary.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(f"{abl}/summary.json", "w"), indent=1)
    print("\n".join(L))
    if complete:
        open(f"{abl}/COMPLETE", "w").write("1\n")
    elif not a.allow_partial:
        raise SystemExit("incomplete")


if __name__ == "__main__":
    main()
