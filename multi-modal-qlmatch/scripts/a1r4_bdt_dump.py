"""A1 round 4, Part 3: per-hit dump for the data / corrected-MC BDTs (plan sec. 3.1, 3.5). CPU only.

python scripts/a1r4_bdt_dump.py --out DIR [--samples beam_on,ext,bnb_overlay] [--max-events N] [--workers 8]

Reads $QLFM_REF_WORK/cache/ub_r1/<sample>_p0 through Corpus / EventDataset(truth=True, wc_labels=False, slopes=True) /
collate, so hit_nu_edep stays the TRUTH (is_sim_nu); the Wire-Cell label wc_nu = hit_wc_main & ev_wc_generic_nu &
ev_wc_in_nusel is read separately. For the open overlay, rms_fm3d / rms_angle are the output of eval_perturb.perturb
(w_meas3dv2 / w_angle) on the collated batches (the same code as Part 2); real-data samples are never changed
(rms_fm3d = rms_angle = rms). Writes DIR/hits_<sample>.npz and DIR/splits.npz (event -> part 0/1/2 = train/val/test,
split by (run, subrun), 50/20/30 % of the events, seed 0, within each sample)."""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlfm import eval_perturb as E  # noqa: E402
from qlfm.data.dataset import Corpus, EventDataset, collate  # noqa: E402

UB_R1 = os.path.join(os.environ.get("QLFM_REF_WORK", "/lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work"), "cache", "ub_r1")
OVERLAY = ("bnb_overlay", "nue_overlay")          # simulated nu hits: corrected; everything else is real data
EV_KEYS = ("run", "subrun", "event", "wc_generic_nu", "wc_in_nusel")
FRACS = (0.5, 0.2, 0.3)


def split_by_subrun(run, subrun, seed=0, fracs=FRACS):
    """Event -> part (0 train, 1 val, 2 test) so that no (run, subrun) is shared between parts."""
    key = run.astype(np.int64) * 1_000_000 + subrun.astype(np.int64)
    grp, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv)
    order = np.random.default_rng(seed).permutation(len(grp))
    cum = np.cumsum(cnt[order]) / cnt.sum()
    part_g = np.empty(len(grp), np.uint8)
    edges = np.cumsum(fracs)
    part_g[order] = np.minimum(np.searchsorted(edges[:-1], cum - 1e-12, side="left"), len(fracs) - 1)
    return part_g[inv]


def wc_main(corpus, gidx):
    """hit_wc_main columns of the events gidx, concatenated in the order of the collated hits."""
    out = []
    for g in gidx:
        s, j = corpus.locate(int(g))
        sh = corpus.shards[s]
        h0, hn = int(sh.ev("hit_off")[j]), int(sh.ev("hit_cnt")[j])
        out.append(np.asarray(sh.hit("wc_main")[h0:h0 + hn]))
    return np.concatenate(out) if out else np.zeros(0, np.int8)


def dump_batch(b, corpus, overlay):
    """Per-hit dict of numpy arrays for one collated batch."""
    n = b["n_events"]
    ev = b["hit_evt"]
    gen = (b["ev_wc_generic_nu"].bool() & b["ev_wc_in_nusel"].bool())            # [n_events]
    wcm = torch.from_numpy(wc_main(corpus, b["gidx"].tolist()) > 0)
    if overlay:
        rms_fm3d = E.perturb(b, "w_meas3dv2", 0.0)["hit_rms"]
        rms_angle = E.perturb(b, "w_angle", 0.0)["hit_rms"]
    else:
        rms_fm3d = rms_angle = b["hit_rms"]
    out = dict(integral=b["hit_q"], rms=b["hit_rms"], rms_fm3d=rms_fm3d, rms_angle=rms_angle,
               plane=b["hit_plane"].to(torch.uint8), wire=b["hit_wire"].to(torch.int16), tick=b["hit_time"],
               is_sim_nu=b["hit_nu_edep"] > 0, wc_nu=wcm & gen[ev], nnb=b["hit_nnb"], s=b["hit_slope"],
               gidx=b["gidx"][ev].to(torch.int32), run=b["ev_run"][ev].to(torch.int32), subrun=b["ev_subrun"][ev].to(torch.int32),
               event=b["ev_event"][ev].to(torch.int32))
    return {k: v.numpy() for k, v in out.items()}


def dump_sample(sample, out_dir, max_events, workers, bs=16):
    t0 = time.time()
    corpus = Corpus(UB_R1, f"{sample}_p0")
    n = corpus.n
    idx = np.arange(n if not max_events else min(max_events, n))
    if max_events:                           # smoke: spread over the sample so that several subruns are present
        idx = np.unique(np.linspace(0, n - 1, max_events).astype(int))
    run, subrun = corpus.ev_array("run")[idx], corpus.ev_array("subrun")[idx]
    part = split_by_subrun(run, subrun)
    overlay = sample in OVERLAY
    ds = EventDataset(corpus, idx, truth=True, wc_labels=False, ev_keys=EV_KEYS, slopes=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate, num_workers=workers)
    chunks = []
    for i, b in enumerate(loader):
        chunks.append(dump_batch(b, corpus, overlay))
        if i % 20 == 0:
            print(f"  {sample}: batch {i}/{len(loader)} ({time.time() - t0:.0f} s)", flush=True)
    d = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    pos = np.searchsorted(idx, d["gidx"])
    assert (idx[pos] == d["gidx"]).all()
    d["part"] = part[pos]
    p = os.path.join(out_dir, f"hits_{sample}.npz")
    np.savez(p + ".tmp.npz", **d)
    os.replace(p + ".tmp.npz", p)
    print(f"{sample}: {len(idx)} events, {len(d['rms'])} hits, wc_nu hits {int(d['wc_nu'].sum())}, "
          f"sim-nu hits {int(d['is_sim_nu'].sum())} -> {p} ({time.time() - t0:.0f} s)", flush=True)
    return idx, run, subrun, part


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default="beam_on,ext,bnb_overlay")
    ap.add_argument("--max-events", type=int, default=None, help="smoke test: events per sample")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="redo samples whose hits_<sample>.npz exists")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(4)
    sp_path = os.path.join(args.out, "splits.npz")

    def add_splits(d):
        old = dict(np.load(sp_path)) if os.path.exists(sp_path) else {}
        np.savez(sp_path + ".tmp.npz", **{**old, **d})
        os.replace(sp_path + ".tmp.npz", sp_path)

    for s in args.samples.split(","):
        have = os.path.exists(os.path.join(args.out, f"hits_{s}.npz"))
        if have and not args.force:
            print(f"{s}: hits file exists, skipped", flush=True)
            if not os.path.exists(sp_path) or f"{s}_part" not in np.load(sp_path).files:    # killed between the two writes
                z = np.load(os.path.join(args.out, f"hits_{s}.npz"))
                g, first = np.unique(z["gidx"], return_index=True)
                add_splits({f"{s}_gidx": g, f"{s}_run": z["run"][first], f"{s}_subrun": z["subrun"][first], f"{s}_part": z["part"][first]})
            continue
        idx, run, subrun, part = dump_sample(s, args.out, args.max_events, args.workers)
        add_splits({f"{s}_gidx": idx, f"{s}_run": run, f"{s}_subrun": subrun, f"{s}_part": part})
    print("dump done", flush=True)


if __name__ == "__main__":
    main()
