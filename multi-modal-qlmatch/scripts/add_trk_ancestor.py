#!/usr/bin/env python
"""Add trk_ancestor.npy (G4 primary ancestor of every cached track, track_table.ancestor_trackid) to a merged SBND
simulation cache that already has the 0.6 track columns (scripts/add_blobs_v06.py), in place (#19, instance head).

The cached trk_mother_trackid chain is cut wherever a mother was not saved, so cosmic secondaries cannot be walked
back to their muon; ancestor_trackid in the v06 HDF5 is that primary. Per merged shard: its meta.json "sources"
(full/<name>.h5) -> v06/<name>.h5, track_table/ancestor_trackid in event order; checked against the cache's trk_cnt and
trk_trackid. Marker trk_ancestor.done; reruns skip done shards.

Usage: add_trk_ancestor.py SAMPLE_CACHE_DIR [SAMPLE_CACHE_DIR ...] [--jobs 1] [--src-sub v06]
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import h5py
import numpy as np


def ancestors(path, n_expected):
    with h5py.File(path, "r") as f:
        n = f["event_table/event_id"].shape[0]
        sc = f["track_table/event_id.seq_cnt"][:]
        cnt = np.zeros(n, np.int64)
        cnt[sc[:, 0]] = sc[:, 1]
        anc = f["track_table/ancestor_trackid"][:].ravel().astype(np.int32)
        tid = f["track_table/trackid"][:].ravel().astype(np.int32)
    assert n == n_expected, (path, n, n_expected)
    return cnt, anc, tid


def add(job):
    d, sub = job
    done = os.path.join(d, "trk_ancestor.done")
    if os.path.exists(done):
        return d, "skip"
    meta = json.load(open(os.path.join(d, "meta.json")))
    tcnt = np.load(os.path.join(d, "ev_trk_cnt.npy")).astype(np.int64)
    ttid = np.load(os.path.join(d, "trk_trackid.npy"), mmap_mode="r")
    srcs = meta["sources"]
    # events per source from the shard's own event list (sources are concatenated in order)
    run = np.load(os.path.join(d, "ev_run.npy"))
    anc_all, t0, e0 = [], 0, 0
    for src in srcs:
        path = src.replace("/full/", f"/{sub}/")
        with h5py.File(path, "r") as f:
            n = f["event_table/event_id"].shape[0]
        cnt, anc, tid = ancestors(path, n)
        assert (cnt == tcnt[e0:e0 + n]).all(), f"{path}: tracks per event differ from the cache"
        assert (tid == ttid[t0:t0 + len(tid)]).all(), f"{path}: trackid order differs from the cache"
        anc_all.append(anc)
        e0 += n
        t0 += len(tid)
    assert e0 == len(run) == meta["n_events"], (d, e0, meta["n_events"])
    anc = np.concatenate(anc_all)
    assert len(anc) == len(ttid), (d, len(anc), len(ttid))
    np.save(os.path.join(d, "trk_ancestor.tmp.npy"), anc)
    os.replace(os.path.join(d, "trk_ancestor.tmp.npy"), os.path.join(d, "trk_ancestor.npy"))
    stats = dict(n_tracks=int(len(anc)), self_ancestor=float(np.mean(anc == np.asarray(ttid))))
    json.dump(stats, open(done, "w"))
    return d, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="+")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--src-sub", default="v06")
    ap.add_argument("--only", type=int, default=None)
    a = ap.parse_args()
    shards = sorted(d for s in a.samples for d in glob.glob(os.path.join(s, "*_p0"))
                    if os.path.exists(os.path.join(d, "meta.json")))
    if a.only:
        shards = shards[:a.only]
    jobs = [(d, a.src_sub) for d in shards]
    it = map(add, jobs) if a.jobs == 1 else Pool(a.jobs).imap_unordered(add, jobs)
    for d, st in it:
        print(os.path.basename(d), st, flush=True)


if __name__ == "__main__":
    main()
