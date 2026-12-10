#!/usr/bin/env python
"""Wire-Cell event-level reconstruction of the chosen events, from the sbnd-h5maker 0.6 HDF5 (fm4npp-lartpc #18).

For every event of the infer.py outputs (matched by run/subrun/event) this reads wc_event_table (one row per nu
candidate) and wc_cluster_table (cluster charge), and keeps the leading candidate (largest cluster charge; it includes candidates below the
15 cm length floor of the hit label, which wc_event_table also lists), both over
all candidates (stages 1-2) and over candidates that pass the PR cosmic tagger (cosmict_flag == 0, stages 1-3):
  wc_n, wc0_n                   number of candidates
  wc_enu, wc0_enu               reco_enu of the leading candidate (MeV in the h5 -> GeV here), NaN if none
  wc_vtx, wc0_vtx               reco_vtx (cm)
  wc_numu, wc_nue, wc_fc        numu_score, nue_score, match_isFC of the leading stage 1-2 candidate

python generic-nu-sel/wc_events.py --h5 'GLOB' [--h5 'GLOB' ...] --infer OUT/sim --out OUT/sim_wc.npz
"""
import argparse
import glob
import os
from multiprocessing import Pool

import h5py
import numpy as np


def rse_key(r, s, e):
    return (np.asarray(r, np.int64) << 40) | (np.asarray(s, np.int64) << 20) | np.asarray(e, np.int64)


def offsets(f, table):
    sc = f[f"{table}/event_id.seq_cnt"][:]
    start = np.concatenate([[0], np.cumsum(sc[:, 1])[:-1]])
    return {int(e): (int(a), int(n)) for (e, n), a in zip(sc, start)}


WANT = {}


def one_file(path):
    """rows (event position, {column: value}) of the wanted events in one h5 file"""
    res = []
    with h5py.File(path, "r") as f:
        eid = f["event_table/event_id"][:]
        k = rse_key(eid[:, 0], eid[:, 1], eid[:, 2])
        hit = [(ev, WANT[int(kk)]) for ev, kk in enumerate(k) if int(kk) in WANT]
        if not hit:
            return res
        W = {c: f[f"wc_event_table/{c}"][:] for c in ("cluster_id", "cosmict_flag", "reco_enu", "reco_vtx",
                                                     "numu_score", "nue_score", "match_isFC")}
        C = {c: f[f"wc_cluster_table/{c}"][:] for c in ("cluster_id", "charge")}
        ow, oc = offsets(f, "wc_event_table"), offsets(f, "wc_cluster_table")
        for ev, i in hit:
            d = dict(found=True)
            w0, wn = ow.get(ev, (0, 0))
            if wn:
                c0, cn = oc.get(ev, (0, 0))
                qmap = dict(zip(C["cluster_id"][c0:c0 + cn, 0].tolist(), C["charge"][c0:c0 + cn, 0].tolist()))
                q = np.array([qmap.get(int(c), 0.0) for c in W["cluster_id"][w0:w0 + wn, 0]])
                ct = W["cosmict_flag"][w0:w0 + wn, 0] == 0
                j = w0 + int(np.argmax(q))
                d.update(wc_n=wn, wc0_n=int(ct.sum()), wc_enu=W["reco_enu"][j, 0] / 1000.0, wc_vtx=W["reco_vtx"][j],
                         wc_numu=W["numu_score"][j, 0], wc_nue=W["nue_score"][j, 0], wc_fc=W["match_isFC"][j, 0])
                if ct.any():
                    j0 = w0 + int(np.flatnonzero(ct)[np.argmax(q[ct])])
                    d.update(wc0_enu=W["reco_enu"][j0, 0] / 1000.0, wc0_vtx=W["reco_vtx"][j0])
            res.append((i, d))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", action="append", required=True)
    ap.add_argument("--infer", required=True, help="infer.py output dir (shard_*.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    sh = [np.load(p) for p in sorted(glob.glob(os.path.join(a.infer, "shard_*.npz")))]
    key = np.concatenate([rse_key(s["run"], s["subrun"], s["event"]) for s in sh])
    want = {int(k): i for i, k in enumerate(key)}
    n = len(key)
    out = dict(key=key, wc_n=np.zeros(n, np.int32), wc0_n=np.zeros(n, np.int32), wc_enu=np.full(n, np.nan),
               wc0_enu=np.full(n, np.nan), wc_vtx=np.full((n, 3), np.nan), wc0_vtx=np.full((n, 3), np.nan),
               wc_numu=np.full(n, np.nan), wc_nue=np.full(n, np.nan), wc_fc=np.full(n, -1, np.int8),
               found=np.zeros(n, bool))
    files = sorted(set(p for g in a.h5 for p in glob.glob(g)))
    global WANT
    WANT = want
    with Pool(a.procs) as pool:
        for rows in pool.imap_unordered(one_file, files, chunksize=4):
            for i, d in rows:
                for k, v in d.items():
                    out[k][i] = v
    np.savez(a.out, **out)
    print(f"{a.out}: {n} events, found {int(out['found'].sum())}, with a candidate {int((out['wc_n'] > 0).sum())}, "
          f"after the cosmic tagger {int((out['wc0_n'] > 0).sum())}", flush=True)


if __name__ == "__main__":
    main()
