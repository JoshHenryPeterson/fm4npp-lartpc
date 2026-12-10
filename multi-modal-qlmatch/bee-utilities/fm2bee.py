#!/usr/bin/env python
"""FM result -> BEE 3D points, built on the Wire-Cell 3D blobs of the sbnd-h5maker 0.6 HDF5 (fm4npp-lartpc #17).

For each event:
  * blob score = FM nu probability of the blob's hits, averaged with weight hit charge x hit-blob weight
    (wc_hit_blob_table; p_hit from fm_infer.py, one value per hit in hit_table order);
  * points: npoints per blob (Wire-Cell's own sampling count, >= 1), sampled uniformly
      x   : across the blob's slice span (4 ticks per slice x drift_cm_per_tick) around center_x (or center_x_t0cor)
      y,z : inside the intersection of the blob's three wire strips (rejection sampling in a box around the centre);
            wire index from sbnd_detector.json: TPC 0 as computed, TPC 1 reversed (n_wires - 1 - index), which puts
            97-100% of blob centres inside their own wire ranges (u/v/w_wire_index_min/max, half-open);
  * output, one directory per event OUT/<run>_<subrun>_<event>/ :
      fm.json      every point; cluster_id = 1 (FM nu, blob score >= THR) or 0 (cosmic); q = blob charge / npoints
      fm-nu.json   only the FM-nu points
    Both carry the per-point fm_score and wc_cluster_id, and the event-level FM score in their header.
      wc12.json    Wire-Cell stages 1-2 (the ν-candidate hit label R1/R1rw were fine-tuned on: wc_hit_table.wc_nu_index
                   >= 0) and
      wc13.json    stages 1-3 (the same, candidates passing the PR cosmic tagger, wc_event_table.cosmict_flag == 0):
                   the same blob points, a blob kept if >= 0.5 of its hit charge (x hit-blob weight) carries the label,
                   i.e. built exactly like the FM layer; cluster_id = Wire-Cell cluster id (#19)
    --layer NAME renames the FM files (NAME.json, NAME-nu.json), so several models can share one event folder.
The JSON keys follow the BEE point format (runNo, subRunNo, eventNo, geom, type, x, y, z, q, cluster_id).

Usage: fm2bee.py --h5 FILE.h5 [--h5 ...] --fm FM_DIR --out OUT [--keys RSE.tsv] [--x raw|t0cor] [--thr 0.5]
                 [--layer fm] [--wc-layers 1]
"""
import argparse
import json
import os

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DET = os.path.join(HERE, "..", "sbnd-h5maker", "sbnd_detector.json")


class Wires:
    def __init__(self, path=DET):
        d = json.load(open(path))
        self.wp = {(w["tpc"], w["plane"]): w for w in d["wire_planes"]}
        self.cm_per_tick = d["drift_cm_per_tick"]

    def index(self, y, z, tpc, plane):
        """continuous wire index (wire centres at integers), LArSoft numbering as hit_table.local_wire"""
        w = self.wp[(tpc, plane)]
        c = ((y - w["wire0_yz"][0]) * w["pitch_dir_yz"][0] + (z - w["wire0_yz"][1]) * w["pitch_dir_yz"][1]) / w["pitch"]
        return c if tpc == 0 else w["n_wires"] - 1 - c


def read_event(f, ev):
    """all rows of the needed tables for event number ev (row order of event_table)"""
    def rows(table, cols):
        sc = f[f"{table}/event_id.seq_cnt"][:]
        start = np.concatenate([[0], np.cumsum(sc[:, 1])[:-1]])
        k = np.flatnonzero(sc[:, 0] == ev)
        if not len(k):
            return {c: np.zeros(0) for c in cols}
        a, n = start[k[0]], sc[k[0], 1]
        return {c: f[f"{table}/{c}"][a:a + n, 0] for c in cols}
    B = rows("wc_blob_table", ["blob_id", "center_x", "center_x_t0cor", "center_y", "center_z", "charge", "cluster_id",
                               "npoints", "slice_index_min", "slice_index_max", "tpc", "u_wire_index_min",
                               "u_wire_index_max", "v_wire_index_min", "v_wire_index_max", "w_wire_index_min",
                               "w_wire_index_max"])
    HB = rows("wc_hit_blob_table", ["hit_id", "blob_id", "weight"])
    H = rows("hit_table", ["hit_id", "integral"])
    W = rows("wc_hit_table", ["hit_id", "wc_nu_index"])
    C = rows("wc_event_table", ["nu_index", "cosmict_flag"])
    assert (W["hit_id"] == H["hit_id"]).all(), "wc_hit_table not in hit_table order"
    good = set(C["nu_index"][C["cosmict_flag"] == 0].astype(int).tolist())
    H["wc12"] = (W["wc_nu_index"] >= 0).astype(np.float64)
    H["wc13"] = np.isin(W["wc_nu_index"], list(good)).astype(np.float64) * H["wc12"]
    return B, HB, H


def blob_scores(B, HB, H, p_hit):
    assert len(p_hit) == len(H["hit_id"]), (len(p_hit), len(H["hit_id"]))
    q = np.clip(H["integral"].astype(np.float64), 0, None)
    order = np.argsort(B["blob_id"])
    bpos = order[np.searchsorted(B["blob_id"][order], HB["blob_id"])]
    w = HB["weight"] * q[HB["hit_id"]]
    num = np.bincount(bpos, w * p_hit[HB["hit_id"]], len(B["blob_id"]))
    den = np.bincount(bpos, w, len(B["blob_id"]))
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0), den > 0


def sample_points(B, wires, rng, x_mode="raw", max_try=60):
    n_b = len(B["blob_id"])
    npt = np.maximum(B["npoints"].astype(int), 1)
    xs, ys, zs, owner = [], [], [], []
    cx = B["center_x_t0cor"] if x_mode == "t0cor" else B["center_x"]
    for i in range(n_b):
        t, n = int(B["tpc"][i]), int(npt[i])
        dx = (B["slice_index_max"][i] - B["slice_index_min"][i]) * wires.cm_per_tick
        lo = [B[f"{c}_wire_index_min"][i] - 0.5 for c in "uvw"]
        hi = [B[f"{c}_wire_index_max"][i] - 0.5 for c in "uvw"]
        span = max(hi[p] - lo[p] for p in range(3)) * 0.3 + 0.6          # box half-size (cm), wire pitch 0.3 cm
        acc_y, acc_z = np.zeros(0), np.zeros(0)
        for _ in range(4):
            m = max(max_try * n, 64)
            y = B["center_y"][i] + rng.uniform(-span, span, m)
            z = B["center_z"][i] + rng.uniform(-span, span, m)
            ok = np.ones(m, bool)
            for p in range(3):
                c = wires.index(y, z, t, p)
                ok &= (c >= lo[p]) & (c < hi[p])
            acc_y, acc_z = np.concatenate([acc_y, y[ok]]), np.concatenate([acc_z, z[ok]])
            if len(acc_y) >= n:
                break
        if len(acc_y) < n:                       # degenerate blob: fall back to its centre
            acc_y = np.concatenate([acc_y, np.full(n - len(acc_y), B["center_y"][i])])
            acc_z = np.concatenate([acc_z, np.full(n - len(acc_z), B["center_z"][i])])
        xs.append(cx[i] + rng.uniform(-0.5, 0.5, n) * dx)
        ys.append(acc_y[:n])
        zs.append(acc_z[:n])
        owner.append(np.full(n, i))
    if not owner:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(owner)


def bee_json(path, rse, name, x, y, z, q, cid, extra):
    d = dict(runNo=str(rse[0]), subRunNo=str(rse[1]), eventNo=str(rse[2]), geom="sbnd", type=name,
             x=np.round(x, 2).tolist(), y=np.round(y, 2).tolist(), z=np.round(z, 2).tolist(),
             q=np.round(q, 1).tolist(), cluster_id=np.asarray(cid, int).tolist(), **extra)
    with open(path, "w") as fo:
        json.dump(d, fo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", action="append", required=True)
    ap.add_argument("--fm", required=True, help="fm_infer.py output dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default=None, help="run subrun event list; default: every event with an FM file")
    ap.add_argument("--x", default="t0cor", choices=["raw", "t0cor"],
                    help="blob x: t0-corrected (default; what Wire-Cell clustering-pr-global shows) or imaging frame")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", default="fm", help="FM layer name: NAME.json and NAME-nu.json")
    ap.add_argument("--wc-layers", type=int, default=1, help="also write wc12.json and wc13.json")
    a = ap.parse_args()
    wires = Wires()
    want = None
    if a.keys:
        want = {tuple(int(v) for v in l.split()[:3]) for l in open(a.keys)
                if l.strip() and not l.startswith("#") and l.split()[0].isdigit()}
    rng = np.random.default_rng(a.seed)
    n = 0
    for path in a.h5:
        f = h5py.File(path, "r")
        eid = f["event_table/event_id"][:]
        for ev, (r, s, e) in enumerate(eid):
            rse = (int(r), int(s), int(e))
            fmf = os.path.join(a.fm, "%d_%d_%d.npz" % rse)
            if (want is not None and rse not in want) or not os.path.exists(fmf):
                continue
            fm = np.load(fmf)
            B, HB, H = read_event(f, ev)
            score, has_hits = blob_scores(B, HB, H, fm["p_hit"])
            x, y, z, own = sample_points(B, wires, rng, a.x)
            q = (B["charge"] / np.maximum(B["npoints"], 1))[own]
            nu = score[own] >= a.thr
            od = os.path.join(a.out, "%d_%d_%d" % rse)
            os.makedirs(od, exist_ok=True)
            hdr = dict(fm_model=str(fm["model"]), fm_event_score=float(fm["p_evt"]), fm_logodds=float(fm["logodds"]),
                       fm_threshold=a.thr, x_frame=a.x, source_h5=os.path.abspath(path))
            pts = dict(fm_score=np.round(score[own], 3).tolist(),
                       wc_cluster_id=B["cluster_id"][own].astype(int).tolist())
            L = a.layer
            bee_json(os.path.join(od, f"{L}.json"), rse, L, x, y, z, q, nu.astype(int), {**hdr, **pts})
            bee_json(os.path.join(od, f"{L}-nu.json"), rse, f"{L}-nu", x[nu], y[nu], z[nu], q[nu], np.ones(nu.sum(), int),
                     {**hdr, "fm_score": np.round(score[own][nu], 3).tolist(),
                      "wc_cluster_id": B["cluster_id"][own][nu].astype(int).tolist()})
            summ = dict(rse=rse, n_blobs=int(len(B["blob_id"])), n_blobs_without_hits=int((~has_hits).sum()),
                        n_points=int(len(x)), n_points_nu=int(nu.sum()), fm_event_score=float(fm["p_evt"]))
            if a.wc_layers:
                for wl, title in (("wc12", "Wire-Cell stages 1-2 (nu candidate)"),
                                  ("wc13", "Wire-Cell stages 1-3 (+ PR cosmic tagger)")):
                    ws, _ = blob_scores(B, HB, H, H[wl])
                    k = ws[own] >= 0.5
                    bee_json(os.path.join(od, f"{wl}.json"), rse, wl, x[k], y[k], z[k], q[k], B["cluster_id"][own][k],
                             dict(title=title, x_frame=a.x, source_h5=os.path.abspath(path)))
                    summ[f"n_points_{wl}"] = int(k.sum())
            json.dump(summ, open(os.path.join(od, f"{L}-summary.json"), "w"))
            n += 1
            print(rse, "blobs", len(B["blob_id"]), "points", len(x), "nu points", int(nu.sum()),
                  "p_evt %.2f" % float(fm["p_evt"]), flush=True)
    print(f"wrote {n} events to {a.out}")


if __name__ == "__main__":
    main()
