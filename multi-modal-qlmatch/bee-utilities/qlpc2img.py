#!/usr/bin/env python3
"""Bee imaging layer (<n>-img-global.json) from a Wire-Cell step-1 qlmatching file (qlpctree.tar.gz) (fm4npp-lartpc #17).

    qlpc2img.py <qlpctree.tar.gz> <outdir> [--events run:subrun:event,...] [--first-index N]

Writes <outdir>/data/<n>/<n>-img-global.json per event (n = first-index, first-index+1, ... in tar order, or only the
listed events in the listed order). Points: the tar's "3d" point cloud (every live blob's sampled points), x/y/z in cm
(tar mm x 0.1, x NOT t0-corrected, as step 1's img-global), q = mean of the U/V/W charges of the point
(ucharge_val, vcharge_val, wcharge_val), cluster_id = real_cluster_id = the blob's cluster ident (cluster_scalar.ident).
That is the numbering of qlpc2op.py's op_cluster_ids, so each flash's cluster list points at these clusters.

Compared with step 1's own img-global (mabc.zip) on the selected data events: the same points (97.5% equal to 0.01 cm
on the first event) and the same q formula, but a different cluster numbering: step 1's img-global numbers clusters
1..N and keeps clusters that the qlpctree merges per flash bundle apart (its op.json lists them per flash, e.g. [1, 4]).
"""
import argparse, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sbnd-h5maker"))
from wc_blobs import tensor_sets

MM_TO_CM = 0.1


def img_json(meta, A):
    out = {"runNo": str(meta.get("runNo")), "subRunNo": str(meta.get("subRunNo")), "eventNo": str(meta.get("eventNo")),
           "geom": "sbnd", "type": "img-global", "x": [], "y": [], "z": [], "q": [], "cluster_id": [], "real_cluster_id": []}
    live = [k for k in A if k and re.match(r"pointtrees/\d+/live$", k)]
    if not live:
        return out
    L = live[0]
    par = A[L]
    lp = lambda k: A[L + "/lpcmaps/arrays/" + k]
    N = L + "/pointclouds/namedpcs/"
    cl = np.where(lp("cluster_scalar") > 0)[0]
    bl = np.where(lp("scalar") > 0)[0]
    rank = np.full(len(par), -1, np.int64)
    rank[cl] = np.arange(len(cl))
    ids = A[N + "cluster_scalar/arrays/ident"].astype(np.int64)
    n3 = lp("3d")[bl].astype(np.int64)
    cid = np.repeat(ids[rank[par[bl]]], n3)
    P = lambda k: A[N + "3d/arrays/" + k]
    assert n3.sum() == len(P("x"))
    q = (P("ucharge_val") + P("vcharge_val") + P("wcharge_val")) / 3.0
    out.update(x=np.round(P("x") * MM_TO_CM, 3).tolist(), y=np.round(P("y") * MM_TO_CM, 3).tolist(),
               z=np.round(P("z") * MM_TO_CM, 3).tolist(), q=np.round(q, 2).tolist(),
               cluster_id=cid.tolist(), real_cluster_id=cid.tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tar"); ap.add_argument("outdir")
    ap.add_argument("--events", default="", help="run:subrun:event,... (default: every event in the tar)")
    ap.add_argument("--first-index", type=int, default=0)
    a = ap.parse_args()
    want = [tuple(int(v) for v in e.split(":")) for e in a.events.split(",") if e]
    got = {}
    for meta, A, _ in tensor_sets(a.tar):
        rse = (int(meta["runNo"]), int(meta["subRunNo"]), int(meta["eventNo"]))
        if want and rse not in want:
            continue
        got[rse] = img_json(meta, A)
        if want and len(got) == len(want):
            break
    order = want or list(got)
    lines = []
    for i, rse in enumerate(order):
        n = a.first_index + i
        assert rse in got, rse
        d = os.path.join(a.outdir, "data", str(n))
        os.makedirs(d, exist_ok=True)
        json.dump(got[rse], open(os.path.join(d, f"{n}-img-global.json"), "w"))
        lines.append("%d r%d_s%d_e%d" % ((n,) + rse))
    open(os.path.join(a.outdir, "order-img.txt"), "w").write("\n".join(lines) + "\n")
    print(f"{len(lines)} events")


if __name__ == "__main__":
    main()
