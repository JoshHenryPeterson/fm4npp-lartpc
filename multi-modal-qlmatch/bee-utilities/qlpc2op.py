#!/usr/bin/env python3
"""Bee light file (<n>-op.json) from a Wire-Cell step-1 qlmatching file (qlpctree.tar.gz), without rerunning Wire-Cell.

    qlpc2op.py <qlpctree.tar.gz> <outdir> [--events run:subrun:event,...] [--first-index N]

Writes <outdir>/data/<n>/<n>-op.json for each event (tensor set) in the tar, n = first-index, first-index+1, ... in
tar order (or only the listed events, in the listed order), and <outdir>/order.txt ("<n> r<run>_s<subrun>_e<event>").

Source: the tar's "opflash" point cloud (one row per flash x PMT: gid, group, apa, ch, pe, time in ns) and
cluster_scalar (ident, matched_flash_gid).  Fields as in the op.json that Wire-Cell step 1 writes into mabc.zip:
  op_t (us), op_peTotal, op_pes (PE per PMT channel 0..N-1), op_flash_group, apa ('0'/'1'), op_cluster_ids,
  runNo, subRunNo, eventNo, geom.  Flashes are sorted by time.
Differences from step 1's op.json:
  - op_pes_pred is [] for every flash: the predicted PE of the light match is not stored in the tar;
  - op_cluster_ids holds the tar's step-1 cluster idents (cluster_scalar.ident with matched_flash_gid = the flash),
    not the cluster_id numbering of the step-1 Bee clustering json.
Checked against the step-1 op.json of the 67 selected data events (sbnd-wirecell-production #7): 2,170 flashes, op_t, op_peTotal,
op_pes, op_flash_group and apa agree for every flash.
Needs numpy and sbnd-h5maker/wc_blobs.py (tensor_sets), found next to this directory or via PYTHONPATH."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sbnd-h5maker"))
from wc_blobs import tensor_sets


def op_json(meta, A):
    def arr(pc, name):
        for k, v in A.items():
            if k.endswith("/live/pointclouds/namedpcs/%s/arrays/%s" % (pc, name)):
                return v
        return None
    gid, grp, apa, ch, pe, t = (arr("opflash", n) for n in ("gid", "group", "apa", "ch", "pe", "time"))
    out = {"runNo": str(meta.get("runNo")), "subRunNo": str(meta.get("subRunNo")), "eventNo": str(meta.get("eventNo")),
           "geom": "sbnd", "op_t": [], "op_peTotal": [], "op_pes": [], "op_pes_pred": [], "op_flash_group": [],
           "apa": [], "op_cluster_ids": []}
    if gid is None or len(gid) == 0:
        return out
    ident, mgid = arr("cluster_scalar", "ident"), arr("cluster_scalar", "matched_flash_gid")
    nch = int(ch.max()) + 1
    flashes = []
    for g in np.unique(gid):
        m = gid == g
        pes = np.zeros(nch)
        np.add.at(pes, ch[m].astype(int), pe[m])
        cl = sorted(int(i) for i, x in zip(ident, mgid) if x == g) if ident is not None and mgid is not None else []
        flashes.append((float(t[m][0]) / 1000.0, float(pe[m].sum()), pes, int(grp[m][0]), str(int(apa[m][0])), cl))
    for ft, tot, pes, gr, ap, cl in sorted(flashes, key=lambda f: f[0]):
        out["op_t"].append(round(ft, 5)); out["op_peTotal"].append(round(tot, 4)); out["op_pes"].append([round(float(x), 4) for x in pes])
        out["op_pes_pred"].append([]); out["op_flash_group"].append(gr); out["apa"].append(ap); out["op_cluster_ids"].append(cl)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tar"); ap.add_argument("outdir")
    ap.add_argument("--events", default="", help="run:subrun:event,... (default: every event in the tar)")
    ap.add_argument("--first-index", type=int, default=0)
    a = ap.parse_args()
    want = [tuple(int(x) for x in e.split(":")) for e in a.events.split(",") if e]
    got = {}
    for meta, A, M in tensor_sets(a.tar):
        rse = (int(meta.get("runNo")), int(meta.get("subRunNo")), int(meta.get("eventNo")))
        if want and rse not in want:
            continue
        got[rse] = op_json(meta, A)
    order = want if want else list(got)
    missing = [e for e in order if e not in got]
    if missing:
        sys.exit("qlpc2op.py: events not in %s: %s" % (a.tar, missing))
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "order.txt"), "a") as o:
        for i, rse in enumerate(order):
            n = a.first_index + i
            d = os.path.join(a.outdir, "data", str(n)); os.makedirs(d, exist_ok=True)
            json.dump(got[rse], open(os.path.join(d, "%d-op.json" % n), "w"))
            o.write("%d r%d_s%d_e%d\n" % ((n,) + rse))


if __name__ == "__main__":
    main()
