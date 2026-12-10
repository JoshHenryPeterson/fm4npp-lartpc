#!/usr/bin/env python
"""Collect chosen events from per-pair Wire-Cell Bee zips into one BEE zip, with the light (fm4npp-lartpc #17).

Each pair folder SRC/<sample>/<pair>/ holds mabc-pr.zip (step-2 Bee layers of all the pair's events),
mabc-pr-order.tsv (Bee index -> run/subrun/event) and <pair>.qlpctree.tar.gz (step 1). For every requested event, in
the order given, this copies the event's step-2 layers into data/<k>/<k>-<layer>.json (k = 0, 1, ...) and adds
data/<k>/<k>-op.json made from the tar by qlpc2op.py (flashes; op_pes_pred is empty there) and data/<k>/<k>-img-global.json
by qlpc2img.py (step-1 imaging points, cluster_id = the op_cluster_ids numbering). Writes OUT.zip and
OUT-order.txt ("<k> r<run>_s<subrun>_e<event> <sample>/<pair> <label>").

Usage: wc_collect.py --src SRC --events EVENTS.tsv --out OUT.zip [--match GLOB]
  EVENTS.tsv: events.tsv of #17 (columns sample, group, run, subrun, event, pair_id, ...); --match keeps rows whose
  group matches (fnmatch), e.g. 'r1rw_display/on_rand_*'.
"""
import argparse
import csv
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--match", default="r1rw_display/*")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.events), delimiter="\t") if fnmatch.fnmatch(r["group"], a.match)]
    pat = re.compile(r"^data/(\d+)/(\d+)-(.+)\.json$")
    order = []
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as zout, tempfile.TemporaryDirectory() as tmp:
        for k, r in enumerate(rows):
            rse = (int(r["run"]), int(r["subrun"]), int(r["event"]))
            pdir = os.path.join(a.src, r["sample"], r["pair_id"])
            idx = None
            for line in open(os.path.join(pdir, "mabc-pr-order.tsv")):
                if line.startswith("#"):
                    continue
                i, ev = line.split()
                if tuple(int(v) for v in ev.split("/")) == rse:
                    idx = int(i)
            assert idx is not None, (rse, pdir)
            zin = zipfile.ZipFile(os.path.join(pdir, "mabc-pr.zip"))
            layers = []
            for name in zin.namelist():
                m = pat.match(name)
                if m and int(m.group(1)) == idx:
                    raw = zin.read(name)
                    d = json.loads(raw)
                    if isinstance(d, dict) and "runNo" in d:          # some layers (e.g. lists) carry no header
                        assert (int(d["runNo"]), int(d["subRunNo"]), int(d["eventNo"])) == rse, (name, rse)
                    zout.writestr(f"data/{k}/{k}-{m.group(3)}.json", raw)
                    layers.append(m.group(3))
            od = os.path.join(tmp, str(k))
            tar = os.path.join(pdir, r["pair_id"] + ".qlpctree.tar.gz")
            subprocess.run([sys.executable, os.path.join(HERE, "qlpc2op.py"), tar, od, "--events", "%d:%d:%d" % rse,
                            "--first-index", str(k)], check=True, stdout=subprocess.DEVNULL)
            op = os.path.join(od, "data", str(k), f"{k}-op.json")
            d = json.load(open(op))
            assert (int(d["runNo"]), int(d["subRunNo"]), int(d["eventNo"])) == rse, (op, rse)
            zout.write(op, f"data/{k}/{k}-op.json")
            layers.append("op")
            # step-1 imaging points with the qlpctree cluster idents (= op_cluster_ids numbering of qlpc2op.py)
            subprocess.run([sys.executable, os.path.join(HERE, "qlpc2img.py"), tar, od, "--events", "%d:%d:%d" % rse,
                            "--first-index", str(k)], check=True, stdout=subprocess.DEVNULL)
            img = os.path.join(od, "data", str(k), f"{k}-img-global.json")
            di = json.load(open(img))
            assert (int(di["runNo"]), int(di["subRunNo"]), int(di["eventNo"])) == rse, (img, rse)
            zout.write(img, f"data/{k}/{k}-img-global.json")
            layers.append("img-global")
            order.append("%d r%d_s%d_e%d %s/%s %s %s" % ((k,) + rse + (r["sample"], r["pair_id"], r["group"],
                                                                     ",".join(sorted(layers)))))
            print(order[-1].split()[:4], len(d["op_t"]), "flashes", flush=True)
    with open(os.path.splitext(a.out)[0] + "-order.txt", "w") as fo:
        fo.write("\n".join(order) + "\n")
    print(f"{a.out}: {len(order)} events")


if __name__ == "__main__":
    main()
