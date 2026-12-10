#!/usr/bin/env python
"""Merge FM layers into a Wire-Cell BEE zip (fm4npp-lartpc #17).

Copies every file of the Wire-Cell zip unchanged (numbering kept) and adds, for each event folder data/<n>/,
the fm2bee.py layers of the same run/subrun/event as data/<n>/<n>-<layer>.json (default layers: fm, fm-nu).
The run/subrun/event of folder n is read from its Wire-Cell files (runNo, subRunNo, eventNo).

Usage: bee_merge.py --wc WC.zip --fm FM2BEE_DIR --out OUT.zip [--layers fm,fm-nu] [--only-events]
  --only-events : keep only the Wire-Cell event folders that have FM layers (renumbered 0, 1, ... with an order file)
"""
import argparse
import json
import os
import re
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wc", required=True)
    ap.add_argument("--fm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="fm,fm-nu")
    ap.add_argument("--only-events", action="store_true")
    a = ap.parse_args()
    layers = a.layers.split(",")
    zin = zipfile.ZipFile(a.wc)
    pat = re.compile(r"^data/(\d+)/(\d+)-(.+)\.json$")
    files = {}
    for name in zin.namelist():
        m = pat.match(name)
        if m:
            files.setdefault(int(m.group(1)), []).append((m.group(3), name))
    rse = {}
    for n, fl in files.items():
        d = json.loads(zin.read(fl[0][1]))
        rse[n] = (int(d["runNo"]), int(d["subRunNo"]), int(d["eventNo"]))
    have = {n for n in files if os.path.isdir(os.path.join(a.fm, "%d_%d_%d" % rse[n]))}
    keep = sorted(have) if a.only_events else sorted(files)
    renum = {n: i for i, n in enumerate(keep)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    order = []
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as zout:
        for n in keep:
            k = renum[n]
            for layer, name in files[n]:
                zout.writestr(f"data/{k}/{k}-{layer}.json", zin.read(name))
            added = []
            if n in have:
                for layer in layers:
                    p = os.path.join(a.fm, "%d_%d_%d" % rse[n], layer + ".json")
                    if os.path.exists(p):
                        d = json.load(open(p))
                        assert (int(d["runNo"]), int(d["subRunNo"]), int(d["eventNo"])) == rse[n], (n, p)
                        zout.write(p, f"data/{k}/{k}-{layer}.json")
                        added.append(layer)
            order.append("%d r%d_s%d_e%d %s" % ((k,) + rse[n] + (",".join(sorted(l for l, _ in files[n]) + added),)))
    with open(os.path.splitext(a.out)[0] + "-order.txt", "w") as fo:
        fo.write("\n".join(order) + "\n")
    print(f"{a.out}: {len(keep)} events, FM layers added to {len(have & set(keep))}")


if __name__ == "__main__":
    main()
