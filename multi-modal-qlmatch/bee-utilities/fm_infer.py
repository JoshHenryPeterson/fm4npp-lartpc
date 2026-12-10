#!/usr/bin/env python
"""FM per-hit nu scores for chosen SBND events, for the BEE display (fm4npp-lartpc #17).

Runs a finished qlfm multi-task run (e.g. R1rw) on events of a qlfm cache and writes one npz per event:
  OUT/<run>_<subrun>_<event>.npz : p_hit (sigmoid of the hit head, one value per hit in the HDF5 hit_table order),
                                   p_evt (softmax P(nu-in-AV) of the event head), logodds, run, subrun, event
The cache keeps each event's hits in hit_table order (qlfm.data.convert), so p_hit[i] belongs to hit_id i.

Usage (GPU node, QLFM_DETECTOR=sbnd; P3 runs need the pimm venv for spconv):
  fm_infer.py --run RUN_DIR --corpus CACHE[,CACHE] --out DIR (--all | --keys RSE.tsv)
  RSE.tsv: lines "run subrun event" (extra columns ignored; '#' comments allowed)
"""
import argparse
import os

import numpy as np
import torch

from qlfm.data.dataset import Corpus, EventDataset, collate, to_device
from qlfm.eval_perturb import load_run


def rse_key(r, s, e):
    return (np.asarray(r, np.int64) << 40) | (np.asarray(s, np.int64) << 20) | np.asarray(e, np.int64)


def pick(corpus, keys_file):
    k = rse_key(corpus.ev_array("run"), corpus.ev_array("subrun"), corpus.ev_array("event"))
    if keys_file is None:
        return np.arange(corpus.n)
    want = []
    for line in open(keys_file):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        if not f[0].lstrip("-").isdigit():          # header line
            continue
        want.append(rse_key(int(f[0]), int(f[1]), int(f[2])))
    idx = np.flatnonzero(np.isin(k, np.array(want)))
    print(f"{len(idx)} of {len(want)} requested events found in the corpus", flush=True)
    return idx


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default=None, help="run subrun event list; default: every event of the corpus")
    ap.add_argument("--bs", type=int, default=4)
    a = ap.parse_args()
    dev = torch.device("cuda")
    _, _, model, _ = load_run(a.run, dev)
    model.width = "native"                                  # real data: widths as measured
    model.tasks = ["hit", "evt_nu"]
    model.light_off_pass = False
    model.eval()
    corpus = Corpus(a.corpus)
    idx = pick(corpus, a.keys)
    os.makedirs(a.out, exist_ok=True)
    run, sub, evn = corpus.ev_array("run"), corpus.ev_array("subrun"), corpus.ev_array("event")
    cnt = corpus.ev_array("hit_cnt")
    dl = torch.utils.data.DataLoader(EventDataset(corpus, idx, truth=True), batch_size=a.bs, shuffle=False,
                                     collate_fn=collate, num_workers=2)
    torch.manual_seed(0)
    n = 0
    for b in dl:
        b = to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b)
        he = b["hit_evt"].cpu().numpy()
        ph = torch.sigmoid(o["hit"].float()).reshape(-1).cpu().numpy()
        lg = o["evt_nu"].float()
        pe = torch.softmax(lg, -1)[:, 1].cpu().numpy()
        lo = (lg[:, 1] - torch.logaddexp(lg[:, 0], lg[:, 2])).cpu().numpy()
        for i, g in enumerate(b["gidx"].cpu().numpy()):
            p = ph[he == i].astype(np.float32)
            assert len(p) == int(cnt[g]), (g, len(p), int(cnt[g]))    # every hit of the event, in order
            np.savez(os.path.join(a.out, f"{run[g]}_{sub[g]}_{evn[g]}.npz"), p_hit=p, p_evt=np.float32(pe[i]),
                     logodds=np.float32(lo[i]), run=int(run[g]), subrun=int(sub[g]), event=int(evn[g]), model=a.run)
            n += 1
    print(f"wrote {n} events to {a.out}", flush=True)


if __name__ == "__main__":
    main()
