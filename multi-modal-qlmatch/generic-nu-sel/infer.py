#!/usr/bin/env python
"""FM (and Wire-Cell) per-event selection inputs for the inclusive-nu efficiency / purity study (fm4npp-lartpc #18).

Runs a finished qlfm multi-task run (e.g. P3 R1rw) on a list of cache events and keeps, per event, the evt_nu logits and
sums over hits of three selections on the same hits:
  model : FM nu hits, sigmoid(hit head) > HIT_THR (0.5)
  wc    : Wire-Cell nu-candidate footprint, stages 1-2 (hit_pnd_nu > 0: charge-light match + TGM/STM/light-mismatch veto)
  wc0   : the same after the PR cosmic tagger, stages 1-3 (hit_pnd_nu_ct0 > 0)
Sums (per selection S):
  qc_S     collection-plane (plane 2) charge of the S hits, ADC x tick (calorimetric energy proxy)
  nc_S     collection-plane hit count of the S hits
  e_S      MC nu deposit on the S hits, MeV, all planes (hit_nu_edep; completeness = e_S / e_true)
plus qc_tot, nc_tot, qc_true (collection charge of hits with a nu deposit > 0.05 MeV) and e_true (all nu deposit on hits).
Event columns: run, subrun, event, nu_energy (GeV), nu_pdg, is_cc, nu_vtx (cm), n_nu, fl_t, fl_pe, sample, gidx.

Usage (GPU node, QLFM_DETECTOR=sbnd, pimm venv for P3):
  python generic-nu-sel/infer.py --run RUN --corpus DIRS --events IDX.npy --out OUT [--shard K/N]
  --shard K/N: this process handles events K, K+N, K+2N, ... of IDX.npy and writes OUT/shard_K_of_N.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from qlfm import geometry as G                                    # noqa: E402
from qlfm.data.dataset import Corpus, to_device                    # noqa: E402
from qlfm.data.labels import HIT_NU_EDEP_MEV                       # noqa: E402
from qlfm.eval_perturb import load_run                             # noqa: E402
from qlfm.eval_sbnd_data import DS, collate_ct0                    # noqa: E402

HIT_THR = 0.5
COLL = 2
EV_KEEP = ("run", "subrun", "event", "nu_energy", "nu_pdg", "is_cc", "nu_vtx", "n_nu", "fl_t", "fl_pe")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--events", required=True, help=".npy of corpus indices")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    k, n = (int(v) for v in a.shard.split("/"))
    path = os.path.join(a.out, f"shard_{k:03d}_of_{n:03d}.npz")
    if os.path.exists(path):
        print("exists", path)
        return
    assert G.DETECTOR == "sbnd", "set QLFM_DETECTOR=sbnd"
    t0 = time.time()
    dev = torch.device("cuda")
    _, ns, model, multitask = load_run(a.run, dev)
    assert multitask
    model.tasks, model.light_off_pass = ["hit", "evt_nu"], False
    model.width = "native"                   # no width rescaling (simulation as simulated, data as measured)
    model.eval()
    corpus = Corpus(a.corpus)
    idx = np.load(a.events)[k::n]
    m = len(idx)
    pos = np.full(corpus.n, -1, np.int64)
    pos[idx] = np.arange(m)
    dl = torch.utils.data.DataLoader(DS(corpus, idx, truth=True), batch_size=a.bs, shuffle=False,
                                     collate_fn=collate_ct0, num_workers=a.workers, pin_memory=True)
    keys = [f"{p}_{s}" for s in ("tot", "true", "model", "wc", "wc0") for p in ("qc", "nc", "e")]
    agg = {kk: np.zeros(m) for kk in keys}
    logit = np.full((m, 3), np.nan, np.float32)
    torch.manual_seed(0)
    done = 0
    for b in dl:
        b = to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b)
        g = pos[b["gidx"].cpu().numpy()]
        he, ne = b["hit_evt"], b["n_events"]
        edep = b["hit_nu_edep"].clamp(min=0)
        sel = {"tot": torch.ones_like(edep, dtype=torch.bool),
               "true": edep > HIT_NU_EDEP_MEV,
               "model": torch.sigmoid(o["hit"].float()).reshape(-1) > HIT_THR,
               "wc": b["hit_pnd_nu"] > 0,
               "wc0": b["hit_ct0"] > 0}
        coll = b["hit_plane"] == COLL
        q = b["hit_q"].clamp(min=0)
        for s, msk in sel.items():
            for p, val in (("qc", q * (msk & coll)), ("nc", (msk & coll).float()), ("e", edep * msk)):
                acc = torch.zeros(ne, device=dev, dtype=torch.float64).index_add_(0, he, val.double())
                agg[f"{p}_{s}"][g] = acc.cpu().numpy()
        logit[g] = o["evt_nu"].float().cpu().numpy()
        done += ne
        if done % 400 < ne:
            print(f"{done}/{m} events, {(time.time() - t0) / 60:.1f} min", flush=True)
    assert not np.isnan(logit).any(), "events without a prediction"
    ev = {kk: corpus.ev_array(kk)[idx] for kk in EV_KEEP}
    ev["sample"] = np.repeat([os.path.basename(os.path.dirname(sh.dir)) for sh in corpus.shards], corpus.sizes)[idx]
    os.makedirs(a.out, exist_ok=True)
    minutes = (time.time() - t0) / 60
    np.savez(path + ".tmp.npz", logit=logit, gidx=idx, **agg, **{kk: np.asarray(v) for kk, v in ev.items()})
    os.replace(path + ".tmp.npz", path)
    meta = dict(run=a.run, corpus=a.corpus, events=a.events, shard=a.shard, n_events=int(m), minutes=minutes,
                sec_per_event=minutes * 60 / max(m, 1), host=os.uname().nodename, hit_thr=HIT_THR)
    json.dump(meta, open(path.replace(".npz", ".json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
