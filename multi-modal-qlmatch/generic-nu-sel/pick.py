#!/usr/bin/env python
"""Held-out event lists for the efficiency / purity study (fm4npp-lartpc #18).

  sim : BNB CV events of the test split of splits_sbnd_full.npz (pretraining and the sim fine-tunes of the R1rw chain
        used only the train split). Corpus = cache/sbnd_m/bnb (first sample of the full corpus, so indices agree).
  off : beam-off events of the test split of splits_sbnd_data.npz (file-level split of the real-data fine-tune).
        Corpus = cache/sbnd_data_m/bnb-opendata,cache/sbnd_data_m/offbeam-intime-run1 (indices into that pair).

python generic-nu-sel/pick.py --out DIR [--n-sim N --n-off N --seed 0] [--split test]
Writes DIR/sim.npy, DIR/off.npy (sorted corpus indices) and DIR/pick.json (corpora, counts, exposure).

Exposure of the chosen simulation events (pot_sim_total in pick.json, DIR/sim_pot.npy per event): each event carries
its h5 file's POT / events (POT per file from the units' flat CAFs, prod_aurora, fm4npp-lartpc-data/pot/; POT per
event varies by 4% between files). Event -> h5 file: each cache shard lists its source files in order (meta.json);
checked against the per-subrun table (every event's run/subrun belongs to its file).
Beam-off gates of the chosen events (gates_off_total, DIR/off_gates.npy): each event carries its pair's gates / events
(rec.hdr.noffbeambnb of the merged CAF, porting_sbndbuild03, pot/offbeam-gates-per-pair.tsv); event -> pair from the
sample's lists/events.tsv.gz.
"""
import argparse
import csv
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qlfm.data.dataset import Corpus  # noqa: E402

C = os.path.join(os.environ.get("QLFM_WORK", "/lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work"), "cache")
SIM = f"{C}/sbnd_m/bnb"
FULL = f"{C}/sbnd_m/bnb,{C}/sbnd_m/nuecc,{C}/sbnd_m/ncdr"
DATA = f"{C}/sbnd_data_m/bnb-opendata,{C}/sbnd_data_m/offbeam-intime-run1"
POT = "/lus/eagle/projects/LArTPC_FM/yuhw/fm4npp-lartpc-data/pot"
OFF_EVENTS = "/lus/eagle/projects/LArTPC_FM/yuhw/fm4npp-lartpc-data/sbnd-data-offbeam-intime-run1/v06/lists/events.tsv.gz"


def off_gates_per_event(data, idx):
    """beam-off gates per chosen event (pair gates / pair events)"""
    G = {}
    for line in open(f"{POT}/offbeam-gates-per-pair.tsv"):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        G[f[0]] = (int(f[5]), int(f[6]))
    pair, cnt = {}, {}
    for line in gzip.open(OFF_EVENTS, "rt"):
        if line.startswith("#"):
            continue
        p, r, s, e = line.split()
        pair[(int(r), int(s), int(e))] = p
        cnt[p] = cnt.get(p, 0) + 1
    assert all(cnt[p] == G[p][0] for p in cnt), "events per pair differ from the CAF counts"
    run, srun, evn = (data.ev_array(k)[idx] for k in ("run", "subrun", "event"))
    ps = [pair[(int(r), int(s), int(e))] for r, s, e in zip(run, srun, evn)]
    return np.array([G[p][1] / G[p][0] for p in ps]), ps


def sim_pot_per_event(corpus):
    """POT per event of the BNB CV corpus (file POT / file events), with the event -> file map checked"""
    F = {r["h5_file"]: (int(r["caf_events"]), float(r["pot"]))
         for r in csv.DictReader(open(f"{POT}/bnb-cv-pot-per-file.tsv"), delimiter="\t")}
    sub = {}
    for r in csv.DictReader(open(f"{POT}/bnb-cv-pot-per-subrun.tsv"), delimiter="\t"):
        sub.setdefault(r["h5_file"], set()).add((int(r["run"]), int(r["subrun"])))
    run, srun = corpus.ev_array("run"), corpus.ev_array("subrun")
    pot, names, g = np.zeros(corpus.n), np.empty(corpus.n, object), 0
    for sh in corpus.shards:
        for p in sh.meta["sources"]:
            h = os.path.basename(p)
            n, q = F[h]
            assert all((int(a), int(b)) in sub[h] for a, b in zip(run[g:g + n], srun[g:g + n])), h
            pot[g:g + n], names[g:g + n] = q / n, h
            g += n
    assert g == corpus.n
    return pot, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sim", type=int, default=0, help="random subset (0 = all)")
    ap.add_argument("--n-off", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    full = Corpus(FULL)
    sid = full.sample_id()
    z = np.load(f"{C}/splits_sbnd_full.npz")[a.split]
    sim = np.sort(z[sid[z] == 0])
    simc = Corpus(SIM)
    assert simc.n == int((sid == 0).sum())
    pot, _ = sim_pot_per_event(simc)
    data = Corpus(DATA)
    sd = data.sample_id()
    zd = np.load(f"{C}/splits_sbnd_data.npz")[a.split]
    off = np.sort(zd[sd[zd] == 1])
    if a.n_sim:
        sim = np.sort(rng.choice(sim, a.n_sim, replace=False))
    if a.n_off:
        off = np.sort(rng.choice(off, a.n_off, replace=False))
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "sim.npy"), sim)
    np.save(os.path.join(a.out, "off.npy"), off)
    np.save(os.path.join(a.out, "sim_pot.npy"), pot[sim])
    gates, pairs = off_gates_per_event(data, off)
    np.save(os.path.join(a.out, "off_gates.npy"), gates)
    info = dict(split=a.split, seed=a.seed, sim_corpus=SIM, off_corpus=DATA, n_sim=int(len(sim)), n_off=int(len(off)),
                pot_sim_total=float(pot[sim].sum()), pot_source=f"{POT}/bnb-cv-pot-per-file.tsv",
                gates_off_total=float(gates.sum()), n_off_pairs=len(set(pairs)),
                gates_source=f"{POT}/offbeam-gates-per-pair.tsv")
    json.dump(info, open(os.path.join(a.out, "pick.json"), "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main()
