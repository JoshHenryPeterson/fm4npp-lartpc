"""Split objects (#19): does the model call part of one object nu and the rest cosmic? Hit-level nu tagging of a finished
multi-task model, scored per instance, with and without instance smoothing. No retraining.

python -m qlfm.eval_inst --run RUN --corpus DIRS --events IDX.npy --out OUT_ROOT/<tag>/<chunk>   (QLFM_DETECTOR=sbnd)
python -m qlfm.eval_inst report OUT_ROOT

Instances that are scored (per event; a hit belongs to the instance of its highest-charge Wire-Cell blob,
qlfm.data.dataset.hit_instances):
  wc     Wire-Cell clusters (simulation and data)
  truth  G4 interactions: the neutrino interaction, or one cosmic primary with its secondaries (simulation only)

Hit decisions (nu if the value > 0.5), each kept as per-instance and per-event charge sums:
  raw     the model's hit probability p
  emb     p averaged (charge-weighted) over the model's own instances: greedy clustering of its T6 embeddings
          (seed = highest-charge free hit, members = free hits within INST_DD of the seed, then of the members' mean);
          only for models with an inst head
  wcvote  p averaged over Wire-Cell clusters (reference: what a perfect "same object, same label" rule on Wire-Cell's
          clustering would do)

Report, per sample (sim / beam-on / off-beam) and variant:
  split_frac   share of instances with >= MIN_HITS hits and some model-nu charge whose model-nu charge fraction is
               in [0.1, 0.9] (one object, two labels)
  mixed_q      sum over those instances of min(nu charge, other charge) / their total charge
  sim:  T1 charge-weighted efficiency / purity / F1 vs truth on T1-eligible events
  data: share of Wire-Cell nu charge the model tags (beam-on events with a WC candidate), share of model nu charge inside
        the WC footprint, and the model's nu share of all charge (off-beam: should be ~0)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

from qlfm import geometry as G
from qlfm.data.dataset import Corpus, EventDataset, collate, to_device
from qlfm.data.labels import EV_KEYS, HIT_NU_EDEP_MEV, INST_DD, event_labels
from qlfm.eval_perturb import load_run

MIN_HITS = 30
VARIANTS = ("raw", "emb", "wcvote")


class DS(EventDataset):
    """hit_inst = Wire-Cell clusters (always) and hit_tinst = truth instances (simulation, if the cache has
    trk_ancestor)"""

    def __getitem__(self, i):
        from qlfm.data.dataset import hit_instances
        out = super().__getitem__(i)
        s, j = self.c.locate(out["gidx"])
        sh = self.c.shards[s]
        hn = len(out["hit_plane"])
        out["hit_inst"] = hit_instances(sh, j, hn, "wc")
        sim = not bool(sh.ev("is_data")[j]) and os.path.exists(os.path.join(sh.dir, "trk_ancestor.npy"))
        out["hit_tinst"] = hit_instances(sh, j, hn, "truth") if sim else np.full(hn, -1, np.int32)
        return out


def coll(items):
    b = collate(items)
    b["hit_inst"] = torch.from_numpy(np.concatenate([it["hit_inst"] for it in items]).astype(np.int64))
    b["hit_tinst"] = torch.from_numpy(np.concatenate([it["hit_tinst"] for it in items]).astype(np.int64))
    return b


def cluster_emb(e, q, r=INST_DD, max_k=400):
    """greedy clustering of one event's embeddings e (n, D) -> labels (n,), -1 = left over after max_k clusters"""
    n = len(e)
    lab = torch.full((n,), -1, dtype=torch.long, device=e.device)
    free = torch.ones(n, dtype=torch.bool, device=e.device)
    for k in range(max_k):
        if not free.any():
            break
        i = int(torch.where(free, q, torch.full_like(q, -1.0)).argmax())
        mem = free & ((e - e[i]).norm(dim=1) < r)
        mem[i] = True
        c = e[mem].mean(0)
        mem2 = free & ((e - c).norm(dim=1) < r)
        mem = mem2 if mem2.any() else mem
        lab[mem] = k
        free &= ~mem
    return lab


def smooth(p, q, key):
    """charge-weighted mean of p over hits with the same key (key < 0: hit keeps p)"""
    ok = key >= 0
    if not ok.any():
        return p.clone()
    u, inv = torch.unique(key[ok], return_inverse=True)
    w = q[ok].clamp(min=1e-3)
    num = torch.zeros(len(u), device=p.device, dtype=torch.float64).index_add_(0, inv, (w * p[ok]).double())
    den = torch.zeros(len(u), device=p.device, dtype=torch.float64).index_add_(0, inv, w.double())
    out = p.clone()
    out[ok] = (num / den)[inv].float()
    return out


@torch.no_grad()
def predict(run, corpus_dirs, out, events=None, pattern="*", max_events=None, bs=8, workers=6):
    t0 = time.time()
    dev = torch.device("cuda")
    a, ns, model, multitask = load_run(run, dev)
    assert multitask and G.DETECTOR == "sbnd"
    has_inst = "inst" in a["tasks"]
    model.tasks = ["hit", "evt_nu"] + (["inst"] if has_inst else [])
    model.light_off_pass, model.width = False, "native"
    corpus = Corpus(corpus_dirs, pattern)
    idx = np.load(events) if events else np.arange(corpus.n if max_events is None else min(corpus.n, max_events))
    if max_events is not None:
        idx = idx[:max_events]
    loader = torch.utils.data.DataLoader(DS(corpus, idx, truth=True, wc_labels="pnd_nu"), batch_size=bs,
                                         shuffle=False, collate_fn=coll, num_workers=workers, pin_memory=True)
    variants = [v for v in VARIANTS if v != "emb" or has_inst]
    E = {k: [] for k in ["gidx"] + [f"q_{w}" for w in ("tot", "true", "wc")]
         + [f"q_{v}_{w}" for v in variants for w in ("nu", "nu_true", "nu_wc")]}
    I = {k: [] for k in ["gidx", "set", "n", "q", "q_true", "q_wc"] + [f"q_{v}" for v in variants]}
    model.eval()
    for b in loader:
        b = to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b)
        p = torch.sigmoid(o["hit"].float()).reshape(-1)
        q = b["hit_q"].clamp(min=0)
        he, ne, gi = b["hit_evt"], b["n_events"], b["gidx"]
        wkey = torch.where(b["hit_inst"] >= 0, he * (1 << 24) + b["hit_inst"], torch.full_like(he, -1))
        P = {"raw": p, "wcvote": smooth(p, q, wkey)}
        if has_inst:
            emb, ok = o["inst"].float()[:, :-1], o["inst"][:, -1] > 0.5
            key = torch.full_like(he, -1)
            for ev in range(ne):
                m = (he == ev) & ok
                if m.sum() > 1:
                    lab = cluster_emb(emb[m], q[m])
                    key[m] = torch.where(lab >= 0, ev * (1 << 24) + lab, torch.full_like(lab, -1))
            P["emb"] = smooth(p, q, key)
        t = b["hit_nu_edep"] > HIT_NU_EDEP_MEV
        w = b["hit_pnd_nu"] > 0
        add = lambda val: torch.zeros(ne, device=dev, dtype=torch.float64).index_add_(0, he, val.double()).cpu().numpy()
        E["gidx"].append(gi.cpu().numpy())
        E["q_tot"].append(add(q)); E["q_true"].append(add(q * t)); E["q_wc"].append(add(q * w))
        for v in variants:
            s = P[v] > 0.5
            E[f"q_{v}_nu"].append(add(q * s)); E[f"q_{v}_nu_true"].append(add(q * (s & t)))
            E[f"q_{v}_nu_wc"].append(add(q * (s & w)))
        for name, inst in (("wc", b["hit_inst"]), ("truth", b["hit_tinst"])):
            ok = inst >= 0
            if not ok.any():
                continue
            u, inv = torch.unique(he[ok] * (1 << 24) + inst[ok], return_inverse=True)
            sm = lambda val: torch.zeros(len(u), device=dev, dtype=torch.float64).index_add_(0, inv, val[ok].double()).cpu().numpy()
            I["gidx"].append(gi[u // (1 << 24)].cpu().numpy()); I["set"].append(np.full(len(u), name))
            I["n"].append(sm(torch.ones_like(q))); I["q"].append(sm(q)); I["q_true"].append(sm(q * t))
            I["q_wc"].append(sm(q * w))
            for v in variants:
                I[f"q_{v}"].append(sm(q * (P[v] > 0.5)))
    E = {k: np.concatenate(v) for k, v in E.items()}
    I = {k: np.concatenate(v) if v else np.zeros(0) for k, v in I.items()}
    lab = event_labels({k: corpus.ev_array(k) for k in EV_KEYS})
    E["elig_hit"] = lab["hit"][0][E["gidx"]]
    E["is_data"] = corpus.ev_array("is_data")[E["gidx"]]
    E["sample"] = np.repeat([os.path.basename(os.path.dirname(sh.dir)) for sh in corpus.shards], corpus.sizes)[E["gidx"]]
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "events.npz"), **E)
    np.savez(os.path.join(out, "instances.npz"), **I)
    meta = dict(run=run, corpus=corpus_dirs, events=events, n_events=int(len(E["gidx"])), variants=variants,
                minutes=(time.time() - t0) / 60)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)


# ---------------- report ----------------
def _cat(files):
    d = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([x[k] for x in d]) for k in d[0]} if d else {}


def report_one(out):
    E = _cat(sorted(glob.glob(os.path.join(out, "*", "events.npz"))))
    I = _cat(sorted(glob.glob(os.path.join(out, "*", "instances.npz"))))
    if not E:
        return None
    variants = [v for v in VARIANTS if f"q_{v}_nu" in E]
    res = {}
    samp = np.where(E["is_data"] == 0, "sim", np.where(np.char.find(E["sample"].astype(str), "offbeam") >= 0, "offbeam", "beamon"))
    ev_samp = dict(zip(E["gidx"].tolist(), samp.tolist()))
    isamp = np.array([ev_samp[g] for g in I["gidx"].tolist()]) if len(I.get("gidx", [])) else np.zeros(0, str)
    for s in ("sim", "beamon", "offbeam"):
        m = samp == s
        if not m.any():
            continue
        r = {"n_events": int(m.sum())}
        for v in variants:
            x = {}
            nu, tot = E[f"q_{v}_nu"][m], E["q_tot"][m]
            x["nu_share_of_all_charge"] = float(nu.sum() / max(tot.sum(), 1e-9))
            if s == "sim":
                e = m & E["elig_hit"]
                tp = E[f"q_{v}_nu_true"][e].sum()
                eff, pur = tp / max(E["q_true"][e].sum(), 1e-9), tp / max(E[f"q_{v}_nu"][e].sum(), 1e-9)
                x.update(t1_eff=float(eff), t1_pur=float(pur), t1_f1=float(2 * eff * pur / max(eff + pur, 1e-9)))
            if s == "beamon":
                e = m & (E["q_wc"] > 0)
                x.update(wc_in_model=float(E[f"q_{v}_nu_wc"][e].sum() / max(E["q_wc"][e].sum(), 1e-9)),
                         model_in_wc=float(E[f"q_{v}_nu_wc"][e].sum() / max(E[f"q_{v}_nu"][e].sum(), 1e-9)))
            for name in ("wc", "truth"):
                k = (isamp == s) & (I["set"] == name) & (I["n"] >= MIN_HITS) if len(isamp) else np.zeros(0, bool)
                if not k.any():
                    continue
                qn, qq = I[f"q_{v}"][k], I["q"][k]
                touched = qn > 0
                f = qn[touched] / np.maximum(qq[touched], 1e-9)
                split = (f >= 0.1) & (f <= 0.9)
                x[f"{name}_n_inst"] = int(k.sum())
                x[f"{name}_n_touched"] = int(touched.sum())
                x[f"{name}_split_frac"] = float(split.mean()) if touched.any() else float("nan")
                x[f"{name}_split_per_1k_events"] = float(1000 * split.sum() / m.sum())
                x[f"{name}_mixed_q"] = float(np.minimum(qn, qq - qn)[touched].sum() / max(qq[touched].sum(), 1e-9))
            r[v] = x
        res[s] = r
    return res


def report(root):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d):
            continue
        r = report_one(d)
        if r is None:
            continue
        json.dump(r, open(os.path.join(d, "report.json"), "w"), indent=1)
        rows.append(dict(tag=os.path.basename(d), **r))
    with open(os.path.join(root, "report_all.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for r in rows:
        print(r["tag"])
        for s in ("sim", "beamon", "offbeam"):
            if s not in r:
                continue
            for v in VARIANTS:
                if v not in r[s]:
                    continue
                x = r[s][v]
                extra = (f"T1 F1 {x['t1_f1']:.3f} (eff {x['t1_eff']:.3f}, pur {x['t1_pur']:.3f})" if s == "sim" else
                         f"WC-in-model {x['wc_in_model']:.3f}, model-in-WC {x['model_in_wc']:.3f}" if s == "beamon" else
                         f"nu share of all charge {100 * x['nu_share_of_all_charge']:.3f}%")
                sp = "  ".join(f"{n}: split {x[f'{n}_split_frac']:.3f} ({x[f'{n}_split_per_1k_events']:.0f}/1k ev), mixed q {x[f'{n}_mixed_q']:.3f}"
                               for n in ("wc", "truth") if f"{n}_split_frac" in x)
                print(f"  {s:8s} {v:7s} {extra} | {sp}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "report":
        return report(argv[1])
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--events", default=None)
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--time-limit", type=float, default=None, help="accepted for run_queue.sh; unused")
    a = ap.parse_args(argv)
    predict(a.run, a.corpus, a.out, a.events, a.pattern, a.max_events, a.bs, a.workers)
    json.dump({"done": True}, open(os.path.join(a.out, "metrics.json"), "w"))     # run_queue.sh completion marker


if __name__ == "__main__":
    main()
