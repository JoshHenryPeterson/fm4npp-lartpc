"""Multi-task downstream training: ONE backbone, one head per task (T1-T5), trained together (single GPU).

python -m qlfm.train_multitask --mode finetune --fm RUN/fm.pt --label-frac 0.01 --out DIR

This is how a foundation model is deployed: one backbone shared by all tasks. Heads, losses, val/test subsets,
predictions and metrics are those of qlfm.train_downstream, so every task can be compared with its single-task run:
  * training events: the labelled pool; each task's loss uses only the events eligible for that task
  * T5 (light) sees charge only: a light-pretrained qlfm backbone runs a second, light-off pass for it
  * loss balancing: each task loss is divided by a running mean of itself, so all tasks start at weight ~1
  * model selection (--select): last = the final checkpoint of the cosine schedule (default; a per-task best
    would not be one backbone, and relative score changes are dominated by tasks that start near 0);
    rel = best mean over tasks of the val-score change since the first evaluation / max(|first|, 0.1)
  * test: the single-task test subset of every task (same seeds and sizes); OUT/<task>/preds_test.npz and
    OUT/<task>/metrics.json have the single-task format, OUT/metrics.json collects all tasks
"""
import argparse
import contextlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qlfm.data.dataset import Corpus, EventDataset, collate, to_device
from qlfm.data.labels import EV_KEYS, HIT_NU_EDEP_MEV, INST_DD, INST_DV, N_OUT, event_labels
from qlfm.evaluate import metrics_for
from qlfm.models.heads import AttnPool, HitHead, InstHead, LateLight, LightHead, XFusion
from qlfm.ref import build_backbone
from qlfm.train_downstream import layer_groups, light_target

TASKS = ("hit", "evt_nu", "flavor", "energy", "light")


def check_args(args):
    if args.width != "native" and args.domain != "sim":
        raise SystemExit("--width and --domain are exclusive (would perturb twice)")
    return args


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.expandvars("$QLFM_WORK/cache/bnb,$QLFM_WORK/cache/nue"))
    ap.add_argument("--splits", default=os.path.expandvars("$QLFM_WORK/cache/splits_all.npz"))
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--mode", required=True, choices=["frozen", "finetune"])
    ap.add_argument("--fm", required=True, help="pretrained checkpoint, or none (qlfm from scratch: --d/--depth/...)")
    ap.add_argument("--backbone", default="qlfm", choices=["qlfm", "fm4npp", "fm4npp_l", "panda", "panda_l", "polarmae"])
    ap.add_argument("--late-light", type=int, default=0, help="as train_downstream (2 = strong late fusion)")
    ap.add_argument("--hit-feat", default="native", choices=["native", "raw", "none"])
    ap.add_argument("--pimm-prep", default="matched", choices=["matched", "legacy"])
    ap.add_argument("--width", default="native", choices=["native", "meas", "meas3d", "const", "sbnd", "sbnd_rand"],
                    help="hit widths in training and evaluation (#9): meas = simulated nu hits rescaled to data "
                         "(qlfm.eval_perturb w_meas; meas3d = Sunny's 3D factors), const = every hit the same width "
                         "(no width information), sbnd = every SBND hit rescaled per plane to data (#14, F_SBND), "
                         "sbnd_rand = width-robust (#16): random per-event factor in training only "
                         "(eval_perturb.random_width_sbnd); validation and test see unmodified widths")
    ap.add_argument("--domain", default="sim", choices=["sim", "real", "real_noVnorm"],
                    help="input domain in training and evaluation (A1 round 3; qlfm.eval_perturb.DOMAINS): real = "
                         "w_meas3d widths + l_comb80 light. Exclusive with --width. T5 targets stay native.")
    ap.add_argument("--labels", default="truth", choices=["truth", "wc", "wc_sbnd", "wc0_sbnd"],
                    help="wc (#10, D5): train/test on Wire-Cell labels of a corpus with WC columns (real data): "
                         "T1 = hit in WC's in-time main cluster of a WC generic-nu event, T2 = WC generic nu; "
                         "events need wc_in_nusel; tasks hit, evt_nu, light only; needs --width native. "
                         "wc_sbnd / wc0_sbnd (#14): SBND real data, T1 = hit on a WC nu-candidate footprint "
                         "(wc0: candidates passing the PR cosmic tagger), T2 = event has such a hit (ev_wc_any / "
                         "ev_wc0_any)")
    ap.add_argument("--inst-src", default="auto", choices=["auto", "truth", "wc"],
                    help="T6 inst target (#19): truth = G4 interaction through the Wire-Cell blobs (simulation), wc = "
                         "Wire-Cell clusters (real data); auto = wc with --labels wc_sbnd/wc0_sbnd, else truth")
    ap.add_argument("--inst-cap", type=int, default=2048, help="T6: at most this many hits per event in the loss")
    ap.add_argument("--init", default=None,
                    help="start from a finished multi-task run (RUN_DIR/best.pt: backbone and the heads of the "
                         "tasks trained here), e.g. a simulation fine-tune before fine-tuning on real data (#14)")
    ap.add_argument("--freeze-blocks", type=int, default=-1,
                    help="finetune mode (#13): freeze the backbone embeddings (layer 0) and blocks 1..K; -1 = none")
    ap.add_argument("--lp-ft", type=int, default=0,
                    help="finetune mode (#13): train only the heads for the first N optimizer steps, then fine-tune "
                         "(LP-FT, Kumar et al. 2022)")
    ap.add_argument("--max-hits", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--label-frac", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--layer-decay", type=float, default=0.9)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--n-val", type=int, default=2000, help="val events per task")
    ap.add_argument("--n-test", type=int, default=20000, help="test events per task (single-task default)")
    ap.add_argument("--n-test-light", type=int, default=10000, help="T5 test events (round-4 T5 runs)")
    ap.add_argument("--loss-ema", type=float, default=0.99)
    ap.add_argument("--select", default="last", choices=["last", "rel"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--time-limit", type=float, default=50.0)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--state-every", type=float, default=20.0)
    # scratch-only architecture args read by build_backbone (unused for checkpoints)
    ap.add_argument("--light", type=int, default=1)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--pos-mode", default="centroid")
    # #16: new tokenizers and 3D blobs (defaults = models before #16)
    ap.add_argument("--charge-stem", default="mlp", choices=["mlp", "cnn", "hybrid"], help="cnn / hybrid: sparse-conv stems (pimm venv)")
    ap.add_argument("--pos3d", type=int, default=0, help="3D position embedding of charge tokens from blobs")
    ap.add_argument("--light-tok", default="pmt", choices=["pmt", "flash", "pmt_flash"])
    ap.add_argument("--pmt-pos", default="v1", choices=["v1", "v2"])
    ap.add_argument("--blobs", type=int, default=0, help="3D Wire-Cell blob voxel tokens")
    ap.add_argument("--blob-voxel", type=float, default=10.0)
    ap.add_argument("--max-blob-tokens", type=int, default=4096)
    ap.add_argument("--pos-freq", type=int, default=10)
    ap.add_argument("--cell-wires", type=int, default=16)
    ap.add_argument("--cell-ticks", type=int, default=64)
    return check_args(ap.parse_args(argv))


class MultiTaskModel(nn.Module):
    """Shared backbone (+ optional shared late light) and one head per task."""

    def __init__(self, backbone, tasks, mode, late_light=0, hit_feat="native"):
        super().__init__()
        self.backbone, self.tasks, self.mode, self.hit_feat = backbone, tasks, mode, hit_feat
        self.fusion = XFusion(backbone.d) if late_light == 2 else None
        d = self.fusion.d if self.fusion is not None else backbone.d
        self.light = LateLight(d) if late_light else None
        from qlfm.models.heads import RawHit
        self.raw_hit = RawHit() if ("hit" in tasks and hit_feat == "raw") else None
        hit_dim = {"native": backbone.hit_dim, "raw": 64, "none": 0}[hit_feat]
        heads = {}
        for t in tasks:
            if t == "hit":
                heads[t] = HitHead(d, hit_dim, extra_dim=d if late_light else 0)
            elif t == "light":
                heads[t] = LightHead(backbone.d)
                for k, fn in (hit_extra or {}).items():
                    a.setdefault(k, []).append(fn(b)[mh].cpu())
            elif t == "inst":
                heads[t] = InstHead(d, backbone.hit_dim if hit_feat == "native" else 0, out_dim=N_OUT["inst"])
            else:
                heads[t] = AttnPool(d, out_dim=N_OUT[t])
        self.heads = nn.ModuleDict(heads)
        # T5 must see charge only: a backbone with light in its input gets a separate light-off pass
        self.light_off_pass = "light" in tasks and bool(getattr(backbone, "light_on", False))

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "frozen":
            self.backbone.eval()
        return self

    def _bb(self, b):
        frozen_all = not any(p.requires_grad for p in self.backbone.parameters())
        with torch.no_grad() if frozen_all else contextlib.nullcontext():
            return self.backbone(b)

    def forward(self, b):
        if getattr(self, "width", "native") == "sbnd_rand":
            if self.training:                       # #16: randomised widths in training; evaluation stays nominal
                from qlfm.eval_perturb import random_width_sbnd
                b = random_width_sbnd(b)
        elif getattr(self, "width", "native") != "native":
            from qlfm.eval_perturb import perturb
            b = perturb(b, "w_" + self.width, 0.0)
        if getattr(self, "domain", "sim") != "sim":
            from qlfm.eval_perturb import DOMAINS, perturb
            b = perturb(b, DOMAINS[self.domain], 0.0)
        out = {}
        need_main = any(t != "light" for t in self.tasks)
        if need_main or not self.light_off_pass:
            o = self._bb(b)
            z, evt = o["z"], o["evt"]
            if "light" in self.tasks and not self.light_off_pass:      # charge-only backbone: before late light
                out["light"] = self.heads["light"](z, evt, b["n_events"])
        if need_main:
            if self.light is not None:
                zl, levt, lpool = self.light(b)
            if self.fusion is not None:
                z = self.fusion(z, evt, zl, b["n_events"])
            if "hit" in self.tasks:
                extra = lpool[b["hit_evt"]] if self.light is not None else None
                h_hit = self.raw_hit(b) if self.raw_hit is not None else (o["h_hit"] if self.hit_feat == "native" else None)
                out["hit"] = self.heads["hit"](h_hit, z, o["hit2tok"], extra)
            if "inst" in self.tasks:
                out["inst"] = self.heads["inst"](o["h_hit"] if self.hit_feat == "native" else None, z, o["hit2tok"])
            if self.light is not None:
                z, evt = torch.cat([z.to(zl.dtype), zl]), torch.cat([evt, levt])
            for t in self.tasks:
                if t not in ("hit", "light", "inst"):
                    out[t] = self.heads[t](z, evt, b["n_events"])
        if self.light_off_pass:
            self.backbone.light_on = False
            try:
                o2 = self._bb(b)
            finally:
                self.backbone.light_on = True
            out["light"] = self.heads["light"](o2["z"], o2["evt"], b["n_events"])
        return out


def _norm(x, eps=1e-8):
    return torch.sqrt((x * x).sum(-1) + eps)       # no NaN gradient at 0


def inst_loss(o, b, hit_ok, cap=2048):
    """Discriminative loss (De Brabandere et al. 2017) of the T6 embeddings o (n_hits, D+1; last column = has token) on
    the hits with hit_ok and an instance: pull every hit to within INST_DV of its instance mean, push the means of
    different instances of the same event at least 2 INST_DD apart, small pull of the means to 0. Each event keeps at
    most ~cap random hits. None if no event has a usable hit."""
    e, inst, he = o[:, :-1], b["hit_inst"], b["hit_evt"]
    m = hit_ok & (o[:, -1] > 0.5) & (inst >= 0)
    if int(m.sum()) < 2:
        return None
    ne = torch.zeros(b["n_events"], device=e.device).index_add_(0, he[m], torch.ones_like(he[m], dtype=torch.float32))
    keep = (cap / ne.clamp(min=1)).clamp(max=1)[he]
    m = m & (torch.rand(len(m), device=e.device) < keep)
    idx = m.nonzero().squeeze(1)
    if len(idx) < 2:
        return None
    e, he = e[idx].float(), he[idx]
    uk, k = torch.unique(he * (1 << 24) + inst[idx], return_inverse=True)
    K = len(uk)
    cnt = torch.zeros(K, device=e.device).index_add_(0, k, torch.ones_like(k, dtype=torch.float32))
    mu = torch.zeros(K, e.shape[1], device=e.device).index_add_(0, k, e) / cnt[:, None]
    pull_h = F.relu(_norm(e - mu[k]) - INST_DV) ** 2
    pull = (torch.zeros(K, device=e.device).index_add_(0, k, pull_h) / cnt).mean()
    kev = uk // (1 << 24)
    same = (kev[:, None] == kev[None, :]) & ~torch.eye(K, dtype=torch.bool, device=e.device)
    push = (F.relu(2 * INST_DD - _norm(mu[:, None, :] - mu[None, :, :])[same]) ** 2).mean() if same.any() else 0.0 * pull
    return pull + push + 0.001 * _norm(mu).mean()


def task_losses(out, b, lab, class_w, inst_cap=2048):
    """Per-task losses on the events of the batch eligible for each task (tasks without such events are skipped)."""
    g = b["gidx"]
    losses = {}
    for t, o in out.items():
        o = o.float()
        elig, y = lab[t]
        m = elig[g]
        if t == "light":
            tgt = light_target(b)
            losses[t] = F.mse_loss(o, tgt) + F.mse_loss(o[..., -1], tgt[..., -1])
        elif t == "hit":
            mh = m[b["hit_evt"]]
            if not mh.any():
                continue
            tgt = (b["hit_nu_edep"][mh] > HIT_NU_EDEP_MEV).float()
            w = b["hit_q"][mh].clamp(min=1.0).log1p()
            losses[t] = (F.binary_cross_entropy_with_logits(o[mh], tgt, reduction="none") * w).sum() / w.sum()
        elif t == "inst":
            l = inst_loss(o, b, m[b["hit_evt"]], inst_cap)
            if l is not None:
                losses[t] = l
        else:
            if not m.any():
                continue
            if t in ("evt_nu", "flavor"):
                losses[t] = F.cross_entropy(o[m], y[g][m], weight=class_w[t])
            else:
                losses[t] = F.huber_loss(o[m].squeeze(1), y[g][m].float(), delta=0.5)
    return losses


@torch.no_grad()
def predict(model, loader, dev, sets, lab_np, hit_extra=None):
    """Predictions of every task on its own subset (sets[t]: sorted gidx array) of the union loader.
    hit_extra: optional {name: fn(batch) -> per-hit tensor}, returned as extra hit columns."""
    model.eval()
    acc = {t: {"pred": [], "gidx": [], "hit_q": [], "hit_pnd": [], "hit_evt": [], "hit_tgt": [], "light_tgt": [],
               "inst": []} for t in sets}
    gen = torch.Generator(device=dev).manual_seed(0)
    for b in loader:
        b = to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b)
        g = b["gidx"]
        gn = g.cpu().numpy()
        for t in sets:
            sel = torch.from_numpy(np.isin(gn, sets[t])).to(dev)
            if not sel.any():
                continue
            o = out[t].float()
            a = acc[t]
            if t == "hit":
                mh = sel[b["hit_evt"]]
                a["pred"].append(torch.sigmoid(o[mh]).cpu())
                a["hit_q"].append(b["hit_q"][mh].cpu())
                a["hit_pnd"].append(b["hit_pnd_nu"][mh].cpu())
                a["hit_tgt"].append((b["hit_nu_edep"][mh] > HIT_NU_EDEP_MEV).cpu())
                a["hit_evt"].append(g[b["hit_evt"]][mh].cpu())
                for k, fn in (hit_extra or {}).items():
                    a.setdefault(k, []).append(fn(b)[mh].cpu())
            elif t == "inst":                     # <= ~256 random hits with an instance per event
                he = b["hit_evt"]
                mh = sel[he] & (o[:, -1] > 0.5) & (b["hit_inst"] >= 0)
                ne = torch.zeros(b["n_events"], device=dev).index_add_(0, he[mh], torch.ones_like(o[mh, 0]))
                mh &= torch.rand(len(mh), device=dev, generator=gen) < (256 / ne.clamp(min=1)).clamp(max=1)[he]
                a["pred"].append(o[mh, :-1].half().cpu())
                a["inst"].append(b["hit_inst"][mh].cpu())
                a["hit_evt"].append(g[he][mh].cpu())
            elif t == "light":
                a["pred"].append(o[sel].half().cpu())
                a["light_tgt"].append(light_target(b)[sel].half().cpu())
            else:
                a["pred"].append(o[sel].cpu())
            a["gidx"].append(g[sel].cpu())
    model.train()
    res = {}
    for t, a in acc.items():
        gidx = torch.cat(a["gidx"]).numpy()
        r = {"gidx": gidx, "pred": torch.cat(a["pred"]).numpy()}
        if t in ("hit", "light", "inst"):
            r.update({k: torch.cat(v).numpy() for k, v in a.items() if v and k not in ("pred", "gidx")})
        else:
            r["y"] = lab_np[t][1][gidx]
        res[t] = r
    return res


def main(argv=None):
    args = get_args(argv)
    tasks = [t for t in args.tasks.split(",") if t]
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    corpus = Corpus(args.corpus)
    sp = np.load(args.splits)
    ev = {k: corpus.ev_array(k) for k in EV_KEYS}
    lab_np = event_labels(ev)
    if args.labels == "wc":
        assert set(tasks) <= {"hit", "evt_nu", "light"}, "--labels wc supports hit, evt_nu, light"
        assert args.width == "native", "--labels wc: real-data hits are already data-like (use --width native)"
        wc_ok = corpus.ev_array("wc_in_nusel") == 1
        gen = (corpus.ev_array("wc_generic_nu") == 1).astype(np.int64)
        lab_np["hit"] = (wc_ok, None)
        lab_np["evt_nu"] = (wc_ok, gen)
    if args.labels in ("wc_sbnd", "wc0_sbnd"):
        assert set(tasks) <= {"hit", "evt_nu", "light", "inst"}, "--labels wc_sbnd supports hit, evt_nu, light, inst"
        assert args.width == "native", "--labels wc_sbnd: real-data hits are already data-like (use --width native)"
        anyw = corpus.ev_array("wc_any" if args.labels == "wc_sbnd" else "wc0_any").astype(np.int64)
        lab_np["hit"] = (np.ones(len(anyw), bool), None)
        lab_np["evt_nu"] = (np.ones(len(anyw), bool), anyw)
    inst_src = args.inst_src if args.inst_src != "auto" else ("wc" if args.labels in ("wc_sbnd", "wc0_sbnd") else "truth")
    lab_np["light"] = (lab_np["light"][0], None)
    lab_np["hit"] = (lab_np["hit"][0], None)
    lab = {t: (torch.from_numpy(lab_np[t][0]).to(dev),
               torch.from_numpy(lab_np[t][1]).to(dev) if lab_np[t][1] is not None else None) for t in tasks}

    pool = sp[f"lab_f{args.label_frac:g}"]
    any_elig = np.zeros(len(lab_np["light"][0]), bool)
    for t in tasks:
        any_elig |= lab_np[t][0]
    tr = pool[any_elig[pool]]
    # identical subsets to train_downstream (same seeds, per-task eligibility)
    pick = lambda idx, n, seed: np.sort(np.random.default_rng(seed).permutation(idx)[:n])
    va = {t: pick(sp["val"][lab_np[t][0][sp["val"]]], args.n_val, 11) for t in tasks}
    te = {t: pick(sp["test"][lab_np[t][0][sp["test"]]], args.n_test_light if t == "light" else args.n_test, 12)
          for t in tasks}

    np.savez(os.path.join(args.out, "event_lists.npz"), train=tr, **{f"val_{t}": v for t, v in va.items()},
             **{f"test_{t}": v for t, v in te.items()})
    backbone = build_backbone(args.backbone, args, None if args.fm == "none" else args.fm)
    model = MultiTaskModel(backbone, tasks, args.mode, args.late_light, args.hit_feat).to(dev)
    model.width, model.domain = args.width, args.domain
    if args.init:
        sd = torch.load(os.path.join(args.init, "best.pt"), map_location=dev)
        own = model.state_dict()
        use = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in use]
        assert not [k for k in missing if k.startswith("backbone.")], f"--init: backbone keys missing {missing[:5]}"
        model.load_state_dict(use, strict=False)
        print(f"init from {args.init}: {len(use)} tensors, not loaded {missing[:8]}", flush=True)
    if args.mode == "frozen":
        for n_, p in backbone.named_parameters():
            p.requires_grad_("adapter_" in n_)
        backbone.eval()
    lr = args.lr or {"finetune": 2e-4, "frozen": 1e-3}[args.mode]
    if args.mode == "finetune":
        if args.freeze_blocks >= 0:              # partial freezing: embeddings + the first K blocks stay fixed
            for n_, p in backbone.named_parameters():
                if backbone.layer_id(n_) <= args.freeze_blocks:
                    p.requires_grad_(False)
        opt = torch.optim.AdamW(layer_groups(model, lr, args.layer_decay), lr=lr)
        tunable = [p for p in backbone.parameters() if p.requires_grad]
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
        for g in opt.param_groups:
            g["lr_scale"] = 1.0
    steps = args.max_steps
    class_w = {}
    for t in tasks:
        if t in ("evt_nu", "flavor"):
            trt = tr[lab_np[t][0][tr]]
            cnt = np.bincount(lab_np[t][1][trt], minlength=3).astype(np.float64)
            class_w[t] = torch.tensor((cnt.sum() / np.maximum(cnt, 1) / 3) ** 0.5, dtype=torch.float32, device=dev)

    cfg_ = getattr(getattr(backbone, "fm", None), "cfg", None)       # blob arrays only when the model consumes them
    blobs = bool(args.blobs or args.pos3d or (cfg_ is not None and (cfg_.use_blobs or cfg_.pos3d)))
    mk = lambda idx, shuffle, bs: torch.utils.data.DataLoader(
        EventDataset(corpus, idx, truth=True, wc_labels={"wc": True, "wc_sbnd": "pnd_nu", "wc0_sbnd": "pnd_nu_ct0"}
                     .get(args.labels, False), blobs=blobs, inst=inst_src if "inst" in tasks else None),
                     batch_size=bs, shuffle=shuffle,
        collate_fn=collate,
        num_workers=args.workers, pin_memory=True, drop_last=shuffle, persistent_workers=shuffle)
    mbs = max(1, args.bs // args.accum)
    trl = mk(tr, True, max(1, min(args.bs, max(2, len(tr) // 2)) // args.accum))
    val = mk(np.unique(np.concatenate(list(va.values()))), False, mbs)
    tel = mk(np.unique(np.concatenate(list(te.values()))), False, mbs)
    info = dict(vars(args), tasks=tasks, inst_src=inst_src if "inst" in tasks else None, n_train=len(tr), n_train_task={t: int(lab_np[t][0][tr].sum()) for t in tasks},
                n_val={t: len(v) for t, v in va.items()}, n_test={t: len(v) for t, v in te.items()}, steps=steps,
                n_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(json.dumps(info), flush=True)

    best, best_step, step, logs, ref, ema = -1e9, 0, 0, [], None, {}
    ck, st = os.path.join(args.out, "best.pt"), os.path.join(args.out, "state.pt")
    keep = lambda k: args.mode != "frozen" or not k.startswith("backbone.") or "adapter_" in k
    if args.resume and os.path.exists(st):
        s = torch.load(st, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step, best, best_step, logs, ref, ema = s["step"], s["best"], s["best_step"], s["logs"], s["ref"], s["ema"]
        print(f"resumed at step {step}", flush=True)
    t_state = time.time()

    def save_state():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best, best_step=best_step,
                        logs=logs, ref=ref, ema=ema), st + ".tmp")
        os.replace(st + ".tmp", st)

    model.train()
    done = False
    while not done:
        micro = 0
        for b in trl:
            b = to_device(b, dev)
            if args.lp_ft and args.mode == "finetune":     # LP-FT: heads only for the first lp_ft steps
                for p in tunable:
                    p.requires_grad_(step >= args.lp_ft)
            if micro == 0:
                for g in opt.param_groups:
                    w = min(1.0, (step + 1) / max(1, steps // 20))
                    g["lr"] = lr * g["lr_scale"] * w * 0.5 * (1 + np.cos(np.pi * step / steps))
                opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(b)
            losses = task_losses(out, b, lab, class_w, args.inst_cap)
            for t, l in losses.items():               # running loss scale per task
                v = float(l.detach())
                ema[t] = v if t not in ema else args.loss_ema * ema[t] + (1 - args.loss_ema) * v
            loss = sum(l / max(ema[t], 1e-6) for t, l in losses.items()) / max(len(losses), 1)
            (loss / args.accum).backward()
            micro += 1
            if micro < args.accum:
                continue
            micro = 0
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % args.eval_every == 0 or step == steps:
                res = predict(model, val, dev, va, lab_np)
                m = {t: metrics_for(t, res[t]) for t in tasks}
                sc = {t: m[t]["score"] for t in tasks}
                if ref is None:
                    ref = sc
                rel = [(sc[t] - ref[t]) / max(abs(ref[t]), 0.1) for t in tasks if np.isfinite(sc[t]) and np.isfinite(ref[t])]
                sel = float(np.mean(rel)) if rel else float("nan")
                logs.append({"step": step, "sel": sel, **{f"loss_{t}": float(l.detach()) for t, l in losses.items()},
                             **{f"score_{t}": sc[t] for t in tasks}})
                print(json.dumps(logs[-1]), flush=True)
                if args.select == "last" or np.isfinite(sel) and sel > best or not os.path.exists(ck):
                    if np.isfinite(sel) or args.select == "last":
                        best, best_step = sel, step
                    torch.save({k: v for k, v in model.state_dict().items() if keep(k)}, ck)
                if args.resume and step < steps and (time.time() - t_state) / 60 > args.state_every:
                    save_state()
                    t_state = time.time()
            if step >= steps or (time.time() - t0) / 60 > args.time_limit:
                if args.resume and step < steps:
                    save_state()
                    print(f"time limit at step {step}/{steps}: state saved, exiting for resume", flush=True)
                    return
                done = True
                break
    if not os.path.exists(ck) or args.select == "last":
        torch.save({k: v for k, v in model.state_dict().items() if keep(k)}, ck)
        best_step = step
    model.load_state_dict(torch.load(ck, map_location=dev), strict=False)
    res = predict(model, tel, dev, te, lab_np)
    allm = {}
    for t in tasks:
        m = metrics_for(t, res[t])
        allm[t] = m
        d = os.path.join(args.out, t)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "preds_test.npz"), **{k: v for k, v in res[t].items() if v is not None})
        json.dump(dict(task=t, multitask=True, test=m, best_step=best_step, final_step=step, n_test=len(te[t])),
                  open(os.path.join(d, "metrics.json"), "w"), indent=1)
    out = dict(info, best_sel=best, best_step=best_step, final_step=step, truncated=step < steps, test=allm,
               minutes=(time.time() - t0) / 60, val_log=logs)
    json.dump(out, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    if os.path.exists(st):
        os.remove(st)
    print("TEST", json.dumps({t: allm[t]["score"] for t in tasks}), flush=True)


if __name__ == "__main__":
    main()
