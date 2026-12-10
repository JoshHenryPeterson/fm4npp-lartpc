"""Memory-mapped dataset over converted shards + packed collate."""
import glob
import json
import os

import numpy as np
import torch

HIT_FEAT = ("plane", "wire", "time", "integral", "rms")
HIT_TRUTH = ("nu_edep", "cat", "pnd_nu")
BLOB_COLS = ("x", "y", "z", "q", "ext", "tpc")          # cache blob_<col>.npy (#16) read for the model
BLOB_LABEL_COLS = ("cluster", "nu", "trackid")            # read only with blob_labels=True (labels / analysis)
OPH = ("ch", "t", "pe")


class Shard:
    def __init__(self, d):
        self.dir = d
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.n = self.meta["n_events"]
        self._ev, self._hit, self._oph = {}, {}, {}
        self.has_tpc = os.path.exists(os.path.join(d, "hit_tpc.npy"))       # SBND (2 TPCs)
        self.has_flash = os.path.exists(os.path.join(d, "ev_fl_pmt.npy"))   # brightest in-window flash
        self.has_blobs = os.path.exists(os.path.join(d, "ev_blob_off.npy"))  # Wire-Cell 3D blobs (#16)
        self.has_txyz = os.path.exists(os.path.join(d, "hit_txyz.npy"))      # per-hit truth 3D position (#16)

    def ev(self, k):
        if k not in self._ev:
            self._ev[k] = np.load(os.path.join(self.dir, f"ev_{k}.npy"), mmap_mode="r")
        return self._ev[k]

    def hit(self, k):
        if k not in self._hit:
            self._hit[k] = np.load(os.path.join(self.dir, f"hit_{k}.npy"), mmap_mode="r")
        return self._hit[k]

    def blob(self, k):
        key = "blob_" + k
        if key not in self._hit:
            self._hit[key] = np.load(os.path.join(self.dir, f"blob_{k}.npy"), mmap_mode="r")
        return self._hit[key]

    def hb(self, k):
        key = "hb_" + k
        if key not in self._hit:
            self._hit[key] = np.load(os.path.join(self.dir, f"hb_{k}.npy"), mmap_mode="r")
        return self._hit[key]

    def trk(self, k):
        key = "trk_" + k
        if key not in self._hit:
            self._hit[key] = np.load(os.path.join(self.dir, f"trk_{k}.npy"), mmap_mode="r")
        return self._hit[key]

    def oph(self, k):
        if k not in self._oph:
            self._oph[k] = np.load(os.path.join(self.dir, f"oph_{k}.npy"), mmap_mode="r")
        return self._oph[k]


class Corpus:
    """Shards of one or more samples; global event index = (shard, local index).

    `root` may be a comma-separated list of sample directories (e.g. ".../bnb,.../nue");
    samples are concatenated in that order and `sample_id` records the origin of each event."""

    def __init__(self, root, pattern="*"):
        self.roots = root.split(",")
        self.shards, sid = [], []
        for k, r in enumerate(self.roots):
            dirs = sorted(d for d in glob.glob(os.path.join(r, pattern)) if os.path.exists(os.path.join(d, "meta.json")))
            if not dirs:
                raise FileNotFoundError(f"no converted shards under {r}/{pattern}")
            self.shards += [Shard(d) for d in dirs]
            sid += [k] * len(dirs)
        self.shard_sample = np.array(sid)
        self.sizes = np.array([s.n for s in self.shards])
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)[:-1]])
        self.n = int(self.sizes.sum())

    def locate(self, gidx):
        s = np.searchsorted(self.starts, gidx, side="right") - 1
        return s, gidx - self.starts[s]

    def ev_array(self, k):
        return np.concatenate([np.asarray(s.ev(k)) for s in self.shards])

    def sample_id(self):
        return np.repeat(self.shard_sample, self.sizes)


class EventDataset(torch.utils.data.Dataset):
    """Returns raw hits/ophits for one event (+ truth columns if `truth`)."""

    def __init__(self, corpus: Corpus, indices, truth=False, ev_keys=(), wc_labels=False, blob_labels=False, inst=None,
                 slopes=False, blobs=True):
        self.c = corpus
        self.blobs = blobs                   # False: skip the blob / hit-blob arrays even if the cache has them
        # inst (#19, instance head): per-hit instance id hit_inst (0..K-1 within the event, -1 = none), through the hit's
        # highest-charge Wire-Cell blob: "truth" = the blob's G4 track -> its neutrino interaction (nu_idx) or, for
        # cosmics, its primary ancestor (trk_ancestor, scripts/add_trk_ancestor.py); "wc" = the blob's Wire-Cell cluster
        self.inst = inst
        self.blob_cols = BLOB_COLS + (BLOB_LABEL_COLS if blob_labels else ())
        self.idx = np.asarray(indices, dtype=np.int64)
        self.truth = truth
        self.ev_keys = ev_keys
        # wc_labels (issue #10, D5): the T1 target column hit_nu_edep is replaced by the Wire-Cell nu label,
        # hit in WC's in-time main cluster & event passes WC generic nu (1.0 = nu hit), for training on real data.
        # SBND (#14): wc_labels = a hit column name, "pnd_nu" (WC nu-candidate footprint) or "pnd_nu_ct0"
        # (candidates passing the PR cosmic tagger), used as the T1 target
        self.wc_labels = wc_labels
        self.slopes = slopes      # A1 round 4: add hit_slope / hit_nnb (angle_corr.hit_slopes) for the truth nu hits

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        g = int(self.idx[i])
        s, j = self.c.locate(g)
        sh = self.c.shards[s]
        h0, hn = int(sh.ev("hit_off")[j]), int(sh.ev("hit_cnt")[j])
        o0, on = int(sh.ev("oph_off")[j]), int(sh.ev("oph_cnt")[j])
        out = {"gidx": g}
        cols = HIT_FEAT + (("tpc",) if sh.has_tpc else ()) + (HIT_TRUTH if self.truth else ())
        for k in cols:
            out["hit_" + k] = np.asarray(sh.hit(k)[h0:h0 + hn])
        if isinstance(self.wc_labels, str):
            out["hit_nu_edep"] = (np.asarray(sh.hit(self.wc_labels)[h0:h0 + hn]) > 0).astype(np.float16)
        elif self.wc_labels:
            gen = bool(sh.ev("wc_generic_nu")[j]) and bool(sh.ev("wc_in_nusel")[j])
            out["hit_nu_edep"] = (np.asarray(sh.hit("wc_main")[h0:h0 + hn]) > 0).astype(np.float16) * float(gen)
        if self.slopes:                      # local track slope of the simulated-nu hits (neighbours: all hits of the plane)
            from qlfm.angle_corr import hit_slopes
            out["hit_slope"], out["hit_nnb"] = hit_slopes(
                out["hit_wire"], out["hit_time"] / 8.0, out["hit_integral"], out["hit_rms"], out["hit_plane"],
                np.zeros(hn, np.int64), query=np.asarray(sh.hit("nu_edep")[h0:h0 + hn]) > 0)
        for k in OPH:
            out["oph_" + k] = np.asarray(sh.oph(k)[o0:o0 + on])
        for k in self.ev_keys:
            out["ev_" + k] = np.asarray(sh.ev(k)[j])
        if sh.has_flash:
            out["fl_pmt"] = np.asarray(sh.ev("fl_pmt")[j], dtype=np.float32)
            out["fl_t"] = float(sh.ev("fl_t")[j])
            out["fl_pe"] = float(sh.ev("fl_pe")[j])
        if sh.has_blobs and self.blobs:                 # #16: blobs of this event and the hit-blob pairs (event-local indices)
            b0, bn = int(sh.ev("blob_off")[j]), int(sh.ev("blob_cnt")[j])
            for k in self.blob_cols:
                out["blob_" + k] = np.asarray(sh.blob(k)[b0:b0 + bn])
            p0, pn = int(sh.ev("hb_off")[j]), int(sh.ev("hb_cnt")[j])
            out["hb_hit"] = np.asarray(sh.hb("hit")[p0:p0 + pn])
            out["hb_blob"] = np.asarray(sh.hb("blob")[p0:p0 + pn])
        if self.truth and sh.has_txyz:
            out["hit_txyz"] = np.asarray(sh.hit("txyz")[h0:h0 + hn])
        if self.inst:
            out["hit_inst"] = hit_instances(sh, j, hn, self.inst)
        return out


NU_INST = 1 << 40          # instance key of neutrino interaction k: NU_INST + k (cosmic keys are G4 track ids)


def blob_instances(sh, j, kind):
    """instance key per Wire-Cell blob of event j (int64, -1 = none)"""
    b0, bn = int(sh.ev("blob_off")[j]), int(sh.ev("blob_cnt")[j])
    if kind == "wc":
        c = np.asarray(sh.blob("cluster")[b0:b0 + bn]).astype(np.int64)
        return np.where(c >= 0, c, -1)
    assert kind == "truth", kind
    t0, tn = int(sh.ev("trk_off")[j]), int(sh.ev("trk_cnt")[j])
    bt = np.asarray(sh.blob("trackid")[b0:b0 + bn]).astype(np.int64)
    if tn == 0:
        return np.full(bn, -1, np.int64)
    tid = np.asarray(sh.trk("trackid")[t0:t0 + tn]).astype(np.int64)
    nu = np.asarray(sh.trk("nu_idx")[t0:t0 + tn]).astype(np.int64)
    anc = np.asarray(sh.trk("ancestor")[t0:t0 + tn]).astype(np.int64)
    o = np.argsort(tid, kind="stable")
    k = np.clip(np.searchsorted(tid[o], bt), 0, tn - 1)
    r = o[k]
    found = (tid[r] == bt) & (bt > 0)
    return np.where(found, np.where(nu[r] >= 0, NU_INST + nu[r], anc[r]), -1)


def hit_instances(sh, j, hn, kind):
    """per-hit instance index 0..K-1 within event j (int32, -1 = hit in no blob or blob without an instance)"""
    out = np.full(hn, -1, np.int32)
    if not sh.has_blobs or hn == 0:
        return out
    b0, bn = int(sh.ev("blob_off")[j]), int(sh.ev("blob_cnt")[j])
    p0, pn = int(sh.ev("hb_off")[j]), int(sh.ev("hb_cnt")[j])
    if bn == 0 or pn == 0:
        return out
    binst = blob_instances(sh, j, kind)
    bq = np.asarray(sh.blob("q")[b0:b0 + bn]).astype(np.float64)
    hh = np.asarray(sh.hb("hit")[p0:p0 + pn]).astype(np.int64)
    hb = np.asarray(sh.hb("blob")[p0:p0 + pn]).astype(np.int64)
    s = np.lexsort((-bq[hb], hh))                       # per hit, its highest-charge blob first
    first = np.ones(pn, bool)
    first[1:] = hh[s][1:] != hh[s][:-1]
    key = np.full(hn, -1, np.int64)
    key[hh[s][first]] = binst[hb[s][first]]
    ok = key >= 0
    if ok.any():
        out[ok] = np.unique(key[ok], return_inverse=True)[1].astype(np.int32)
    return out


def collate(items):
    """Pack variable-length events into flat tensors with event indices."""
    n = len(items)
    b = {"n_events": n, "gidx": torch.tensor([it["gidx"] for it in items])}
    nh = [len(it["hit_plane"]) for it in items]
    no = [len(it["oph_ch"]) for it in items]
    b["hit_evt"] = torch.repeat_interleave(torch.arange(n), torch.tensor(nh))
    b["oph_evt"] = torch.repeat_interleave(torch.arange(n), torch.tensor(no))
    cat = lambda k: np.concatenate([it[k] for it in items])
    b["hit_plane"] = torch.from_numpy(cat("hit_plane").astype(np.int64))
    b["hit_wire"] = torch.from_numpy(cat("hit_wire").astype(np.int64))
    b["hit_time"] = torch.from_numpy(cat("hit_time").astype(np.float32) / 8.0)
    b["hit_q"] = torch.from_numpy(cat("hit_integral").astype(np.float32))
    b["hit_rms"] = torch.from_numpy(cat("hit_rms").astype(np.float32))
    if "hit_slope" in items[0]:
        b["hit_slope"] = torch.from_numpy(cat("hit_slope").astype(np.float32))
        b["hit_nnb"] = torch.from_numpy(cat("hit_nnb").astype(np.int16))
    if "hit_tpc" in items[0]:
        b["hit_tpc"] = torch.from_numpy(cat("hit_tpc").astype(np.int64))
    b["oph_ch"] = torch.from_numpy(cat("oph_ch").astype(np.int64))
    b["oph_t"] = torch.from_numpy(cat("oph_t").astype(np.float32))
    b["oph_pe"] = torch.from_numpy(cat("oph_pe").astype(np.float32))
    if "hit_nu_edep" in items[0]:
        b["hit_nu_edep"] = torch.from_numpy(cat("hit_nu_edep").astype(np.float32))
        b["hit_cat"] = torch.from_numpy(cat("hit_cat").astype(np.int64))
        b["hit_pnd_nu"] = torch.from_numpy(cat("hit_pnd_nu").astype(np.float32))
    for k in items[0]:
        if k.startswith("ev_"):
            b[k] = torch.from_numpy(np.stack([np.asarray(it[k]) for it in items]))
    if all("fl_pmt" in it for it in items):
        b["fl_pmt"] = torch.from_numpy(np.stack([it["fl_pmt"] for it in items]))
        b["fl_t"] = torch.tensor([it["fl_t"] for it in items], dtype=torch.float32)
        b["fl_pe"] = torch.tensor([it["fl_pe"] for it in items], dtype=torch.float32)
    if all("blob_x" in it for it in items):
        nb = [len(it["blob_x"]) for it in items]
        b["blob_evt"] = torch.repeat_interleave(torch.arange(n), torch.tensor(nb))
        b["blob_xyz"] = torch.from_numpy(np.stack([cat("blob_x"), cat("blob_y"), cat("blob_z")], 1).astype(np.float32))
        b["blob_q"] = torch.from_numpy(cat("blob_q").astype(np.float32))
        b["blob_ext"] = torch.from_numpy(cat("blob_ext").astype(np.float32).reshape(-1, 4))
        b["blob_tpc"] = torch.from_numpy(cat("blob_tpc").astype(np.int64))
        for k in ("trackid", "nu"):
            if "blob_" + k in items[0]:
                b["blob_" + k] = torch.from_numpy(cat("blob_" + k).astype(np.int64))
        hoff = np.concatenate([[0], np.cumsum(nh)[:-1]])
        boff = np.concatenate([[0], np.cumsum(nb)[:-1]])
        b["hb_hit"] = torch.from_numpy(np.concatenate([it["hb_hit"].astype(np.int64) + o for it, o in zip(items, hoff)]))
        b["hb_blob"] = torch.from_numpy(np.concatenate([it["hb_blob"].astype(np.int64) + o for it, o in zip(items, boff)]))
    if all("hit_inst" in it for it in items):
        b["hit_inst"] = torch.from_numpy(cat("hit_inst").astype(np.int64))
    if all("hit_txyz" in it for it in items):
        b["hit_txyz"] = torch.from_numpy(cat("hit_txyz").astype(np.float32).reshape(-1, 3))
    return b


def to_device(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
