"""A1 round-4 unit checks: pytest tests/test_a1r4.py  or  python tests/test_a1r4.py  (from the repo root, qlfm env; CPU only).
Tests that need the open-data cache (ub_r1) are skipped if it is missing."""
import contextlib
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from qlfm import angle_corr as A  # noqa: E402
from qlfm import eval_perturb as E  # noqa: E402

UB_R1 = os.path.join(os.environ.get("QLFM_REF_WORK", "/lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work"), "cache", "ub_r1")


def ticks(d):
    return torch.tensor(d, dtype=torch.float32) + E.ANODE_TICK


# ---------------- Part 1 ----------------
def test_meas3dv2_table():
    dc = ticks(E.D_C)
    for p in (0, 1, 2):
        f = E.width_factor(torch.full((6,), p), dc, "meas3dv2")
        assert torch.allclose(f, torch.tensor(E.F_MEAS_3D_V2[p]), atol=1e-6, rtol=0), p
    assert E.F_MEAS_3D_V2[2][5] > E.F_MEAS_3D_V2[2][4]                      # Y end is not monotonic
    mid = E.width_factor(torch.tensor([2]), ticks([(E.D_C[4] + E.D_C[5]) / 2]), "meas3dv2")   # interpolation across it
    assert abs(float(mid) - (0.906 + 0.907) / 2) < 1e-6
    # end values held beyond the table, and below it
    assert abs(float(E.width_factor(torch.tensor([2]), ticks([9000.0]), "meas3dv2")) - 0.907) < 1e-6
    assert abs(float(E.width_factor(torch.tensor([0]), ticks([0.0]), "meas3dv2")) - 1.0) < 1e-6
    # plane subsets
    pl = torch.arange(3).repeat_interleave(2)
    f = E.width_factor(pl, ticks([E.D_C[5]] * 6), "meas3dv2@2")
    assert torch.equal(f[:4], torch.ones(4)) and abs(float(f[5]) - 0.907) < 1e-6
    f = E.width_factor(pl, ticks([E.D_C[5]] * 6), "meas3dv2@0,1")
    assert torch.equal(f[4:], torch.ones(2)) and abs(float(f[0]) - 0.885) < 1e-6


def test_old_tables_unchanged():
    assert E.F_MEAS_3D[2] == [1.000, 0.967, 0.941, 0.926, 0.915, 0.903]
    assert E.F_MEAS_3D[0] == [1.000, 0.960, 0.922, 0.907, 0.892, 0.880]
    assert E.F_MEAS_3D[1] == [1.000, 0.980, 0.954, 0.938, 0.942, 0.941]
    assert E.TABLES["meas3d"] is E.F_MEAS_3D and E.TABLES["meas3dv2"] is E.F_MEAS_3D_V2
    assert E.SLOW_DIM == [0.83, 0.65, 0.61, 0.64] and E.SLOW_BRIGHT == [0.82, 0.63, 0.48, 0.45]
    assert E.VARIANTS["w_meas3d"] == ("meas3d", 0.0, ()) and E.VARIANTS["l_comb80"][2] == ("scale80", "slow", "tail")
    assert E.VARIANTS["d_real"][0] == "meas3d" and E.DOMAINS["real"] == "d_real"


def test_slow_v2_factors():
    dt = torch.tensor([0.0, 0.4, 0.5, 1.0, 1.5, 2.0, 2.99, 3.0, 7.0, 8.0, 12.0])
    for bright, v in ((False, E.SLOW_DIM_V2), (True, E.SLOW_BRIGHT_V2)):
        pb = torch.full_like(dt, 700.0 if bright else 100.0)
        f = E.light_factor_dt(dt, pb, ("slow_v2",))
        exp = [1, 1, v[0], v[1], v[2], v[3], v[3], 1, 1, 1, 1]
        assert torch.allclose(f, torch.tensor(exp, dtype=torch.float32)), (bright, f)
    assert E.SLOW_DIM_V2 == [0.95, 0.61, 0.59, 0.64] and E.SLOW_BRIGHT_V2 == [0.99, 0.56, 0.42, 0.46]
    # tail unchanged: 0.37 at dt >= 8 us, bright only; combination multiplies
    assert E.TAIL_F == 0.37 and E.TAIL_DT == 8.0
    dt2, pb2 = torch.tensor([1.25, 9.0, 9.0]), torch.tensor([700.0, 700.0, 100.0])
    f = E.light_factor_dt(dt2, pb2, ("scale80", "slow_v2", "tail"))
    assert torch.allclose(f, torch.tensor([0.8 * 0.56, 0.37, 1.0]))
    f_old = E.light_factor_dt(dt2, pb2, ("slow",))
    assert abs(float(f_old[0]) - 0.63) < 1e-6


def test_variant_bookkeeping():
    for v in E.ROUND4_VARIANTS:
        assert v in E.VARIANTS and v not in E.WIDTH_VARIANTS and v not in E.LIGHT_VARIANTS, v
    assert "w_meas3d" in E.WIDTH_VARIANTS and "l_slow" in E.LIGHT_VARIANTS       # round-1/2 meaning of `all` kept
    assert E.VARIANTS["w_meas3dv2_Y"][0] == "meas3dv2@2" and E.VARIANTS["l_comb80_v2"][2] == ("scale80", "slow_v2", "tail")
    assert E.needs_slopes(["nominal", "w_angle_Y"]) and not E.needs_slopes(["nominal", "w_meas3dv2", "l_slow_v2"])
    assert "t_slow_v2" in E.T5_TARGETS and "t_comb80_v2" in E.T5_TARGETS


# ---------------- Part 2: slopes ----------------
def line(n, dw, dd, w0=100.0, t0=1000.0):
    """n hits along a line, spacing dw cm in wire direction and dd cm in drift (returns wire, tick arrays)."""
    i = np.arange(n)
    return w0 + i * dw / A.WIRE_CM, t0 + i * dd / A.TICK_CM


def cols(w, t, plane=0, evt=0, q=10.0, rms=4.0):
    n = len(w)
    return dict(wire=np.asarray(w, float), tick=np.asarray(t, float), q=np.full(n, q) if np.isscalar(q) else np.asarray(q, float),
                rms=np.full(n, rms) if np.isscalar(rms) else np.asarray(rms, float),
                plane=np.full(n, plane) if np.isscalar(plane) else np.asarray(plane),
                evt=np.full(n, evt) if np.isscalar(evt) else np.asarray(evt))


def both(c, query=None):
    s1, n1 = A.hit_slopes(c["wire"], c["tick"], c["q"], c["rms"], c["plane"], c["evt"], query)
    s2, n2 = A.hit_slopes_ref(c["wire"], c["tick"], c["q"], c["rms"], c["plane"], c["evt"], query)
    assert np.array_equal(n1, n2), (n1, n2)
    assert np.allclose(s1, s2, atol=1e-4, rtol=0, equal_nan=True), (s1, s2)
    return s1, n1


def test_slope_geometry():
    w, t = line(21, 0.3, 0.0)                              # along the wire: s capped
    s, n = both(cols(w, t))
    assert (s == 50).all() and (n >= 5).all()
    w, t = line(41, 0.0, 0.0549 * 1.0)                      # along the drift: s ~ 0, k = 4
    s, n = both(cols(w, t))
    assert (s < 1e-6).all()
    k = 1 / np.maximum(np.abs(s), 0.5) ** 2
    assert np.allclose(k, 4)
    w, t = line(21, 0.1, 0.1)                               # 45 degrees in cm: s = 1, k = 1
    s, n = both(cols(w, t))
    assert np.allclose(s, 1.0, atol=1e-6)
    w, t = line(21, 0.1, 0.2)                               # slope 0.5
    s, n = both(cols(w, t))
    assert np.allclose(s, 0.5, atol=1e-6)


def test_slope_few_neighbours_and_radius():
    s, n = both(cols([100, 101, 300], [1000, 1010, 4000]))      # isolated hits
    assert np.isnan(s).all() and list(n) == [2, 2, 1]
    # 4 neighbours incl. itself -> NaN; 5 -> finite
    w, t = line(4, 0.3, 0.0)
    s, n = both(cols(w, t))
    assert np.isnan(s).all() and (n == 4).all()
    w, t = line(5, 0.3, 0.0)
    s, n = both(cols(w, t))
    assert (n == 5).all() and np.isfinite(s).all()
    # radius: neighbour at 1.49 cm in, at 1.51 cm out (hit 0 at the origin, four hits near it, one probe)
    base_w, base_t = [100.0, 100.0, 101.0, 101.0, 99.0], [1000.0, 1001.0, 1000.0, 1001.0, 1000.0]
    for dist, inside in ((1.49, True), (1.51, False)):
        w = base_w + [100.0]
        t = base_t + [1000.0 + dist / A.TICK_CM]
        s, n = A.hit_slopes(*(np.array(a, float) for a in (w, t, [10] * 6, [4] * 6)), np.zeros(6, int), np.zeros(6, int))
        assert (n[0] == 6) == inside, (dist, n[0])
        both(cols(w, t))


def test_slope_invalid_and_separation():
    w, t = line(8, 0.1, 0.0)
    c = cols(w, t)
    c["rms"][1] = np.nan; c["q"][2] = 0.0; c["q"][3] = 1e6; c["q"][4] = -3.0       # 4 invalid hits
    s, n = both(c)
    assert list(n[[0, 5, 6, 7]]) == [4] * 4 and np.isnan(s[[0, 5, 6, 7]]).all()          # only 4 valid points
    assert list(n[1:5]) == [4] * 4                                                       # invalid hit: not its own neighbour
    c = cols(w, t, plane=np.array([0, 1] * 4), evt=np.array([0, 0, 0, 0, 1, 1, 1, 1]))    # split by plane and event
    s, n = both(c)
    assert (n <= 2).all() and np.isnan(s).all()
    w, t = line(20, 0.1, 0.0)
    s, n = both(cols(w, t, plane=np.arange(20) % 2))                                     # interleaved planes: each has 10
    assert (s == 50).all()
    s, n = both(cols(w, t), query=np.arange(20) < 3)                                     # query mask
    assert np.isfinite(s[:3]).all() and np.isnan(s[3:]).all() and (n[3:] == 0).all()


def test_slope_random_vs_ref():
    rng = np.random.default_rng(1)
    n = 600
    c = cols(rng.integers(0, 60, n) * 1.0, rng.uniform(1000, 1300, n), plane=rng.integers(0, 3, n), evt=rng.integers(0, 2, n),
             q=rng.uniform(-1, 20, n), rms=np.where(rng.uniform(size=n) < 0.05, np.nan, rng.uniform(1, 6, n)))
    both(c)


# ---------------- Part 2: correction ----------------
def hand_factor(rms, plane, tick, s):
    dl0, dl1, dt0, dt1 = A.DELTAS[plane]
    dk = max(tick - 830.0, 0.0) / 1000.0
    k = 1 / max(abs(s), 0.5) ** 2 if math.isfinite(s) else 0.0
    ex = dl0 + dl1 * dk + k * (dt0 + dt1 * dk)
    return math.sqrt(max(rms ** 2 - ex, 0.25 * rms ** 2)) / rms


def test_angle_factor_hand_values():
    assert A.DELTAS == {0: (-0.486, 0.301, -0.380, 1.230), 1: (1.024, 0.425, 0.899, 1.065), 2: (-0.286, 0.698, -0.219, 1.041)}
    for p in (0, 1, 2):
        for tick in (830.0, 830.0 + 4271.0):
            for s in (float("nan"), 50.0, 1.0, 0.0):              # k = 0, ~0, 1, 4
                for rms in (3.0, 4.0, 8.0):
                    f = float(A.angle_factor(torch.tensor([rms]), torch.tensor([p]), torch.tensor([tick]), torch.tensor([s])))
                    assert abs(f - hand_factor(rms, p, tick, s)) < 1e-5, (p, tick, s, rms, f)
    # plan item 0.4: Y at the cathode, along the drift, rms 4 ticks: 0.91
    f = float(A.angle_factor(torch.tensor([4.0]), torch.tensor([2]), torch.tensor([5101.0]), torch.tensor([float("nan")])))
    assert abs(f - 0.9116) < 1e-3 and abs(f - E.F_MEAS_3D_V2[2][5]) < 0.01
    # floor: excess > 0.75 rms^2 gives exactly 0.5 ; k = 4 at the cathode, Y
    f = float(A.angle_factor(torch.tensor([4.0]), torch.tensor([2]), torch.tensor([5101.0]), torch.tensor([0.0])))
    assert f == 0.5
    # negative excess broadens: U at the anode, k = 0: excess = -0.486 -> rms grows
    f = float(A.angle_factor(torch.tensor([4.0]), torch.tensor([0]), torch.tensor([830.0]), torch.tensor([float("nan")])))
    assert f > 1.0 and abs(f - math.sqrt(1 + 0.486 / 16)) < 1e-6
    # d < 0 is clamped to 0
    a = A.angle_factor(torch.tensor([4.0]), torch.tensor([2]), torch.tensor([100.0]), torch.tensor([1.0]))
    b = A.angle_factor(torch.tensor([4.0]), torch.tensor([2]), torch.tensor([830.0]), torch.tensor([1.0]))
    assert torch.equal(a, b)
    # mode L == k forced to 0; non-finite rms unchanged; plane subset
    s = torch.tensor([1.0, 1.0, 1.0])
    pl, tk = torch.tensor([0, 1, 2]), torch.full((3,), 3000.0)
    fl = A.angle_factor(torch.full((3,), 4.0), pl, tk, s, "L")
    fn = A.angle_factor(torch.full((3,), 4.0), pl, tk, torch.full((3,), float("nan")), "full")
    assert torch.allclose(fl, fn)
    r = A.angle_rms(torch.tensor([float("nan"), 4.0]), torch.tensor([2, 2]), torch.tensor([3000.0] * 2), torch.tensor([1.0, 1.0]))
    assert torch.isnan(r[0]) and r[1] != 4.0
    r = A.angle_rms(torch.full((3,), 4.0), pl, tk, s, "full", {2})
    assert r[0] == 4.0 and r[1] == 4.0 and r[2] != 4.0


def make_batch(nh=300, seed=0):
    rng = np.random.default_rng(seed)
    edep = (rng.uniform(0, 1, nh) * (rng.uniform(size=nh) < 0.5)).astype(np.float32)
    return dict(n_events=1, hit_evt=torch.zeros(nh, dtype=torch.long), hit_plane=torch.from_numpy(rng.integers(0, 3, nh)),
                hit_time=torch.from_numpy(rng.uniform(830, 5000, nh).astype(np.float32)),
                hit_rms=torch.from_numpy(rng.uniform(2, 6, nh).astype(np.float32)),
                hit_q=torch.from_numpy(rng.uniform(1, 50, nh).astype(np.float32)), hit_nu_edep=torch.from_numpy(edep),
                hit_slope=torch.from_numpy(np.where(rng.uniform(size=nh) < 0.3, np.nan, rng.uniform(0, 50, nh)).astype(np.float32)))


def test_perturb_angle():
    b = make_batch()
    sim = b["hit_nu_edep"] > 0
    for v in ("w_angle", "w_angle_L", "w_angle_Y", "w_angle_UV"):
        p = E.perturb(b, v, 0.0)
        assert torch.equal(p["hit_rms"][~sim], b["hit_rms"][~sim]), v                 # real hits never change
        assert (p["hit_rms"][sim] != b["hit_rms"][sim]).any(), v
        assert torch.equal(p["hit_q"], b["hit_q"])
    py, puv = E.perturb(b, "w_angle_Y", 0.0), E.perturb(b, "w_angle_UV", 0.0)
    y = b["hit_plane"] == 2
    assert torch.equal(py["hit_rms"][~y], b["hit_rms"][~y]) and torch.equal(puv["hit_rms"][y], b["hit_rms"][y])
    full = E.perturb(b, "w_angle", 0.0)["hit_rms"]
    assert torch.allclose(torch.where(y, py["hit_rms"], puv["hit_rms"]), full)
    b2 = dict(b); b2["hit_slope"] = torch.full_like(b["hit_slope"], float("nan"))
    assert torch.equal(E.perturb(b2, "w_angle", 0.0)["hit_rms"], E.perturb(b2, "w_angle_L", 0.0)["hit_rms"])
    b3 = dict(b); del b3["hit_slope"]
    with raises(KeyError):
        E.perturb(b3, "w_angle", 0.0)
    # width variants and light variants stay out of the way of the angle path
    assert "hit_slope" in E.perturb(b, "w_meas3dv2", 0.0)


@contextlib.contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"did not raise {exc.__name__}")


def test_angle_diag():
    """Perturbed._collect_angle mean factor per (plane, bin, class) equals the hand-computed factors."""
    b = make_batch(nh=3000, seed=3)
    b["hit_nnb"] = torch.where(torch.isnan(b["hit_slope"]), 2, 20).to(torch.int16)
    w = E.Perturbed(torch.nn.Identity(), 0.0)
    w._collect_angle(b)
    d = w.angle_summary()
    sim = (b["hit_nu_edep"] > 0)
    assert d["n_nu_hits"] == int(sim.sum()) and abs(d["frac_nnb_lt5"] - float(torch.isnan(b["hit_slope"][sim]).float().mean())) < 1e-6
    f = A.angle_factor(b["hit_rms"], b["hit_plane"], b["hit_time"], b["hit_slope"])
    for p in (0, 1, 2):
        m = sim & (b["hit_plane"] == p)
        assert abs(sum(d["mean_factor_all_classes"][p][i] * d["n_hits_all_classes"][p][i] for i in range(6)) - float(f[m].sum())) < 1e-3


# ---------------- production vs reference on real events ----------------
def test_slopes_real_events():
    if not os.path.isdir(os.path.join(UB_R1, "bnb_overlay_p0")):
        print("SKIP test_slopes_real_events (no ub_r1 cache)")
        return
    from qlfm.data.dataset import Corpus, EventDataset
    c = Corpus(UB_R1, "bnb_overlay_p0")
    split = np.load(os.path.join(UB_R1, "split_tag.npz"))["tag"]
    idx = np.flatnonzero(split == split.max())[:20] if len(split) == c.n else np.arange(20)
    idx = idx[:20] if len(idx) >= 20 else np.arange(20)
    ds = EventDataset(c, idx, truth=True, slopes=True)
    for i in range(0, 20, 5):                              # 4 events checked against the O(N^2) reference on a query subset
        it = ds[i]
        nu = np.flatnonzero(it["hit_nu_edep"] > 0)
        assert len(it["hit_slope"]) == len(it["hit_rms"])
        qs = np.random.default_rng(i).permutation(nu)[:25]
        qm = np.zeros(len(it["hit_rms"]), bool); qm[qs] = True
        sr, nr = A.hit_slopes_ref(it["hit_wire"], it["hit_time"] / 8.0, it["hit_integral"], it["hit_rms"], it["hit_plane"],
                                  np.zeros(len(qm), int), qm)
        assert np.array_equal(it["hit_nnb"][qs], nr[qs]), i
        assert np.allclose(it["hit_slope"][qs], sr[qs], atol=1e-4, equal_nan=True), i
        assert np.isnan(it["hit_slope"][~np.isin(np.arange(len(qm)), nu)]).all()           # only nu hits are computed


# ---------------- Part 3: dump ----------------
def test_split_by_subrun():
    import a1r4_bdt_dump as D
    rng = np.random.default_rng(0)
    run, sub = rng.integers(1, 4, 500), rng.integers(1, 30, 500)
    part = D.split_by_subrun(run, sub)
    key = run * 1000 + sub
    for k in np.unique(key):
        assert len(np.unique(part[key == k])) == 1                      # no subrun in two parts
    fr = np.bincount(part, minlength=3) / len(part)
    assert fr[0] > 0.35 and fr[2] > 0.15 and fr[1] > 0.05, fr
    assert np.array_equal(part, D.split_by_subrun(run, sub))             # deterministic


def test_dump_columns():
    if not os.path.isdir(os.path.join(UB_R1, "bnb_overlay_p0")):
        print("SKIP test_dump_columns (no ub_r1 cache)")
        return
    import a1r4_bdt_dump as D
    from qlfm.data.dataset import Corpus, EventDataset, collate
    for sample in ("bnb_overlay", "beam_on"):
        c = Corpus(UB_R1, f"{sample}_p0")
        idx = np.array([0, c.n // 2, c.n - 1])
        if sample == "bnb_overlay":                    # pick events where WC and truth differ (a WC-selected event with cosmics)
            gen = c.ev_array("wc_generic_nu").astype(bool) & c.ev_array("wc_in_nusel").astype(bool)
            idx = np.concatenate([np.flatnonzero(gen)[:2], idx[:1]])
        ds = EventDataset(c, idx, truth=True, wc_labels=False, ev_keys=D.EV_KEYS, slopes=True)
        b = collate([ds[i] for i in range(len(idx))])
        d = D.dump_batch(b, c, sample in D.OVERLAY)
        assert np.array_equal(d["rms"], b["hit_rms"].numpy())
        sim = d["is_sim_nu"]
        if sample == "bnb_overlay":
            assert np.array_equal(sim, (b["hit_nu_edep"] > 0).numpy()) and sim.any()
            assert np.array_equal(d["rms_fm3d"], E.perturb(b, "w_meas3dv2", 0.0)["hit_rms"].numpy())
            assert np.array_equal(d["rms_angle"], E.perturb(b, "w_angle", 0.0)["hit_rms"].numpy())
            assert np.array_equal(d["rms_fm3d"][~sim], d["rms"][~sim]) and np.array_equal(d["rms_angle"][~sim], d["rms"][~sim])
            assert (d["rms_fm3d"][sim] != d["rms"][sim]).any() and (d["rms_angle"][sim] != d["rms"][sim]).any()
            # wc_nu: from hit_wc_main and the event columns, not from the truth; differs from is_sim_nu
            exp = []
            for g in idx:
                s_, j = c.locate(int(g)); sh = c.shards[s_]
                h0, hn = int(sh.ev("hit_off")[j]), int(sh.ev("hit_cnt")[j])
                gn = bool(sh.ev("wc_generic_nu")[j]) and bool(sh.ev("wc_in_nusel")[j])
                exp.append((np.asarray(sh.hit("wc_main")[h0:h0 + hn]) > 0) & gn)
            assert np.array_equal(d["wc_nu"], np.concatenate(exp)) and d["wc_nu"].any()
            assert (d["wc_nu"] != sim).any()
        else:
            assert not sim.any()
            assert np.array_equal(d["rms_fm3d"], d["rms"]) and np.array_equal(d["rms_angle"], d["rms"])   # real data untouched
        assert len(d["rms"]) == len(d["gidx"]) == len(d["wc_nu"]) == len(d["s"])


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                print("FAIL", name, e)
                fails += 1
    sys.exit(1 if fails else 0)
