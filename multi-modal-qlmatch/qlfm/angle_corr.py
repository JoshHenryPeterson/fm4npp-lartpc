"""A1 round 4, Part 2: drift- and track-slope-dependent width correction for simulated neutrino hits
(docs/a1_check_round_4_plan.md sec. 2).

    k       = 1 / max(|s|, 0.5)^2 where s is finite, else 0
    dk      = d / 1000                                   d = max(tick - 830, 0) (ticks from the anode)
    excess  = dL0 + dL1 dk + k (dT0 + dT1 dk)            [ticks^2], per plane
    rms_new = sqrt(max(rms^2 - excess, 0.25 rms^2))      (rms_new >= rms / 2; negative excess broadens the hit)

s = |d wire cm / d drift cm| of the principal axis of the unweighted hit positions within R_NB = 1.5 cm of the hit on the
same plane of the same event (wire x 0.3 cm, tick x 0.0549 cm); neighbours are all hits with finite rms and
0 < integral < 1e6 (the hit itself counts if it is such a hit); s is NaN (-> k = 0) with fewer than MIN_NB neighbours;
s is capped at S_CAP. hit_slopes (cKDTree) is the production implementation, hit_slopes_ref a plain O(N^2) reference.
"""
import numpy as np
import torch

WIRE_CM, TICK_CM, R_NB, MIN_NB, S_CAP = 0.3, 0.0549, 1.5, 5, 50.0
Q_MAX = 1e6
ANODE_TICK = 830.0
DELTAS = {0: (-0.486, 0.301, -0.380, 1.230),       # U: dL0, dL1, dT0, dT1
          1: (1.024, 0.425, 0.899, 1.065),         # V
          2: (-0.286, 0.698, -0.219, 1.041)}       # Y


def _valid(q, rms):
    return np.isfinite(rms) & (q > 0) & (q < Q_MAX)


def _slope_from_points(x):
    """x: [n, 2] (wire cm, drift cm) neighbour positions -> s of the principal axis (S_CAP if e_d = 0)."""
    c = x - x.mean(0)
    a, b, d = float((c[:, 0] ** 2).sum()), float((c[:, 0] * c[:, 1]).sum()), float((c[:, 1] ** 2).sum())
    th = 0.5 * np.arctan2(2 * b, a - d)                 # angle of the largest-eigenvalue eigenvector (e_w, e_d)
    ew, ed = abs(np.cos(th)), abs(np.sin(th))
    return S_CAP if ed == 0 else min(ew / ed, S_CAP)


def hit_slopes(wire, tick, q, rms, plane, evt, query=None):
    """Local slope s and neighbour count per hit (arrays of one length; tick in ticks). query: bool mask of the hits to
    compute (default all); other hits get s = NaN, n_nb = 0. Returns (s float32, n_nb int16)."""
    from scipy.spatial import cKDTree
    n = len(wire)
    s, nb = np.full(n, np.nan, np.float32), np.zeros(n, np.int16)
    if n == 0:
        return s, nb
    wire, tick, q, rms = (np.asarray(a, dtype=np.float64) for a in (wire, tick, q, rms))
    qm = np.ones(n, bool) if query is None else np.asarray(query, bool)
    ok = _valid(q, rms)
    key = np.asarray(evt, np.int64) * 3 + np.asarray(plane, np.int64)
    pos = np.stack([wire * WIRE_CM, tick * TICK_CM], 1)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    cut = np.flatnonzero(np.diff(ks)) + 1
    for g in np.split(order, cut):
        qi = g[qm[g]]
        pi = g[ok[g]]
        if len(qi) == 0 or len(pi) == 0:
            continue
        pts = pos[pi]
        lists = cKDTree(pts).query_ball_point(pos[qi], r=R_NB)
        for i, l in zip(qi, lists):
            nb[i] = len(l)
            if len(l) >= MIN_NB:
                s[i] = _slope_from_points(pts[l])
    return s, nb


def hit_slopes_ref(wire, tick, q, rms, plane, evt, query=None):
    """Plain NumPy O(N^2) reference of hit_slopes (eigh of the 2 x 2 covariance)."""
    n = len(wire)
    s, nb = np.full(n, np.nan, np.float32), np.zeros(n, np.int16)
    wire, tick, q, rms = (np.asarray(a, dtype=np.float64) for a in (wire, tick, q, rms))
    plane, evt = np.asarray(plane), np.asarray(evt)
    ok = _valid(q, rms)
    pos = np.stack([wire * WIRE_CM, tick * TICK_CM], 1)
    for i in range(n):
        if query is not None and not query[i]:
            continue
        m = ok & (plane == plane[i]) & (evt == evt[i])
        l = np.flatnonzero(m & (np.hypot(*(pos - pos[i]).T) <= R_NB))
        nb[i] = len(l)
        if len(l) >= MIN_NB:
            c = np.cov(pos[l].T, bias=True)
            w, v = np.linalg.eigh(c)
            ew, ed = abs(v[0, 1]), abs(v[1, 1])
            s[i] = S_CAP if ed == 0 else min(ew / ed, S_CAP)
    return s, nb


def excess_ticks2(plane, tick, s, mode="full"):
    """Width^2 excess [ticks^2] per hit (torch). mode: full | L (k forced to 0). plane, tick, s: tensors of one length."""
    d = (tick.float() - ANODE_TICK).clamp(min=0)
    dk = d / 1000.0
    tab = torch.tensor([DELTAS[p] for p in (0, 1, 2)], dtype=torch.float32, device=tick.device)[plane.long()]   # [n, 4]
    k = torch.where(torch.isfinite(s), 1.0 / s.abs().clamp(min=0.5) ** 2, torch.zeros_like(s))
    if mode == "L":
        k = torch.zeros_like(k)
    return tab[:, 0] + tab[:, 1] * dk + k * (tab[:, 2] + tab[:, 3] * dk)


def angle_rms(rms, plane, tick, s, mode="full", planes=None):
    """Corrected rms (torch). planes: optional iterable of plane ids to correct (others unchanged); hits with non-finite
    rms are left unchanged."""
    r2 = rms.float() ** 2
    new = torch.sqrt(torch.maximum(r2 - excess_ticks2(plane, tick, s, mode), 0.25 * r2))
    keep = torch.isfinite(rms)
    if planes is not None:
        keep = keep & torch.isin(plane, torch.tensor(sorted(planes), device=plane.device))
    return torch.where(keep, new, rms.float())


def angle_factor(rms, plane, tick, s, mode="full", planes=None):
    """rms_new / rms (1 where rms is 0 or non-finite)."""
    new = angle_rms(rms, plane, tick, s, mode, planes)
    ok = torch.isfinite(rms) & (rms != 0)
    return torch.where(ok, new / torch.where(ok, rms.float(), torch.ones_like(new)), torch.ones_like(new))
