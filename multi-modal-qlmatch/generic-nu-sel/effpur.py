#!/usr/bin/env python
"""Inclusive-nu selection efficiency and purity, FM vs Wire-Cell, simulation + beam-off data (fm4npp-lartpc #18).

Inputs: infer.py outputs OUT/sim, OUT/off (+ optional wc_events.py tables OUT/sim_wc.npz, OUT/off_wc.npz) and a
normalisation file (weights.json, below).

Signal (inclusive): the event's neutrino (event_table nu = the one with most collection-plane deposit) has its true
vertex in the fiducial volume (the SBND nu FV of the Wire-Cell BDT work: |x| <= 190, |y| <= 190, 10 <= z <= 450 cm,
minus the cathode band |x| <= 5 cm, minus the corner x < 0, y > 100, z > 250 cm); any flavour, CC or NC.
Variant --signal numucc: also |pdg| = 14 and CC (P. Singh's numu CC NuCandidate curve).

Selections (per event, on the same hits):
  WC 1-2 : any Wire-Cell nu-candidate hit (charge-light match + TGM/STM/light-mismatch veto); the "NuCandidate" stage
  WC 1-3 : the same after the PR cosmic tagger
  FM     : event score (evt_nu log-odds of class 1) >= t and at least one FM nu hit (hit sigmoid > 0.5) on the
           collection plane.
The Wire-Cell selections are the hit labels the R1rw fine-tune used: candidates of at least 15 cm (the label's length
floor). wc_event_table also lists shorter candidates (1-4 cm clusters, frequent in beam-off data); they are not selected.
FM thresholds: t = 0 (p = 0.5) and the highest t at which the FM reaches the efficiency of WC 1-2 (the FM's beam-off
pass rate is far below Wire-Cell's, so a threshold matched to Wire-Cell's beam-off rate does not exist).
A selected signal event counts as selected signal only if the selection holds >= 60% of the nu's deposited energy on
hits (completeness, all planes) - the "completeness > 60%" rule of the reference plot.

Efficiency vs true E_nu = selected signal / signal (simulation only).
Purity vs reconstructed energy = sum w (selected signal) / sum w (selected), simulation (w = 1, includes the
in-time cosmics of the simulated spills) + beam-off data (w = w_off). Reconstructed energy: E_cal = k * collection
charge of the selected hits, the same k for every selection (k = median E_nu / collection nu charge of FV CC events);
Wire-Cell also against its own reco_enu (leading candidate) when wc_events.py tables are given.

Beam-off weight (X. Ning, BDT retraining, 25 Nov 2026, p3): beam-off stands for spills without a nu interaction,
  w_off = (1 - f) * (spills per POT) * POT_sim / G_off
weights.json: {"pot_per_sim_event": .., "gates_per_off_event": .., "f": .., "spills_per_pot": .., "source": ".."}
--pick DIR (pick.py output) replaces them by the exposure of the chosen events: pick.json pot_sim_total (per-file
POT) and, when present, gates_off_total (per-file beam-off gates).

python generic-nu-sel/effpur.py --in OUT --weights weights.json [--signal inclusive|numucc] [--tag NAME]
Writes OUT/effpur_<tag>.json and OUT/effpur_<tag>.png/.pdf.
"""
import argparse
import glob
import json
import os

import numpy as np

E_BINS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 3.0])          # GeV; above 1 GeV one bin (as the reference)
E_PLOT = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 2.0])
COMPLETENESS = 0.6
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]           # categorical slots 1-4, fixed order
MARKERS = ["o", "s", "^", "D"]


def load(d):
    sh = [dict(np.load(p, allow_pickle=True)) for p in sorted(glob.glob(os.path.join(d, "shard_*.npz")))]
    assert sh, f"no shards in {d}"
    return {k: np.concatenate([s[k] for s in sh]) for k in sh[0]}


def in_fv(v):
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    box = (np.abs(x) <= 190) & (np.abs(y) <= 190) & (z >= 10) & (z <= 450)
    return box & ~(np.abs(x) <= 5) & ~((x < 0) & (y > 100) & (z > 250))


def in_av(v):
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    return (np.abs(x) <= 202.05) & (np.abs(y) <= 200) & (z >= 0) & (z <= 500)


def score(E):
    lg = E["logit"].astype(np.float64)
    return lg[:, 1] - np.logaddexp(lg[:, 0], lg[:, 2])


def wmean_err(p, w):
    neff = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
    return float(np.sqrt(max(p * (1 - p), 0) / max(neff, 1)))


def binned(x, num, den, w=None):
    w = np.ones(len(x)) if w is None else w
    out = []
    for lo, hi in zip(E_BINS[:-1], E_BINS[1:]):
        m = den & (x >= lo) & (x < hi)
        d = float(w[m].sum())
        n = float(w[m & num].sum())
        p = n / d if d > 0 else float("nan")
        out.append(dict(lo=float(lo), hi=float(hi), num=n, den=d, val=p, err=wmean_err(p, w[m]) if d > 0 else 0.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--signal", default="inclusive", choices=["inclusive", "numucc"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--label", default="FM (R1rw)")
    ap.add_argument("--pick", default=None, help="pick.py dir: exposure of the chosen events")
    a = ap.parse_args()
    tag = a.tag or a.signal
    S, O = load(os.path.join(a.inp, "sim")), load(os.path.join(a.inp, "off"))
    W = json.load(open(a.weights))
    if a.pick:
        P = json.load(open(os.path.join(a.pick, "pick.json")))
        W.update({k: P[k] for k in ("pot_sim_total", "gates_off_total") if k in P})
        assert P["n_sim"] == len(S["run"]) and P["n_off"] == len(O["run"]), "pick and infer outputs differ"
    n_sim, n_off = len(S["run"]), len(O["run"])
    pot_sim = W.get("pot_sim_total", n_sim * W.get("pot_per_sim_event", np.nan))
    g_off = W.get("gates_off_total", n_off * W.get("gates_per_off_event", np.nan))
    w_off = (1 - W["f"]) * W["spills_per_pot"] * pot_sim / g_off
    # ---- truth
    vtx = S["nu_vtx"].reshape(-1, 3).astype(np.float64)
    fv = in_fv(vtx) & (S["n_nu"] > 0)
    av = in_av(vtx) & (S["n_nu"] > 0)
    sig = fv & (S["e_true"] > 0)
    if a.signal == "numucc":
        sig &= (np.abs(S["nu_pdg"]) == 14) & (S["is_cc"] > 0)
    etrue = S["nu_energy"].astype(np.float64)
    cc = fv & (S["is_cc"] > 0) & (S["qc_true"] > 0)
    k_cal = float(np.median(etrue[cc] / S["qc_true"][cc]))
    # ---- selections
    sc_s, sc_o = score(S), score(O)
    wc_off_rate = {s: float((O[f"nc_{s}"] > 0).mean()) for s in ("wc", "wc0")}

    def fm_sel(E, sc, t):
        return (sc >= t) & (E["nc_model"] > 0)

    comp_fm = np.where(S["e_true"] > 0, S["e_model"] / np.maximum(S["e_true"], 1e-9), 0.0)
    good_fm = sig & (comp_fm >= COMPLETENESS) & (S["nc_model"] > 0)
    eff_wc = {s: float((sig & (S[f"nc_{s}"] > 0) & (S[f"e_{s}"] >= COMPLETENESS * S["e_true"])).sum() / max(sig.sum(), 1))
              for s in ("wc", "wc0")}

    def match_eff(eff):
        """loosest-purity-preserving FM threshold: the highest t whose FM efficiency still reaches eff (None if FM never
        reaches it)"""
        g = np.sort(sc_s[good_fm])[::-1]                     # FM efficiency at t = g[i] is (i + 1) / n_signal
        need = int(np.ceil(eff * max(sig.sum(), 1)))
        return float(g[need - 1]) if 0 < need <= len(g) else None

    t12, t13 = match_eff(eff_wc["wc"]), match_eff(eff_wc["wc0"])
    sels = [("WC stages 1-2 (NuCandidate)", "wc", None), ("WC stages 1-3 (+PR cosmic tagger)", "wc0", None),
            (f"{a.label}, p > 0.5", "model", 0.0)]
    if t12 is not None:
        sels.append((f"{a.label}, efficiency = WC 1-2", "model", t12))
    res = dict(inputs=dict(dir=os.path.abspath(a.inp), n_sim=n_sim, n_off=n_off, weights=W, pot_sim=pot_sim,
                           gates_off=g_off, w_off=w_off, signal=a.signal, completeness=COMPLETENESS, k_cal=k_cal,
                           n_signal=int(sig.sum()), t_eff_wc12=t12, t_eff_wc13=t13, wc_eff=eff_wc, wc_off_rate=wc_off_rate),
               curves=[])
    wc_tab = {s: (dict(np.load(os.path.join(a.inp, f"{s}_wc.npz"))) if os.path.exists(os.path.join(a.inp, f"{s}_wc.npz"))
                  else None) for s in ("sim", "off")}
    for name, s, t in sels:
        if t is None:
            sel_s, sel_o = S[f"nc_{s}"] > 0, O[f"nc_{s}"] > 0
        else:
            sel_s, sel_o = fm_sel(S, sc_s, t), fm_sel(O, sc_o, t)
        comp = np.where(S["e_true"] > 0, S[f"e_{s}"] / np.maximum(S["e_true"], 1e-9), 0.0)
        good = sel_s & sig & (comp >= COMPLETENESS)
        ecal_s, ecal_o = k_cal * S[f"qc_{s}"], k_cal * O[f"qc_{s}"]
        x = np.concatenate([ecal_s, ecal_o])
        w = np.concatenate([np.ones(n_sim), np.full(n_off, w_off)])
        selall = np.concatenate([sel_s, sel_o])
        goodall = np.concatenate([good, np.zeros(n_off, bool)])
        tot_sel = float(w[selall].sum())
        bkg = dict(sim_fv_low_completeness=float((sel_s & sig & ~good).sum()),
                   sim_av_not_fv=float((sel_s & ~sig & av).sum()), sim_out_of_av=float((sel_s & ~sig & ~av).sum()),
                   beam_off=float(sel_o.sum() * w_off))
        c = dict(name=name, sel=s, t=t, eff=float(good.sum() / max(sig.sum(), 1)), n_sel_signal=int(good.sum()),
                 pur=float(good.sum() / max(tot_sel, 1e-9)), sel_weighted=tot_sel, off_rate=float(sel_o.mean()),
                 bkg_weighted=bkg, eff_vs_etrue=binned(etrue, good, sig),
                 pur_vs_ecal=binned(x, goodall, selall, w))
        c["eff_err"] = wmean_err(c["eff"], np.ones(int(sig.sum())))
        c["pur_err"] = wmean_err(c["pur"], w[selall])
        if s in ("wc", "wc0") and wc_tab["sim"] is not None and wc_tab["off"] is not None:
            key = "wc_enu" if s == "wc" else "wc0_enu"
            xr = np.nan_to_num(np.concatenate([wc_tab["sim"][key], wc_tab["off"][key]]), nan=-1.0)
            c["pur_vs_wc_reco_enu"] = binned(xr, goodall, selall & (xr >= 0), w)
        res["curves"].append(c)
    # efficiency-purity scan over the FM event threshold
    scan = []
    lo, hi = np.quantile(sc_s[S["nc_model"] > 0], [0.001, 0.999])
    for t in np.linspace(lo, hi, 60):
        ss, so = fm_sel(S, sc_s, t), fm_sel(O, sc_o, t)
        comp = np.where(S["e_true"] > 0, S["e_model"] / np.maximum(S["e_true"], 1e-9), 0.0)
        g = ss & sig & (comp >= COMPLETENESS)
        tot = ss.sum() + so.sum() * w_off
        scan.append(dict(t=float(t), eff=float(g.sum() / max(sig.sum(), 1)), pur=float(g.sum() / max(tot, 1e-9)),
                         off_rate=float(so.mean())))
    res["fm_scan"] = scan
    out = os.path.join(a.inp, f"effpur_{tag}")
    json.dump(res, open(out + ".json", "w"), indent=1)
    plot(res, out)
    for c in res["curves"]:
        print(f"{c['name']:45s} eff {c['eff']:.3f}+-{c['eff_err']:.3f}  pur {c['pur']:.3f}+-{c['pur_err']:.3f}  "
              f"off-beam pass {c['off_rate']:.4f}  bkg {json.dumps({k: round(v, 1) for k, v in c['bkg_weighted'].items()})}")
    print(json.dumps({k: v for k, v in res["inputs"].items() if k != "weights"}))


def plot(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    I = res["inputs"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    sig = "inclusive nu (CC+NC, all flavours)" if I["signal"] == "inclusive" else "numu CC"
    for i, c in enumerate(res["curves"]):
        lab = f"{c['name']}: eff {100 * c['eff']:.1f}%, pur {100 * c['pur']:.1f}%"
        for j, (key, title) in enumerate((("eff_vs_etrue", "eff"), ("pur_vs_ecal", "pur"))):
            v = np.array([b["val"] for b in c[key]])
            e = np.array([b["err"] for b in c[key]])
            ax[j].errorbar(E_PLOT, v, yerr=e, color=COLORS[i], marker=MARKERS[i], ms=6, lw=2, capsize=0, label=lab)
    sc = res["fm_scan"]
    ax[2].plot([p["pur"] for p in sc], [p["eff"] for p in sc], color=COLORS[2], lw=2, label="FM, event threshold scan")
    for i, c in enumerate(res["curves"]):
        ax[2].plot(c["pur"], c["eff"], marker=MARKERS[i], color=COLORS[i], ms=9, ls="none", label=c["name"])
    ax[0].set(xlabel="true neutrino energy (GeV)", ylabel="selection efficiency",
              title=f"Efficiency vs true E$_\\nu$, signal: {sig} in FV,\ncompleteness > 60%; above 1 GeV one bin")
    ax[1].set(xlabel="calorimetric energy of the selected hits, E$_{cal}$ (GeV)", ylabel="signal purity",
              title=f"Purity vs E$_{{cal}}$, sim + beam-off (w$_{{off}}$ = {I['w_off']:.2f})")
    ax[2].set(xlabel="purity", ylabel="efficiency", title="Efficiency vs purity (integrated)")
    for x in ax[:2]:
        x.set_xlim(0, 3)
    for x in ax:
        x.set_ylim(0, 1.05)
        x.grid(alpha=0.3, lw=0.5)
        x.legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.suptitle(f"SBND BNB CV test {I['n_sim']} events ({I['pot_sim']:.3g} POT) + beam-off {I['n_off']} events "
                 f"({I['gates_off']:.3g} gates); {I['n_signal']} signal events", fontsize=10)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=130)
    fig.savefig(out + ".pdf")


if __name__ == "__main__":
    main()
