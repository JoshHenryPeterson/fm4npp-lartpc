#!/usr/bin/env python
"""Seed summary of effpur.py outputs (fm4npp-lartpc #18): mean and seed spread of efficiency, purity, beam-off pass and
background composition per selection, for every effpur_<tag>.json found in the given run dirs.

python generic-nu-sel/summarize.py OUT_SEED0 OUT_SEED1 ... > summary.md
Rows are matched by position (WC 1-2, WC 1-3, FM p > 0.5, FM at WC 1-2 efficiency); the Wire-Cell rows are the same in
every seed (same events), the FM rows give mean +- standard deviation over seeds.
"""
import glob
import json
import os
import sys

import numpy as np

NAMES = ["WC stages 1-2 (NuCandidate)", "WC stages 1-3 (+PR cosmic tagger)", "FM, p > 0.5", "FM, efficiency = WC 1-2"]


def fmt(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f}" if len(v) == 1 or v.std() < 5e-4 else f"{v.mean():.3f} ± {v.std():.3f}"


def main():
    dirs = sys.argv[1:]
    tags = sorted({os.path.basename(p)[7:-5] for d in dirs for p in glob.glob(os.path.join(d, "effpur_*.json"))})
    for tag in tags:
        R = [json.load(open(os.path.join(d, f"effpur_{tag}.json"))) for d in dirs
             if os.path.exists(os.path.join(d, f"effpur_{tag}.json"))]
        I = R[0]["inputs"]
        print(f"\n### {tag}: {len(R)} seeds; {I['n_sim']} BNB CV events ({I['pot_sim']:.3e} POT), {I['n_off']} beam-off "
              f"({I['gates_off']:.0f} gates), w_off = {I['w_off']:.2f}; {I['n_signal']} signal events\n")
        print("| selection | efficiency | purity | beam-off pass | bkg: FV, completeness < 60% | bkg: in AV, not FV | "
              "bkg: outside AV | bkg: beam-off (weighted) |")
        print("|---|---|---|---|---|---|---|---|")
        for i, name in enumerate(NAMES):
            C = [r["curves"][i] for r in R if len(r["curves"]) > i]
            if not C:
                continue
            print(f"| {name} | {fmt([c['eff'] for c in C])} | {fmt([c['pur'] for c in C])} | "
                  f"{100 * np.mean([c['off_rate'] for c in C]):.2f}% | "
                  + " | ".join(f"{np.mean([c['bkg_weighted'][k] for c in C]):.0f}"
                               for k in ("sim_fv_low_completeness", "sim_av_not_fv", "sim_out_of_av", "beam_off"))
                  + " |")


if __name__ == "__main__":
    main()
