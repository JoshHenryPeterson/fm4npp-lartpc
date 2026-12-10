# Plan: inclusive-ν efficiency and purity, FM (R1rw) vs Wire-Cell on SBND (#18)

Status: smoke test done (4 Dec 2026). Full run approved by the owner on 4 Dec: R1rw seeds 0–2, no forced beam-off-rate matching, ablations not requested. Code is in `generic-nu-sel/` (README.md).

## 1. Goal

Compare the FM selection with Wire-Cell's "NuCandidate" selection on the same simulated and beam-off events:
- **efficiency vs true Eν**, as in the blue curves on page 11 of P. Singh, 22 Oct 2026;
- **purity vs reconstructed energy**, with simulation and beam-off data mixed as on page 3 of X. Ning, BDT retraining, 25 Nov 2026.

## 2. Samples and exposure

All events are held out from the whole R1rw chain.

| sample | events | exposure | source |
|---|---|---|---|
| BNB CV simulation, test split of `splits_sbnd_full.npz` | 62,823 | 3.436e18 POT | `pot/bnb-cv-pot-per-file.tsv` (prod_aurora): file POT / file events, summed over the events. The test split keeps whole subruns. |
| Beam-off data, test files of `splits_sbnd_data.npz` | 10,348 (217 files, 91 runs) | 533,780 gates | `pot/offbeam-gates-per-pair.tsv` (porting_sbndbuild03, `rec.hdr.noffbeambnb`). Its even-run total equals Xuyang's 1,163,817. |

Our `sbnd-bnb-cv` is the BDT talk's Aurora BNB CV sample: 627,205 events, 3.429e19 POT.

**Beam-off weight:** `w_off = (1 − f) · (spills/POT) · POT_sim / G_off`.

| option | inputs | w_off |
|---|---|---|
| **A, default** (owner's choice) | Xuyang's f = 0.0725 and 2,373,461 spills / 9.569e18 POT (beam-on Run 1 + 3) | **1.48** |
| **B, variation** | Run 1 open data only: 960,047 spills / 4.621e18 POT. f = POT per spill × simulated events per POT = 0.088. | **1.22** |

## 3. Definitions

**Signal**
- The event's ν has its true vertex in the BDT ν FV:
  - |x|, |y| ≤ 190 cm, 10 ≤ z ≤ 450 cm;
  - minus the cathode band |x| ≤ 5 cm;
  - minus the corner x < 0, y > 100, z > 250 cm.
- Inclusive means any flavour, CC or NC. A νμ CC variant checks against the reference plot.
- A selected signal event counts as selected signal only if the selected hits hold at least 60% of the ν's deposited energy (completeness, all planes).

**Selections, on the same hits**

| selection | definition |
|---|---|
| WC 1–2 | Wire-Cell ν-candidate hits: charge-light match plus the TGM/STM/light-mismatch veto, candidates of at least 15 cm. This is the label R1rw was fine-tuned on. |
| WC 1–3 | WC 1–2 plus the PR cosmic tagger. |
| FM, p > 0.5 | Event log-odds ≥ 0, and at least one FM ν hit on the collection plane. |
| FM, efficiency = WC 1–2 | The highest event threshold at which the FM still reaches WC 1–2's efficiency. Matching WC's beam-off pass rate is not possible: only about 1.7% of beam-off events have any FM ν hit. |
| FM threshold scan | The whole efficiency-vs-purity curve. |

**Purity**
- Purity = Σw(selected signal) / Σw(selected), with simulation weight 1 and beam-off weight w_off.
- The energy axis is E_cal = k × collection charge of the selected hits, with one k for every selection: k = median Eν / ν collection charge of FV CC events. The FM has no energy reconstruction, so this keeps the axis the same for both methods.
- Wire-Cell is also shown against its own `reco_enu` (leading candidate).

**Simulation widths:** as simulated, with no width rescaling, which is what Wire-Cell saw.

## 4. Smoke test: 1k BNB CV + 1k beam-off, R1rw seed 0

Job 7949589, debug queue, 4 Dec 2026, 18:48–19:00 UTC. Output: `$L/gns/smoke_R1rw_s0/effpur_*`.

In the smoke test the beam-off weight is only 0.24: 1k simulated events (5.5e16 POT) against 1k beam-off events (5.2e4 gates). Beam-off therefore matters less here than it will in the full run, where w_off = 1.48.

| selection | inclusive eff | inclusive purity | νμ CC eff | νμ CC purity | beam-off pass |
|---|---|---|---|---|---|
| WC 1–2 (NuCandidate) | 0.835 ± 0.021 | 0.592 ± 0.023 | 0.963 | 0.505 | 7.0% |
| WC 1–3 | 0.798 ± 0.022 | 0.630 ± 0.023 | 0.913 | 0.533 | 4.3% |
| FM, p > 0.5 | 0.869 ± 0.019 | 0.660 ± 0.023 | 0.967 | 0.544 | 1.3% |
| FM, efficiency = WC 1–2 | 0.835 | 0.727 ± 0.023 | 0.963 | 0.595 | 0.6% |

- Option B changes the purities by less than 0.005 in the smoke test.
- **Background:** most of the selected background is simulated ν events with the vertex outside the FV. For WC 1–2 these are 90 in the AV but outside the FV, and 69 outside the AV, out of 461 selected (weighted: 444 simulated + 70 beam-off × 0.24). There is no reconstructed-vertex FV cut at this stage, the same as for the blue curve.
- **Cross-check with the reference:** our WC 1–2 νμ CC purity (0.505) is close to Prabhjot's NuCandidate purity (54.8%). Our efficiency (0.96) is higher than his 81%. His first stage, the beam window, already loses 16% (83.9%). Our label's flash window and completeness definition differ, and this still needs to be understood before the plot is compared one to one.

## 5. Full-run cost

Measured in the smoke test:
- **Inference:** 0.25 s per event per GPU for simulation and 0.18 s for beam-off. That is 4.9 GPU-hours per model, or about 40 minutes on 2 debug nodes, about 1.4 node-hours.
- **Wire-Cell tables** (`wc_events.py`, once per event list, now parallel): about 10 minutes of CPU.

| run | models | node-hours |
|---|---|---|
| **main** | R1rw seeds 0, 1, 2 | ~4.5 |
| optional ablation 1 | F1 = `ft_rw` s0: simulation fine-tune only, before the real-data fine-tune | ~1.5 |
| optional ablation 2 | R1 s0: no width-robust pretraining | ~1.5 |

Queue: debug or debug-scaling, account LArTPC_FM. `pbs/infer.pbs` is restartable, because finished shards are skipped.

**Expected statistics:** about 20.5k inclusive signal events (about 15k νμ CC). Per energy bin the efficiency errors are at the 1% level. Weighted beam-off makes up about 4% of the WC 1–2 selected sample, against about 1% for the FM.

## 6. Outputs and reporting

- `effpur_{inclusive,numucc}_{A,B}.{json,png,pdf}` per model, plus a seed-averaged summary.
- Posted on #18. A slide goes in the status deck and the live deck.

## 7. Possible follow-ups (not in this run)

- **Reco-vertex FV cut,** the green curve of the reference. Wire-Cell has `reco_vtx`. The FM could use the 3D extent of its ν blobs. This would remove most of the out-of-FV background.
- **Data-like widths for the simulation** (`--perturb w_sbnd`): the same events with data-like hit widths.
- **Beam-on data:** event rates for FM and Wire-Cell against the prediction from simulation plus beam-off, as a data/MC check.
