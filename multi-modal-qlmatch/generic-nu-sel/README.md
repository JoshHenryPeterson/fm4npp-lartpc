# generic-nu-sel: inclusive-ν efficiency and purity, FM vs Wire-Cell (fm4npp-lartpc #18)

This compares the FM selection with the Wire-Cell "NuCandidate" selection on the same events. The FM is the P3 R1rw chain:
- width-robust pretraining;
- random-width simulation fine-tune;
- real-data fine-tune with Wire-Cell stage 1–2 labels.

It follows the blue curves on page 11 of P. Singh's talk (22 Oct 2026): efficiency vs true Eν and purity vs reconstructed energy. Simulation and beam-off data are mixed with the beam-off weight of X. Ning's BDT-retraining talk (25 Nov 2026, page 3).

## Steps

| step | tool | where | output |
|---|---|---|---|
| 1. events | `pick.py` | CPU | `sim.npy`: BNB CV test split of `splits_sbnd_full.npz`. `off.npy`: beam-off test split of `splits_sbnd_data.npz`. Use `--n-sim`/`--n-off` for a random subset. |
| 2. FM + Wire-Cell per event | `infer.py` (via `pbs/infer.pbs`) | GPU, pimm venv, `QLFM_DETECTOR=sbnd` | `OUT/{sim,off}/shard_K_of_N.npz`: event logits, plus collection charge, hit count and ν deposit of the FM, WC 1–2, WC 1–3, truth and all hits |
| 3. Wire-Cell reco | `wc_events.py` (end of `infer.pbs`) | CPU | `OUT/{sim,off}_wc.npz`: leading candidate's `reco_enu`, `reco_vtx`, scores |
| 4. curves | `effpur.py` | CPU | `OUT/effpur_<tag>.{json,png,pdf}` |

## Definitions (`effpur.py`)

**Signal**
- The event's neutrino has its true vertex in the SBND ν FV used in the BDT work:
  - |x| ≤ 190, |y| ≤ 190, 10 ≤ z ≤ 450 cm;
  - minus the cathode band |x| ≤ 5 cm;
  - minus the corner x < 0, y > 100, z > 250 cm.
- Any flavour, CC or NC. `--signal numucc` keeps νμ CC only, to cross-check against the reference plot.

**Selected signal:** the selected hits hold at least 60% of the ν's deposited energy (completeness).

**Selections**
- **WC 1–2:** any hit in a Wire-Cell ν candidate. A candidate is charge-light matched and passes the TGM/STM/light-mismatch veto. This is the NuCandidate stage.
- **WC 1–3:** the same, plus the PR cosmic tagger.
- **FM:** event log-odds ≥ t, and at least one FM ν hit on the collection plane. The thresholds are:
  - t = 0;
  - t matched to WC 1–2's beam-off pass rate.

**Efficiency and purity**
- Efficiency is computed on simulation only.
- Purity is computed on simulation plus beam-off data, with beam-off weighted by
  `w_off = (1 − f) · (spills / POT) · POT_sim / G_off`.

**Energy axis for purity:** E_cal = k × collection charge of the selected hits.
- One k serves every selection: the median Eν / ν collection charge of FV CC events.
- Wire-Cell is also shown against its own `reco_enu`.

**Normalisation**
- `weights_A.json` (default): Xuyang's f = 0.0725 and spills per POT (beam-on Run 1 + 3).
- `weights_B_run1.json` (variation): beam-on Run 1 open data only, the period of our beam-off sample. Here f = 0.088, from POT per spill × simulated events per POT.
- The POT and gates of the chosen events come from `pick.py` (`--pick`), using the per-file tables in `fm4npp-lartpc-data/pot/`. On the full held-out set the beam-off weight is 1.48 (A) or 1.22 (B).

## Example

```bash
L=/lus/eagle/projects/LArTPC_FM/yuhw/fm4npp-lartpc-work
python generic-nu-sel/pick.py --out $L/gns/pick_smoke --n-sim 1000 --n-off 1000
qsub -q debug -l select=1:system=polaris -l walltime=01:00:00 \
     -v RUN=$L/p3/wcft/R1rw/f1_s0,PICK=$L/gns/pick_smoke,OUT=$L/gns/smoke_R1rw_s0 generic-nu-sel/pbs/infer.pbs
python generic-nu-sel/effpur.py --in $L/gns/smoke_R1rw_s0 --pick $L/gns/pick_smoke --weights generic-nu-sel/weights_A.json
```
