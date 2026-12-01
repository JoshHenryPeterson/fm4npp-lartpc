---
title: a1_check_round_4_preplan.md

---

# A1 check, round 4: Bug fixes, Angle-dependent corrections, Data/MC Checks

This is a document to guide the development of a plan to execute a fourth round of checks related to data/simulation discrepancy in the MicroBooNE open data and the impact that it has on foundtion model performance.

## 1. Background

### File Locations

The repo holding current scripts and documentation is in this location in the Eagle filesystem: `/lus/eagle/projects/LArTPC_FM/`

The directory holding relevant documentation of past work is found in the following directory: `/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch/docs`

The following directory holds work outputs: `/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work`

Another work directory can be found here: `/lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work`
    
### Previous Rounds
    
Round 1 was run by yuhw on 2026-11-09 and documented in `paper-campaign.md`

Round 2 was run by jpeterso and documented in `a1_check_round2_plan.md`, `a1_light_check_round_1_plan.md`, and `technote_a1_round2.md`

Round 3 was run by jpeterso and documented in `a1_check_round3_plan.md` and `technote_a1_round3.md`

## 2. Round 4 Requests

### 1. Bug Fixes and Reruns

#### Charge Corrections

For the charge width checks in round 2, the following corrections, labeled `F_MEAS_3D`, were used to correct the neutrino charge hit widths for each plane.  However, there were bugs that were found in the code that generated these numbers.  After bug fixes, the following numbers were obtained:

```python
F_MEAS_3D = {2: [1.000, 0.961, 0.931, 0.917, 0.906, 0.907],   # Y
             1: [1.000, 0.982, 0.954, 0.938, 0.943, 0.938],   # V
             0: [1.000, 0.957, 0.926, 0.909, 0.887, 0.885]}   # U
```

The charge checks in A1 round 2, found in section 2: Hit-width test (round 2) in `technote_a1_round2.md`, should be replicated with the corrected values.

#### Light Corrections

For slow-light, any flash that occured before the beam window were used to calculate the corrections, meaning that later bins used less flashes than earlier bins.  Now, only flashes early enough that all bins up to 2.5 microseconds are before the beam window.

New real/sim factors for dt in [0.5,1.0), [1.0,1.5), [1.5,2.0), [2.0,3.0) us:
- P_b < 600 PE: 0.95, 0.61, 0.59, 0.64 (was 0.83, 0.65, 0.61, 0.64)
- P_b >= 600 PE: 0.99, 0.56, 0.42, 0.46 (was 0.82, 0.63, 0.48, 0.45)

In the same beam-quiet sample the value holds: sim/real is 2.8 +- 0.7 at 8-13 us and 2.6 +- 1.0 at 13-18 us (factors 0.35 and 0.39).  This leads to the following new late-light correction:

- P_b >= 600 PE: 0.37 at dt >= 8 us

The light checks in A1 round 2, found in section 3: Light check (round 1) in `technote_a1_round2.md`, should be replicated for `l_slow`, `l_tail`, and `l_comb80` with the corrected values.

### 2. Angle-dependant Correction

It was noted that if the longitudinal diffusion was too large in simulation then the transverse diffusion was likely also too large.  This was found to be true.  The correction for this is a drift and track slope dependant correction to simulated (neutrino) hits.  The following is the set of equations to implement the correction:

```python
k = np.where(np.isfinite(s), 1 / np.maximum(np.abs(s), 0.5)**2, 0) 
dk = d/1000
excess = deltaL0 + deltaL1*dk + k*(deltaT0 + deltaT1*dk)
rms_new = np.sqrt(np.maximum(rms**2 - excess, 0.25*(rms**2)))
```

Where d is the drift, and s is the local track slope.  For each hit we take the hits on the same plane in the event within 1.5 cm of it (straight-line distance, with positions wire x 0.3 cm and tick x 0.0549 cm), counting the hit itself. Only hits with a finite width and a charge between 0 and 10^6 are used. We fit the main direction of these points (the principal axis, so neither coordinate is treated as the dependent one) and use s = |dwire cm / ddrift cm|, capped at 50. If fewer than 5 hits lie within 1.5 cm, s is undefined and we set k = 0, so only the along-drift part is corrected. The neighborhood uses hits from any track on that plane, not only hits of the same track.


The deltas are measured per wire plane to be the following:

| Plane | deltaL0 | deltaL1 | deltaT0 | deltaT1 |
| --- | --- | --- | --- | --- |
| U | -0.486 | +0.301 | -0.380 | +1.230 |
| V | +1.024 | +0.425 | +0.899 | +1.065 |
| Y | -0.286 | +0.698 | -0.219 | +1.041 |

Similar to what was done with round 2 and 3, apply these corrections to the MicroBooNE open data, then run inference using the models trained on the uncorrected open data on the corrected open data to measure the drop in performance.  This result should be compared to the corrected `F_MEAS_3D` results.

### 3. Data/Corrected MC Comparisons

Now that we have made many corrections to the Open MicroBooNE data to make the simulated parts more data-like, we should check to see how data-like the corrected open data is.

#### Data / Corrected MC Classification

For each 2D gauss hit, the backbone models are fed integral, rms (width), plane number, wire number, and time tick.  Train three boosted decision trees to classify hits from real data versus:
1. hits from the open MicroBooNE data
2. hits from the open MicroBooNE data with the `F_MEAS_3D` corrections
3. hits from the open MicroBooNE data with the angle dependent width corrections

Once the BDTs are trained, run inference with the following configurations:
1. The first BDT on a selection of real data and open MicroBooNE data
2. The second BDT on a selection of real data and open MicroBooNE data with the new `F_MEAS_3D` corrections
3. The third BDT on a selection of real data and open MicroBooNE data with the angle dependent width corrections
4. The first BDT on a selection of open MicroBooNE data with the new `F_MEAS_3D` corrections
5. The first BDT on a selection of open MicroBooNE data with the angle dependent width corrections

For configurations 1, 2, and 3 report the ROC curve AUC.  For configurations 3 and 4 plot the classification score distribution.

