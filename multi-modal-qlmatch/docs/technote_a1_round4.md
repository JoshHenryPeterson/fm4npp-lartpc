# Tech note: A1 data/sim robustness, round 4 (bug-fixed corrections, angle-dependent width, data/corrected-MC BDTs)

Date: 2026-12-03. Inference only (Parts 1 and 2); Part 3 trains boosted decision trees on CPU. No models were trained.

Plans:
- `docs/a1_check_round_4_preplan.md` (requests)
- `docs/a1_check_round_4_plan.md` (implementation plan)

Raw outputs: `fm4npp-lartpc-work/a1r4/`
- `part1/summary.{md,json}`, `part1/gate_full.txt` (Part 1)
- `part2/summary.{md,json}` (Part 2)
- `bdt/{wcnu,cosmic}/summary.md`, `metrics.json`, `bdt/hits_*.npz`, `bdt/splits.npz` (Part 3)
- `eval/<run>/metrics.json` (per-run evaluation outputs), `figures/`, `STATUS`, `logs/`

## Summary

**Part 1: bug-fixed corrections (inference only, 6 existing models, 3 seeds each).** Δ is relative to the nominal pass of the same job; old = round-2 tables rerun in this round, new = bug-fixed tables.
- **The bug-fixed width table is slightly harsher.**
  - **CL:** T1 charge-weighted Δ −0.2877 → **−0.3177** (new − old −0.0300 ± 0.0034); T2 (all events) Δ −0.0554 → **−0.0640** (−0.0086 ± 0.0012).
  - **C + XF:** T1 Δ −0.0375 → **−0.0401** (−0.0025 ± 0.0001); T2 Δ −0.0035 → **−0.0037** (−0.0002 ± 0.0000).
- **The change comes from the collection plane.** CL with Y only: Δ T1 −0.1680 → **−0.1909** (new − old −0.0229 ± 0.0024); with U and V only: −0.0799 → −0.0794 (+0.0005). In the table, the Y factors fall by 0.006 to 0.010 in drift bins 1 to 4 and rise by 0.004 in bin 5; V changes by at most 0.003 and U by at most 0.005.
- **The bug-fixed slow-light factors change nothing that is visible.** `l_comb80` T1 Δ: CL −0.0010 → −0.0010; C + XF −0.0099 → **−0.0097** (+0.0002 ± 0.0000). T2 Δ changes by 0.0001 or less (all and bright events). `l_tail` was not rerun (its factor 0.37 is unchanged).
- **Reproduction.** All 60 comparisons of nominal, old `w_meas3d`, old `l_slow` and old `l_comb80` against `a1r2/full` and `a1l1/full` agree to ≤ 0.00007 (tolerances 0.002 in T1, 0.001 in T2).

**Part 2: angle- and drift-dependent width correction `w_angle`.**
- **`w_angle` is harsher than the bug-fixed `F_MEAS_3D` for both models in T1, and about equal in T2.**
  - **CL:** T1 Δ **−0.3636 ± 0.0080** against −0.3177 ± 0.0196 for `w_meas3dv2` (paired difference −0.0459 ± 0.0118); T2 Δ −0.0634 against −0.0640 (paired +0.0006 ± 0.0025).
  - **C + XF:** T1 Δ **−0.0554 ± 0.0036** against −0.0401 ± 0.0030 (paired −0.0153 ± 0.0006); T2 Δ −0.0046 against −0.0037.
- **The V plane carries the difference.** CL per-plane T1 Δ for `w_angle` against `w_meas3dv2`: U −0.3120 vs −0.3493, V **−0.4317** vs −0.2839, Y −0.3518 vs −0.3224. C + XF: U −0.0380 vs −0.0486, V **−0.0842** vs −0.0291, Y −0.0461 vs −0.0427.
- **The along-drift term alone** (`w_angle_L`, k = 0) costs CL −0.2065 and C + XF −0.0199 in T1; the slope-dependent term accounts for the rest.
- **Agreement of the mean correction with `F_MEAS_3D_V2`.** Mean `w_angle` factor minus table value, over the six drift bins: Y −0.014 to +0.010; U +0.013 to +0.036; V **−0.092 to −0.069**. At the cathode bin the V difference is −0.085 (inside the ±0.10 soft check).

**Part 3: data / corrected-MC classification (Wire-Cell ν hits, one training seed).**
- **AUC, real vs open:** config 1 (uncorrected) **0.630** (95% CI 0.560 to 0.696); config 2 (`F_MEAS_3D`-corrected) **0.575** (0.508 to 0.645); config 3 (angle-corrected) **0.568** (0.503 to 0.636). The paired reductions are +0.055 (95% CI 0.012 to 0.096) and +0.063 (0.025 to 0.096).
- **The control is at the floor:** real `ext` against non-ν overlay hits gives AUC 0.504 (95% CI 0.497 to 0.511).
- **Corrections move the open data towards real along BDT 1's direction.** BDT 1 AUC against the real test hits: 0.630 (open), 0.595 (`open_fm3d`), 0.592 (`open_angle`). The mean score is 0.318 (open), 0.346, 0.348, against 0.422 for real.
- **The remaining separation does not use the width.** Permutation importance of `rms` is −0.0073 (BDT 2) and −0.0064 (BDT 3), against +0.0684 in BDT 1; `tick` and `wire` carry it. The no-position BDT 1′ (uncorrected) gives AUC 0.539.
- **The real test set is small:** 25 beam-on events (70 of 1,041 beam-on events have a Wire-Cell ν hit). The two correction methods are not separated by this test (AUC 0.575 vs 0.568, bootstrap SD about 0.034). The rule for extra training seeds was not met (AUC differences are 2.6 and 3.4 times their bootstrap SD), so one seed was run.

## 1. Setup

- **Models:** the 6 existing multi-task models used in rounds 2 and 3: qlfm-M CL and qlfm-M C + XF, `finetune/f0.01`, seeds 0, 1, 2 (`neutrinoGPU/yuhw/fm4npp-lartpc-work/s3/mt/qlfm_M_{CL,C_xf}/finetune/f0.01_s{0,1,2}`). Not retrained.
- **Test events:** T1 uses 10,000 events, T2 uses 6,568 events, of which 4,673 are bright (same in all 6 runs).
- **Evaluation command** (one job per model; Part 1 and Part 2 variants share one nominal pass):

```
python -m qlfm.eval_perturb --run <model>/finetune/f0.01_s<seed> --tasks hit,evt_nu \
  --variants w_meas3d,w_meas3dv2,w_meas3dv2_Y,w_meas3dv2_UV,w_angle,w_angle_L,w_angle_Y,w_angle_UV,\
l_slow,l_slow_v2,l_comb80,l_comb80_v2 \
  --save-preds nominal,w_meas3dv2,w_meas3dv2_Y,w_meas3dv2_UV,w_angle,w_angle_Y,w_angle_UV,\
l_comb80_v2 \
  --n-boot 1000 --workers 10 --out a1r4/eval/<run>
```

- **Metrics:** as in rounds 2 and 3.
  - **T1:** ν/cosmic hit F1, charge-weighted (in-run score) and per-event median (paper definition, from saved predictions).
  - **T2:** ν-event AUC, all events and the bright subset (native 3–6 µs PE ≥ 200).
- **Uncertainties:** mean ± seed SD (ddof = 1) over 3 seeds. Per-seed bootstrap 95% CIs (1,000 resamples of events) are in Appendix A. Part 3 has one training seed; its CIs are event bootstraps (1,000 resamples, hits kept with their event).
- **Old and new tables.** The old tables are kept so that round-2 and round-3 results keep their meaning. The new ones are added as new names (suffix `v2`).

### 1.1 Variants

Width factors at the six drift-bin centres (ticks from the anode: 388, 1165, 1941, 2718, 3494, 4271). Factors multiply `hit_rms` of simulated-ν hits only.

| Plane | `F_MEAS_3D` (old, round 2) | `F_MEAS_3D_V2` (`meas3dv2`, new) |
|---|---|---|
| Y | 1.000, 0.967, 0.941, 0.926, 0.915, 0.903 | 1.000, 0.961, 0.931, 0.917, 0.906, 0.907 |
| V | 1.000, 0.980, 0.954, 0.938, 0.942, 0.941 | 1.000, 0.982, 0.954, 0.938, 0.943, 0.938 |
| U | 1.000, 0.960, 0.922, 0.907, 0.892, 0.880 | 1.000, 0.957, 0.926, 0.909, 0.887, 0.885 |

The new Y table is not monotonic (0.906 → 0.907 in the last bin).

Slow-light factors (real/sim, applied to all ophits of flash events), by dt = t − t_b window:

| P_b class | dt window (µs) | `slow` (old) | `slow_v2` (new) |
|---|---|---|---|
| < 600 PE | 0.5–1.0, 1.0–1.5, 1.5–2.0, 2.0–3.0 | 0.83, 0.65, 0.61, 0.64 | 0.95, 0.61, 0.59, 0.64 |
| ≥ 600 PE | 0.5–1.0, 1.0–1.5, 1.5–2.0, 2.0–3.0 | 0.82, 0.63, 0.48, 0.45 | 0.99, 0.56, 0.42, 0.46 |

The late-light factor (`tail`: 0.37 for dt ≥ 8 µs and P_b ≥ 600 PE) already equals the preplan value, so `l_tail` is not rerun.

| Variant | Definition |
|---|---|
| `w_meas3d` | old table, all planes (reproduction) |
| `w_meas3dv2`, `w_meas3dv2_Y`, `w_meas3dv2_UV` | new table on all planes, on Y only, on U and V only |
| `w_angle` | angle- and drift-dependent correction, all planes (section 1.2) |
| `w_angle_L` | same with k forced to 0 (along-drift term only) |
| `w_angle_Y`, `w_angle_UV` | `w_angle` on Y only, on U and V only |
| `l_slow`, `l_comb80` | old slow factors (reproduction); `l_comb80` = `scale80` + `slow` + `tail` |
| `l_slow_v2`, `l_comb80_v2` | new slow factors; `l_comb80_v2` = `scale80` + `slow_v2` + `tail` |

### 1.2 Angle correction

For a simulated-ν hit with width `rms` (ticks), drift `d = max(tick − 830, 0)` (ticks) and plane p:

```
k      = where(isfinite(s), 1 / max(|s|, 0.5)**2, 0)
dk     = d / 1000
excess = dL0[p] + dL1[p]*dk + k*(dT0[p] + dT1[p]*dk)            # ticks^2
rms_new = sqrt(max(rms**2 - excess, 0.25*rms**2))                # floor: rms_new >= rms/2
```

| Plane | dL0 | dL1 | dT0 | dT1 |
|---|---|---|---|---|
| U | −0.486 | +0.301 | −0.380 | +1.230 |
| V | +1.024 | +0.425 | +0.899 | +1.065 |
| Y | −0.286 | +0.698 | −0.219 | +1.041 |

Local slope `s`:
- The neighbourhood set is all hits on the same plane of the same event with finite `rms` and 0 < integral < 10^6, whether ν or cosmic.
- Positions are wire × 0.3 cm and tick × 0.0549 cm. Neighbours are the set members within 1.5 cm, including the hit itself if it is in the set.
- With fewer than 5 neighbours, s is undefined (NaN), so k = 0 and only the along-drift term applies.
- Otherwise s = min(|e_w / e_d|, 50) for the principal axis (e_w, e_d) of the unweighted 2 × 2 covariance of the neighbour positions (s = 50 if e_d = 0).
- Choices not fixed by the preplan: the covariance is unweighted; d is clamped at 0; negative excess broadens the hit (kept as written); a ν hit with non-finite `rms` is unchanged.

Units: `d` and `rms` are in ticks, so the deltas are in ticks². Check (Y, cathode, k = 0, rms = 4 ticks): excess 2.69 ticks², width factor 0.91, which matches the Y table at the cathode (0.907).

### 1.3 Acceptance gates (stage 0, job 7904345, 1 node)

| Gate | Outcome |
|---|---|
| 1. unit tests | passed (log: 23 passed in 6.9 s) |
| 2. width reproduction (smoke, 512 events, 1 CL and 1 C + XF model) | passed: nominal and old `w_meas3d` T1 within 4 × 10^-4 of round 2 on the same 261 events (tolerance 1 × 10^-3) |
| 3. light | passed: PE ratios of `l_slow_v2` and `l_comb80_v2` equal the definitions; outer windows of `l_slow` and `l_comb80` unchanged |
| 4. angle correction | passed: diagnostics reported; soft check passed (cathode bin, smoke, mean `w_angle` factor against the table: U 0.923 vs 0.885, V 0.851 vs 0.938, Y 0.898 vs 0.907). The production-vs-reference slope check on 20 events is not in the logs I read. **Eval slowdown with slopes 2.69× (6 s vs 2 s per pass), above the 1.5× limit (warning), so stage 1 used `--workers 10`** (the smoke used 7) |
| 5. BDT dump smoke (20 events per sample) | passed: columns, equal lengths, real-data widths unchanged, corrected widths differ only on simulated-ν hits, no subrun shared between parts; truth `is_sim_nu` differs from `wc_nu` as intended |
| 6. `qsub`/`qdel` from a compute node | ok |

`GATE_OK` was written on 2026-12-01 13:22.

## 2. Part 1: bug-fixed corrections

### 2.1 Width (Δ vs nominal; nominal row = absolute score)

Mean ± seed SD over 3 seeds. Rows `w_meas3d` use the old table (rerun here), `w_meas3dv2*` the new one. (The old → new tables below use the stored per-run Δ, so a seed SD can differ from this table in the fourth decimal.)

**qlfm-M CL**

| variant | T1 charge-wtd | T1 evt-median | T2 all | T2 bright (pe_win >= 200) |
| --- | --- | --- | --- | --- |
| nominal | 0.9185 ± 0.0002 | 0.9217 ± 0.0007 | 0.9932 ± 0.0028 | 0.9882 ± 0.0035 |
| w_meas3d | −0.2877 ± 0.0165 | −0.3283 ± 0.0198 | −0.0554 ± 0.0081 | −0.0778 ± 0.0195 |
| w_meas3dv2 | −0.3177 ± 0.0196 | −0.3752 ± 0.0253 | −0.0640 ± 0.0092 | −0.0907 ± 0.0225 |
| w_meas3dv2_Y | −0.1909 ± 0.0182 | −0.2080 ± 0.0151 | −0.0266 ± 0.0081 | −0.0413 ± 0.0156 |
| w_meas3dv2_UV | −0.0794 ± 0.0035 | −0.0960 ± 0.0026 | −0.0020 ± 0.0010 | −0.0031 ± 0.0013 |

New − old `w_meas3dv2` − `w_meas3d` (T1 charge-wtd, per seed paired): −0.0300 ± 0.0034; T2: −0.0086 ± 0.0012

Additivity (T1 charge-wtd), `w_meas3dv2`: ΔY + ΔUV = −0.2703 ± 0.0152 vs Δall = −0.3177 ± 0.0196; per seed ΔY+ΔUV-Δall = +0.0393, +0.0538, +0.0492

**qlfm-M C + XF**

| variant | T1 charge-wtd | T1 evt-median | T2 all | T2 bright (pe_win >= 200) |
| --- | --- | --- | --- | --- |
| nominal | 0.8593 ± 0.0017 | 0.8622 ± 0.0015 | 0.9899 ± 0.0005 | 0.9689 ± 0.0004 |
| w_meas3d | −0.0375 ± 0.0030 | −0.0459 ± 0.0038 | −0.0035 ± 0.0003 | −0.0089 ± 0.0006 |
| w_meas3dv2 | −0.0401 ± 0.0030 | −0.0484 ± 0.0039 | −0.0037 ± 0.0003 | −0.0096 ± 0.0006 |
| w_meas3dv2_Y | −0.0259 ± 0.0018 | −0.0314 ± 0.0032 | −0.0023 ± 0.0003 | −0.0062 ± 0.0007 |
| w_meas3dv2_UV | −0.0141 ± 0.0008 | −0.0204 ± 0.0017 | −0.0008 ± 0.0002 | −0.0020 ± 0.0004 |

New − old `w_meas3dv2` − `w_meas3d` (T1 charge-wtd, per seed paired): −0.0025 ± 0.0001; T2: −0.0002 ± 0.0000

Additivity (T1 charge-wtd), `w_meas3dv2`: ΔY + ΔUV = −0.0401 ± 0.0024 vs Δall = −0.0401 ± 0.0030; per seed ΔY+ΔUV-Δall = +0.0006, −0.0006, +0.0001

Old → new for the plane subsets. The old Y-only and U,V-only values are the round-2 values from `a1r2/full` (T1 charge-weighted and T2 all events; those runs have no bright-subset entry for these variants). Mean ± seed SD of the Δ; the "new − old" columns are paired per seed.

**qlfm-M CL**

| subset | T1 charge-wtd old | T1 new | T1 new − old | T2 all old | T2 new | T2 new − old |
|---|---|---|---|---|---|---|
| all planes | −0.2877 ± 0.0164 | −0.3177 ± 0.0196 | −0.0300 ± 0.0034 | −0.0554 ± 0.0081 | −0.0640 ± 0.0092 | −0.0086 ± 0.0012 |
| Y only | −0.1680 ± 0.0158 | −0.1909 ± 0.0182 | −0.0229 ± 0.0024 | −0.0229 ± 0.0070 | −0.0266 ± 0.0081 | −0.0037 ± 0.0011 |
| U, V only | −0.0799 ± 0.0035 | −0.0794 ± 0.0035 | +0.0005 ± 0.0000 | −0.0020 ± 0.0009 | −0.0020 ± 0.0010 | +0.0000 ± 0.0000 |

**qlfm-M C + XF**

| subset | T1 charge-wtd old | T1 new | T1 new − old | T2 all old | T2 new | T2 new − old |
|---|---|---|---|---|---|---|
| all planes | −0.0375 ± 0.0030 | −0.0401 ± 0.0030 | −0.0025 ± 0.0002 | −0.0035 ± 0.0003 | −0.0037 ± 0.0003 | −0.0002 ± 0.0000 |
| Y only | −0.0234 ± 0.0017 | −0.0259 ± 0.0018 | −0.0025 ± 0.0001 | −0.0022 ± 0.0003 | −0.0023 ± 0.0003 | −0.0001 ± 0.0000 |
| U, V only | −0.0142 ± 0.0008 | −0.0141 ± 0.0008 | +0.0001 ± 0.0000 | −0.0008 ± 0.0002 | −0.0008 ± 0.0002 | +0.0000 ± 0.0000 |

Reading: the new − old change is almost all in the Y-only variant. The U and V table values hardly changed (U by at most 0.005, V by at most 0.003).

![Part 1: width test, T1 (charge-weighted, left) and T2 (all events, right) Δ vs nominal, old (grey) and bug-fixed (colour) table. Old bars are shown only for all planes (this round's rerun). Mean over 3 seeds; error bars = seed SD.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p1_width.pdf)

### 2.2 Per-plane T1 (Δ vs nominal on the plane)

Charge-weighted (in-run) and per-event median, bug-fixed table. Subsets: all planes, Y only, U and V only.

**qlfm-M CL**

Charge-weighted (in-run; Δ vs nominal on the same plane):

| plane | nominal | w_meas3dv2 Δ | w_meas3dv2_Y Δ | w_meas3dv2_UV Δ |
|---|---|---|---|---|
| U | 0.9013 ± 0.0002 | −0.3493 ± 0.0166 | −0.1183 ± 0.0169 | −0.2016 ± 0.0076 |
| V | 0.9016 ± 0.0009 | −0.2839 ± 0.0145 | −0.1394 ± 0.0150 | −0.0619 ± 0.0067 |
| Y | 0.9486 ± 0.0001 | −0.3224 ± 0.0263 | −0.3110 ± 0.0238 | −0.0081 ± 0.0005 |

Per-event median F1 (npz; paper definition; Δ vs nominal):

| plane | nominal | w_meas3dv2 Δ | w_meas3dv2_Y Δ | w_meas3dv2_UV Δ |
|---|---|---|---|---|
| U | 0.8927 ± 0.0007 | −0.5037 ± 0.0190 | −0.0956 ± 0.0103 | −0.2791 ± 0.0119 |
| V | 0.8964 ± 0.0007 | −0.3343 ± 0.0167 | −0.1107 ± 0.0069 | −0.0774 ± 0.0081 |
| Y | 0.9712 ± 0.0003 | −0.3598 ± 0.0446 | −0.3510 ± 0.0328 | −0.0035 ± 0.0002 |

**qlfm-M C + XF**

Charge-weighted (in-run; Δ vs nominal on the same plane):

| plane | nominal | w_meas3dv2 Δ | w_meas3dv2_Y Δ | w_meas3dv2_UV Δ |
|---|---|---|---|---|
| U | 0.8391 ± 0.0025 | −0.0486 ± 0.0055 | −0.0166 ± 0.0015 | −0.0308 ± 0.0029 |
| V | 0.8435 ± 0.0032 | −0.0291 ± 0.0013 | −0.0124 ± 0.0007 | −0.0156 ± 0.0003 |
| Y | 0.8907 ± 0.0005 | −0.0427 ± 0.0026 | −0.0457 ± 0.0036 | +0.0006 ± 0.0002 |

Per-event median F1 (npz; paper definition; Δ vs nominal):

| plane | nominal | w_meas3dv2 Δ | w_meas3dv2_Y Δ | w_meas3dv2_UV Δ |
|---|---|---|---|---|
| U | 0.8193 ± 0.0018 | −0.0758 ± 0.0090 | −0.0210 ± 0.0021 | −0.0515 ± 0.0056 |
| V | 0.8307 ± 0.0044 | −0.0416 ± 0.0033 | −0.0147 ± 0.0015 | −0.0259 ± 0.0029 |
| Y | 0.9333 ± 0.0013 | −0.0400 ± 0.0016 | −0.0430 ± 0.0029 | +0.0007 ± 0.0007 |

Old → new per-plane Δ for the all-planes variant (old from `a1r2/full`; charge-weighted from the in-run per-plane scores, per-event median from `t1_npz.json`):

**qlfm-M CL**

| plane | T1 charge-wtd Δ old | new | T1 evt-median Δ old | new |
|---|---|---|---|---|
| U | −0.3286 ± 0.0137 | −0.3493 ± 0.0166 | −0.4699 ± 0.0153 | −0.5037 ± 0.0190 |
| V | −0.2566 ± 0.0119 | −0.2839 ± 0.0145 | −0.2974 ± 0.0138 | −0.3343 ± 0.0167 |
| Y | −0.2827 ± 0.0223 | −0.3224 ± 0.0263 | −0.2881 ± 0.0336 | −0.3598 ± 0.0446 |

**qlfm-M C + XF**

| plane | T1 charge-wtd Δ old | new | T1 evt-median Δ old | new |
|---|---|---|---|---|
| U | −0.0471 ± 0.0056 | −0.0486 ± 0.0055 | −0.0737 ± 0.0094 | −0.0758 ± 0.0090 |
| V | −0.0274 ± 0.0013 | −0.0291 ± 0.0013 | −0.0393 ± 0.0029 | −0.0416 ± 0.0033 |
| Y | −0.0385 ± 0.0025 | −0.0427 ± 0.0026 | −0.0357 ± 0.0013 | −0.0400 ± 0.0016 |

![Part 1: per-plane T1 (charge-weighted) Δ vs nominal on the same plane, bug-fixed table: Y only, U and V only, all planes. Mean over 3 seeds; error bars = seed SD.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p1_width_plane.pdf)

### 2.3 Light

Δ vs nominal; nominal row = absolute score. `l_slow` and `l_comb80` use the old slow factors (rerun), `*_v2` the new ones. `l_tail` is not rerun; its round-2 row is quoted from `a1l1/full` below each table.

**qlfm-M CL**

| variant | T1 charge-wtd | T1 evt-median | T2 all | T2 bright (pe_win >= 200) |
| --- | --- | --- | --- | --- |
| nominal | 0.9185 ± 0.0002 | 0.9217 ± 0.0007 | 0.9932 ± 0.0028 | 0.9882 ± 0.0035 |
| l_slow | −0.0003 ± 0.0000 | −0.0006 ± 0.0001 | +0.0001 ± 0.0002 | +0.0006 ± 0.0006 |
| l_slow_v2 | −0.0003 ± 0.0000 | −0.0006 ± 0.0002 | +0.0001 ± 0.0002 | +0.0005 ± 0.0006 |
| l_comb80 | −0.0010 ± 0.0001 | −0.0020 ± 0.0003 | +0.0001 ± 0.0003 | +0.0005 ± 0.0008 |
| l_comb80_v2 | −0.0010 ± 0.0001 | −0.0019 ± 0.0003 | +0.0001 ± 0.0003 | +0.0005 ± 0.0008 |

New − old `l_slow_v2` − `l_slow`: T1 +0.0000 ± 0.0000; T2 −0.0000 ± 0.0000; T2 bright −0.0000 ± 0.0000

New − old `l_comb80_v2` − `l_comb80`: T1 +0.0000 ± 0.0000; T2 −0.0000 ± 0.0000; T2 bright −0.0000 ± 0.0000

`l_tail` (round 2, not rerun, from `a1l1/full`): T1 Δ −0.0000 ± 0.0000, T2 Δ +0.0000 ± 0.0000, T2 bright Δ −0.0002 ± 0.0005

**qlfm-M C + XF**

| variant | T1 charge-wtd | T1 evt-median | T2 all | T2 bright (pe_win >= 200) |
| --- | --- | --- | --- | --- |
| nominal | 0.8593 ± 0.0017 | 0.8622 ± 0.0015 | 0.9899 ± 0.0005 | 0.9689 ± 0.0004 |
| l_slow | −0.0035 ± 0.0003 | −0.0057 ± 0.0004 | +0.0003 ± 0.0000 | +0.0007 ± 0.0003 |
| l_slow_v2 | −0.0033 ± 0.0004 | −0.0055 ± 0.0005 | +0.0003 ± 0.0000 | +0.0007 ± 0.0002 |
| l_comb80 | −0.0099 ± 0.0002 | −0.0154 ± 0.0011 | −0.0001 ± 0.0001 | −0.0000 ± 0.0004 |
| l_comb80_v2 | −0.0097 ± 0.0002 | −0.0151 ± 0.0012 | −0.0001 ± 0.0001 | −0.0001 ± 0.0004 |

New − old `l_slow_v2` − `l_slow`: T1 +0.0002 ± 0.0000; T2 −0.0000 ± 0.0000; T2 bright −0.0000 ± 0.0000

New − old `l_comb80_v2` − `l_comb80`: T1 +0.0002 ± 0.0000; T2 +0.0000 ± 0.0000; T2 bright −0.0000 ± 0.0000

`l_tail` (round 2, not rerun, from `a1l1/full`): T1 Δ +0.0001 ± 0.0001, T2 Δ −0.0002 ± 0.0001, T2 bright Δ −0.0004 ± 0.0002

T2 by native P_b class (Δ vs nominal), CL:

| variant | P_b < 600 PE | P_b >= 600 PE |
|---|---|---|
| l_slow | −0.0001 ± 0.0005 | +0.0011 ± 0.0013 |
| l_slow_v2 | −0.0001 ± 0.0004 | +0.0011 ± 0.0013 |
| l_comb80 | −0.0004 ± 0.0009 | +0.0013 ± 0.0014 |
| l_comb80_v2 | −0.0004 ± 0.0009 | +0.0013 ± 0.0014 |

T2 by native P_b class (Δ vs nominal), C + XF:

| variant | P_b < 600 PE | P_b >= 600 PE |
|---|---|---|
| l_slow | +0.0001 ± 0.0001 | +0.0007 ± 0.0004 |
| l_slow_v2 | +0.0001 ± 0.0001 | +0.0007 ± 0.0003 |
| l_comb80 | −0.0006 ± 0.0002 | −0.0004 ± 0.0012 |
| l_comb80_v2 | −0.0006 ± 0.0002 | −0.0004 ± 0.0012 |

Measured PE ratio after/before the correction by P_b class and dt window (first seed; windows dt = t − t_b: [−0.25, 0.5), [0.5, 3), [3, 8), [8, ∞) µs). The CL and C + XF first seeds give the same values. The bug-fixed factors change the [0.5, 3) µs ratio from 0.680 to 0.694 (dim) and from 0.532 to 0.533 (bright):

| variant | dim | bright |
|---|---|---|
| l_slow | [1.0, 0.6797, 1.0, 1.0] | [1.0, 0.5323, 1.0, 1.0] |
| l_slow_v2 | [1.0, 0.6936, 1.0, 1.0] | [1.0, 0.5333, 1.0, 1.0] |
| l_comb80 | [0.8, 0.5438, 1.0, 1.0] | [0.8, 0.4259, 1.0, 0.37] |
| l_comb80_v2 | [0.8, 0.5549, 1.0, 1.0] | [0.8, 0.4266, 1.0, 0.37] |

![Part 1: light test, T1 (charge-weighted, left) and T2 (all events, right) Δ vs nominal for `l_slow` and `l_comb80`, old (grey) and bug-fixed factors. Mean over 3 seeds; error bars = seed SD.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p1_light.pdf)

## 3. Part 2: angle-dependent width correction

### 3.1 `w_angle` against the bug-fixed `F_MEAS_3D`

Δ vs nominal; nominal row = absolute score. `w_meas3dv2` rows are from the same jobs, so the Δ are paired.

**qlfm-M CL**

| variant | T1 charge-wtd | T1 evt-median | T2 all | T2 bright (pe_win >= 200) |
| --- | --- | --- | --- | --- |
| nominal | 0.9185 ± 0.0002 | 0.9217 ± 0.0007 | 0.9932 ± 0.0028 | 0.9882 ± 0.0035 |
| w_angle | −0.3636 ± 0.0080 | −0.4424 ± 0.0161 | −0.0634 ± 0.0106 | −0.0902 ± 0.0236 |
| w_angle_L | −0.2065 ± 0.0069 | −0.2017 ± 0.0069 | −0.0299 ± 0.0064 | −0.0435 ± 0.0124 |
| w_angle_Y | −0.1507 ± 0.0105 | −0.1650 ± 0.0104 | −0.0193 ± 0.0062 | −0.0292 ± 0.0115 |
| w_angle_UV | −0.1262 ± 0.0050 | −0.1445 ± 0.0030 | −0.0046 ± 0.0022 | −0.0076 ± 0.0035 |
| w_meas3dv2 | −0.3177 ± 0.0196 | −0.3752 ± 0.0253 | −0.0640 ± 0.0092 | −0.0907 ± 0.0225 |
| w_meas3dv2_Y | −0.1909 ± 0.0182 | −0.2080 ± 0.0151 | −0.0266 ± 0.0081 | −0.0413 ± 0.0156 |
| w_meas3dv2_UV | −0.0794 ± 0.0035 | −0.0960 ± 0.0026 | −0.0020 ± 0.0010 | −0.0031 ± 0.0013 |

`w_angle` − `w_meas3dv2` (per seed paired Δ difference): T1 charge-wtd −0.0459 ± 0.0118; T2 +0.0006 ± 0.0025; T2 bright +0.0004 ± 0.0029

Additivity (T1 charge-wtd), `w_angle`: ΔY + ΔUV = −0.2769 ± 0.0058 vs Δall = −0.3636 ± 0.0080; per seed ΔY+ΔUV-Δall = +0.0824, +0.0894, +0.0882

**qlfm-M C + XF**

| variant | T1 charge-wtd | T1 evt-median | T2 all | T2 bright (pe_win >= 200) |
| --- | --- | --- | --- | --- |
| nominal | 0.8593 ± 0.0017 | 0.8622 ± 0.0015 | 0.9899 ± 0.0005 | 0.9689 ± 0.0004 |
| w_angle | −0.0554 ± 0.0036 | −0.0684 ± 0.0024 | −0.0046 ± 0.0003 | −0.0120 ± 0.0009 |
| w_angle_L | −0.0199 ± 0.0013 | −0.0251 ± 0.0021 | −0.0022 ± 0.0002 | −0.0059 ± 0.0006 |
| w_angle_Y | −0.0257 ± 0.0019 | −0.0315 ± 0.0031 | −0.0022 ± 0.0004 | −0.0056 ± 0.0007 |
| w_angle_UV | −0.0289 ± 0.0005 | −0.0379 ± 0.0019 | −0.0014 ± 0.0001 | −0.0038 ± 0.0007 |
| w_meas3dv2 | −0.0401 ± 0.0030 | −0.0484 ± 0.0039 | −0.0037 ± 0.0003 | −0.0096 ± 0.0006 |
| w_meas3dv2_Y | −0.0259 ± 0.0018 | −0.0314 ± 0.0032 | −0.0023 ± 0.0003 | −0.0062 ± 0.0007 |
| w_meas3dv2_UV | −0.0141 ± 0.0008 | −0.0204 ± 0.0017 | −0.0008 ± 0.0002 | −0.0020 ± 0.0004 |

`w_angle` − `w_meas3dv2` (per seed paired Δ difference): T1 charge-wtd −0.0153 ± 0.0006; T2 −0.0009 ± 0.0000; T2 bright −0.0023 ± 0.0005

Additivity (T1 charge-wtd), `w_angle`: ΔY + ΔUV = −0.0545 ± 0.0022 vs Δall = −0.0554 ± 0.0036; per seed ΔY+ΔUV-Δall = +0.0023, −0.0005, +0.0009

Additivity is not satisfied for CL with either correction (ΔY + ΔUV is less negative than Δall by 0.039 to 0.054 for `w_meas3dv2` and 0.082 to 0.089 for `w_angle`, per seed); for C + XF it holds within 0.003.

![Part 2: `w_angle` (colour) against the bug-fixed `F_MEAS_3D` (grey), T1 (charge-weighted, left) and T2 (all events, right) Δ vs nominal, all planes, Y only, U and V only. Mean over 3 seeds; error bars = seed SD.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p2_angle_vs_meas.pdf)

### 3.2 Per-plane T1

Δ vs nominal on the same plane (charge-weighted, then per-event median).

**qlfm-M CL**

Charge-weighted (in-run; Δ vs nominal on the same plane):

| plane | nominal | w_angle Δ | w_angle_Y Δ | w_angle_UV Δ | w_meas3dv2 Δ |
|---|---|---|---|---|---|
| U | 0.9013 ± 0.0002 | −0.3120 ± 0.0071 | −0.0882 ± 0.0105 | −0.1177 ± 0.0060 | −0.3493 ± 0.0166 |
| V | 0.9016 ± 0.0009 | −0.4317 ± 0.0122 | −0.1055 ± 0.0089 | −0.2900 ± 0.0129 | −0.2839 ± 0.0145 |
| Y | 0.9486 ± 0.0001 | −0.3518 ± 0.0154 | −0.2535 ± 0.0128 | −0.0196 ± 0.0014 | −0.3224 ± 0.0263 |

Per-event median F1 (npz; paper definition; Δ vs nominal):

| plane | nominal | w_angle Δ | w_angle_Y Δ | w_angle_UV Δ | w_meas3dv2 Δ |
|---|---|---|---|---|---|
| U | 0.8927 ± 0.0007 | −0.4120 ± 0.0070 | −0.0713 ± 0.0063 | −0.1496 ± 0.0063 | −0.5037 ± 0.0190 |
| V | 0.8964 ± 0.0007 | −0.6036 ± 0.0249 | −0.0855 ± 0.0065 | −0.4111 ± 0.0178 | −0.3343 ± 0.0167 |
| Y | 0.9712 ± 0.0003 | −0.4226 ± 0.0305 | −0.2594 ± 0.0168 | −0.0096 ± 0.0011 | −0.3598 ± 0.0446 |

**qlfm-M C + XF**

Charge-weighted (in-run; Δ vs nominal on the same plane):

| plane | nominal | w_angle Δ | w_angle_Y Δ | w_angle_UV Δ | w_meas3dv2 Δ |
|---|---|---|---|---|---|
| U | 0.8391 ± 0.0025 | −0.0380 ± 0.0046 | −0.0155 ± 0.0016 | −0.0210 ± 0.0021 | −0.0486 ± 0.0055 |
| V | 0.8435 ± 0.0032 | −0.0842 ± 0.0038 | −0.0115 ± 0.0005 | −0.0722 ± 0.0006 | −0.0291 ± 0.0013 |
| Y | 0.8907 ± 0.0005 | −0.0461 ± 0.0030 | −0.0467 ± 0.0040 | −0.0003 ± 0.0006 | −0.0427 ± 0.0026 |

Per-event median F1 (npz; paper definition; Δ vs nominal):

| plane | nominal | w_angle Δ | w_angle_Y Δ | w_angle_UV Δ | w_meas3dv2 Δ |
|---|---|---|---|---|---|
| U | 0.8193 ± 0.0018 | −0.0571 ± 0.0072 | −0.0202 ± 0.0030 | −0.0339 ± 0.0034 | −0.0758 ± 0.0090 |
| V | 0.8307 ± 0.0044 | −0.1300 ± 0.0068 | −0.0139 ± 0.0021 | −0.1147 ± 0.0012 | −0.0416 ± 0.0033 |
| Y | 0.9333 ± 0.0013 | −0.0437 ± 0.0018 | −0.0450 ± 0.0032 | +0.0001 ± 0.0007 | −0.0400 ± 0.0016 |

![Part 2: per-plane T1 (charge-weighted) Δ, `w_angle` against `w_meas3dv2`, all planes corrected. Mean over 3 seeds; error bars = seed SD.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p2_angle_plane.pdf)

### 3.3 Correction diagnostics

Computed on the simulated-ν hits of the test events (13,806,170 hits with finite `rms`; identical in every job).

- simulated-nu hits with finite rms: 13806170
- fraction with fewer than 5 neighbours (s undefined, k = 0): 0.1092
- fraction at the rms/2 floor: 0.0207; broadened (negative excess): 0.0859; s at the cap (50): 0.0284
- s quantiles (finite s): 0.01: 0.0464, 0.05: 0.285, 0.25: 1.19, 0.5: 2.41, 0.75: 5.41, 0.95: 28.2, 0.99: 50
- per plane (U V Y) floor fraction [0.0194, 0.0416, 0.0069], broadened fraction [0.2091, 0.0, 0.065]

Of these hits, 7.4% have |s| < 0.5 (along the drift), 31.1% have 0.5 ≤ |s| ≤ 2, 50.6% have |s| > 2 and 10.9% have s undefined.

Mean `rms_new / rms` per plane and drift bin, against the `F_MEAS_3D_V2` table (all slope classes). Columns b0 to b5 are the drift bins with centres 388, 1165, 1941, 2718, 3494, 4271 ticks (bracketed in the header).

| plane | b0 (388) | b1 (1165) | b2 (1941) | b3 (2718) | b4 (3494) | b5 (4271) |
|---|---|---|---|---|---|---|
| U w_angle | 1.013 | 0.982 | 0.958 | 0.938 | 0.923 | 0.910 |
| U table | 1.000 | 0.957 | 0.926 | 0.909 | 0.887 | 0.885 |
| V w_angle | 0.908 | 0.891 | 0.880 | 0.869 | 0.859 | 0.853 |
| V table | 1.000 | 0.982 | 0.954 | 0.938 | 0.943 | 0.938 |
| Y w_angle | 0.998 | 0.965 | 0.941 | 0.922 | 0.906 | 0.893 |
| Y table | 1.000 | 0.961 | 0.931 | 0.917 | 0.906 | 0.907 |

Mean `w_angle` factor minus table value, by bin 0 to 5: U +0.013, +0.025, +0.032, +0.029, +0.036, +0.025; V −0.092, −0.091, −0.074, −0.069, −0.084, −0.085; Y −0.002, +0.004, +0.010, +0.005, 0.000, −0.014.

Smoke versus full sample: the stage-0 smoke gave a cathode-bin V difference of −0.087 (0.851 vs 0.938). An earlier development run on about 40 events showed about 0.15 for V at the cathode; that value is not recorded in the result files and is quoted from the request. On the full sample the difference is −0.085, inside the 0.10 soft check.

The same factor split by slope class (|s| < 0.5 along the drift; 0.5 to 2; > 2 along the wire; undefined), with hit counts:

Plane U:

| class | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 | bin 5 |
|---|---|---|---|---|---|---|
| <0.5 | 0.995 (n=43420) | 0.877 (n=56293) | 0.795 (n=62212) | 0.738 (n=70790) | 0.695 (n=73167) | 0.651 (n=62562) |
| 0.5-2 | 1.010 (n=186111) | 0.972 (n=221579) | 0.944 (n=233729) | 0.923 (n=239616) | 0.906 (n=230535) | 0.891 (n=188208) |
| >2 | 1.019 (n=235472) | 1.003 (n=292948) | 0.991 (n=289218) | 0.981 (n=307076) | 0.974 (n=305942) | 0.968 (n=265859) |
| undefined | 1.014 (n=80314) | 1.005 (n=93868) | 0.997 (n=92248) | 0.991 (n=88238) | 0.986 (n=78610) | 0.982 (n=62816) |

Plane V:

| class | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 | bin 5 |
|---|---|---|---|---|---|---|
| <0.5 | 0.770 (n=48597) | 0.721 (n=60835) | 0.692 (n=65766) | 0.662 (n=70486) | 0.630 (n=69208) | 0.616 (n=59025) |
| 0.5-2 | 0.895 (n=209406) | 0.875 (n=246187) | 0.861 (n=252750) | 0.849 (n=263397) | 0.840 (n=253825) | 0.832 (n=201892) |
| >2 | 0.928 (n=265531) | 0.921 (n=305700) | 0.914 (n=307885) | 0.909 (n=325283) | 0.905 (n=323329) | 0.901 (n=269904) |
| undefined | 0.952 (n=86246) | 0.947 (n=100350) | 0.943 (n=98310) | 0.939 (n=92133) | 0.934 (n=82413) | 0.929 (n=66134) |

Plane Y:

| class | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 | bin 5 |
|---|---|---|---|---|---|---|
| <0.5 | 0.974 (n=33228) | 0.876 (n=41037) | 0.805 (n=45066) | 0.750 (n=52857) | 0.705 (n=56065) | 0.661 (n=47258) |
| 0.5-2 | 0.994 (n=232329) | 0.956 (n=272337) | 0.930 (n=278449) | 0.910 (n=292169) | 0.893 (n=270378) | 0.880 (n=218620) |
| >2 | 1.000 (n=510830) | 0.973 (n=605200) | 0.952 (n=599260) | 0.937 (n=626752) | 0.924 (n=618647) | 0.913 (n=534926) |
| undefined | 1.001 (n=79407) | 0.982 (n=90598) | 0.969 (n=90082) | 0.959 (n=85995) | 0.949 (n=77013) | 0.941 (n=62244) |

Readings (derived from the tables above):
- The correction acts mainly on hits running along the drift (|s| < 0.5): mean factors fall to 0.62 (V), 0.65 (U) and 0.66 (Y) at the cathode bin (k = 4 there).
- V is the only plane whose mean factor is below the table in every bin, including the first (0.908 against 1.000). At bin 0 its class means are already 0.770, 0.895, 0.928 and 0.952 (by increasing |s|, then undefined); dL0 = +1.024 on V gives a positive excess at zero drift.
- U is broadened (negative excess) for 20.9% of its hits, V for none and Y for 6.5% (U has dL0 = −0.486 and dT0 = −0.380).

![Part 2: mean `rms_new/rms` against drift per plane for `w_angle` (all hits and by slope class) and the `F_MEAS_3D_V2` curve.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p2_factor_vs_drift.pdf)

![Part 2: distribution of the local slope |s| (capped at 50) for simulated-ν hits with s defined.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p2_slope_hist.pdf)

## 4. Part 3: data / corrected-MC classification

### 4.1 Samples and splits

Real data: `beam_on` of the round-1 corpus (`ub_r1/beam_on_p0`). Open data: `ub_r1/bnb_overlay_p0`, converted by the same chain. The corrected versions `open_fm3d` (`w_meas3dv2`) and `open_angle` (`w_angle`) use the same overlay events, with widths changed on simulated-ν hits only (real-data widths are never changed; gate 5). Features: `integral`, `rms`, `plane`, `wire`, `tick`.

Selection `wcnu` (main): Wire-Cell ν hits on both sides (`hit_wc_main` and the event-level WC flags). Selection `cosmic` (control): all `ext` hits against `bnb_overlay` hits with `is_sim_nu = 0`; only BDT 1 is trained there.

Events and hits in the dump (counted from `bdt/hits_*.npz` and `bdt/splits.npz`; parts 0, 1, 2 = train, validation, test, split by subrun):

| sample | events | hits | WC ν hits | events with ≥ 1 WC ν hit | train / val / test events | train / val / test events with WC ν hits |
|---|---|---|---|---|---|---|
| `beam_on` (real) | 1,041 | 17,163,031 | 54,193 | 70 | 515 / 211 / 315 | 32 / 13 / 25 |
| `ext` (real) | 1,248 | 19,800,873 | 14,177 | 27 | 620 / 238 / 390 | 16 / 4 / 7 |
| `bnb_overlay` (open) | 1,013 | 15,646,177 | 271,516 | 305 | 506 / 168 / 339 | 147 / 48 / 110 |

- **Wire-Cell-selected events.** In the dump, **70 of the 1,041 `beam_on` events** have at least one WC ν hit (54,193 hits); the test part has **25**. In `bnb_overlay`, 305 of 1,013 events have WC ν hits (test: 110).
- **The earlier 849 is not a beam-on number.** 849 equals the number of `bnb_overlay` events with simulated-ν hits (849 events with simulated-ν hits and 514,184 simulated-ν hits). The plan's "70 of 849" mixed two samples; the beam-on figures are 70 of 1,041. That the earlier 849 came from this overlay count is an inference from the match; it is not documented elsewhere.
- Hit counts in the `wcnu` selection (train / validation / test): real 24,756 / 11,076 / 18,361; open 139,671 / 39,564 / 92,281 (no subsampling). Test events: 25 real, 110 open. Of the 92,281 open test hits, 87,656 (95.0%) are simulated-ν hits.
- `cosmic` selection: 2,000,000 hits per class in each of train, validation and test (subsampling cap); test events 390 real (`ext`), 339 open.
- The cross-check against the published open-data test split (plan 3.1) is not in the outputs and was not done.

Training: `HistGradientBoostingClassifier`, learning rate 0.1, 63 leaf nodes, `plane` categorical, class-balanced weights, warm-started in steps of 50 iterations (up to 500) with early stopping on the validation log-loss. The validation log-loss was lowest at the first check (50 iterations) in every BDT, so all BDTs have 50 iterations:

| selection | training iterations kept | validation log-loss at 50, 100, 150 iterations |
|---|---|---|
| `wcnu` BDT 1 | 50 | 0.9432, 1.1314, 1.2827 |
| `wcnu` BDT 2 | 50 | 0.9868, 1.1578, 1.2729 |
| `wcnu` BDT 3 | 50 | 0.9621, 1.1319, 1.2797 |
| `wcnu` BDT 1′ | 50 | 0.7115, 0.7170, 0.7224 |
| `cosmic` BDT 1 | 50 | 0.6933, 0.6937, 0.6941 |

For the `wcnu` BDTs the validation loss is above ln 2 = 0.693 and rises with iterations, so the classifier does not generalise from the training events to the validation events (reading: few real events, 32 in training and 13 in validation, so event- or subrun-level differences dominate). The `cosmic` control is at ln 2.

### 4.2 AUCs

AUC = P(score of a real hit > score of an open hit) on the test part. Intervals are bootstrap over test events (1,000 resamples); differences are paired on the same resampled events.

| config | BDT | samples | AUC | 68% CI | 95% CI | AUC(1) − AUC(this), 68% CI | AUC(1) − AUC(this), 95% CI |
|---|---|---|---|---|---|---|---|
| config1 | 1 | real vs open | 0.6301 | [0.598, 0.665] | [0.560, 0.696] |  |  |
| config2 | 2 | real vs open_fm3d | 0.5750 | [0.540, 0.609] | [0.508, 0.645] | +0.0551 [0.034, 0.078] | [0.012, 0.096] |
| config3 | 3 | real vs open_angle | 0.5676 | [0.534, 0.601] | [0.503, 0.636] | +0.0625 [0.045, 0.082] | [0.025, 0.096] |
| BDT 1′ (no wire, tick) | 1′ | real vs open | 0.5391 | [0.509, 0.568] | [0.473, 0.596] | | |
| `cosmic` control | 1 | ext vs overlay non-ν | 0.5038 | [0.500, 0.508] | [0.497, 0.511] | | |

![Part 3: ROC curves for configurations 1 to 3 (Wire-Cell ν hits) and the `cosmic` control.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p3_roc.pdf)

**Extra seeds.** The plan trains 2 more seeds if an AUC difference is within 2× its bootstrap error. The differences are +0.0551 (bootstrap SD 0.0215, ratio 2.57) and +0.0625 (SD 0.0183, ratio 3.41), so the rule was not triggered and one seed was run. The 95% CIs of the AUCs themselves are wide (about ±0.07). There is no seed spread to quote.

### 4.3 Fixed classifier and score distributions

BDT 1 applied to the corrected open data (configurations 4 and 5). Fixed-classifier AUC is against the same real test hits; KS is the Kolmogorov–Smirnov distance to the real-data score distribution of BDT 1.

| config | samples | fixed-BDT 1 AUC | 68% CI | 95% CI | AUC(1) − this, 68% CI | mean score | frac > 0.5 | KS vs real |
|---|---|---|---|---|---|---|---|---|
| config1 (real) | BDT 1, real test hits | | | | | 0.4225 | 0.3731 | 0 |
| config1 (open) | BDT 1, open test hits | 0.6301 | [0.598, 0.665] | [0.560, 0.696] | | 0.3179 | 0.2257 | 0.1753 |
| config4 | open_fm3d | 0.5953 | [0.562, 0.631] | [0.523, 0.665] | +0.0348 [0.031, 0.039] | 0.3459 | 0.2660 | 0.1300 |
| config5 | open_angle | 0.5923 | [0.559, 0.629] | [0.521, 0.661] | +0.0378 [0.034, 0.042] | 0.3480 | 0.2689 | 0.1238 |

![Part 3: BDT score P(real) distributions (log y). Left: BDT 1 on real, open (config 1), `open_fm3d` (config 4) and `open_angle` (config 5). Middle: BDT 2 on real and `open_fm3d`. Right: BDT 3 on real and `open_angle`.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p3_scores.pdf)

Cross-check on the open side restricted to simulated-ν hits (BDT 1; truth `is_sim_nu = 1`):

| version | AUC real vs open sim-ν hits | 68% CI | mean score | frac > 0.5 | n hits |
|---|---|---|---|---|---|
| open | 0.6342 | [0.602, 0.669] | 0.3148 | 0.2232 | 87656 |
| open_fm3d | 0.5975 | [0.563, 0.633] | 0.3443 | 0.2657 | 87656 |
| open_angle | 0.5944 | [0.561, 0.630] | 0.3465 | 0.2687 | 87656 |

### 4.4 Per plane, importance, and position

Per-plane AUC (configurations 1 to 3, with 95% CI):

| plane | config1 AUC [95% CI] | config2 AUC [95% CI] | config3 AUC [95% CI] |
|---|---|---|---|
| U | 0.5607 [0.486, 0.635] | 0.5718 [0.501, 0.640] | 0.5430 [0.466, 0.619] |
| V | 0.6029 [0.533, 0.682] | 0.5505 [0.435, 0.646] | 0.5546 [0.468, 0.637] |
| Y | 0.6909 [0.593, 0.780] | 0.5994 [0.511, 0.702] | 0.5974 [0.508, 0.696] |

Permutation importance (AUC drop when the feature is shuffled in the test part):

| BDT | base AUC | integral | rms | plane | wire | tick |
|---|---|---|---|---|---|---|
| 1 | 0.6301 | −0.0127 | +0.0684 | +0.0185 | +0.0582 | +0.1029 |
| 2 | 0.5750 | −0.0022 | −0.0073 | +0.0085 | +0.0667 | +0.0928 |
| 3 | 0.5676 | −0.0020 | −0.0064 | +0.0030 | +0.0633 | +0.0854 |

BDT 1′ (no `wire` or `tick`; `integral`, `rms`, `plane` only; uncorrected open data): AUC 0.5391, 95% CI [0.473, 0.596].

Readings (not tested further):
- Both corrections reduce the separation (0.630 → 0.575 and 0.568), and the fixed BDT 1 also scores the corrected open data as more real-like (mean score 0.318 → 0.346 and 0.348, KS 0.175 → 0.130 and 0.124). The two corrections give nearly the same result. The 95% CIs of the three AUCs overlap; the paired AUC reductions exclude zero.
- After correction the BDT does not use `rms` (negative permutation importance); the remaining separation is carried by `tick` and `wire`. The `cosmic` control (0.504) is far below the `wcnu` AUCs of 0.57.
- The per-plane AUC drops on Y (0.691 → 0.599 and 0.597) and V (0.603 → 0.551 and 0.555); on U it goes 0.561 → 0.572 and 0.543. Per-plane 95% CIs are about ±0.07 to ±0.11 and overlap.
- Dropping `wire` and `tick` (BDT 1′, retrained) lowers the uncorrected AUC from 0.630 to 0.539, so a large part of BDT 1's separation needs the position features (topology, dead channels, energy spectrum), while `rms` also contributes (permutation +0.0684). BDT 1′ was not trained on the corrected data.

### 4.5 Width comparison (direct check)

Mean `rms` (ticks) of Wire-Cell ν hits per plane and drift bin (bins 0 to 5 as above) for real, open, `open_fm3d` and `open_angle`, with ratios to real. No per-cell uncertainties are in the output; the real-data cells hold 1,546 to 5,167 hits from only 70 events.

| plane/bin | n real | real | open | fm3d | angle | open/real | fm3d/real | angle/real |
|---|---|---|---|---|---|---|---|---|
| U0 | 2595 | 3.687 | 3.725 | 3.700 | 3.765 | 1.010 | 1.004 | 1.021 |
| U1 | 2186 | 4.154 | 4.235 | 4.061 | 4.181 | 1.019 | 0.978 | 1.007 |
| U2 | 3005 | 4.318 | 4.448 | 4.141 | 4.287 | 1.030 | 0.959 | 0.993 |
| U3 | 2914 | 4.475 | 4.710 | 4.302 | 4.451 | 1.052 | 0.961 | 0.995 |
| U4 | 2399 | 4.991 | 4.990 | 4.474 | 4.642 | 1.000 | 0.896 | 0.930 |
| U5 | 1718 | 4.784 | 5.114 | 4.548 | 4.702 | 1.069 | 0.951 | 0.983 |
| V0 | 2781 | 3.873 | 3.788 | 3.778 | 3.511 | 0.978 | 0.976 | 0.907 |
| V1 | 2718 | 3.760 | 4.204 | 4.123 | 3.817 | 1.118 | 1.096 | 1.015 |
| V2 | 4130 | 3.725 | 4.543 | 4.355 | 4.081 | 1.220 | 1.169 | 1.096 |
| V3 | 3574 | 4.068 | 4.868 | 4.597 | 4.309 | 1.197 | 1.130 | 1.059 |
| V4 | 2897 | 4.625 | 4.894 | 4.635 | 4.312 | 1.058 | 1.002 | 0.932 |
| V5 | 1546 | 4.593 | 5.185 | 4.880 | 4.498 | 1.129 | 1.063 | 0.979 |
| Y0 | 2688 | 3.401 | 3.278 | 3.257 | 3.264 | 0.964 | 0.958 | 0.960 |
| Y1 | 3932 | 3.429 | 3.737 | 3.591 | 3.615 | 1.090 | 1.047 | 1.054 |
| Y2 | 5167 | 3.532 | 4.036 | 3.773 | 3.814 | 1.143 | 1.068 | 1.080 |
| Y3 | 3797 | 4.058 | 4.414 | 4.057 | 4.089 | 1.088 | 1.000 | 1.008 |
| Y4 | 3664 | 4.337 | 4.498 | 4.096 | 4.111 | 1.037 | 0.944 | 0.948 |
| Y5 | 2482 | 4.293 | 4.758 | 4.320 | 4.287 | 1.108 | 1.006 | 0.998 |

Derived from the table (mean over the 18 cells of |ratio − 1|; mean signed ratio − 1): open 0.079 (+0.073); `open_fm3d` 0.054 (+0.012); `open_angle` 0.040 (−0.002). By plane (mean |ratio − 1| for open, `open_fm3d`, `open_angle`): U 0.030, 0.043, 0.021; V 0.124, 0.081, 0.059; Y 0.084, 0.037, 0.039. In U, `open_fm3d` overshoots (mean ratio − 1 = −0.042); in V, `open_angle` is closer to real than `open_fm3d`; in Y the two corrections agree.

![Part 3: mean hit `rms` (ticks) of Wire-Cell ν hits against drift per plane: real, open, `open_fm3d`, `open_angle`.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r4/figures/p3_rms_vs_drift.pdf)

## 5. Caveats

- **All corrections act on simulated-ν hits only.** Cosmic hits in the overlay are real data and are never changed.
- **The light corrections act on all ophits of flash events** (simulated ophits are not labelled), as in rounds 1 to 3.
- **The slope comes from a 1.5 cm neighbourhood that includes hits from other tracks.** Near vertices and in dense cosmic regions it is a mixture; 10.9% of ν hits have too few neighbours and get only the along-drift term. The slope-class tables above show how the factor depends on it.
- **The real-data sample is small.** 1,041 beam-on events in the dump, of which 70 have WC ν hits and 25 are in the test part. The `wcnu` AUCs carry event-bootstrap SDs of about 0.034. One training seed only; the validation loss shows the BDTs overfit to training events (section 4.1).
- **Wire-Cell selection efficiency may differ between real data and overlay,** which affects the `wcnu` comparison. The open-side WC ν selection also contains some non-ν hits (5.0% of open test hits are not simulated-ν).
- **A BDT can separate samples by topology** through `wire` and `tick` (energy spectrum, dead channels), not only by hit shape. The `cosmic` control and the no-position ablation bound this, but the ablation was run on the uncorrected data only.
- **Round-3 models used the old tables** (plan item 0.11). The round-3 `d_real` domain contains the old `F_MEAS_3D` and the old `l_comb80`, so the round-3 cross-domain backbones were trained in a domain that differs slightly from the bug-fixed one. They were not retrained. For scale, the inference-only change in the all-planes width Δ T1 from the bug fix is −0.0300 (CL) and −0.0025 (C + XF), and the change in `l_comb80` T1 Δ is 0.0000 (CL) and +0.0002 (C + XF) (section 2).
- **Round-3 results are not re-derived.** `w_angle` was not run on the round-3 downstream models (`EXTRA_R3=0`).
- **The T5 target test** was not run with the new light factors (`T5=0`).
- **Inference runs in bf16**, as in rounds 2 and 3.
- **`d < 0` is clamped to 0** and negative excess broadens the hit (plan choices; section 1.2).

## 6. Reproduction checks

**Stage 0 (smoke gates).** Gate 2 passed on 512 smoke events (CL: nominal 0.91281 vs 0.91277 and old `w_meas3d` 0.58777 vs 0.58810, on the same 261 events; C + XF: 0.85183 vs 0.85197 and 0.80952 vs 0.80914; tolerance 1 × 10^-3). Gate 3 checked the PE-ratio definitions of the new light variants.

**Full run.** Stage 2 wrote `part1/gate_full.txt` (60 PASS lines for the 6 runs, ending with "FULL CHECKS PASSED"); the stage-2 log shows only its last lines (C + XF seed 2, light variants). I redid the comparison from the `metrics.json` files for all 6 runs: the full-run nominal, old `w_meas3d`, old `l_slow` and old `l_comb80` scores against `a1r2/full` (nominal, `w_meas3d`) and `a1l1/full` (nominal, `l_slow`, `l_comb80`). Differences (full run − reference) are in units of 10^-5; tolerances are 0.002 in T1 (200) and 0.001 in T2 (100).

T1 (charge-weighted, in-run score):

| run | nominal vs a1r2 | `w_meas3d` vs a1r2 | nominal vs a1l1 | `l_slow` vs a1l1 | `l_comb80` vs a1l1 |
|---|---|---|---|---|---|
| CL s0 | −0.7 | −0.9 | −1.8 | −1.4 | −2.2 |
| CL s1 | −0.2 | +2.7 | −1.5 | +0.8 | +1.0 |
| CL s2 | +1.4 | −0.2 | −0.2 | +1.2 | +0.5 |
| C + XF s0 | +1.1 | +1.6 | −2.2 | −4.2 | +1.7 |
| C + XF s1 | +1.7 | +2.9 | +5.6 | +1.5 | +2.0 |
| C + XF s2 | −0.2 | −3.8 | −7.5 | −5.8 | −3.1 |
| **max abs** | **1.7** | **3.8** | **7.5** | **5.8** | **3.1** |
| tolerance | 200 | 200 | 200 | 200 | 200 |

T2 (all events):

| run | nominal vs a1r2 | `w_meas3d` vs a1r2 | nominal vs a1l1 | `l_slow` vs a1l1 | `l_comb80` vs a1l1 |
|---|---|---|---|---|---|
| CL s0 | −0.7 | +2.1 | +0.9 | −1.2 | −0.9 |
| CL s1 | +1.8 | +4.7 | +3.2 | −0.3 | −1.3 |
| CL s2 | −0.7 | −2.1 | −0.1 | +0.2 | +1.4 |
| C + XF s0 | −0.9 | +0.6 | −2.4 | +1.9 | −0.5 |
| C + XF s1 | +0.2 | −0.1 | −1.5 | −2.3 | −2.5 |
| C + XF s2 | −0.2 | −0.2 | +0.4 | −1.3 | +0.8 |
| **max abs** | **1.8** | **4.7** | **3.2** | **2.3** | **2.5** |
| tolerance | 100 | 100 | 100 | 100 | 100 |

All 60 values are inside the tolerances (largest: 7 × 10^-5 in T1, 5 × 10^-5 in T2). Not checked: the new variants have no earlier values to reproduce, and the full-run PE ratios were not compared with the definitions by a separate script (only the smoke run was, in gate 3).

## 7. Compute ledger

Polaris, account `LArTPC_FM`; all three stages ran in the preemptable queue (the plan expected `debug` for stages 0 and 2). Walltimes are `resources_used.walltime` from PBS; node-hours = nodes × walltime. Queue wait = start − queue time.

| Stage | Job | Nodes | Walltime | Node-hours | Queue wait (h) | Work |
|---|---|---|---|---|---|---|
| 0 | 7904345 | 1 | 00:02:04 | 0.03 | 9.9 | tests, smoke evals, gates 1–6 |
| 1 | 7905232 | 2 | 00:38:34 | 1.29 | 40.8 | 6 evaluations (10 workers each), BDT dump on CPU |
| 2 | 7911982 | 1 | 00:03:45 | 0.06 | 8.5 | BDTs, full reproduction checks, summaries, figures |
| | | | **total** | **≈ 1.38** | | |

The plan expected about 4 node-hours (6 maximum). Stage 1: each evaluation took 36.6 to 38.4 minutes (CL seed 0: 37.8 min; per pass at 10 workers, nominal 256 s, an old-table width variant 64 s, `w_angle` 184 s), so the 6 evaluations ran in parallel and all finished by 06:50 after the 06:11 start. The BDT dump took 5 to 7 s per sample, and the BDTs about 40 s. From first submission (2026-12-01 03:27) to completion (2026-12-03 15:24) the chain took about 59.9 h, almost all of it queue wait. `a1r4/STATUS` has the per-stage timestamps.

Not run: `EXTRA_R3` (round-3 models with `w_angle`), `T5`, extra BDT seeds.

## Appendix A. Per-seed bootstrap 95% CIs of the Δ

Δ vs nominal in each run with the bootstrap 95% CI over test events (1,000 resamples), T1 charge-weighted then T2 (all events). Seeds 0, 1, 2.

### A.1 qlfm-M CL, T1 charge-weighted

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `w_meas3d` | −0.2702 [−0.2771, −0.2630] | −0.2902 [−0.2973, −0.2824] | −0.3028 [−0.3105, −0.2947] |
| `w_meas3dv2` | −0.2973 [−0.3047, −0.2898] | −0.3193 [−0.3271, −0.3113] | −0.3365 [−0.3445, −0.3281] |
| `w_meas3dv2_Y` | −0.1747 [−0.1796, −0.1696] | −0.1873 [−0.1926, −0.1818] | −0.2106 [−0.2165, −0.2046] |
| `w_meas3dv2_UV` | −0.0834 [−0.0856, −0.0812] | −0.0782 [−0.0803, −0.0762] | −0.0767 [−0.0789, −0.0748] |
| `w_angle` | −0.3560 [−0.3631, −0.3482] | −0.3629 [−0.3700, −0.3552] | −0.3719 [−0.3796, −0.3636] |
| `w_angle_L` | −0.2009 [−0.2067, −0.1954] | −0.2044 [−0.2096, −0.1987] | −0.2143 [−0.2199, −0.2086] |
| `w_angle_Y` | −0.1423 [−0.1466, −0.1380] | −0.1474 [−0.1515, −0.1430] | −0.1624 [−0.1672, −0.1577] |
| `w_angle_UV` | −0.1313 [−0.1337, −0.1288] | −0.1262 [−0.1286, −0.1239] | −0.1212 [−0.1236, −0.1190] |
| `l_slow` | −0.0003 [−0.0004, −0.0002] | −0.0003 [−0.0004, −0.0002] | −0.0003 [−0.0004, −0.0002] |
| `l_slow_v2` | −0.0003 [−0.0004, −0.0002] | −0.0002 [−0.0003, −0.0001] | −0.0003 [−0.0004, −0.0002] |
| `l_comb80` | −0.0012 [−0.0014, −0.0010] | −0.0010 [−0.0012, −0.0008] | −0.0009 [−0.0011, −0.0007] |
| `l_comb80_v2` | −0.0012 [−0.0014, −0.0009] | −0.0010 [−0.0012, −0.0007] | −0.0009 [−0.0011, −0.0007] |

### A.2 qlfm-M CL, T2 all events

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `w_meas3d` | −0.0495 [−0.0546, −0.0450] | −0.0646 [−0.0697, −0.0590] | −0.0521 [−0.0571, −0.0474] |
| `w_meas3dv2` | −0.0568 [−0.0621, −0.0520] | −0.0745 [−0.0803, −0.0684] | −0.0608 [−0.0661, −0.0557] |
| `w_meas3dv2_Y` | −0.0190 [−0.0215, −0.0166] | −0.0351 [−0.0388, −0.0316] | −0.0256 [−0.0286, −0.0228] |
| `w_meas3dv2_UV` | −0.0016 [−0.0023, −0.0009] | −0.0031 [−0.0041, −0.0022] | −0.0012 [−0.0018, −0.0008] |
| `w_angle` | −0.0573 [−0.0627, −0.0522] | −0.0756 [−0.0816, −0.0693] | −0.0573 [−0.0628, −0.0525] |
| `w_angle_L` | −0.0259 [−0.0293, −0.0226] | −0.0373 [−0.0412, −0.0336] | −0.0264 [−0.0296, −0.0236] |
| `w_angle_Y` | −0.0136 [−0.0157, −0.0117] | −0.0258 [−0.0287, −0.0229] | −0.0184 [−0.0208, −0.0161] |
| `w_angle_UV` | −0.0031 [−0.0039, −0.0023] | −0.0072 [−0.0086, −0.0058] | −0.0035 [−0.0044, −0.0028] |
| `l_slow` | +0.0004 [+0.0001, +0.0008] | −0.0001 [−0.0003, +0.0001] | +0.0002 [+0.0000, +0.0003] |
| `l_slow_v2` | +0.0003 [+0.0000, +0.0008] | −0.0001 [−0.0003, +0.0001] | +0.0001 [+0.0000, +0.0003] |
| `l_comb80` | +0.0004 [+0.0000, +0.0009] | −0.0002 [−0.0006, +0.0002] | +0.0002 [−0.0001, +0.0004] |
| `l_comb80_v2` | +0.0004 [+0.0000, +0.0009] | −0.0002 [−0.0006, +0.0002] | +0.0002 [−0.0001, +0.0004] |

### A.3 qlfm-M C + XF, T1 charge-weighted

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `w_meas3d` | −0.0402 [−0.0418, −0.0387] | −0.0343 [−0.0358, −0.0328] | −0.0381 [−0.0396, −0.0366] |
| `w_meas3dv2` | −0.0427 [−0.0444, −0.0411] | −0.0368 [−0.0383, −0.0352] | −0.0408 [−0.0424, −0.0392] |
| `w_meas3dv2_Y` | −0.0271 [−0.0284, −0.0260] | −0.0239 [−0.0250, −0.0228] | −0.0268 [−0.0280, −0.0256] |
| `w_meas3dv2_UV` | −0.0150 [−0.0157, −0.0143] | −0.0135 [−0.0142, −0.0129] | −0.0139 [−0.0147, −0.0129] |
| `w_angle` | −0.0584 [−0.0604, −0.0565] | −0.0514 [−0.0533, −0.0496] | −0.0564 [−0.0583, −0.0545] |
| `w_angle_L` | −0.0213 [−0.0223, −0.0204] | −0.0186 [−0.0196, −0.0177] | −0.0197 [−0.0206, −0.0188] |
| `w_angle_Y` | −0.0267 [−0.0279, −0.0256] | −0.0235 [−0.0245, −0.0224] | −0.0268 [−0.0279, −0.0257] |
| `w_angle_UV` | −0.0294 [−0.0304, −0.0284] | −0.0285 [−0.0296, −0.0274] | −0.0287 [−0.0298, −0.0277] |
| `l_slow` | −0.0039 [−0.0043, −0.0035] | −0.0033 [−0.0038, −0.0029] | −0.0033 [−0.0037, −0.0028] |
| `l_slow_v2` | −0.0037 [−0.0041, −0.0033] | −0.0032 [−0.0037, −0.0028] | −0.0031 [−0.0034, −0.0027] |
| `l_comb80` | −0.0098 [−0.0106, −0.0091] | −0.0097 [−0.0105, −0.0089] | −0.0101 [−0.0110, −0.0092] |
| `l_comb80_v2` | −0.0097 [−0.0104, −0.0089] | −0.0095 [−0.0103, −0.0087] | −0.0099 [−0.0107, −0.0090] |

### A.4 qlfm-M C + XF, T2 all events

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `w_meas3d` | −0.0033 [−0.0040, −0.0027] | −0.0034 [−0.0040, −0.0028] | −0.0038 [−0.0046, −0.0031] |
| `w_meas3dv2` | −0.0035 [−0.0043, −0.0029] | −0.0035 [−0.0042, −0.0029] | −0.0040 [−0.0048, −0.0033] |
| `w_meas3dv2_Y` | −0.0022 [−0.0027, −0.0017] | −0.0021 [−0.0025, −0.0017] | −0.0027 [−0.0033, −0.0021] |
| `w_meas3dv2_UV` | −0.0007 [−0.0009, −0.0004] | −0.0010 [−0.0013, −0.0007] | −0.0007 [−0.0009, −0.0005] |
| `w_angle` | −0.0044 [−0.0053, −0.0036] | −0.0044 [−0.0051, −0.0036] | −0.0049 [−0.0057, −0.0040] |
| `w_angle_L` | −0.0021 [−0.0026, −0.0017] | −0.0022 [−0.0027, −0.0018] | −0.0024 [−0.0030, −0.0019] |
| `w_angle_Y` | −0.0020 [−0.0025, −0.0016] | −0.0019 [−0.0023, −0.0016] | −0.0027 [−0.0032, −0.0021] |
| `w_angle_UV` | −0.0013 [−0.0017, −0.0010] | −0.0015 [−0.0019, −0.0012] | −0.0013 [−0.0016, −0.0010] |
| `l_slow` | +0.0003 [+0.0000, +0.0006] | +0.0002 [−0.0000, +0.0005] | +0.0002 [−0.0000, +0.0005] |
| `l_slow_v2` | +0.0003 [+0.0000, +0.0005] | +0.0002 [−0.0000, +0.0005] | +0.0002 [−0.0000, +0.0005] |
| `l_comb80` | −0.0000 [−0.0005, +0.0005] | −0.0000 [−0.0005, +0.0005] | −0.0002 [−0.0007, +0.0003] |
| `l_comb80_v2` | −0.0000 [−0.0005, +0.0005] | +0.0000 [−0.0004, +0.0005] | −0.0001 [−0.0006, +0.0003] |
