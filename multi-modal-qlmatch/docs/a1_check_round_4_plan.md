---
title: a1_check_round_4_plan.md
---

# A1 check, round 4: plan

Plan for the requests in `a1_check_round_4_preplan.md` (copy the preplan into `docs/` next to this file):

- **Part 1.** Rerun the round-2 hit-width test with the bug-fixed `F_MEAS_3D` table, and the round-2 light test with the bug-fixed slow-light factors (`l_slow`, `l_comb80`). `l_tail` is not rerun (item 0.2).
- **Part 2.** Add the drift- and track-slope-dependent width correction (`w_angle`). Measure its effect on the existing models, inference only, and compare it with the bug-fixed `F_MEAS_3D`.
- **Part 3.** Train boosted decision trees (BDTs) to separate real-data hits from open-data hits: uncorrected, `F_MEAS_3D`-corrected and angle-corrected. Report AUCs and score distributions.

> **Changes after local-setup check (2026-11-30).** The plan was first written from the GitHub repo; it has now been checked against the local work dir `$W`. Changes:
> - `ub_r1` paths are the `_p0` directories under `$Y` (items 0.7, 3.1); `$Y` is canonical.
> - The BDT dump must use `truth=True, wc_labels=False` and read the WC labels separately (3.1, 3.5, gate 5).
> - Event counts now follow `meta.json` (item 0.7). The old 849 and "70 of 849" are flagged, not confirmed.
> - `a1r4_common.sh` must set `NODES_STAGE0=1` (section 6); `--workers 7` is explicit (2.3).
> - `a1r4_*` is distinct from the older paper `r4_*` scripts (section 7); the `qsub`-from-compute-node check is an open item (section 9).
> - Verified prerequisites are listed in item 0.12.

Execution follows the round-3 pattern. One command on a login node submits a chain of PBS jobs that moves forward on its own, so the SSH session can be closed (section 7). Round 4 is much cheaper than round 3: no training of foundation models, about 5 node-hours in total.

Paths used below:

```
R      = /lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch   (repo)
W      = /lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work                  ($QLFM_WORK)
Y      = /lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work                    (read-only reference)
A1R4   = $W/a1r4                                                                    (all round-4 output)
```

---

## 0. Facts this plan relies on, and corrections to the preplan

File references are to `main` at `0f929d9`.

1. **Where the tables live.**
   - `qlfm/eval_perturb.py` defines `F_MEAS_3D` (line 50; it holds the old values, so adding `meas3dv2` as a new table is correct) and the slow and tail light constants: `SLOW_DIM`, `SLOW_BRIGHT`, `TAIL_DT`, `TAIL_F` (`TAIL_F = 0.37` already matches the preplan).
   - Round 3 builds on `F_MEAS_3D`:
     - `F_MEAS_3D_NOVNORM`;
     - the composite domains `d_real` and `d_real_noVnorm`;
     - `train_multitask --width meas3d`;
     - `train_pretrain --domain`.
   - **Overwriting the tables in place would silently change the meaning of the round-2 and round-3 results and checkpoints.** This plan therefore adds *new* tables and variants, suffixed `v2`, and keeps the old ones for reproduction.
2. **The "new" late-light factor is the existing one.** The preplan's late-light correction (0.37 for dt ≥ 8 µs and P_b ≥ 600 PE) equals the current `TAIL_F = 0.37`.
   - So `l_tail` does not change in round 4 and is **not rerun**. The tables quote its round-2 row.
   - Only the slow-light factors change, which changes `l_slow` and `l_comb80`.
3. **Light variant names.** The code name is `l_comb80`; there is no `l_combo80`. The round-2 technote documents the light check in section 3 ("Light check (round 1)"); its plan is `a1_light_check_round_1_plan.md`. The preplan's `a1_check_round2_plan.md` is `a1_check_round_2_plan.md` in the repo.
4. **Units of the angle correction.** The drift is defined as for `F_MEAS_3D` (confirmed by the user, 2026-11-25):
   - `d` = `tick − 830` (ticks from the anode), the same `d` as `width_factor`, so dk = d/1000;
   - `rms` is `hit_rms` in **ticks**;
   - so the deltas are in **ticks²**.

   Check for Y at the cathode (d ≈ 4271, dk ≈ 4.27), with a hit along the drift direction (k = 0) and rms = 4 ticks:
   - excess = −0.286 + 0.698 × 4.27 = 2.69 ticks²;
   - the width factor is √(1 − 2.69/16) = 0.91;
   - this agrees with the bug-fixed `F_MEAS_3D` Y value at the cathode (0.907).

   Two edge cases the preplan does not cover:
   - **Hits with d < 0** (tick < 830). The formula is a straight line in d, so it has no end values to hold. This plan clamps `d` to ≥ 0.
   - **Negative excess** (U and Y near the anode). The formula then **broadens** the hit, as written. This is kept.
5. **Hit time units.** `EventDataset` items carry `hit_time` × 8 (sub-tick precision). `collate` divides by 8. The slope calculation must use ticks: `hit_time / 8` in raw items, as-is in batches.
6. **Every hit of an event is loaded.** `EventDataset.__getitem__` reads `hit_off:hit_off+hit_cnt`, so the 1.5 cm neighbourhood can be computed from the batch or the item with no cropping. The token cap acts later, in `fm.tokenize`.
7. **Real data available today.** The round-1 corpus (#10, D1) holds four samples in the directories `$Y/cache/ub_r1/{beam_on,ext,bnb_overlay,nue_overlay}_p0`, plus `$Y/cache/ub_r1/split_tag.npz`. `$Y` (= `QLFM_REF_WORK` in `scripts/env.sh`) is the canonical location. `$W/cache/ub_r1` has the same layout and is not used. `Corpus` takes a directory or a comma list, so `a1r4_bdt_dump.py` must use the `_p0` names. All samples were converted by the same `hdf5maker` (`opensamples`) chain and labelled by Wire-Cell:

   | Sample (directory) | Content | Events (`meta.json` `n_events`) |
   |---|---|---|
   | `beam_on_p0` | real data | 1,041 |
   | `ext_p0` | real data | 1,248 |
   | `bnb_overlay_p0` | open overlay | 1,013 |
   | `nue_overlay_p0` | open overlay | 1,271 |

   - **The earlier figure of 849 beam-on events is not the `meta.json` total (849 ≠ 1,041).** It may be a post-split or post-selection subset. This must be confirmed (for example via `split_tag.npz`) on a compute node before the Part 3 statistics are quoted.

   - Hit columns: `hit_integral`, `hit_rms`, `hit_plane`, `hit_wire`, `hit_time`, and `hit_wc_main`.
   - Event columns: `ev_wc_generic_nu`, `ev_wc_in_nusel`.
   - Overlays also have truth `hit_nu_edep`.
   - **Labels.** `EventDataset(wc_labels=True)` *overwrites* `hit_nu_edep` with the WC label (`qlfm/data/dataset.py:113-118`). The dump therefore uses `truth=True, wc_labels=False`, so `hit_nu_edep` stays the truth, and reads `hit_wc_main`, `ev_wc_generic_nu` and `ev_wc_in_nusel` separately (via `ev_keys` and the shard columns). `is_sim_nu` and the perturbations use truth `hit_nu_edep`; `wc_nu` uses the WC labels.
   - `bnb_overlay` events are open-data overlay events. Some are in our training split (`split_tag.npz`).
   - This is the only real-data hit sample available until the round-2 production (D3) arrives. It is the real-data input to Part 3.
8. **Overlay composition matters for Part 3.** In the open overlay, cosmic hits are real (EXT) data; only the ν hits are simulated, and every correction acts only on those. Beam-on events are cosmic-dominated, and only a minority contain a visible ν (WC selects about 70 of 849; **flagged:** this ratio comes from the repo-only draft and uses the 849 that does not match the 1,041 total; recheck both numbers on a compute node).
   - A classifier trained on *all* hits would mostly compare real cosmics with real cosmics, plus event-composition differences, and would hardly see the width corrections.
   - So, as the user decided (2026-11-25), Part 3 trains and evaluates the BDTs on **neutrino hits only**, and uses cosmic-only hits as a control (3.2).
9. **The preplan's configuration numbering.** "For configurations 3 and 4 plot the classification score distribution" is read as **4 and 5**: those are the configurations with no real data, where an AUC cannot be formed. This plan plots the score distributions for 1, 4 and 5 together (BDT 1 on all of them) and for 2 and 3 separately. AUCs are reported for 1, 2 and 3.
10. **Evaluation cost** (rounds 2–3):
    - an `eval_perturb` run costs 12–14 min for width variants and 16–21 min with light variants, on one A100;
    - nominal is computed once per job;
    - the models are the 6 existing multi-task models, `$Y/s3/mt/qlfm_M_{CL,C_xf}/finetune/f0.01_s{0,1,2}`;
    - T1 = `hit`, T2 = `evt_nu`.
11. **Round-3 results used the old tables.** `d_real` contains the old `F_MEAS_3D` and the old `l_comb80`, so the round-3 cross-domain backbones were trained in a domain that is now known to be slightly off.
    - Retraining them is **not** requested and is not in this plan.
    - The technote should say so, and quote the Part 1 change in the inference-only numbers as an indication of the size.
12. **Verified local prerequisites (2026-11-30).**
    - Round 3 is complete: `$W/a1r3` has `COMPLETE`, `GATE_OK`, 32/32 evals and 24 downstream runs.
    - `$W/a1r2/full` and `$W/a1l1/full` hold the 6 reference runs used by gates 2 and 3.
    - `$Y/s3/mt/qlfm_M_{CL,C_xf}/finetune/f0.01_s{0,1,2}` exist.
    - `TAIL_F = 0.37` already matches the preplan (item 0.2).

---

## Part 1: bug-fixed corrections (inference only, as in round 2)

### 1.1 Code (`qlfm/eval_perturb.py`)

**Width table:**

```python
F_MEAS_3D_V2 = {2: [1.000, 0.961, 0.931, 0.917, 0.906, 0.907],   # Y  (round 4, bug-fixed)
                1: [1.000, 0.982, 0.954, 0.938, 0.943, 0.938],   # V
                0: [1.000, 0.957, 0.926, 0.909, 0.887, 0.885]}   # U
TABLES["meas3dv2"] = F_MEAS_3D_V2
```

New `VARIANTS` entries (the `@planes` syntax already exists):

| variant | width kind | purpose |
|---|---|---|
| `w_meas3dv2` | `meas3dv2` | requested variant, all planes |
| `w_meas3dv2_Y` | `meas3dv2@2` | collection only (as `w_meas3d_Y`) |
| `w_meas3dv2_UV` | `meas3dv2@0,1` | induction only (as `w_meas3d_UV`) |

- `w_meas`, `w_diff` and `w_diff_vd` do not depend on the fixed table, so they are not rerun. Their round-2 rows are quoted for context.
- The Y table is no longer monotonic: it rises from 0.906 to 0.907 in the last bin. `_interp` handles this, but the unit test checks it explicitly.

**Light factors.** Add a `slow_v2` light component next to `slow`:

```python
SLOW_DIM_V2 = [0.95, 0.61, 0.59, 0.64]; SLOW_BRIGHT_V2 = [0.99, 0.56, 0.42, 0.46]   # round 4, beam-quiet flashes
```

- `light_factor_dt` gets an `elif k == "slow_v2"` branch that uses the same `SLOW_EDGES` as `slow`.
- `tail` is unchanged (item 0.2).

| variant | light components | purpose |
|---|---|---|
| `l_slow_v2` | `("slow_v2",)` | requested |
| `l_comb80_v2` | `("scale80", "slow_v2", "tail")` | requested |
| `l_comb82_v2` | `("scale82", "slow_v2", "tail")` | optional, for parity with round 2 |

Also add `t_slow_v2` and `t_comb80_v2` to `T5_TARGETS`. The T5 target test (technote round 2, section 4) is not requested, so it is off by default (`T5=1` in `a1r4_common.sh` turns it on).

**Bookkeeping.**
- Add `ROUND4_VARIANTS`. Exclude it from `WIDTH_VARIANTS` and `LIGHT_VARIANTS` so `--variants all` keeps its round-1/2 meaning.
- Do **not** change `d_real` or `DOMAINS`. Optionally add `d_real_v2 = ("meas3dv2", 0.0, ("scale80", "slow_v2", "tail"))` for future use; it is not run here.

### 1.2 Runs

One `eval_perturb` job per model covers Parts 1 and 2, so all deltas share one nominal pass. See 2.3 for the command.

| model | seeds |
|---|---|
| CL `finetune/f0.01` | 0, 1, 2 |
| C + XF `finetune/f0.01` | 0, 1, 2 |

The Part 1 variants in that job are:
- `w_meas3d` (old table; reproduction, Gate 2);
- `w_meas3dv2`, `w_meas3dv2_Y`, `w_meas3dv2_UV`;
- `l_slow` and `l_comb80` (old factors; reproduction and "was → now" pairing);
- `l_slow_v2`, `l_comb80_v2`.

Predictions are saved for `w_meas3dv2` and `l_comb80_v2`, for per-event-median and per-plane T1 (`paper_metrics.t1` / `t1_by_plane`), as in rounds 2 and 3. Predictions are also saved for `w_meas3dv2_Y` and `w_meas3dv2_UV`; round 2 did not save these, so it had no per-event-median for the plane subsets. Each saved variant is about 0.5 GB.

### 1.3 Output (`$A1R4/part1/summary.md`, plus JSON)

Tables mirror technote round 2. Every table shows the **old** value, the **new** value and new − old, so the effect of the bug fix is visible directly.

- **Width (as round-2 Table 2.2):**
  - nominal;
  - Δ vs nominal for `w_meas3d` (old), `w_meas3dv2`, `w_meas3dv2_Y` and `w_meas3dv2_UV`;
  - metrics: T1 charge-weighted, T1 per-event median, T2 all, T2 bright;
  - additivity table (ΔY + ΔUV vs Δall, per seed);
  - per-plane T1, charge-weighted and per-event median (as round-2 section 2.3).
- **Light (as round-2 Table 3.2):**
  - Δ vs nominal for `l_slow`, `l_slow_v2`, `l_comb80`, `l_comb80_v2`;
  - the round-2 `l_tail` row, quoted unchanged (not rerun);
  - the measured PE-ratio table by P_b class and dt window (as round-2 section 3.1, from `pe_win_diag`);
  - T2 by native P_b class (as round-2 section 3.2).

All values are mean ± seed SD over 3 seeds, with per-seed bootstrap CIs in an appendix table.

---

## Part 2: angle-dependent width correction (inference only)

### 2.1 Definition

The correction applies to simulated-ν hits only (`hit_nu_edep > --sim-edep`, as every width variant). For such a hit with width `rms` (ticks), drift `d = max(tick − 830, 0)` (ticks) and plane `p`:

```python
k      = np.where(np.isfinite(s), 1 / np.maximum(np.abs(s), 0.5)**2, 0)
dk     = d / 1000
excess = dL0[p] + dL1[p]*dk + k*(dT0[p] + dT1[p]*dk)              # ticks^2
rms_new = np.sqrt(np.maximum(rms**2 - excess, 0.25*rms**2))        # floor: rms_new >= rms/2
```

| Plane | dL0 | dL1 | dT0 | dT1 |
|---|---|---|---|---|
| U (0) | −0.486 | +0.301 | −0.380 | +1.230 |
| V (1) | +1.024 | +0.425 | +0.899 | +1.065 |
| Y (2) | −0.286 | +0.698 | −0.219 | +1.041 |

**Local slope `s`** (per hit, computed from native hits):

1. **Neighbourhood set:** hits on the same plane of the same event with a finite `rms` and 0 < `integral` < 10⁶. All hits count, whether ν or cosmic and whatever their track.
2. **Positions:** x_w = wire × 0.3 cm, x_d = tick × 0.0549 cm.
3. **Neighbours:** points of the set within 1.5 cm (Euclidean in (x_w, x_d)), including the hit itself if it is in the set.
4. If there are fewer than 5 neighbours, `s` = NaN, so k = 0 and only the along-drift term applies.
5. Otherwise, compute the 2 × 2 covariance of the neighbour positions (unweighted). Take the eigenvector (e_w, e_d) of its largest eigenvalue (the principal axis, so neither coordinate is the dependent one). Then s = min(|e_w / e_d|, 50), with s = 50 when e_d = 0.

Choices the preplan leaves open, set here as defaults:
- the covariance is **unweighted** (not charge-weighted);
- a ν hit that fails the quality cut still gets an `s` from its valid neighbours, but is not its own neighbour;
- a ν hit with non-finite `rms` is left unchanged.

**Variants**, all with the same `s`:

| variant | definition | purpose |
|---|---|---|
| `w_angle` | full correction, all planes | requested |
| `w_angle_L` | k forced to 0 (along-drift part only) | isolates the slope-dependent part |
| `w_angle_Y` | full correction on Y only | plane decomposition, comparable with `w_meas3dv2_Y` |
| `w_angle_UV` | full correction on U and V only | comparable with `w_meas3dv2_UV` |

### 2.2 Code

| file | change |
|---|---|
| `qlfm/angle_corr.py` (new) | `DELTAS`, `hit_slopes(wire, tick, q, rms, plane, evt)` → (`s`, `n_nb`), using `scipy.spatial.cKDTree.query_ball_point` per (event, plane). `angle_factor(rms, plane, tick, s, mode)` returns `rms_new / rms`, with `mode ∈ {full, L}` and an optional plane subset. A plain O(N²) NumPy reference, `hit_slopes_ref`, is kept for the tests. |
| `qlfm/data/dataset.py` | `EventDataset(..., slopes=False)`. When true, `__getitem__` adds `hit_slope` (float32, NaN if undefined) and `hit_nnb` (int16), computed on the CPU in the DataLoader worker, so the work runs in parallel across workers. `collate` concatenates them when present. |
| `qlfm/eval_perturb.py` | Width kind `angle[_L][@planes]`. `perturb` uses `b["hit_slope"]` for it and raises an error if the column is missing. `main` sets `slopes=True` when any requested variant needs it. Diagnostics go into `metrics.json`, from the nominal pass on ν hits: <ul><li>fraction of ν hits with `n_nb < 5`;</li><li>quantiles of `s`;</li><li>fraction of hits at the 0.25 floor;</li><li>fraction broadened (negative excess);</li><li>mean `rms_new / rms` per plane and drift bin (`D_C` bins).</li></ul> |
| `tests/test_a1r4.py` | see 2.5 |

The per-plane, per-drift-bin mean factor goes in the technote next to the `F_MEAS_3D_V2` table. It is the most direct check that the two corrections describe the same effect.

**Cost check.** `cKDTree` per (event, plane) costs O(N log N). It adds CPU time per event in the workers, but none to the GPU. Gate 4 measures the slowdown of the eval loop. If it exceeds 1.5×:
- first raise `--workers` (Polaris nodes have 32 cores for 4 GPUs);
- then, as a fallback, cache `hit_slope` per test event under `$A1R4/slopes/` with a separate CPU job.

### 2.3 Runs

The command per model (Part 1 and Part 2 variants in one job):

```
python -m qlfm.eval_perturb --run $Y/s3/mt/<model>/finetune/f0.01_s<seed> --tasks hit,evt_nu \
  --variants w_meas3d,w_meas3dv2,w_meas3dv2_Y,w_meas3dv2_UV,w_angle,w_angle_L,w_angle_Y,w_angle_UV,\
l_slow,l_slow_v2,l_comb80,l_comb80_v2 \
  --save-preds w_meas3dv2,w_meas3dv2_Y,w_meas3dv2_UV,w_angle,w_angle_Y,w_angle_UV,l_comb80_v2 \
  --n-boot 1000 --workers 7 --out $A1R4/eval/s3_mt_<model>_finetune_f0.01_s<seed>
```

- `--workers 7` is passed explicitly; the `eval_perturb` default is 6.
- There are 12 variants plus nominal per job. Expect 30–40 min per job on one A100, so 6 jobs on 8 GPUs need about 4 GPU-h.
- **Optional (`EXTRA_R3=1`, off by default):** evaluate the 24 round-3 downstream runs (`$W/a1r3/down/*`) with `--absolute-domain --variants w_angle,w_meas3dv2`. This answers whether models trained in the round-3 "real" domain also cope with the angle-corrected domain. It costs about 4 more GPU-h.

### 2.4 Output (`$A1R4/part2/summary.md`, plus JSON)

- **Main table.** Δ vs nominal for `w_angle`, `w_angle_L`, `w_angle_Y`, `w_angle_UV`, next to `w_meas3dv2` and its plane subsets (from the same jobs, so the deltas are paired). Metrics: T1 charge-weighted, T1 per-event median, T2 all, T2 bright. Also `w_angle − w_meas3dv2`, paired per seed.
- **Per-plane T1** (charge-weighted and per-event median) for `w_angle` and `w_meas3dv2`.
- **Additivity**: ΔY + ΔUV vs Δall, for `w_angle`.
- **Correction diagnostics** (2.2): `s` distribution, fraction with k = 0, fraction at the floor and fraction broadened.
  - Mean factor per plane and drift bin against `F_MEAS_3D_V2`.
  - The same factor split into three slope classes: |s| < 0.5 (along the drift), 0.5–2, and > 2 (along the wire).

### 2.5 Unit tests (`tests/test_a1r4.py`)

- `F_MEAS_3D_V2` factor at each `D_C` bin equals the table, per plane. The non-monotonic Y end is checked.
- `w_meas3d` still uses the old table (old variant unchanged).
- `slow_v2` factors per dt bin and P_b class equal the preplan values. The `tail` component is unchanged.
- `hit_slopes` against `hit_slopes_ref` on synthetic events:
  - a straight line along the wire gives `s` = 50 (cap);
  - a line along the drift gives `s` ≈ 0 and k = 4;
  - a 45° line gives `s` = 1 and k = 1;
  - an isolated hit with fewer than 5 neighbours gives NaN and k = 0;
  - a neighbour at 1.49 cm is in and one at 1.51 cm is out;
  - invalid hits (NaN rms, q ≤ 0, q ≥ 10⁶) are excluded;
  - hits on other planes and in other events are excluded.
- `angle_factor` against hand-computed values for each plane at d = 0 and d = 4271, k ∈ {0, 1, 4}. Floor case: excess > 0.75 rms² gives exactly 0.5. Negative excess broadens the hit.
- `perturb(b, "w_angle")` changes `hit_rms` only on ν hits. `w_angle_L` equals `w_angle` when all `s` are NaN.
- Production vs reference agreement on 20 real events from the test split: `s` within 1e-4, `n_nb` identical.

---

## Part 3: data / corrected-MC classification (BDTs)

### 3.1 Samples and features

**Real data:** `$Y/cache/ub_r1/beam_on_p0`.

**Open data:** `$Y/cache/ub_r1/bnb_overlay_p0`. It is open-data overlay, converted by the same chain as `beam_on`, so file-format and conversion differences cannot drive the classifier.
- Cross-check: the published open-data test split (`$Y/cache`, `splits_all.npz` `test`, 1,000 events). This shows whether the published HDF5 differs from the `ub_r1` conversion.
- `nue_overlay_p0` is not used. Its ν content differs from beam-on BNB by construction.

**Open-data versions,** all from the same `bnb_overlay` events, with widths changed on simulated-ν hits only:

| tag | widths |
|---|---|
| `open` | native |
| `open_fm3d` | `w_meas3dv2` (bug-fixed `F_MEAS_3D`) |
| `open_angle` | `w_angle` |

**Features** (as fed to the backbones): `integral`, `rms`, `plane`, `wire`, `tick` (ticks).
- The corrected `rms` columns are computed with `eval_perturb.perturb` on collated batches, so Parts 2 and 3 use exactly the same code.

**Extra columns** (not features): `sample`, `run`, `subrun`, `event`, `gidx`, `is_sim_nu`, `wc_nu`, `nnb`, `s`.
- `wc_nu` is `hit_wc_main & ev_wc_generic_nu & ev_wc_in_nusel`, from the WC columns read separately. `is_sim_nu` is from the truth `hit_nu_edep` (the dump uses `truth=True, wc_labels=False`; item 0.7).

### 3.2 Hit selections

The BDTs use neutrino hits only. Both selections are run with the same code and recipe:

| selection | real side | open side | role |
|---|---|---|---|
| `wcnu` (**main**) | Wire-Cell ν hits (`wc_nu`) of `beam_on` | Wire-Cell ν hits of `bnb_overlay` | **all three BDTs and configurations 1–5.** Real data have no truth, so ν hits are selected by Wire-Cell on both sides; the same algorithm on both sides keeps the comparison like-for-like. This is where the corrections act. |
| `cosmic` (control) | all hits of `ext` | `bnb_overlay` hits with `is_sim_nu = 0` | both sides are real data, so the AUC is the floor set by run period, channel status and trigger. Only BDT 1 is trained here, since the corrections do not change these hits. |

Notes:
- `wcnu` has only about 70 beam-on events but tens of thousands of hits. Its event-level statistical error is estimated by bootstrap over events (3.4).
- On the open side, the WC ν cluster also contains some cosmic hits, which no correction changes. The real side has the same contamination, so it is kept. Cross-check (no new BDT): the configuration 1–5 scores restricted to open hits with `is_sim_nu = 1`.
- An AUC of `wcnu` close to the `cosmic` floor means that, after correction, the ν hits are no more distinguishable than real data from two run periods.

### 3.3 BDTs and configurations

**Training.**
- **Classifier:** `sklearn.ensemble.HistGradientBoostingClassifier` (already a dependency; xgboost is not needed). Settings:
  - `max_iter=500`, `learning_rate=0.1`, `max_leaf_nodes=63`, early stopping on the validation set;
  - `plane` declared categorical;
  - the same settings for every BDT.
- **Splits by subrun** (no event or subrun shared between parts), within each sample: 50% train, 20% validation, 30% test.
  - The *same* `bnb_overlay` events go to the same part for `open`, `open_fm3d` and `open_angle`, so configurations 1–5 are evaluated on identical events.
- **Class balance:** sample weights equalise the total weight of real and open hits in training. Hit counts are capped at 2 M per class per selection (random, seeded) to keep training to minutes on CPU.

**BDTs** (trained on the `wcnu` selection):

| BDT | trained on |
|---|---|
| 1 | real vs `open` |
| 2 | real vs `open_fm3d` |
| 3 | real vs `open_angle` |

**Configurations** (always on the test part):

| # | BDT | samples | reported |
|---|---|---|---|
| 1 | 1 | real vs `open` | ROC, AUC |
| 2 | 2 | real vs `open_fm3d` | ROC, AUC |
| 3 | 3 | real vs `open_angle` | ROC, AUC |
| 4 | 1 | `open_fm3d` | score distribution |
| 5 | 1 | `open_angle` | score distribution |

Extra outputs (cheap, and needed to read the numbers):
- **Fixed-classifier AUCs.** BDT 1 on real vs `open_fm3d`, and BDT 1 on real vs `open_angle`. Configurations 4 and 5, read as AUCs against the same real test hits, show how far each correction moves the open data towards real data *along the direction BDT 1 learned*. AUCs 2 and 3 instead say how separable the corrected data still are when the classifier is retrained.
- **Score-distribution summaries** for configurations 1, 4 and 5:
  - mean score;
  - fraction above 0.5;
  - Kolmogorov–Smirnov distance to the real-data score distribution.
- **Per-plane AUCs** for configurations 1–3.
- **Permutation feature importance** for each BDT.
- **AUC without position.** An ablation BDT 1′ on `integral`, `rms`, `plane` only shows how much of the separation comes from `wire`/`tick` (topology, dead channels) rather than from hit shape.
- **Direct width comparison.** Mean and median `rms` per plane and drift bin for real, `open`, `open_fm3d` and `open_angle` in the `wcnu` selection, with ratios to real. This is the direct check of the corrections that the BDT summarises.

### 3.4 Uncertainties

- AUC 68/95% intervals: bootstrap over **test events** (1,000 resamples, hits kept together), not over hits.
- Differences AUC₁ − AUC₂ and AUC₁ − AUC₃ are paired: the same resampled events in both.
- One training seed by default. If the `wcnu` AUC differences are within 2× their bootstrap error, train 2 more seeds (different subsampling and `random_state`) and quote the seed spread (`BDT_SEEDS=3`, CPU only).

### 3.5 Code

| file | purpose |
|---|---|
| `scripts/a1r4_bdt_dump.py` | Loads the `$Y/cache/ub_r1/*_p0` samples (and optionally the open-data test split) through `Corpus` / `EventDataset(slopes=True)` / `collate`, and applies `perturb(b, "w_meas3dv2")` and `perturb(b, "w_angle")`. Writes per-sample `hits_<sample>.npz` (features + extra columns + `rms_fm3d`, `rms_angle`) and `splits.npz` (event → part). CPU only. |
| `scripts/a1r4_bdt.py` | Builds selections, trains the BDTs, runs configurations 1–5 and the extras, and runs the bootstraps. Writes `$A1R4/bdt/<selection>/metrics.json`, `roc_*.npz`, `scores_*.npz`. |
| `scripts/a1_round4_figures.py` | All figures (section 5), in the style of `a1_round3_figures.py`. |
| `tests/test_a1r4.py` | Dump on 3 events: `rms_fm3d` and `rms_angle` equal the `perturb` output, and the real-data rms is never changed. Splits do not share a subrun. `is_sim_nu` follows truth `hit_nu_edep` (not the WC label) and `wc_nu` follows the WC columns, checked on a `bnb_overlay_p0` event where they differ. |

---

## 4. Acceptance gates (Stage 0, automated)

Stage 0 writes `$A1R4/GATE_OK` only if all of these pass. Otherwise it writes `GATE_FAIL` with the reason and stops.

1. `pytest tests/test_a1r2.py tests/test_a1_light.py tests/test_a1r3.py tests/test_a1r4.py` passes. Earlier rounds are unchanged.
2. **Width reproduction** (smoke: 1 CL and 1 C + XF model, 500 test events). `nominal` and old `w_meas3d` match the round-2 per-run values restricted to the same events within 1e-3.
   - In the full runs, Stage 2 re-checks against `a1r2/full`: within 0.002 in T1 and 0.001 in T2.
3. **Light reproduction.** The same check for `l_slow` and `l_comb80` against `a1l1/full`. The PE-ratio diagnostic for `l_slow_v2` and `l_comb80_v2` must equal the definitions exactly (as round-2 section 3.1).
4. **Angle correction.**
   - Production `hit_slopes` agrees with the reference on 20 events.
   - The smoke run reports the diagnostics of 2.2.
   - The eval slowdown vs a width-only job is recorded (≤ 1.5× required, else raise `--workers` and recheck; see 2.2).
   - **Soft check** (logged, not blocking): the mean `w_angle` factor per plane at the cathode bin is within ±0.10 of `F_MEAS_3D_V2`. A larger difference points to an implementation error (for example, `rms` or `d` in the wrong units; item 0.4).
5. **BDT dump smoke** on 20 events per sample: the column checks of 3.5 pass. This includes the label check: `hit_nu_edep` in the dump is the truth (not the WC label), and `wc_nu` comes from `hit_wc_main` and the event columns.
6. A `qsub`/`qdel` test from the compute node works (needed for chaining; fallback as in round 3).

---

## 5. Outputs

```
$A1R4/
  STATUS, GATE_OK | GATE_FAIL
  smoke/
  eval/<model>/metrics.json, preds_<variant>.npz      # 6 jobs (Parts 1 and 2)
  part1/summary.md, summary.json
  part2/summary.md, summary.json
  bdt/hits_<sample>.npz, splits.npz
  bdt/{wcnu,cosmic}/metrics.json, roc_*.npz, scores_*.npz, summary.md
  figures/
  tasks/ logs/
```

Disk use:
- predictions: about 7 × 0.5 GB × 6 ≈ 21 GB;
- BDT hit dumps: a few GB.

Figures, in the style of rounds 2 and 3, absolute and Δ:
- Part 1: width T1/T2 (old vs new table), light T1/T2 (old vs new slow factors), per-plane T1.
- Part 2: `w_angle` vs `w_meas3dv2`, overall and per plane. Also the mean correction factor vs drift per plane, `w_angle` (by slope class) against the `F_MEAS_3D_V2` curve.
- Part 3:
  - ROC curves for configurations 1–3 (`wcnu`), with the `cosmic` control curve for reference;
  - score distributions for configurations 1 (real and `open`), 4 and 5 on one panel (log y);
  - the same for BDTs 2 and 3 on their own samples;
  - mean rms per plane vs drift (real, `open`, `open_fm3d`, `open_angle`) for `wcnu`.

---

## 6. Compute budget (Polaris, account `LArTPC_FM`)

| stage | queue | nodes × walltime | work | expected |
|---|---|---|---|---|
| 0: tests, smoke, gates | debug | 1 × 1:00 (`NODES_STAGE0=1`) | gates 1–6 | ~0.7 nh |
| 1: evaluations + BDT dump | debug-scaling or preemptable | 2 × 1:00 (retry if incomplete) | 6 eval jobs on 8 GPUs; dump on the CPUs at the same time | ~2 nh |
| 2: BDTs, summaries, figures | debug | 1 × 1:00 | BDTs (CPU), Gate 2/3 full checks, `part1`/`part2`/`bdt` summaries, figures | ~1 nh |
| **total** | | | | **~4 nh** (6 nh max) |

- `a1r4_common.sh` must set `NODES_STAGE0=1` explicitly. The round-3 defaults (`scripts/a1r3_common.sh:19-35`) have `NODES_STAGE0=2` (debug), so it must not be inherited from the copy.
- `EXTRA_R3=1` adds about 1 nh to Stage 1.
- `BDT_SEEDS=3` adds about 0.5 nh to Stage 2.
- Add the job IDs and node-hours to the ledger in `paper-campaign.md` afterwards.

---

## 7. Unattended execution

**Naming.** `scripts/r4_*.py` and `scripts/r4_ledger.sh` already exist from the earlier paper "round 4". The `a1r4_*` scripts here are distinct; do not mix them up.

This reuses the round-3 machinery: `run_queue.sh` with the lock-race fix, the chain-forward PBS stages, and the `STATUS` file. All state lives on the filesystem, and each stage skips finished work.

- **`scripts/a1r4_common.sh`**: paths, the model list, and generators for the eval task file and the dump task.
- **`scripts/pbs/a1r4_stage0.pbs`**: gates. On success, writes `GATE_OK` and submits stage 1.
- **`scripts/pbs/a1r4_stage1.pbs`** (2 nodes):
  - `run_queue.sh` on the eval task file (8 GPUs);
  - `a1r4_bdt_dump.py` in the background on node 1's CPUs.
  - If all `metrics.json` files and the dump are present, submit stage 2. Otherwise resubmit itself (≤ 3 retries).
- **`scripts/pbs/a1r4_stage2.pbs`**: `a1r4_bdt.py` for each selection, then the summaries, the full Gate 2/3 checks, the figures, and `STATUS: COMPLETE`.

User commands:

```bash
bash $R/scripts/a1r4_submit.sh            # submits stage 0; SSH can be closed
```

```bash
bash $R/scripts/a1r4_status.sh            # STATUS tail, qstat, per-stage counts
```

```bash
bash $R/scripts/a1r4_submit.sh --resume   # re-submits the first incomplete stage
```

If `qsub` from compute nodes fails (Gate 6), use `a1r4_submit.sh --chain`. It submits all stages from the login node with `-W depend=afterok`, as in round 3.

---

## 8. Implementation order (interactive session, before submission)

1. Make a branch, `a1r4`, from `main`. **Ask the user before committing.**
2. Part 1 tables and variants, with their tests.
3. `qlfm/angle_corr.py`, the dataset `slopes` option, and the `angle` width kind, with tests. Run the reference-vs-production check on a handful of real events on a login node.
4. `a1r4_bdt_dump.py`, `a1r4_bdt.py`, and a small local dry run of the BDT pipeline on about 50 events per sample.
5. `a1r4_common.sh`, the stage PBS scripts, `a1r4_submit.sh` and `a1r4_status.sh` (copied from `a1r3_*` and trimmed), and the summary and figure scripts.
6. A code-review pass on the diff (subagent).
7. Commit; then the user runs `a1r4_submit.sh`.

After `STATUS: COMPLETE`, write `docs/technote_a1_round4.md`. It covers:
- Part 1 tables (old → new);
- the Part 2 comparison with `F_MEAS_3D_V2` and the correction diagnostics;
- the Part 3 AUCs, score distributions and width comparison;
- caveats;
- the node-hour ledger.

---

## 9. Open choices (defaults chosen; change before implementation if needed)

| choice | default in this plan | alternative |
|---|---|---|
| Bug-fixed tables | new names (`meas3dv2`, `slow_v2`); old kept | overwrite `F_MEAS_3D` / `SLOW_*` in place (changes the meaning of the round-2/3 variants and `--width meas3d` checkpoints) |
| d < 0 | clamped to 0 | apply as is |
| Slope fit | unweighted PCA | charge-weighted PCA |
| Real-data sample | `ub_r1/beam_on_p0` (1,041 events per `meta.json`; the earlier 849 is unconfirmed) | wait for the D3 production (more statistics) |
| Open sample for the BDTs | `ub_r1/bnb_overlay_p0`; published test split as a cross-check | published test split as primary |
| ν hits for the BDTs | Wire-Cell ν hits on both sides | truth ν hits on the open side (not like-for-like with real data) |
| Configurations plotted | 1, 4, 5 together; 2 and 3 separately | 3 and 4 only, as literally written in the preplan |
| T5 target test with new light factors | off (`T5=1`) | on |
| Round-3 models with `w_angle` | off (`EXTRA_R3=1`) | on |

**Open items.**
- Confirm that `qsub` works from compute nodes for self-chaining. Round 3 relied on it, but it has not been re-checked (gate 6; fallback `a1r4_submit.sh --chain`).
- Confirm the beam-on event count (849 vs 1,041) and the WC-selected count on a compute node before Part 3 statistics.

## 10. Caveats to carry into the write-up

- All corrections act on simulated-ν hits only. Cosmic hits in the overlay are real data and are never changed.
- The light corrections act on all ophits of flash events, because simulated ophits are not labelled (as in rounds 1–3).
- The angle correction depends on a local slope from a 1.5 cm neighbourhood that includes hits from other tracks. Near vertices and in dense cosmic regions the slope is a mixture; the slope-class split in 2.4 shows how much this matters.
- The real-data sample is small: 1,041 beam-on events per `meta.json` (the earlier 849 and "about 70 WC-selected" are unconfirmed; item 0.7). The `wcnu` AUCs carry event-bootstrap errors. Wire-Cell selection efficiency may differ between real data and overlay, which affects the `wcnu` comparison.
- A BDT can also separate samples by topology through `wire`/`tick` (for example, ν energy spectrum, dead channels), not only by hit shape. The `cosmic` control and the no-position ablation bound this.
- Round-3 Part 2 used the old tables (item 0.11). Its conclusions are not re-derived here.
