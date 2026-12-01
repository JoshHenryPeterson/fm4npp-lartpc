# A1 check, round 2 addendum: plan

Date: 2026-12-01. Status: plan only; nothing has been run.

Deliverable: `docs/technote_a1_round2_addendum.pdf`, which remakes Figure 1 of `docs/technote_a1_round2.pdf` as the reviewer asked.

Paths:
- R = `/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch`
- W = `/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work`
- Y = `/lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work`

## 1. Background and request

Figure 1 of the round-2 tech note is `W/a1_round2/figures/a1r2_width_T1_qwtd_abs.pdf`, made by `R/scripts/a1_round2_figures.py`. It shows absolute T1 (charge-weighted ν/cosmic hit F1) for qlfm-M CL and qlfm-M C + XF under seven hit-width variants. The values are means over seeds 0–2 of the `s3/mt` 1%-label fine-tunes.

Reviewer comment: remake the figure with
- only two variants, `nominal` and `w_meas3d`;
- three models: CL, C + XF, and a charge-only model **C** that never has access to light.

## 2. Facts that shape the plan

1. **CL and C + XF need no new runs.**
   - `W/a1r2/full/s3_mt_qlfm_M_{CL,C_xf}_finetune_f0.01_s{0,1,2}/metrics.json` already holds `results.hit.{nominal,w_meas3d}` (score, CI, delta, by_plane).
   - It also holds `results.evt_nu`.
   - Predictions were saved for exactly these two variants (`preds_nominal.npz`, `preds_w_meas3d.npz`), so the per-event median T1 is available too.
2. **No charge-only C model exists.**
   - `Y/s3/mt` contains only `qlfm_M_CL`, `qlfm_M_C_xf` and `panda_xf`.
   - The nearest existing runs do not fit:
     - `Y/r3/qlfm_M_C/{hit,evt_nu}` are single-task with `late_light=1`, so they see light.
     - `Y/r4/t5/qlfm_M_C_pre0.90/light` has only a T5 head.
   - C + XF is not charge-only: it uses the charge-only encoder `Y/pre/m_c_f0.90/fm.pt` plus `--late-light 2` (cross-attention light fusion).
3. **How to make C light-free** (`R/qlfm/train_multitask.py`):
   - The `m_c_f0.90` backbone has no light module (`light_on` False).
   - `--late-light 0` (the default) builds no `LateLight` or `XFusion` (lines 119–131).
   - The `light` task (T5) uses light as a regression target, through the light head (lines 163, 179). So C must drop `light` from `--tasks`.
   - C therefore trains on `hit,evt_nu,flavor,energy`, the s3 default tasks minus `light`. This keeps the multi-task setup as close as possible to CL and C + XF; T1 and T2 heads are unchanged.
4. **`qlfm/eval_perturb.py` should run on C unmodified.**
   - `load_run` (around line 536) rebuilds the model from `metrics.json` (`fm`, `late_light`, `tasks`).
   - Native light is read only for the T2 bright-subset selection and for T5. It is never fed to a `late_light=0` model.
   - Do not pass `--t5-targets`.
   - The smoke run (§3.2) confirms all of this.
5. **Cost reference.**
   - The C + XF s3 fine-tune took 44 min (`minutes` key); CL took about 60 min.
   - One round-2 eval (seven variants, n-boot 1000) took about 12 min; two variants will take less.

## 3. Runs

### 3.1 Fine-tune C (3 runs)

Use the same command as the C + XF line in `Y/tasks/s3_mt.txt`, with no `--late-light` and with `--tasks` set, for seeds S = 0, 1, 2:

```
python -m qlfm.train_multitask --mode finetune \
  --fm Y/pre/m_c_f0.90/fm.pt --tasks hit,evt_nu,flavor,energy \
  --label-frac 0.01 --max-steps 6000 --seed S \
  --n-test 10000 --n-test-light 10000 --n-val 2000 --eval-every 500 \
  --out W/a1r2add/s3/mt/qlfm_M_C/finetune/f0.01_sS
```

- Outputs go under W, so nothing is written to Y.
- Queue: `R/scripts/pbs/a1r2add.pbs`, modelled on `a1r2_all.pbs`. It uses the debug queue, 1 node and 1 h walltime, and runs the 3 seeds in parallel on 3 GPUs with `scripts/run_queue.sh`.
- Acceptance checks:
  - `metrics.json` has `late_light: 0`, tasks without `light`, and `fm` set to `m_c_f0.90`.
  - The model has no light parameters (assert in the job: no `light`, `fusion` or `light_on`).
  - The in-run hit and evt_nu scores are finite.

### 3.2 Width evaluation of C (3 runs)

In the same job, after the fine-tunes, run:

```
python -m qlfm.eval_perturb --run W/a1r2add/s3/mt/qlfm_M_C/finetune/f0.01_sS \
  --tasks hit,evt_nu --variants w_meas3d --save-preds nominal,w_meas3d \
  --n-boot 1000 --out W/a1r2add/full/s3_mt_qlfm_M_C_finetune_f0.01_sS
```

- Run a smoke test first, on s0 with `--n-boot 200`. Acceptance checks:
  - nominal T1 equals the training-time test score within 1e-3;
  - `w_meas3d` changes only `hit_rms` of simulated-ν hits (same check as round 2);
  - the run does not error on the missing light head.
- Add C to the summary: extend `scripts/a1r2_summarize.py`, or write `scripts/a1r2add_summarize.py`, to write `W/a1r2add/full/summary.md`.

**Budget:** about 1 node-hour in total, in one debug job of about 60–75 min: fine-tune about 45 min, then smoke and eval about 15 min. If the debug queue's 1 h limit is too tight, split the job into two, chained with `qsub -W depend=afterok`.

## 4. Figure

- Write a new script, `R/scripts/a1r2add_figure.py`. Do not edit `a1_round2_figures.py`: it is monolithic and checks every number against tech-note §2.2.
  - Reuse its style: colours, fonts, the 0–1 y-axis, `pdf.fonttype=42`, and the 7.0 × 3.8 size.
  - Grouped bars: x = {`nominal`, `w_meas3d`}, with three bars per group, CL (`#2a78d6`), C + XF (`#eb6834`) and C (a third colour from the same palette, checked with the dataviz validator).
  - Bar height = mean over 3 seeds; error bar = seed SD (ddof = 1), as in Figure 1.
  - Label each bar with its value, and label the drop on the `w_meas3d` group.
- Consistency check: the CL and C + XF numbers must equal the round-2 §2.2 values within 2e-4. The script asserts this from the `metrics.json` files.
- Outputs:
  - main: `W/a1_round2/figures/a1r2add_width_T1_qwtd_abs.pdf`;
  - companion panel, the same layout for the per-event median T1 (from saved predictions);
  - T2 (AUC) panel, for completeness;
  - `a1r2add_figure_data.json`, the plotted numbers.
- Work split: a subagent (Sonnet) writes the script from this spec; the main session reviews the figure.

## 5. Addendum tech note

- Files:
  - source: `R/docs/technote_a1_round2_addendum.md`;
  - build directory: `R/docs/technote_a1_round2_addendum-tex/`, using a copy of `md2tex.py`;
  - compile with `W/tools/tectonic/tectonic -X compile`;
  - output: `R/docs/technote_a1_round2_addendum.pdf`.
- Contents, about 2 pages:
  1. Reviewer request, and a pointer to Figure 1 of the round-2 note.
  2. Definition of C (§2, items 2–3), with its training command and run paths.
  3. Table: T1 charge-weighted, T1 per-event median and T2 for nominal and Δ `w_meas3d`, three models, mean ± seed SD, with per-seed bootstrap CIs in a short appendix.
  4. The new figure, plus the per-event-median companion.
  5. Reading. This states the observed result; nothing is assumed in advance. The question is whether C's width sensitivity tracks C + XF (the charge-only encoder is robust, so the CL loss comes from light-in-encoder pretraining) or CL. Also state C's nominal T1 compared with C + XF, which measures what late light adds.
- Work split: a subagent (Sonnet) drafts the Markdown from `summary.md` and this plan, and builds the PDF. The main session checks every number against `metrics.json`.

## 6. Execution order

1. Write `a1r2add.pbs` and the task list; review; submit. This is the only step that uses compute (about 1 node-hour).
2. When the job finishes: check acceptance (§3.1, §3.2) and the summary.
3. Figure script (§4).
4. Addendum note and PDF (§5).
5. Commit the scripts, the plan and the addendum note (.md, .tex, .pdf). The run outputs stay in W.

## 7. Out of scope

- Other width variants (`w_meas`, `w_meas3d_Y`, `w_meas3d_UV`, `w_diff*`) for C.
- Light-variant tests for C, which have no meaning for a model without light.
- More seeds, other label fractions, and PANDA.

## 8. Open points

- **C's task set.** Planned: `hit,evt_nu,flavor,energy`, which drops T5 because it uses light as a target. The alternative is `hit,evt_nu` only. That is closer to "only the tasks in the figure", but further from the CL / C + XF training mix.
- **Checkpoint selection.** C uses the same `best.pt` rule as s3 (validation over all its tasks). Confirm that this matches how the CL and C + XF checkpoints were chosen.
