---
title: light_tok_ablation_plan.md
---

# Light-tokenizer ablation (OpFlash vs per-PMT tokens): plan

Plan for the requests in `light_tok_ablation_preplan.md`. Written 2026-12-04, after a read-only check of the code and the work dir while the charge-stem round (`abl1`) is still running.

The study pretrains two qlfm-M CL arms that differ from the charge-stem baseline only in the light tokenizer. It fine-tunes them like the baseline, then adds a second pretraining seed for the baseline and for the better flash arm:

| arm | dir name | `--light-tok` | light tokens / event | features / token | status |
|---|---|---|---|---|---|
| L0 | `abl1_nostem` | `pmt` | 120 | 17 | **reused** from `$W/abl1` (pretrain done; 3 fine-tunes done) |
| L1 | `abl_lt_flash` | `flash` | 1 | 123 | new |
| L2 | `abl_lt_pmtflash` | `pmt_flash` | 120 | 3 | new |

Execution follows the `abl1` pattern. One command on a login node submits a self-chaining set of PBS jobs, and all state lives on the filesystem. Total cost is about 13–17 node-h (section 7).

Paths:

```
R    = /lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch          (main checkout; do not run jobs from it)
WT   = /lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-wt-ablt/multi-modal-qlmatch   (new worktree, branch ablt; jobs run from here)
WA   = /lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-wt-abl1/multi-modal-qlmatch   (abl1 worktree; READ-ONLY, its jobs are running)
W    = /lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work                          ($QLFM_WORK)
Y    = /lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work                            (reference, read-only)
ABLT = $W/ablt                                                                            (all output of this round)
PY   = $W/tools/pimm/.venv/bin/python                                                     (pimm venv, as abl1)
```

---

## 0. Facts this plan relies on, and corrections to the preplan

File references are to branch `abl1` at `1981887` (the commit the L0 baseline ran from), unless stated otherwise.

1. **The has-flash flag is always 1: a bug, which must be fixed.**
   - The converter initialises `fl_t = -1.0` for events with no flash (`qlfm/data/convert.py:117`).
   - `tokenize_flash` treats only `fl_t < -1e3` as "no flash" (`qlfm/tokenize.py:182`, `has = (fl_t > -1e3)`).
   - So a flash-less event gets has-flash = 1, a flash time of −1 µs (−1/3 after scaling) and zero PE. In the SBND training window (`G.LIGHT_EDGES`, about −3 to 21 µs) that is a plausible real flash time.
   - Measured on `$W/cache/sbnd_m` (2026-12-04): `fl_n == 0` ⇔ `fl_t == −1` ⇔ `fl_pe ≤ 0` holds exactly. 18,596 of 627,205 BNB events (3.0%), 12 of 268,839 νe CC and 10 of 26,744 NC have no flash: **18,618 of 922,788 (2.0%) overall.**
   - The preplan's "events with no flash in the window get has-flash = 0 and zero features" is therefore not what the code does. Fix in step 1 (section 2, item 1).
2. **The cache has the flash columns.** All 60 shards under `$W/cache/sbnd_m/{bnb(40),nuecc(18),ncdr(2)}` have `ev_fl_pmt` (float32 [n, 120]), `ev_fl_t`, `ev_fl_pe` and `ev_fl_n`.
   - `$W/cache/sbnd_m` is a symlink to the `LArTPC_FM/yuhw` copy and carries a `VERIFIED` marker.
   - `EventDataset` emits `fl_pmt/fl_t/fl_pe` whenever the shard has them (`dataset.py:125-128`), and `collate` adds them only if every item has them (`dataset.py:167-170`). No loader change is needed. **No need to confirm the path with Haiwang.**
3. **The recipe comes from `abl1_nostem`, not from `$Y/sbnd_full/pre/m_cl`.** The `m_cl` `args.json` predates #16 and has no `light_tok`, `pmt_pos`, `charge_stem`, `pos3d` or `blobs` keys. Copying it would silently give `--pmt-pos v1` and the 3D defaults. Use `PRE_ARGS_COMMON` from `$WA/scripts/abl1_common.sh`, which is exactly L0's recipe:
   - `--subset pre_f0.90 --bs 64 --d 384 --depth 12 --heads 6 --steps 34000 --light 1 --width native --domain sim --pmt-pos v2 --pos3d 0 --blobs 0 --aux3d-weight 0 --charge-stem mlp --stem-visible-only 0`, seed 0, with the three-sample `--corpus` and `--splits $W/cache/splits_sbnd_full.npz`.
   - `pre_f0.90` is the preplan's "train" (737,991 events).
4. **Tokenizer details** (`tokenize.py:166-191`, `fm.py:41,60-65`, `encoder.py:223-261`):
   - `flash`: one token, features `[log1p PE per PMT (G.N_PMT), t/3, log1p total, has]`. That is 123 features for SBND, sized from `G.N_PMT`, so `QLFM_DETECTOR=sbnd` must be set (the `abl1` common script does this). The embedding is `FlashEmbed`: an MLP plus one learned position vector, with **no PMT position**. `--pmt-pos` is ignored. Pass `v2` anyway, so the args differ from L0's only in `light_tok`.
   - `pmt_flash`: 120 tokens of `[log1p PE of this PMT, log1p total, has]` through `LightEmbed`, which uses `--pmt-pos v2` (PMT y/z, PMT-id and TPC-side embeddings, as L0). **`--pmt-pos v2` is required:** the pretraining default is v1.
   - The `/3.0` time scale is a plain scale. SBND `fl_t` spans about −3 to 21 µs (median about 1 µs).
   - The flash is the brightest one in the whole light-token window, **not the beam window**. In this cosmic-heavy sample it is often a cosmic flash. This is the intended design (preplan section 3), but it goes into the caveats.
5. **Light masking with one token.** `light_mask` (`fm.py:205-211`) draws a per-event mode: all PMTs masked with p = 0.4, about half of them with p = 0.4, none otherwise.
   - For L1, "partial" masks the single token with probability 0.5. So about 60% of events have the flash masked, the same expected fraction as for L0's PMT tokens, but per event it is all or nothing. The preplan's "effectively all-or-nothing" is right.
6. **The light-loss weight differs across arms (not in the preplan).** The light loss is an unnormalised MSE on the raw token features, added to the charge loss with weight 1.0.
   - The targets differ: 17 time-profile features (L0), 123 features (L1), 3 features (L2). So the *gradient weight* of light vs charge in pretraining differs per arm, not only the reported loss.
   - In L2's partial mode, two of the three features (log1p total, has) are identical on all 120 tokens and can be copied from visible tokens, so that part of L2's light task is trivial.
   - This plan keeps the recipe as implemented (weight 1.0; section 8 lists the alternative). It records the light-to-charge loss ratio, so the confound is documented.
7. **Fine-tuning needs no flags per arm.** With `--fm`, `qlfm/ref/qlfm_backbone.py` `build` restores `light_tok`, `pmt_pos` and `charge_stem` from `fm.pt`. The `abl1` fine-tune line works unchanged:

   ```
   $PY -m qlfm.train_multitask --mode finetune --fm $ABLT/pre/<arm>/fm.pt --backbone qlfm --late-light 0 --pmt-pos v2 \
     --charge-stem mlp --label-frac 0.01 --seed <s> --max-steps 6000 --n-test 10000 \
     --corpus $W/cache/sbnd_m/bnb,$W/cache/sbnd_m/nuecc,$W/cache/sbnd_m/ncdr \
     --splits $W/cache/splits_sbnd_full.npz --domain sim --out $ABLT/down/<arm>_finetune_s<s>
   ```

   - `--corpus` is required: the `train_multitask` default is MicroBooNE. The charge-stem plan's "exact command" omits it, but `abl1_common.sh` `ft_line` passes it.
   - The light-off pass for T5 (`train_multitask.py:138,179-184`) sets `use_light = False`, which also skips the flash tokens. T5 is therefore charge-only for every arm.
   - The T5 target is always the per-PMT `tokenize_light` features (`train_downstream.py:126-130`), as the preplan says. Its docstring "32 x 17" is stale; the shape follows `G.N_PMT`.
8. **Pretraining seed.** `--seed` sets `torch.manual_seed(seed + rank)`, so it changes the initialisation and masks. It also changes the data order: `InfiniteSampler` is seeded with `seed*1000 + rank*7 + step` (`train_pretrain.py:250`). The subset (`pre_f0.90`) and the validation masks (`torch.cuda.manual_seed(1234)`) are fixed. A second seed needs only `--seed 1` and a new output dir.
9. **T2 bright-flash AUC needs a new SBND truth file.** `paper_metrics.t2` (`paper_metrics.py:123-131`) uses `tr["pe_win"][gidx] >= tr["t2_cut"]` from `QLFM_PAPER_TRUTH`, which defaults to `$W/paper/truth.npz`.
   - **That default is the MicroBooNE file** (830,807 events, cut 200 PE). Using it on SBND gidx gives wrong or out-of-range results. No SBND full-cache `truth.npz` or `light_stats.npz` exists under `$W` or `$Y`.
   - To build one:
     1. Run `scripts/r4_light_stats.py`, which sums PE over `G.BEAM_WINDOW_US` = 0–3 µs, with `QLFM_DETECTOR=sbnd`, `QLFM_CORPUS` set to the three-sample cache and `QLFM_SPLITS=splits_sbnd_full.npz`.
     2. Run `python -m qlfm.paper_metrics truth` with `QLFM_LIGHT_STATS`, `QLFM_PAPER_TRUTH`, `QLFM_CORPUS` and `QLFM_SPLITS` pointing to `$ABLT/paper/`.
   - The cut is chosen **on validation**, by balanced accuracy over a log grid of 1 to about 31,600 PE, then snapped to `G.T2_PE_CUTS` = (100, 200, 500, 1000, 2000, 5000). The `geometry.py:95` comment expects a validation best near 2.7k PE, which snaps to 2000.
   - **Never overwrite `$W/paper/truth.npz`.**
   - `abl1_summary.py` reports T2 as the all-event `auc` from `metrics.json`, so L0's bright-flash AUC must also be computed here.
10. **Predictions are on disk.** Fine-tunes save `OUT/<task>/preds_test.npz`. For `evt_nu` it holds `gidx, pred, y`, with global `gidx`. The bright-flash AUC and the has-flash splits can therefore be computed post hoc on CPU for every arm, L0 included. The `hit` predictions are about 3 GB per run.
11. **No flash smoke test exists.** Nothing in `tests/` or `scripts/` exercises the flash tokens. `abl1_check_smoke.py` hardcodes `pmt_pos == v2` and the three `abl1` arm names, and `abl1_common.sh` hardcodes `ARMS`, `arm_stem`, `n_pre_done` and `stage_complete`. New `ablt_*` scripts are needed (section 2).
12. **Commits.** `ad2ed66` (#16, flash tokens) and `eea8fe1` (flash columns) are ancestors of `abl1`. The only code change of this round is the has-flash fix (item 1). It touches the flash path only, so L0 (`pmt`) is bit-identical across the two branches.
13. **The charge-stem round's state (2026-12-04).**
    - All three `abl1` pretrains are done, and the `nostem` and `hwstem` fine-tunes are done (3/3 each).
    - `abl1_s2_hybrid` (job 7945947, preemptable) is queued.
    - There is no `abl1` summary yet.
    - L0's pretrain and its three fine-tunes are therefore already usable.
14. **Real costs from `abl1`** (1 node = 4 GPUs):
    - `nostem` pretraining took about 100 train-min (1579 ev/s), or 1.7–2 node-h including preemption restarts.
    - Fine-tuning 3 seeds in parallel on one node took about 54 min, about 0.9 node-h per arm.
    - Queue waits on `preemptable` were long, up to about 25 h.

### Preplan claims that change

| preplan | this plan |
|---|---|
| no-flash events get has-flash = 0 | false today (item 1); fixed in step 1 |
| copy the args from `$Y/.../m_cl` | copy from `abl1_nostem` / `PRE_ARGS_COMMON` (item 3) |
| L1 `--pmt-pos` "–" | pass `v2` (ignored by `FlashEmbed`), so args differ only in `light_tok` |
| "No update to the repo is needed" (section 9) | needed: has-flash fix, `ablt_*` scripts, flash smoke checks, SBND truth file, summary script |
| confirm the cache path with Haiwang | verified (item 2) |
| T2 bright-flash AUC via `paper_metrics` | requires a new SBND `truth.npz` (item 9) |
| step 2 waits for the charge round's smoke test | that smoke test passed on 2026-12-02; this round can start now |
| pretrain ≈ 2.5–3.5 node-h per arm | ≈ 1.7–2.2 node-h, from `abl1` actuals (item 14) |

---

## 1. Arms and runs

| run | pretrain dir | pretrain seed | fine-tunes | when |
|---|---|---|---|---|
| L0 | `$W/abl1/pre/abl1_nostem` (reused, read-only) | 0 | `$W/abl1/down/abl1_nostem_finetune_s{0,1,2}` (reused) | done |
| L1 | `$ABLT/pre/abl_lt_flash` | 0 | `$ABLT/down/abl_lt_flash_finetune_s{0,1,2}` | first pass |
| L2 | `$ABLT/pre/abl_lt_pmtflash` | 0 | `$ABLT/down/abl_lt_pmtflash_finetune_s{0,1,2}` | first pass |
| L0′ | `$ABLT/pre/abl1_nostem_ps1` | 1 | `$ABLT/down/abl1_nostem_ps1_finetune_s{0,1,2}` | first pass (submitted with L1, L2, as the preplan suggests) |
| L1′ and/or L2′ | `$ABLT/pre/abl_lt_<x>_ps1` | 1 | `..._ps1_finetune_s{0,1,2}` | after the first-pass summary (section 3, stage 3) |

Pretrain arguments: `PRE_ARGS_COMMON` + `--light-tok {pmt|flash|pmt_flash}` + `--seed {0|1}`. Nothing else changes.

- L0′ runs from the `ablt` branch. The has-flash fix doesn't touch the `pmt` path (gate 1 checks this), so L0′ is directly comparable with L0.
- L0′ also gives the charge-stem round its pretraining-noise estimate.
- The fine-tune seeds are 0, 1, 2 for every pretraining, all tasks T1–T5, 1% labels (`lab_f0.01`, 7,380 events), with the command in item 0.7.

**Fairness check (gate 3).** For each new pretrain, `args.json` must match `$W/abl1/pre/abl1_nostem/args.json` except for `light_tok`, `seed` (′ runs), `out`, `n_params`, `time_limit` and the job-id stdout key.

---

## 2. Code (step 1, on branch `ablt`)

All defaults stay unchanged, and existing checkpoints (M CL, P3, the `abl1` arms) must still load strictly.

1. **Has-flash fix** (`qlfm/tokenize.py:182`): `has = (fl_t > -1e3) & (fl_pe > 0)`.
   - This is exact on this cache (item 0.1) and also keeps the old `< -1e3` sentinel.
   - `t` is already zeroed when `has = 0`; with `fl_pe = 0` the PE features are already zero.
   - Update the docstring: "converter writes −1 and zero PE when there is no flash".
   - No cache rewrite is needed. No existing checkpoint uses `flash` or `pmt_flash`.
2. **`scripts/ablt_common.sh`**, adapted from `$WA/scripts/abl1_common.sh`:
   - `ABL=$W/ablt`, arms `abl_lt_flash abl_lt_pmtflash abl1_nostem_ps1` plus the ′ arms.
   - An `arm_args` case giving `--light-tok`/`--seed` per arm.
   - `L0_PRE=$W/abl1/pre/abl1_nostem` and `L0_DOWN=$W/abl1/down`, read-only.
   - `check_code` requires `*-wt-ablt/*` and branch `ablt`.
   - PBS job names `ablt_s<N>_<short>` with short ids `L1 L2 L0p1 L1p1 L2p1`. They must **not** contain `abl1`, so that the `abl1` status and submit scripts never see them, and vice versa.
3. **`scripts/pbs/ablt_{smoke,pre,ft,stats,summary}.pbs`**, copied from the `abl1` ones. `ablt_stats.pbs` is new (section 3, stage T).
4. **`scripts/ablt_check_smoke.py`**, for the gates in section 4.
5. **`scripts/ablt_summary.py`**, built from `abl1_summary.py`. Output in section 5. It reads L0 from `$W/abl1` and the rest from `$ABLT`. It computes:
   - the bright-flash AUC (reusing `paper_metrics.t2` with `QLFM_PAPER_TRUTH=$ABLT/paper/truth.npz`);
   - the has-flash splits (from the cache's `ev_fl_n`);
   - the second-seed decision (section 3).
6. **`scripts/ablt_{submit,status}.sh`**: as in `abl1`, including `--resume` and `--chain`. `ablt_submit.sh` refuses to run while any `ablt_s*` job is queued or running.
7. **`tests/test_ablt.py`** (CPU):
   - has = 0 when `fl_t = −1, fl_pe = 0`, with the time and PE features zero;
   - unchanged output for real flashes;
   - `tokenize_light` output bit-identical before and after the change;
   - `FM` builds with each `light_tok`, with `light_feat` = 17 / 123 / 3 under `QLFM_DETECTOR=sbnd`;
   - the `abl1_nostem` `fm.pt` and M CL load strictly.

---

## 3. Stages (unattended)

```
stage 0  ablt_smoke    (1 node, 1 h, preemptable→debug-scaling→debug, -r n)   gates 1–5 → GATE_OK
   ├── stage T  ablt_stats   (1 node, 1 h, CPU)        SBND light_stats.npz + truth.npz → $ABLT/paper/
   ├── stage 1  ablt_pre L1   (1 node, 5 h wall, --time-limit 290, resume from ckpt.pt, ≤6 retries)
   ├── stage 1  ablt_pre L2
   └── stage 1  ablt_pre L0p1
          └── stage 2  ablt_ft <arm>  (1 node, 2 h, 3 seeds on GPUs 0–2 via run_queue.sh, ≤4 retries)
stage 3  ablt_summary first pass  (after the L1 and L2 fine-tunes and stage T; mkdir-lock)
          → summary_pass1.{md,json}, decision_seed2.json → stage 1 for L1p1 and/or L2p1 → stage 2
stage 4  ablt_summary final       (after every fine-tune, stage T and decision) → summary.{md,json}, COMPLETE
```

- **Chaining** works as in `abl1`. Each stage checks the files on disk and, if complete, submits its successor, otherwise it resubmits itself with `RETRY+1`. The stage that completes the last required fine-tune takes the `tasks/s3.lock` or `tasks/s4.lock` lock and submits the summary.
- **Stage T** (SBND truth) is independent of the GPUs. Gate 5 runs it on 2,000 events in stage 0 first. Stage 3 waits for its outputs.
- **Second-seed rule** (stage 3, written to `decision_seed2.json` and `STATUS` before any ′ submission). Compare L1 and L2 on mean T1 (hit F1) and mean T2 (all-event AUC) over the 3 fine-tune seeds:
  - A metric is **tied** when the min–max seed ranges of L1 and L2 overlap.
  - If both metrics are tied, run **both** L1′ and L2′ (the preplan's tie rule).
  - Otherwise, take the arm that wins every non-tied metric. If the arms win different metrics, run both.
  - `SEED2=manual` in `ablt_common.sh` stops after stage 3 instead and waits for `ablt_submit.sh --seed2 L1|L2|both`.
- **Running beside `abl1`.**
  - Nothing reads from or writes to `$WA` or `$W/abl1` except the read-only L0 inputs.
  - All jobs use `preemptable`, which allows 20 queued jobs per user; `abl1` has 1 queued.
  - The debug queues allow one queued job per user. Stage 0 tries `preemptable` first, so it doesn't block `abl1`, which no longer uses them.

User commands (login node):

```bash
bash $WT/scripts/ablt_submit.sh            # stage 0; SSH can be closed
bash $WT/scripts/ablt_status.sh            # STATUS tail, qstat (ablt_* only), per-arm step and fine-tune counts
bash $WT/scripts/ablt_submit.sh --resume   # resubmit the first incomplete stage per arm
```

---

## 4. Acceptance gates (stage 0)

Stage 0 writes `$ABLT/GATE_OK` only if all of these pass. Otherwise it writes `GATE_FAIL` with the reason.

1. `pytest tests/test_ablt.py tests/test_abl1.py` passes.
2. **GPU smoke**, on small subsets of the real splits:
   - 200-step 4-rank pretrains of L1 and L2, then a 100-step fine-tune of each (`--n-test 300 --n-test-light 300 --n-val 100 --eval-every 50`, as the `abl1` smoke).
   - Assert that the batch carries `fl_pmt/fl_t/fl_pe` and no `blob_*`, `hb_hit` or `hb_blob` arrays (same loader assertion as `abl1`).
   - Assert that the fine-tuned backbone's `light_tok` equals the arm's, and that `light_feat` is 123 or 3.
   - Assert finite losses, and a projected pretrain time below 12 node-h per 34k steps.
   - Record events/s per arm.
3. **Fairness:** the smoke `args.json` files differ from `abl1_nostem`'s only in the allowed keys (section 1).
4. **Light-loss diagnostic** (logged, not blocking): `loss_l / loss_c` and `loss_l_all / loss_c` at step 200 for L1 and L2, next to L0's step-4000 values from its `log.jsonl` (item 0.6).
5. **Has-flash fraction** on train, val and test, from `ev_fl_n` (expected about 2%; item 0.1), plus the smoke of stage T on 2,000 events. The fraction of tokens with `has = 0` in a smoke batch must equal the `ev_fl_n == 0` fraction of that batch. This is the end-to-end check of the fix.

---

## 5. Outputs and report

```
$ABLT/
  STATUS, GATE_OK | GATE_FAIL, COMPLETE
  smoke/ (throughput.txt, has_flash.json, loss_ratio.json)
  paper/light_stats.npz, truth.npz, t2_cut.json        # SBND, val-chosen cut
  pre/<arm>/{fm.pt, ckpt.pt, args.json, log.jsonl, done}
  down/<arm>_finetune_s{0,1,2}/{metrics.json, best.pt, <task>/...}
  summary_pass1.{md,json}, decision_seed2.json, summary.{md,json}
  tasks/ logs/
```

`summary.md` contains:

1. **Main table:** T1 hit F1, T2 AUC (all events), T3 macro-F1, T4 energy resolution ↓, T5 light MSE ↓ for L0, L1, L2.
   - Each entry is the mean and the min–max over the 3 fine-tune seeds.
   - For arms with two pretraining seeds, it also gives each pretraining seed separately and the pooled 6 runs.
   - It includes the preplan's reference rows (SBND-pre M CL, P3, Wire-Cell), copied from the 2026-11-25 deck.
2. **T2 bright-flash AUC** with the val-chosen SBND cut (`t2_cut.json` records the grid best and the snapped cut), for every arm including L0.
3. **Has-flash:**
   - the has-flash fraction of the test set;
   - T1 and T2 split by has-flash, with the event counts. The has-flash = 0 group is small (about 2% of events, mostly BNB cosmics), so give it with its count and don't over-read it.
4. **Pretraining validation losses:** `val_loss_c` (comparable across arms); `val_loss_l` and `val_loss_l_all` (each on its own target, not comparable); the light/charge loss ratio (item 0.6).
5. **Throughput** (events/s per node) and node-hours per stage, summed from `STATUS` "ended after N min" lines.
6. **Significance rule**, as in the charge-stem round: a difference is real when the seed ranges don't overlap and the means differ by more than about twice the typical seed range (about 0.004 in T1). Once L0′ exists, use the pooled spread over both pretraining seeds. Readings as in preplan section 7.

**Afterwards:** write `docs/technote_light_tok_ablation.md`, and add the job IDs and node-hours to the ledger in `docs/paper-campaign.md` (`## Node-hour ledger`).

---

## 6. Implementation order (interactive session, before submission)

1. Create the worktree from the `abl1` branch head, without touching `$WA`:
   `git -C $R worktree add -b ablt ../fm4npp-lartpc-wt-ablt abl1`. Copy this plan and the preplan into `$WT/multi-modal-qlmatch/docs/`.
2. The has-flash fix and `tests/test_ablt.py`; run the tests on a login node (CPU).
3. `ablt_common.sh`, the PBS scripts, `ablt_check_smoke.py`, `ablt_summary.py`, and `ablt_{submit,status}.sh`. Dry-run `ablt_summary.py --allow-partial` on L0 alone; it reads only existing `abl1` outputs.
4. A code-review pass on the diff (subagent).
5. **Ask the user before committing.** Then the user runs `ablt_submit.sh`.

**Merging.**
- `ablt` contains the `abl1` commits, so merge `abl1` into `main` first, following the merge plan in memory (conflict in `qlfm/data/dataset.py`, `slopes=` vs `blobs=`: keep both), then merge `ablt`.
- **Before merging `abl1` into `main`:** `docs/architecture_ablation_round1_plan.md` and `docs/light_ablation_round1_plan.md` (the light-removal study, which runs after this round) are untracked on `main` and tracked on `abl1`. Git aborts a merge that would overwrite an untracked file, even one with identical content (checked with git 2.51). On 2026-12-04 both untracked copies were byte-identical to `abl1`'s. Check again with `git show abl1:<path> | cmp - <path>`, then delete them, or move them aside if they have been edited since, and merge. The merge brings them back as tracked files.
- Do not `git worktree remove` either worktree while its jobs are queued.

---

## 7. Compute budget (Polaris, account `LArTPC_FM`)

| stage | work | node-h |
|---|---|---|
| 0 | tests, 2 × 200-step pretrains, 2 × 100-step fine-tunes, gates | ≈ 0.7 |
| T | SBND light stats and truth (CPU, full cache) | ≈ 0.3–0.5 |
| 1 | pretrain L1, L2, L0′ (≈ 1.7–2.2 each, with preemption; L1 has 119 fewer tokens, so it may be a little cheaper) | ≈ 5–6.5 |
| 2 | fine-tune L1, L2, L0′ (≈ 0.9–1.0 each) | ≈ 3 |
| 3 → 1, 2 | L1′ and/or L2′: pretrain + fine-tune (≈ 2.6–3.2 each) | ≈ 2.6–6.4 |
| 3, 4 | summaries | ≈ 0.2 |
| **total** | | **≈ 12–17 node-h** (one ′ flash arm: ≈ 12–14) |

This is small against the allocation. Wall-clock time is dominated by `preemptable` queue waits (item 0.14). Submitting L0′ with L1 and L2 saves one queue cycle.

---

## 8. Open choices (defaults chosen; change before implementation if needed)

| choice | default | alternative |
|---|---|---|
| Has-flash bug (item 0.1) | fix in the tokenizer (`fl_pe > 0`) | leave as is and report it as a known defect (L1/L2 then never see has = 0, and 2% of events get a fake flash at −1 µs) |
| Light-loss weight (item 0.6) | as implemented (weight 1.0 for every arm); record the loss ratio | normalise the light loss per arm (changes the #16 recipe; one more knob) |
| Second-seed choice | automatic, by the rule in section 3 | `SEED2=manual`: stop after the first pass and decide by hand |
| L0′ timing | submitted with L1 and L2 | wait for the first-pass result |
| Flash window | brightest flash in the light-token window, as cached | beam-window flash (out of scope; preplan section 8) |
| T2 bright cut | val-chosen and snapped to `G.T2_PE_CUTS` (`paper_metrics.build_truth`) | the unsnapped val best |

## 9. Caveats to carry into the write-up

- The flash token holds the brightest flash in a −3 to 21 µs window, often a cosmic flash, not necessarily the beam flash. L1/L2 vs L0 therefore also compares "one flash" with "all light in the window".
- The light-loss scale differs per arm, so the effective light weight in pretraining differs (item 0.6). The light losses are not comparable across arms.
- L2's partial-mask light task is partly trivial (shared features on all tokens).
- If the has-flash fix is adopted, L1/L2 test the fixed tokenizer. Haiwang's repo still has the bug, so report it upstream.
- With one pretraining seed for L2 or L1 (whichever is not repeated), its spread covers fine-tune noise only.
