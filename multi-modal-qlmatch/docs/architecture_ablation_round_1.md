# Tech note: Architecture ablation, round 1 (charge stem and light tokenizer, SBND simulation)

Date: 2026-12-10. Two completed ablation campaigns on SBND simulation: the charge-stem round (branch `abl1`, 3 arms) and the light-tokenizer round (branch `ablt`, 3 arms, with a second pretraining seed for two of them).

Plans:
- `docs/architecture_ablation_round1_plan.md` (charge stem)
- `docs/light_tok_ablation_plan.md`, `docs/light_tok_ablation_preplan.md` (light tokenizer)

Raw outputs: `fm4npp-lartpc-work/abl1/` and `fm4npp-lartpc-work/ablt/`
- `summary.{md,json}`, `STATUS`, `logs/` in each directory
- `ablt/paper/t2_cut.json`, `ablt/smoke/{has_flash.json,throughput.txt,loss_ratio.json}`

## Summary

All numbers are test metrics of fine-tuned qlfm-M CL models (1% labels), mean over 3 fine-tune seeds unless stated. Arm A of the charge round is the same model as L0 of the light round.

**Charge-stem round (one pretraining seed per arm).**
- **A CNN charge stem helps.** T1 hit F1: A (no stem) 0.9225, B (Haiwang's stem, masking leak fixed) 0.9423, C (hybrid stem) 0.9468. B − A = +0.0198 and C − A = +0.0243. The fine-tune seed ranges in T1 are 0.0013 (A) and 0.0002 (B, C) wide. T3 and T5 move the same way (T3 B − A +0.0130, C − A +0.0214; T5 B − A −0.0323, C − A −0.0423, lower is better).
- **Hybrid versus Haiwang's stem is not established.** C − B is +0.0045 in T1, +0.0084 in T3 and −0.0100 in T5. These gaps are of the same order as the pretraining-seed spread seen in the light round (section 5). T2 and T4 differences between B and C are 0.0004 and 0.0007.
- **C costs about twice as much as B in pretraining.** 788 against 1398 events/s per node; 3.26 against 1.99 train node-h. C also ran out of memory in fine-tuning on a 40 GB GPU and needed `--accum 2`.
- **No sign of a masking leak.** The masked-charge val losses of B and C (0.2890, 0.3001) are close to A's (0.2749) rather than near P3's 0.241, which benefits from its stem and blob leaks.

**Light-tokenizer round (L0 and L2 have two pretraining seeds, L1 has one).**
- **Per-PMT time-profile tokens are much better than a flash token.** T1 pooled over both pretraining seeds: L0 0.9210, L2 (flash on 120 PMT tokens) 0.8635, L1 (one flash token) 0.8075 (seed 0). L1 − L0 = −0.1135 and L2 − L0 = −0.0575 in T1. The gaps in T2 to T5 have the same sign.
- **L2 is better than L1** (T1 +0.0561), but still far below L0.
- **Possible confound:** the light loss is not normalised per tokenizer. Its weight relative to the charge loss is larger in the flash arms (val light/charge ratio 1.5 for L0, 5.1 for L1, 2.3 for L2), and their masked-charge loss is also worse. Part of the gap may come from this rather than from the token content alone (section 7).
- **Bright-flash events do not explain the gap.** T2 bright-flash AUC (seed 0): L0 0.9874, L1 0.9595, L2 0.9717. Dim-flash AUC: 0.9719, 0.9462, 0.9575.
- **A has-flash bug was found and fixed before the L1 and L2 pretrains.** About 2.0% of events have no flash; the old tokenizer marked them as having one.

**Pretraining-seed noise (new).**
- **Fine-tune seed ranges understate the noise.** L0 T1 is 0.9225 (pretrain seed 0) against 0.9195 (seed 1), and the ranges do not overlap. L2 T1 is 0.8684 against 0.8587. The pretraining-seed difference in T1 is 0.0030 (L0) and 0.0098 (L2).
- **Effect on the conclusions.** Stem against no stem (+0.020, +0.024 in T1) and flash against per-PMT (−0.06 to −0.11 in T1) stay far above this. Hybrid against Haiwang's stem (+0.0045 in T1) does not.

**Recommendations (not settled facts).**
- Keep per-PMT tokens with `--pmt-pos v2` as the default light tokenizer.
- Adopt a charge stem. Use B unless a second pretraining seed of B and C shows that C is better.

## 1. Setup common to both rounds

- **Model:** qlfm-M CL (d = 384, 12 layers), 34,000 pretraining steps, 64 events per GPU on 4 GPUs (one Polaris node), pretraining seed 0 unless stated.
- **Data:** SBND simulation cache `sbnd_m` (`bnb`, `nuecc`, `ncdr`). Splits `splits_sbnd_full`: pretraining subset `pre_f0.90` 737,991 events, validation 92,589, test 92,208.
- **No Wire-Cell 3D information:** `--pos3d 0 --blobs 0 --aux3d-weight 0`. Native widths (no width correction). `--pmt-pos v2`.
- **Fine-tuning:** all tasks T1 to T5 together, 1% labels (`lab_f0.01`, 7,380 events), fine-tune seeds 0, 1, 2, `--n-test 10000`. Environment: the `pimm` venv.
- **Tasks and metrics:**
  - **T1:** hit-level ν/cosmic F1, charge-weighted (`f1_q`). Higher is better.
  - **T2:** ν event AUC. Higher is better.
  - **T3:** flavour macro-F1. Higher is better.
  - **T4:** energy resolution. Lower is better.
  - **T5:** light MSE predicted from charge. Lower is better.
- **Cell format:** mean (min–max, n). n is the number of fine-tune runs.
- **Shared baseline:** arm A of the charge round (`abl1_nostem`) is L0 of the light round. It was trained once and is reused.
- **Reference rows** are copied from the summaries: SBND-pre M CL (v1 PMT positions, no stem), P3 (CNN stem and all 3D components), and Wire-Cell (T1 only, 0.931).

## 2. Charge-stem round

### 2.1 Arms

| arm | directory | `--charge-stem` | description |
|---|---|---|---|
| A | `abl1_nostem` | `mlp` | no stem (per-hit MLP only) |
| B | `abl1_hwstem` | `cnn` | Haiwang's sparse-CNN stem, with the masking leak fixed (`--stem-visible-only 1`) |
| C | `abl1_hybrid` | `hybrid` | Haiwang's stem plus a per-hit readout (plan section 4) |

- **Masking leak.** In P3 the stem ran on all hits, including hits of masked tokens, so it saw the target. `--stem-visible-only 1` restricts the stem to hits of visible tokens in pretraining. B and C use it. The default is 0, so P3 stays reproducible.
- **Hybrid stem (plan section 4).** It adds a parallel branch to the hit MLP, with a last layer that starts at zero (a fresh model equals A). The branch has residual sparse blocks, a per-hit readout that fuses the pixel feature with the raw hit features, footprint painting of ±1 tick bin, an anisotropic first convolution and one downsample level.
- **Commits:** 417fbe0 (code, pipeline), 1981887 (smoke-gate fix), be79fd1 (hybrid `--accum 2`). Merged as 83ef9d6.

### 2.2 Results

| | T1 hit F1 | T2 AUC | T3 macro-F1 | T4 energy resolution (lower is better) | T5 light MSE (lower is better) |
|---|---|---|---|---|---|
| A: no stem | 0.9225 (0.9218–0.9231, n=3) | 0.9923 (0.9913–0.9931, n=3) | 0.7678 (0.7660–0.7700, n=3) | 0.2124 (0.2105–0.2135, n=3) | 0.6279 (0.6270–0.6293, n=3) |
| B: Haiwang's stem (leak fixed) | 0.9423 (0.9422–0.9423, n=3) | 0.9952 (0.9944–0.9959, n=3) | 0.7808 (0.7763–0.7840, n=3) | 0.2082 (0.2081–0.2085, n=3) | 0.5957 (0.5948–0.5973, n=3) |
| C: hybrid stem | 0.9468 (0.9467–0.9469, n=3) | 0.9956 (0.9950–0.9960, n=3) | 0.7891 (0.7868–0.7905, n=3) | 0.2075 (0.2033–0.2102, n=3) | 0.5856 (0.5845–0.5872, n=3) |
| *reference: SBND-pre M CL* | *0.920–0.922* | *0.994–0.997* | *0.766–0.772* | *0.218–0.219* | *0.623–0.624* |
| *reference: P3* | *0.964–0.966* | *0.997–0.998* | *0.796–0.801* | *0.200–0.203* | *0.567–0.576* |
| *reference: Wire-Cell* | *0.931* | | | | |

![Charge-stem round: T1 to T5 per arm. Dots are single fine-tune runs; bars are min–max over seeds 0 to 2. Light grey band: SBND-pre M CL. Dark grey band: P3. Dashed line: Wire-Cell (T1).](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch/docs/architecture_ablation_round_1-tex/fig_charge_round.pdf)

Differences between arm means (computed from `summary.json`; for T4 and T5 a negative value is an improvement):

| difference | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|
| B − A | +0.0198 | +0.0029 | +0.0130 | −0.0042 | −0.0323 |
| C − A | +0.0243 | +0.0033 | +0.0214 | −0.0049 | −0.0423 |
| C − B | +0.0045 | +0.0004 | +0.0084 | −0.0007 | −0.0100 |

- **Stem against no stem.** Both stems improve all five metrics. In T1 the B and C seed ranges do not touch the A range, and the T1 gains are more than 10 times the largest fine-tune seed range of any arm (0.0013).
- **Both stems are still below P3 in T1.** B is at 0.9423 and C at 0.9468, against 0.964–0.966 for P3. Both are above Wire-Cell (0.931). P3 has other 3D components and the leak, so the remainder is not attributed here.
- **C against B.** C is ahead in T1, T3 and T5 and ties in T2 and T4. The fine-tune ranges are narrow, but see section 5 for the pretraining-seed noise.

### 2.3 Pretraining validation losses, throughput and cost

2048 validation events, identical masks, step 34,000.

| arm | masked charge | masked light | light from charge only | events/s (node) | train node-h | job node-h (pretrain / fine-tune) |
|---|---|---|---|---|---|---|
| A: no stem | 0.2749 | 0.4191 | 0.6046 | 1578.9 | 1.66 | 1.62 / 0.90 |
| B: Haiwang's stem | 0.2890 | 0.4159 | 0.5983 | 1398.3 | 1.99 | 1.78 / 1.02 |
| C: hybrid stem | 0.3001 | 0.4175 | 0.6006 | 788.0 | 3.26 | 3.13 / 1.13 |

- The masked-charge loss is higher for B and C than for A (0.2890 and 0.3001 against 0.2749), while their downstream scores are better. A lower masked-charge loss in pretraining therefore does not predict the fine-tune ranking here.
- The masked-light losses are within 0.003 of each other.
- Train node-h is the pretraining time from the training log. Job node-h is the wall time of the PBS jobs (one node each). They differ because of start-up, evaluation and preemption.

### 2.4 Deviations and issues

- **Hybrid fine-tune ran out of memory.** On the 40 GB A100 at batch size 32, all 3 seeds failed within seconds with `torch.OutOfMemoryError` (first attempt 2026-12-05). Fine-tuning encodes all tokens; pretraining encodes only the visible 40%. The chain stalled after 4 empty retries until 2026-12-07.
- **Fix:** hybrid fine-tunes use `--accum 2` (two micro-batches of 16, effective batch 32, same learning rate and steps) and `PYTORCH_ALLOC_CONF=expandable_segments:True`. A and B ran at batch size 32 without accumulation (accum 1, 1, 1 for both; 2, 2, 2 for C).
- **Consequence:** the per-hit loss is averaged within each micro-batch of 16 before combining, and the loss-scale running average is updated per micro-batch. This is a small difference in loss weighting from A and B. Part of C − A and C − B may come from it.
- **Earlier issues:** the stage-0 smoke gate failed because of a CPU-only test of the spconv zero-initialisation check (fixed in 1981887). The hybrid pretrain was preempted about 4 times and resumed from its checkpoints.
- **Corpus flag:** the fine-tune command adds `--corpus W/cache/sbnd_m/{bnb,nuecc,ncdr}`. The plan's command omitted it, and the `train_multitask` default is the MicroBooNE cache.

## 3. Light-tokenizer round

### 3.1 Arms

Arms differ only in the light tokenizer (`--light-tok`). The charge side is arm A (MLP stem).

| arm | directory | `--light-tok` | light tokens × features |
|---|---|---|---|
| L0 | `abl1_nostem` (seed 1: `abl1_nostem_ps1`) | `pmt` | 120 × 17 (per-PMT time profile) |
| L1 | `abl_lt_flash` | `flash` | 1 × 123 (log1p PE per PMT, time, log1p total PE, has-flash) |
| L2 | `abl_lt_pmtflash` (seed 1: `abl_lt_pmtflash_ps1`) | `pmt_flash` | 120 × 3 (log1p PE of this PMT, log1p total PE, has-flash), with `--pmt-pos v2` |

- **Second pretraining seed.** L0 (seed 1) was submitted with the first pass. L2 (seed 1) was chosen automatically by the plan's rule on 2026-12-09: L2 won every non-tied metric (T1 and T2), so only L2 got a second seed. L1 has one pretraining seed.
- **Commits:** 824102e (arms, tokenizer fix, pipeline), 0630aab (smoke-gate check fix). Merged as 90a1e53.

### 3.2 Has-flash bug and smoke-gate failure

- **Has-flash bug.** The converter writes `fl_t = -1` and `fl_pe = 0` for events without a flash. `tokenize_flash` tested only `fl_t > -1e3`, so these events got has-flash = 1, a flash time of −1 µs (a plausible real time) and zero PE. In `sbnd_m`, 18,618 of 922,788 events (2.0%) have no flash. By split: train 2.03% (14,978 of 737,991), val 2.00% (1,854 of 92,589), test 1.94% (1,786 of 92,208).
- **Fix:** `has = (fl_t > -1e3) & (fl_pe > 0)`. No cache rewrite was needed. No earlier checkpoint used `flash` or `pmt_flash`. The smoke test (`smoke/has_flash.json`) with a half-no-flash batch of 256 events gives has = 0 for exactly half the tokens in both arms.
- **Smoke-gate failure (2026-12-05).** The first stage-0 job failed in the smoke results check. The check read `light_tok` from `metrics.json`, but that value is an unused CLI default when `--fm` is set. The fix (0630aab) checks the fine-tuned weights. The gate passed on 2026-12-07 (L1 1685.2 events/s, L2 1585.4 events/s).

### 3.3 Results

| | T1 hit F1 | T2 AUC (all events) | T3 macro-F1 | T4 energy resolution (lower is better) | T5 light MSE (lower is better) |
|---|---|---|---|---|---|
| L0 `pmt`, pretrain seed 0 | 0.9225 (0.9218–0.9231, n=3) | 0.9923 (0.9913–0.9931, n=3) | 0.7678 (0.7660–0.7700, n=3) | 0.2124 (0.2105–0.2135, n=3) | 0.6279 (0.6270–0.6293, n=3) |
| L0 `pmt`, pretrain seed 1 | 0.9195 (0.9187–0.9205, n=3) | 0.9940 (0.9923–0.9955, n=3) | 0.7676 (0.7635–0.7699, n=3) | 0.2138 (0.2129–0.2151, n=3) | 0.6293 (0.6284–0.6306, n=3) |
| **L0 pooled** | 0.9210 (0.9187–0.9231, n=6) | 0.9931 (0.9913–0.9955, n=6) | 0.7677 (0.7635–0.7700, n=6) | 0.2131 (0.2105–0.2151, n=6) | 0.6286 (0.6270–0.6306, n=6) |
| L1 `flash`, pretrain seed 0 | 0.8075 (0.8068–0.8088, n=3) | 0.9820 (0.9815–0.9826, n=3) | 0.6489 (0.6462–0.6519, n=3) | 0.3171 (0.3137–0.3210, n=3) | 0.7532 (0.7515–0.7543, n=3) |
| L2 `pmt_flash`, pretrain seed 0 | 0.8684 (0.8679–0.8690, n=3) | 0.9856 (0.9849–0.9869, n=3) | 0.7004 (0.6982–0.7032, n=3) | 0.2531 (0.2525–0.2536, n=3) | 0.7061 (0.7048–0.7071, n=3) |
| L2 `pmt_flash`, pretrain seed 1 | 0.8587 (0.8575–0.8597, n=3) | 0.9860 (0.9853–0.9873, n=3) | 0.6865 (0.6852–0.6880, n=3) | 0.2580 (0.2570–0.2593, n=3) | 0.7159 (0.7112–0.7198, n=3) |
| **L2 pooled** | 0.8635 (0.8575–0.8690, n=6) | 0.9858 (0.9849–0.9873, n=6) | 0.6935 (0.6852–0.7032, n=6) | 0.2556 (0.2525–0.2593, n=6) | 0.7110 (0.7048–0.7198, n=6) |
| *reference: SBND-pre M CL* | *0.920–0.922* | *0.994–0.997* | *0.766–0.772* | *0.218–0.219* | *0.623–0.624* |
| *reference: P3* | *0.964–0.966* | *0.997–0.998* | *0.796–0.801* | *0.200–0.203* | *0.567–0.576* |

![Light-tokenizer round: T1 to T5 per arm. Circle: pretraining seed 0; square: pretraining seed 1; bars: min–max over 3 fine-tune seeds; dots: single runs; black line: pooled mean. Grey bands as in the charge-round figure.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch/docs/architecture_ablation_round_1-tex/fig_light_round.pdf)

Differences between arm means (pooled for L0 and L2; from `summary.json`):

| difference | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|
| L1 − L0 | −0.1135 | −0.0111 | −0.1188 | +0.1039 | +0.1245 |
| L2 − L0 | −0.0575 | −0.0073 | −0.0742 | +0.0424 | +0.0823 |
| L2 − L1 | +0.0561 | +0.0038 | +0.0446 | −0.0615 | −0.0422 |

- **Ordering.** L0 is best, then L2, then L1, in all five metrics. For T4 and T5 lower is better, so the signs are reversed in the table.
- **Size.** In T1 the L1 − L0 gap is 0.1135 and the L2 − L0 gap is 0.0575. Both are many times the pretraining-seed spread of section 5.
- **T2 is the least affected metric.** L1 − L0 is −0.0111 in all-event AUC.

### 3.4 T2 by flash brightness

The beam window is 0–3 µs. An event is bright if its PE in that window is at least 5000. The cut was chosen on validation: best 3550 PE (balanced accuracy 0.9099), snapped to the grid 100, 200, 500, 1000, 2000, 5000. The fraction bright is 0.7745.

| run | bright AUC | dim AUC | all-event AUC |
|---|---|---|---|
| L0, pretrain seed 0 | 0.9874 (0.9863–0.9882, n=3) | 0.9719 (0.9683–0.9761, n=3) | 0.9923 (0.9913–0.9931, n=3) |
| L0, pretrain seed 1 | 0.9950 (0.9942–0.9964, n=3) | 0.9723 (0.9599–0.9844, n=3) | 0.9940 (0.9923–0.9955, n=3) |
| L1, pretrain seed 0 | 0.9595 (0.9528–0.9676, n=3) | 0.9462 (0.9393–0.9520, n=3) | 0.9820 (0.9815–0.9826, n=3) |
| L2, pretrain seed 0 | 0.9717 (0.9680–0.9751, n=3) | 0.9575 (0.9572–0.9578, n=3) | 0.9856 (0.9849–0.9869, n=3) |
| L2, pretrain seed 1 | 0.9740 (0.9702–0.9780, n=3) | 0.9575 (0.9545–0.9617, n=3) | 0.9860 (0.9853–0.9873, n=3) |

![Light-tokenizer round: T2 AUC for bright-flash and dim-flash events. Circle: pretraining seed 0; square: pretraining seed 1; bars: min–max over fine-tune seeds.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch/docs/architecture_ablation_round_1-tex/fig_t2_bright_dim.pdf)

- The ordering L0 > L2 > L1 holds for both bright and dim events, and for both pretraining seeds where they exist. The gap is larger for bright events (L0 − L1 about 0.028 to 0.036 at seed 0 and 1) than for dim events (about 0.026).
- The bright AUC of L0 differs between its pretraining seeds by 0.0076 (0.9874 against 0.9950), with non-overlapping ranges. The dim AUC of L0 is the same for both seeds (0.9719, 0.9723) with a wide range for seed 1.

### 3.5 Events without a flash

The group with no flash is small: 178 of the 10,000 T1 test events. Read its numbers with the counts. T2 AUC is not defined for it (the 147 T2 events in this group are all of one class).

| run | T1 F1 (flash, n=9822) | T1 F1 (no flash, n=178) |
|---|---|---|
| L0, pretrain seed 0 | 0.9228 (0.9221–0.9235, n=3) | 0.8996 (0.8984–0.9004, n=3) |
| L0, pretrain seed 1 | 0.9200 (0.9191–0.9210, n=3) | 0.8859 (0.8826–0.8887, n=3) |
| L1, pretrain seed 0 | 0.8083 (0.8076–0.8096, n=3) | 0.7472 (0.7467–0.7475, n=3) |
| L2, pretrain seed 0 | 0.8690 (0.8686–0.8696, n=3) | 0.8259 (0.8197–0.8301, n=3) |
| L2, pretrain seed 1 | 0.8594 (0.8582–0.8604, n=3) | 0.8051 (0.8034–0.8085, n=3) |

- Events without a flash have lower T1 F1 than the rest in every arm (by 0.023 to 0.061). They are mostly BNB cosmics.
- The has-flash fix matters for this group only. It affects about 2% of events and cannot explain the 0.06 to 0.11 gap in the full sample.

### 3.6 Pretraining validation losses

2048 validation events, identical masks, step 34,000. The masked-charge loss is comparable across arms. The light losses are on different targets (17, 123 or 3 features) and are not comparable. Their ratio to the charge loss shows the effective light weight.

| arm | pretrain seed | masked charge | masked light | light from charge only | light / charge | events/s (node) | train node-h |
|---|---|---|---|---|---|---|---|
| L0 `pmt` | 0 | 0.2749 | 0.4191 | 0.6046 | 1.5244 | 1578.9 | 1.66 |
| L0 `pmt` | 1 | 0.2787 | 0.4285 | 0.6180 | 1.5378 | 1580.1 | 1.64 |
| L1 `flash` | 0 | 0.3932 | 1.9926 | 1.8811 | 5.0672 | 1675.0 | 1.56 |
| L2 `pmt_flash` | 0 | 0.3410 | 0.7964 | 1.2319 | 2.3354 | 1583.5 | 1.60 |
| L2 `pmt_flash` | 1 | 0.3388 | 0.7995 | 1.2343 | 2.3600 | 1580.0 | 1.72 |

- The masked-charge val loss is worse in the flash arms (0.3932 for L1, 0.341 and 0.339 for L2) than in L0 (0.275, 0.279). The charge side is the same in all arms.
- Throughput is the same within a few percent in all arms (1,579 to 1,675 events/s). The light tokenizer is not a cost factor.

## 4. Decision rule for the second seed

The plan's rule picks the arm that wins every non-tied metric in T1 and T2 (mean over 3 fine-tune seeds). A metric is tied when the L1 and L2 ranges overlap. Outcome: L2 wins T1 (0.8684 against 0.8075) and T2 (0.9856 against 0.9820) with no overlap. The rule selected L2 on 2026-12-09, written to `STATUS`, and L2 seed 1 was submitted automatically.

## 5. Pretraining-seed noise

Both plans define a "real" difference as: the min–max ranges do not overlap, and the means differ by more than about twice the typical range (about 0.004 in T1 for M CL). The range is over fine-tune seeds only. It does not include the variation from the pretraining seed.

![Pretraining-seed noise: T1 hit F1 of single fine-tune runs for L0 (left) and L2 (right), by pretraining seed. Black line: mean of the three runs.](/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc/multi-modal-qlmatch/docs/architecture_ablation_round_1-tex/fig_pretrain_seed_noise.pdf)

| arm | T1 pretrain seed 0 | T1 pretrain seed 1 | difference | pooled range (n=6) |
|---|---|---|---|---|
| L0 | 0.9225 (0.9218–0.9231) | 0.9195 (0.9187–0.9205) | 0.0030 | 0.0044 |
| L2 | 0.8684 (0.8679–0.8690) | 0.8587 (0.8575–0.8597) | 0.0098 | 0.0115 |

- **Fine-tune ranges understate the noise.** For both arms the two pretraining seeds have non-overlapping T1 ranges. The pretraining-seed difference (0.0030, 0.0098) is about 2 to 9 times the fine-tune seed range of one pretraining seed (0.0011 to 0.0022).
- **The noise differs by arm and metric.** For L0 the seed difference is at most 0.0030 in T1 to T5 (T2 0.0017, T3 0.0002, T4 0.0014, T5 0.0014). For L2 it is larger: T1 0.0098, T3 0.0139, T4 0.0049, T5 0.0098. With two pretraining seeds this is an estimate from a single pair per arm, not a measured distribution.
- **A working estimate:** the pretraining-seed spread is about 0.003 (L0) to about 0.01 (L2) in T1. A difference should be at least a few times this to count as real with one pretraining seed.

Re-reading the two rounds with this spread:

| comparison | T1 difference | verdict |
|---|---|---|
| L1 − L0 | −0.1135 | far above the spread, holds |
| L2 − L0 | −0.0575 | far above the spread, holds |
| L2 − L1 | +0.0561 | far above the spread, holds |
| B − A | +0.0198 | about 2 to 7 times the spread; holds, and also in T3 and T5 |
| C − A | +0.0243 | same |
| C − B | +0.0045 | same order as the spread (0.003 to 0.01); **not established** |

- **C − B** is also +0.0084 in T3 and −0.0100 in T5, similar to the L2 pretraining-seed differences (0.0139 and 0.0098). It is larger than the L0 differences in T3 and T5 (0.0002, 0.0014). With one pretraining seed per arm the data cannot separate these. A second pretraining seed of B and C is needed.
- **B − A and C − A** (+0.0198 and +0.0243 in T1) exceed the largest pretraining-seed difference seen in T1 for the MLP-stem arm (0.0030) by a factor of about 7. They are likely real. The pretraining-seed noise of the stem arms themselves was not measured.

## 6. Conclusions and recommendations

These are recommendations based on one simulation study. They are not settled facts.

- **Light tokenizer.** Keep per-PMT time-profile tokens (`pmt`, `--pmt-pos v2`) as the default. Both flash-based tokenizers are worse in all five metrics (T1 by 0.06 to 0.11). Replacing the per-PMT time profiles with the per-PMT flash PE (L2) is clearly worse, though better than a single flash token (L1).
- **Charge stem.** Adopt a charge stem. Both stems improve T1 by 0.020 to 0.024 and T5 by 0.03 to 0.04 over no stem.
- **Which stem.** Use B (Haiwang's stem with `--stem-visible-only 1`) unless a second pretraining seed confirms that C is better. C costs about twice as much in pretraining (788 against 1,398 events/s; 3.26 against 1.99 train node-h), needs `--accum 2` in fine-tuning on 40 GB GPUs, and gains at most a small amount (+0.0045 in T1) that is not established.
- **Next step if C matters:** second pretraining seeds of B and C (about 2.0 and 3.3 train node-h each, plus fine-tunes).

## 7. Caveats

- **The flash token is not the beam flash.** It holds the brightest flash in the −3 to 21 µs window, which is often a cosmic flash. L1 and L2 against L0 therefore also compare "one flash" with "all light in the window".
- **The light-loss scale differs per arm.** The light/charge val-loss ratio is 1.5 (L0), 5.1 (L1) and 2.3 (L2). The flash arms also have a worse masked-charge val loss (0.275 for L0; 0.393 for L1; 0.341 for L2). Part of the downstream gap may come from the effective light weight and not from the token content alone. A per-arm normalised light loss would separate the two. It was not run.
- **L2's partial-mask light task is partly trivial.** This is a caveat from the plan; it was not quantified.
- **One pretraining seed** for A, B, C and L1. L0 and L2 have two. Differences of the size of the pretraining-seed noise (section 5) cannot be resolved.
- **Hybrid fine-tuning used `--accum 2`,** a small change in the loss weighting (section 2.4). The C − A and C − B comparisons include it.
- **The no-flash group is small** (178 of 10,000 T1 events). Its numbers are noisy.
- **Simulation only, native widths.** There is no data-like width test (`--width sbnd`) and no real-data metric. A CNN stem that sees hit widths could change the width sensitivity; this was not tested here.
- **Masked-charge losses of B and C are comparable with A but not with P3,** because P3 leaks through the stem and the blobs.
- **Significance rule.** The tables in `ablt/summary.md` mark all L-differences "real" under the old rule. Section 5 shows the rule is incomplete. The verdicts in this note use the larger spread.

## 8. Compute ledger

Job wall time in node-hours (one Polaris node per job, `preemptable` queue, account LArTPC_FM). Preempted segments are not logged. Smoke stages are not included.

| campaign | node-h | contents |
|---|---|---|
| `abl1` (charge stem) | 9.58 | pretrain 1.62 + 1.78 + 3.13, fine-tune 0.90 + 1.02 + 1.13 |
| `ablt` (light tokenizer) | 9.68 | pretrain 1.57 (L1) + 1.60 (L2) + 1.65 (L0 seed 1) + 1.30 (L2 seed 1); fine-tune 0.90 + 0.92 + 0.80 + 0.80; stage T 0.15 |

- **`abl1` jobs.** Stage-0 smoke gate 7904364 (failed gate, 2026-12-01), 7905397 (passed, 2026-12-02). Stage 1: 7907784 (A), 7907785 (B), 7907786 (C). Stage 2: 7929598 (A), 7937691 (B). Hybrid fine-tune: 7945947, 7950578, 7953444, 7954340, 7954926 failed with OOM or empty retries; 7960871 succeeded (2026-12-08). Summary job 7970559 (2026-12-09).
- **`ablt` jobs.** Smoke 7950355 (gate failed, 2026-12-05) and 7960905 (passed, 2026-12-07). Stage T 7961181. Stage 1: 7961182 (L1), 7961184 (L2), 7961185 (L0 seed 1), 7991058 (L2 seed 1). Stage 2: 7983762 (L1), 7985103 (L2), 7986422 (L0 seed 1), 8006088 (L2 seed 1). Decision job 7989982. Summary job 8008010 (2026-12-09).
- **Queue waits were the main delay.** Examples: `abl1` stage-1 jobs submitted 2026-12-02 09:10 started 2026-12-03 10:09 or later (about 25 h); `ablt` stage-1 jobs submitted 2026-12-07 17:40 started 2026-12-09 04:39 to 05:48 (about 35 h); the hybrid fine-tune resubmitted on 2026-12-07 15:04 started on 2026-12-08 19:35 (about 28 h). Compute time for both campaigns is about 19 node-h; calendar time was about 9 days (2026-12-01 to 2026-12-09).
- **The hybrid fine-tune OOM** cost four empty retries and about 2 days (2026-12-05 to 2026-12-07) before the manual fix.

## 9. Reproduction

- **Work directories:** `fm4npp-lartpc-work/abl1` and `fm4npp-lartpc-work/ablt` (checkpoints under `pre/`, fine-tunes under `ft/`, logs under `logs/`, results in `summary.{md,json}`).
- **Commands (from the repo root, on a Polaris login node):**

```
scripts/abl1_submit.sh      # charge round, all stages
scripts/ablt_submit.sh      # light round, all stages
scripts/abl1_status.sh      # status of the charge round
scripts/ablt_status.sh      # status of the light round
scripts/abl1_summary.py     # rebuild abl1/summary.{md,json}
scripts/ablt_summary.py     # rebuild ablt/summary.{md,json}
```

- **Figures:** `scripts/arch_abl_r1_figures.py` reads the two `summary.json` files and writes the figure PDFs into `docs/architecture_ablation_round_1-tex/`.
- **Commits:** charge round 417fbe0, 1981887, be79fd1 (branch `abl1`, merged 83ef9d6); light round 824102e, 0630aab (branch `ablt`, merged 90a1e53).
- **Not committed:** this note, its figures and the figure script are new files in the working tree.
