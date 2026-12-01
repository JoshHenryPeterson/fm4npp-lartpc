---
title: architecture_ablation_round1_plan.md
---

# Architecture ablation, round 1: CNN charge stem

*Plan written 2026-11-25. Context: Haiwang's P3 model (#16, commit `ad2ed66`, status deck `docs/status-2026-11-25.pdf`) added a sparse-CNN charge stem together with several other changes. The deck notes that "which part does what is the job of the ablations" (next step 4). This round isolates the charge stem.*

*Changes after local-setup check (2026-11-30).* The plan was first written from the GitHub repo; checked against the local work dir `$W=/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work`:

- **Smoke-test assertion fixed.** `EventDataset` loads blob columns whenever the cache has them, so step 1 now adds an `EventDataset(blobs=...)` flag; the assertion depends on it (section 6).
- **`$Y` defined**, and the data now come from `$W/cache` (verified); no need to confirm the path with Haiwang (section 7).
- **Recipe** taken from the M CL `args.json`; `--pmt-pos v2` and `--charge-stem` are set explicitly per arm (section 2).
- **Python env:** all three arms run in `$W/tools/pimm/.venv` (spconv), not the `scripts/env.sh` `$PY` (section 6).
- **Budget** raised to about 3.5-4.5 node-h per arm; resume chain or longer walltime (section 6).
- **New work listed:** `abl1_*` scripts, `hybrid` choice, `--stem-visible-only` (section 6).
- **Stem leak fix** needs `fm.embed` reordered, and must also exclude cap-dropped hits (section 5).
- **Outputs and interface added** (section 6): fixed output locations under `$W/abl1` and one exact fine-tune command, shared with `light_ablation_round1_plan.md` (its M1 = these fine-tunes). Step 4 now quotes the command; the backbone reads `charge_stem`/`pmt_pos` from `fm.pt`, so those flags are redundant at fine-tune, and `hybrid` must be added to `train_multitask`'s `--charge-stem` choices.

## 1. Question

Does a sparse-CNN stem in the charge tokenizer improve the SBND simulation scores of the qlfm-M CL model? If it does, which stem works better:

- Haiwang's stem (`--charge-stem cnn`), or
- the hybrid stem that combines Haiwang's stem with the SCOTT-inspired per-hit stem (section 4)?

## 2. Arms

All three arms are qlfm-M CL models: charge and light in pretraining, the same encoder, the same recipe. **They differ only in the charge stem.**

| arm | name | charge stem | stem sees masked hits in pretraining? |
|---|---|---|---|
| A | `abl1_nostem` | none: per-hit MLP only (`--charge-stem mlp`, the current default) | n/a |
| B | `abl1_hwstem` | Haiwang's `SparseStem`, with the masking leak fixed (section 5) | no |
| C | `abl1_hybrid` | hybrid stem (section 4) | no |

Common settings for every arm:

- **Encoder and recipe:** the SBND-pretrained M CL recipe. `$Y` is `QLFM_REF_WORK` from `scripts/env.sh`, `/lus/eagle/projects/neutrinoGPU/yuhw/fm4npp-lartpc-work` (read-only reference). The checkpoint is `$Y/sbnd_full/pre/m_cl/{args.json,fm.pt,ckpt.pt,log.jsonl,done}`. Its `args.json` gives: steps 34000, batch size 64 (per GPU, world 4), lr 1.5e-4, d 384, depth 12, mask_ratio 0.6, pos_mode centroid, time_limit 173. Copy these exactly, so the only differences are the ones listed here.
- **Keys the old `args.json` lacks.** It predates #16, so the plan sets `--pmt-pos v2` and `--charge-stem {mlp,cnn,hybrid}` explicitly for each arm, and repoints the corpus and splits to the `$W` paths of section 7 (the saved ones point into `$Y`).
- **New light tokens: `--pmt-pos v2`**, the light-token position embedding P3 used. It changes only how each PMT token's position is embedded:
  - the Fourier (y, z) embedding uses scales from the SBND geometry (about 407 × 501 cm), not the MicroBooNE scales (130, 1100 cm) that `v1` keeps;
  - a new embedding of the PMT's TPC side (x < 0 / x > 0) tells apart SBND's facing PMT walls, which share (y, z).

  The token features stay the default per-PMT ones (`--light-tok pmt`, the default): 120 tokens, each with a 16-bin log1p PE time profile plus log1p total PE. The OpFlash tokens (`--light-tok flash | pmt_flash`) are not used.
- **No Wire-Cell 3D information** (section 3): `--pos3d 0 --blobs 0 --aux3d-weight 0`.
- **Width:** native simulation widths (`--width native`) in pretraining and fine-tuning, as in P3 and M CL.

## 3. Wire-Cell 3D information is not used

None of the arms uses any of P3's three 3D components:

- **no 3D position of charge tokens from Wire-Cell blobs** (`--pos3d 0`);
- **no 3D blob voxel tokens, and therefore no hit–blob "nexus" pooling and no masked-blob loss** (`--blobs 0`);
- **no auxiliary pretraining head that predicts the truth 3D position of charge tokens** (`--aux3d-weight 0`).

This makes the stem comparison independent of Wire-Cell 3D. The resulting models also apply where Wire-Cell blobs are not available, for example MicroBooNE until step 7 of the deck.

**The blob leak, and why it does not arise here.** In P3, the blobs leak information about masked charge into masked-charge pretraining.

- Wire-Cell solves its blobs from all the hits in the event, including hits of the charge tokens that the MAE masks.
- So the visible blob tokens and the `pos3d` positions of visible charge tokens still carry information about the masked 2D charge, both its presence and its amount in 3D.
- P3 guards only the nexus term, which pools visible hits only (`fm.py`, around line 219). It does not guard the blob tokens themselves, nor `pos3d`.

The decoder can therefore partly rebuild masked charge from 3D information that was derived from that same charge. This makes P3's masked-charge validation loss (0.241) not comparable with M CL's (0.308), and it may weaken what pretraining teaches. Because no arm here uses blobs, this leak is absent by construction. The stem leak in section 5 is a separate issue, and this round fixes it.

## 4. The hybrid stem (arm C)

The hybrid stem combines Haiwang's `SparseStem` (`qlfm/models/encoder.py:40`; defaults `ch=(32, 64, 64)`, `t_bin=4`; attached only when `stem == "cnn"`, line 77) with the per-hit SparseHitBlock design. It is **not yet in the repo**; section 6, step 1 implements it.

| component | origin |
|---|---|
| A separate parallel branch added to `hit_mlp(raw 4-d)`. The last layer starts at zero, so a fresh model equals arm A. The `hit_mlp` keys are unchanged. | Haiwang |
| One sparse image per (event, TPC, plane), at wire × (tick / 4) resolution. Float32 in the stem, LayerNorm. | Haiwang |
| CNN inputs are per-pixel only: log charge, log hit count, mean rms. No coordinates inside the cell. | Haiwang |
| Pre-norm residual sparse blocks (2 blocks of 2 × SubMConv 3×3, 64 channels) | Josh |
| Per-hit readout: the pixel feature is concatenated with the hit's raw 4-d features and its position inside the pixel, then a fusion MLP produces a 128-d output. This mixes CNN and raw features nonlinearly before pooling. | Josh |
| Footprint painting: each hit fills ±1 tick bin (fixed, not rms-based), so hits on steep tracks are neighbours in the submanifold convolution | new |
| An anisotropic first convolution (3 wires × 5 tick bins) and one downsample-by-2 level with a residual block, for a larger receptive field | new |
| During pretraining, runs only on hits of visible tokens | new (section 5) |

Option: `--charge-stem hybrid`. The rms-based footprint and the stem without rms input are switches for a later round. They are not arms here.

## 5. The stem masking leak (applies to arms B and C)

In `MAE.forward` (`qlfm/models/fm.py`, around lines 215–216), the code calls `fm.embed(ct, lt, b)`, which runs the stem on every hit in the batch, before `charge_mask` chooses the masked tokens.

Beyond the masking itself, `stem_input` (`qlfm/models/fm.py:74-81`) builds the stem input from the raw batch `b`, i.e. all hits, including hits dropped by the token cap (`hit_keep` false, `hit2tok` = -1). The fix must exclude those too.

Haiwang's stem sees a window of 7 wires × 28 ticks. So visible tokens next to a masked region carry the masked hits' charge, which is exactly what the decoder must rebuild.

**Fix:**

1. Compute `mc = self.charge_mask(ct, n)` before the embedding. This needs a reorder: `fm.embed` runs at `fm.py:215` and `charge_mask` at `fm.py:216`. `embed` must take an optional per-hit keep mask (or `mc`).
2. Filter the stem input with `vis = ct.hit_keep & ~mc[ct.hit2tok.clamp(min=0)]` (`hit_keep` is `qlfm/tokenize.py:46`, set at line 122 with `hit2tok` at 123). The blob nexus code at `fm.py:223` already uses the equivalent `hit_ok = (ct.hit2tok >= 0) & ~mc[...]`. Apply `vis` to every array that `stem_input` returns.
3. Masked hits get a zero stem term. Their tokens are replaced by `mask_c` anyway.

**Implementation:**

- The fix goes behind an option (`--stem-visible-only`, default 0), so P3 stays reproducible.
- Arms B and C use 1. Arm A has no stem and is unaffected.
- Fine-tuning does no masking, so the fix changes nothing there.

## 6. Steps

| step | what | cost |
|---|---|---|
| 1 | **Code.** (a) Add `HybridStem` and the `hybrid` choice of `--charge-stem` (currently `["mlp", "cnn"]` at `qlfm/train_pretrain.py:49` and `qlfm/train_multitask.py:103`) to `encoder.py`, `fm.py` and both train scripts. (b) Add `--stem-visible-only` (section 5). (c) Add an `EventDataset(..., blobs=False)` flag in `qlfm/data/dataset.py` (constructor at line 89), wired from `args.blobs` in `train_pretrain.py` (lines 242, 246) and `train_multitask.py` (line 343); when off, the blob block of `__getitem__` (lines 127-135: `blob_*`, `hb_hit`, `hb_blob`) is skipped. Commit `115d154` only skips the label columns, so without (c) a cache with 0.6 blob columns, such as the local `$W/cache/sbnd_m`, still loads them. Default `blobs=True` keeps other callers unchanged. Numbers are unaffected either way (`fm.tokenize_blob` returns None when blobs are off); this is about I/O and assertion correctness. (d) Add a CPU unit test of footprint painting and hit/pixel indexing, plus a test that masked and cap-dropped hits never reach the stem. (e) Add `scripts/abl1_{common,submit,status}.sh` and `scripts/pbs/abl1_*.pbs`, modeled on `a1r3_*` (see `a1r3_stage1.pbs`). Defaults unchanged; old checkpoints (M CL, P3) still load strictly. | — |
| 2 | **Smoke test** on GPU with `$W/tools/pimm/.venv/bin/python`, 200 steps per arm on a small subset. Check that the batch carries **no** `blob_*`, `hb_hit` or `hb_blob` arrays; this holds only with the `blobs=` flag of step 1(c), and the assertion goes in the loader. `hit_txyz` is still loaded under `truth=True` (fine-tuning uses `truth=True`, `train_multitask.py:343`) and is expected there; either exclude it from the assertion or assert that the model does not consume it. Also verify that the `mpiexec` rank setup of the new pbs works with the venv python. Measure events/s per arm. | < 0.5 node-h |
| 3 | **Pretrain** arms A, B, C with the M CL recipe (section 2). The original 34k steps took 173 min on one 4-GPU node; the stems add cost, so budget ≈ 3.5–4.5 node-h per arm. | ≈ 3.5–4.5 node-h each |
| 4 | **Fine-tune** each arm with the command in "Outputs and interface" below: `train_multitask --mode finetune`, all tasks T1–T5, 1% labels (`lab_f0.01`, 7,380 events), seeds 0, 1, 2 (9 runs) | ≈ 0.7 node-h per arm |
| 5 | **Report** (section 8) | — |

Total ≈ 13–17 node-h on `LArTPC_FM` (allocation balance 4,932 node-h is ample).

### Outputs and interface (used by the light ablation)

`$W=/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work`. `light_ablation_round1_plan.md` reuses these outputs and references this subsection verbatim.

- **Root:** `$W/abl1`.
- **Pretrains:** `$W/abl1/pre/<arm>/` with `fm.pt, ckpt.pt, args.json, log.jsonl, done`. Arms: `abl1_nostem` (A, `--charge-stem mlp`), `abl1_hwstem` (B, `cnn`), `abl1_hybrid` (C, `hybrid`).
- **Fine-tunes:** `$W/abl1/down/<arm>_finetune_s{0,1,2}/` with `metrics.json` and `best.pt` (written by `train_multitask`; read by `eval_perturb.load_run`, `qlfm/eval_perturb.py` ~539-565).
- **Exact fine-tune command** (recipe of a1r3, `scripts/a1r3_common.sh:102-103`; the `train_multitask` defaults differ, e.g. `--n-test` defaults to 20000, so every flag is explicit), with `QLFM_DETECTOR=sbnd` and `PIMM_PY=$W/tools/pimm/.venv/bin/python`:

  ```
  $PIMM_PY -m qlfm.train_multitask --mode finetune --fm $W/abl1/pre/<arm>/fm.pt --backbone qlfm --late-light 0 --pmt-pos v2 --charge-stem <stem> --label-frac 0.01 --seed <s> --max-steps 6000 --n-test 10000 --splits $W/cache/splits_sbnd_full.npz --domain sim --out $W/abl1/down/<arm>_finetune_s<s>
  ```

  Batch size is the default 32; `--width` is left at its default `native`; tasks are the default T1–T5.
- **Assumptions and checks.** With `--fm` set, `qlfm_backbone.build` reads `charge_stem` and `pmt_pos` from the checkpoint's `args.json`, so `--charge-stem <stem>` and `--pmt-pos v2` are redundant at fine-tune; they are kept for clarity and must match the pretrain (`<stem>` = mlp, cnn, hybrid). `--domain sim` is the default and a1r3 always passes it explicitly; SBND simulation uses `sim`. `--charge-stem` currently allows only `mlp`/`cnn`, so step 1 adds `hybrid`.
- **Rule for the light ablation.** Its M1 = these fine-tunes (arm A). Any light-ablation fine-tune (M2–M8, M1f–M4f) must use this same command, changing only the stated flags.

**Environment.** `scripts/env.sh` sets `PY` to `/soft/applications/conda/2025-09-25/mconda3/bin/python`, which has no spconv; `pretrain_multi.pbs` and the `a1r3` scripts use it. `SparseStem` needs spconv, so all three arms, including the mlp arm A, run with `$W/tools/pimm/.venv/bin/python` (torch 2.10+cu126, spconv-cu126 2.3.8, cumm). This keeps the same venv for every arm. The new pbs sets `PY` to it; the smoke test verifies it.

**Walltime.** Either request walltime above 3.5 h per arm, or use the `a1r3`-style chain: `a1r3_stage1.pbs` asks 3:30 on the preemptable queue, passes `--time-limit` = walltime minus 10 min, and `train_pretrain` resumes from `ckpt.pt` (written every `val_every` = 4000 steps and at exit). The `abl1_*` pbs should follow that pattern.

## 7. Data

The SBND simulation that Haiwang used for M CL and P3. It is on Polaris and not in the repo.

- **Raw HDF5:** BNB CV (627k events), νe CC (269k), NC Δ radiative (27k). The raw files are under `/lus/eagle/projects/LArTPC_FM/yuhw/fm4npp-lartpc-data/sbnd-{bnb-cv,ncdr,nuecc}` (verified). The `v06` subdirectory and the 0.4 `.../neutrinoGPU/.../sbnd-*/full` paths cited in the first version are unverified; they do not matter, because the cache is what is used.
- **qlfm cache:** the merged 60-shard cache `cache/sbnd_m/{bnb,nuecc,ncdr}`. **Use the local copy `$W/cache/sbnd_m/{bnb,nuecc,ncdr}`** (verified: 922,788 events, 60 shards), which has the 0.6 blob columns. These arms don't use those columns, but the loader still reads them unless the `blobs=` flag of step 1(c) is added (`115d154` only skips the label columns).
- **Splits:** `$W/cache/splits_sbnd_full.npz` (includes `lab_f0.01`): pretraining on `train` (737,991 events), validation on `val` (92,589), test on `test` (92,208), and fine-tuning labels from `lab_f0.01`. These are the same events as M CL and P3.
- `QLFM_DETECTOR=sbnd` (geometry from `sbnd-h5maker/sbnd_detector.json`: 2 TPCs, 120 PMTs, beam window 0–3 µs).

## 8. Report

**Simulation T1–T5 for each arm.** Fine-tuned, 1% labels, 3 seeds. Give the mean and the min–max over seeds.

| | T1 hit F1 | T2 AUC | T3 macro-F1 | T4 energy resolution ↓ | T5 light MSE ↓ |
|---|---|---|---|---|---|
| A: no stem | | | | | |
| B: Haiwang's stem (leak fixed) | | | | | |
| C: hybrid stem | | | | | |
| *reference: SBND-pre M CL (v1 PMT positions, no stem)* | *0.920–0.922* | *0.994–0.997* | *0.766–0.772* | *0.218–0.219* | *0.623–0.624* |
| *reference: P3 (all 3D components)* | *0.964–0.966* | *0.997–0.998* | *0.796–0.801* | *0.200–0.203* | *0.567–0.576* |
| *reference: Wire-Cell* | *0.931* | | | | |

The reference rows come from the 2026-11-25 deck. They are context, not arms. Two comparisons it allows:

- **A vs M CL** shows the effect of the new light tokens (`--pmt-pos v2`) alone.
- **The best arm vs P3** bounds what the Wire-Cell 3D components add on top of the stem.

**Also report:**

- final pretraining validation losses (masked charge, masked light, light from charge only);
- training throughput (events/s per node);
- node-hours.

The masked-charge losses of arms B and C can be compared with arm A, because no arm leaks. They **cannot** be compared with P3's 0.241, because P3 has both the stem and the blob leak.

**Reading the results.**

- A difference counts as real when the seed ranges don't overlap and the means differ by more than about twice the typical seed range. That is about 0.004 in T1 for M CL.
- **B vs A:** does Haiwang's stem help without 3D?
- **C vs B:** does the hybrid help more?
- If the stem's effects are small next to P3's gains, the 3D components carry P3's improvement.

## 9. Out of scope for this round, candidates for round 2

- The data-like-width test (`--width sbnd` at test time) and the real-data metrics (E4–E7). This matters because P3 is more width-sensitive than M CL, and a CNN on rms may be part of the cause.
- Hybrid-stem variants: rms-based footprint, no rms input, no downsample level.
- OpFlash light tokens.
- The other P3 components one at a time (`pos3d`, blobs, 3D head), with the blob leak addressed.
- P3 retrained with `--stem-visible-only 1`, to see how much the stem leak moved P3.
