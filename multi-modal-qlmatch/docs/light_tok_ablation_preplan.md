---
title: light_tok_ablation_preplan.md

---

# Architecture ablation: light tokenizer (OpFlash tokens vs per-PMT SBND tokens)

This document guides the development of a plan for an ablation study of the new OpFlash light tokenizers (`--light-tok flash | pmt_flash`, issue #16, commit `ad2ed66`). They are compared with the current per-PMT SBND light tokenizer. The study is built to match `architecture_ablation_round1_plan.md` (CNN charge stem), so the two rounds share one baseline and their results can be read side by side.

## 1. Question

Do OpFlash light tokens improve the SBND simulation scores of the qlfm-M CL model compared with the current per-PMT light tokens? If they do, which form works better:

- one token per event carrying the in-window flash (`flash`), or
- one token per PMT carrying only that flash (`pmt_flash`)?

## 2. Arms

All arms are qlfm-M CL models: charge and light in pretraining, the same encoder, the same recipe. **They differ only in the light tokenizer.**

| arm | name | `--light-tok` | `--pmt-pos` | light tokens per event | features per token |
|---|---|---|---|---|---|
| L0 | `abl1_nostem` (**= charge-stem arm A, reused**) | `pmt` | `v2` | 120 | 17: log1p PE in 16 time bins + log1p total |
| L1 | `abl_lt_flash` | `flash` | – (no PMT position embedding) | 1 | 123: log1p PE per PMT, flash time / 3 µs, log1p total, has-flash |
| L2 | `abl_lt_pmtflash` | `pmt_flash` | `v2` | 120 | 3: log1p PE of this PMT in the flash, log1p flash total, has-flash |

**L0 is arm A of the charge-stem round.** That arm already uses the MLP charge tokenizer, `--light-tok pmt --pmt-pos v2`, no Wire-Cell 3D and native widths. So L0 is not retrained here: its pretraining checkpoint and its three fine-tunes are reused. This makes it the shared baseline of both ablation rounds.

What each comparison isolates:

- **L1 vs L0:** OpFlash token vs per-PMT time profiles. Three things change at once: the token count (1 vs 120), the PMT position embedding (none vs `v2`), and the time information (one flash time vs 16-bin profiles that sum all light in the window).
- **L2 vs L0:** same per-PMT token layout and position embedding; only the token content changes (brightest flash only, no time profile). This isolates the value of the time profile and of light outside the brightest flash.
- **L1 vs L2:** the token layout for the same flash information (apart from the flash time, which L2 lacks).

The earlier `--pmt-pos v1` arm is dropped. The charge-stem plan already reads "A vs SBND-pre M CL" as the effect of `v2` alone.

Common settings for every arm (identical to the charge-stem round):

- **Encoder and recipe:** the SBND-pretrained M CL recipe (`$Y/sbnd_full/pre/m_cl`, d 384, 12 layers, 34k steps, batch 64 events per GPU × 4 GPUs). Copy the exact arguments from the arguments saved in that checkpoint, so the only differences are the ones listed here.
- **Charge tokenizer:** the original per-hit MLP (`--charge-stem mlp`), as in qlfm M. No stem, so `--stem-visible-only` doesn't apply.
- **No Wire-Cell 3D information:** `--pos3d 0 --blobs 0 --aux3d-weight 0` (no 3D blob positions, no blob tokens, no auxiliary 3D head).
- **Width:** native simulation widths (`--width native`) in pretraining and fine-tuning, as in P3 and M CL (the original P3 recipe).
- **Environment:** the pimm venv, as in the charge-stem round, so that the environment doesn't differ from L0 (arm A).

## 3. Notes on the flash tokens

- **First real test.** P3 never used the flash tokens (it ran with `--light-tok pmt`). They have only been smoke-tested on a 64-event fake-blob cache.
- **Which flash:** the converter stores, per event, the brightest OpFlash by total PE among those inside the light-token window `G.LIGHT_EDGES` (SBND: from `sbnd_detector.json`). It is not restricted to the 0–3 µs beam window. Events with no flash in the window get has-flash = 0 and zero features.
- **Cache:** the flash columns (`ev_fl_pmt`, `ev_fl_t`, `ev_fl_pe`) have been written for SBND since #11 (`eea8fe1`). No cache work is needed.
- **Pretraining light loss:** in L1 there is one light token per event, so the "partial" light-masking mode is effectively all-or-nothing. The masked-light losses (`loss_l`, `loss_l_all`) have different targets in L0, L1 and L2 and **cannot be compared** across arms. The masked-charge loss can.
- **T5 is comparable.** The T5 target is always the per-PMT `tokenize_light` features (`train_downstream.light_target`), whatever `--light-tok` is. So T5 measures how well each backbone predicts the full per-PMT light from charge, on the same target.
- **No blob leak and no stem leak:** no arm uses blobs or a stem (charge-stem plan, sections 3 and 5).

## 4. Seeds

- **First pass:** one pretraining seed (seed 0) per arm, fine-tuned with seeds 0, 1, 2. This is the same as the charge-stem round.
- **Additional pretraining seeds:** a second pretraining (`--seed 1`) of **L0** and of **the better flash arm** (L1 or L2, by mean T1 and T2 after the first pass). Fine-tune each with seeds 0, 1, 2.
  - This measures pretraining noise, which neither round measures yet. The L0 second seed also serves the charge-stem round, because L0 = arm A.
  - If L1 and L2 tie within seed spread, give the second seed to both.

## 5. Steps

| step | what | cost |
|---|---|---|
| 1 | **Smoke test** of L1 and L2 on GPU in the pimm venv: 200 steps each on a small subset. Check that the batch carries `fl_pmt`, `fl_t`, `fl_pe` and **no** blob, hit-blob or truth-xyz arrays (same loader assert as the charge round). Record the has-flash fraction on train and val, and events/s per arm. | < 0.5 node-h |
| 2 | **Pretrain** L1 and L2 (seed 0) with the M CL recipe. L0 = arm A from the charge-stem round. | ≈ 2.5–3.5 node-h each |
| 3 | **Fine-tune** L1 and L2: `train_multitask --mode finetune`, all tasks T1–T5, 1% labels (`lab_f0.01`, 7,380 events), seeds 0, 1, 2 (6 runs). | ≈ 0.7 node-h per arm |
| 4 | **Second pretraining seed** of L0 and the better flash arm, with 3 fine-tunes each (section 4). | ≈ 3.2–4.2 node-h per arm |
| 5 | **Report** (section 7). | – |

Total ≈ 14–17 node-h on `LArTPC_FM`. L1 has 119 fewer tokens per event, so its pretraining may be somewhat faster than the estimate.

**Ordering with the charge-stem round:** step 2 can start as soon as the charge round's smoke test (its step 2) has passed, because both use the same commit and environment. Step 4's L0 seed can be submitted together with the charge round's pretrainings.

## 6. Data

The same data as the charge-stem round (its section 7):

- **qlfm cache:** the merged 60-shard cache `cache/sbnd_m/{bnb,nuecc,ncdr}` that Haiwang used for M CL and P3 (under `LArTPC_FM/yuhw/fm4npp-lartpc-work`, with the 0.6 blob columns added in place; not read here). Confirm the path with Haiwang before step 2.
- **Splits:** `splits_sbnd_full.npz`: pretraining on `train` (737,991 events), validation on `val` (92,589), test on `test` (92,208), fine-tuning labels from `lab_f0.01`.
- `QLFM_DETECTOR=sbnd` (2 TPCs, 120 PMTs, beam window 0–3 µs).

## 7. Report

**Simulation T1–T5 for each arm.** Fine-tuned, 1% labels. Give the mean and the min–max over seeds (over 3 fine-tune seeds; for arms with two pretraining seeds, also per pretraining seed and pooled over all 6 runs).

| | T1 hit F1 | T2 AUC | T3 macro-F1 | T4 energy resolution ↓ | T5 light MSE ↓ |
|---|---|---|---|---|---|
| L0: per-PMT tokens (`v2`) = charge arm A | | | | | |
| L1: one OpFlash token | | | | | |
| L2: per-PMT flash tokens (`v2`) | | | | | |
| *reference: SBND-pre M CL (v1 PMT positions)* | *0.920–0.922* | *0.994–0.997* | *0.766–0.772* | *0.218–0.219* | *0.623–0.624* |
| *reference: P3 (CNN stem + all 3D components)* | *0.964–0.966* | *0.997–0.998* | *0.796–0.801* | *0.200–0.203* | *0.567–0.576* |
| *reference: Wire-Cell* | *0.931* | | | | |

The reference rows come from the 2026-11-25 deck and are the same as in the charge-stem report. Together with that report, the table allows:

- **light-tokenizer effect** (L1, L2 vs L0) next to the **charge-stem effect** (arms B, C vs A), both measured from the same baseline;
- **pretraining noise** (the two L0 pretraining seeds), which sets the scale for both rounds.

**Also report:**

- T2 bright-flash AUC (`paper_metrics`, SBND cut from `geometry.T2_PE_CUTS`). It is the most light-dependent event metric;
- the has-flash fraction of the test set, and T1/T2 split by has-flash (events with no in-window flash get an empty flash token in L1 and L2);
- final pretraining validation losses: masked charge (comparable across arms), masked light and light from charge only (each arm on its own target, not comparable);
- training throughput (events/s per node) and node-hours.

**Reading the results.** Use the same rule as the charge-stem round:

- A difference counts as real when the seed ranges don't overlap and the means differ by more than about twice the typical seed range (about 0.004 in T1 for M CL). Once the second pretraining seeds exist, use the pooled spread instead.
- **L1 ≈ L0:** a single flash token carries the light information the tasks need, at 1/120 of the light tokens.
- **L1 or L2 > L0:** the explicit flash helps (expected mainly on T2 and T5).
- **L0 > L2:** the time profile, or light outside the brightest flash, matters.

## 8. Out of scope for this round (candidates for round 2)

These match the charge-stem round's out-of-scope list, so both rounds can move to them together:

- the data-like-width test (`--width sbnd` at test time) and the real-data metrics (E4–E7), including the real-data fine-tune with Wire-Cell labels. Off-beam ν charge (flash-coincident cosmics) is the data metric where the flash tokens should matter most, so it is the first light candidate for round 2;
- per-PMT tokens and the flash token together (needs code: `--light-tok` is exclusive now);
- a flash token restricted to the beam window, or the flash time added to `pmt_flash`;
- the best light tokenizer combined with the best charge stem.

## 9. Repo status

**No update to `JoshHenryPeterson/fm4npp-lartpc` is needed for this round.** It runs on the original P3 recipe with native widths and without the real-data fine-tune. Everything it uses is already in `main` and identical to Haiwang's repo:

- `qlfm/tokenize.py` (`tokenize_flash`), `qlfm/models/fm.py` and `encoder.py` (`FlashEmbed`, `LightEmbed` with `v2`);
- `--light-tok`, `--pmt-pos`, `--light`, `--seed` in `train_pretrain.py` and `train_multitask.py`;
- checkpoint loading of `light_tok` / `pmt_pos` (`qlfm/ref/qlfm_backbone.py`);
- the converter and caches (flash columns since `eea8fe1`).

What Haiwang has and this repo lacks (`--width sbnd_rand`, `p3_display_pick.py`) is only needed for the width-robust recipe and event displays, both out of scope here.

To keep L0 shared with the charge-stem round, run both rounds from the same commit. The charge round's step 1 code (`HybridStem`, `--stem-visible-only`) leaves the defaults unchanged, so L1 and L2 can run on that commit. A task generator for these runs (arms × pretraining seeds × fine-tune seeds → `run_queue.sh` lines) still has to be written, as for the charge round.
