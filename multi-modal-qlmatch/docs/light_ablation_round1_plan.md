---
title: light_ablation_plan_round1.md
---

# Light ablation, round 1: is the light used, and where does early fusion's gain come from?

*Plan written 2026-11-25. It runs **after** the architecture ablation, round 1 (`architecture_ablation_round1_plan.md`, CNN charge stem) has reported. It adopts that round's winning charge stem, its light tokens, its SBND simulation data and its no-Wire-Cell-3D settings. Code references are to the merged fork (commit `0f929d9`).*

*Changes after local-setup check (2026-11-30).* Checked against the local work dir `$W=/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work` and the architecture plan:

- **T2 bright cut is detector-aware (blocker).** `eval_perturb.py` hardcodes the MicroBooNE window (3-6 µs) and 200 PE; the SBND beam window is 0-3 µs. Step 1 adds a code change; the PE threshold is chosen on validation, before any variant is evaluated (sections 4, 8).
- **Launch scripts added (blocker):** `scripts/lab1_{common,submit,status}.sh` and `scripts/pbs/lab1_*.pbs`, on the `a1r3_*` pattern (sections 8, 9).
- **Dependency interface:** arms are `abl1_nostem` (A), `abl1_hwstem` (B), `abl1_hybrid` (C); M1 and the fine-tune recipe follow the architecture plan's "Outputs and interface" section, with explicit flags. Light-ablation outputs go under `$W/lab1/{pre,down,eval}/` (sections 2, 3).
- **Fairness check** on `fm.pt` / `args.json` lists the allowed differences (section 2).
- **Budget** raised: C\* + CLs\* ≈ 7-9 node-h, total ≈ 15-20 node-h (section 9).
- **New flags marked as new**; `--late-pmt-pos v2` is required; new args go into `get_args` and `metrics.json` (section 8).
- **Open item:** check that frozen runs save their heads into `best.pt` in the form `load_run` expects (section 8).

## 1. Questions

The first paper claims that (a) light helps the foundation model, and (b) feeding the light at the start (early fusion, **CL**: PMT tokens in the encoder from pretraining on) is better than feeding it in the downstream heads (late fusion, **C+XF**: charge-only pretraining, light added by cross-attention in the head). This round tests what lies behind (a) and (b):

1. **Does the trained model use the light at inference?** Remove it and see how much the scores drop (ablation 1).
2. **Does it use the *event-specific* match between charge and light**, or only light statistics that any event would supply? Swap light between events at inference, and train with swapped light (ablation 2).
3. **Is CL's advantage carried by the light tokens at inference, or by what learning from light did to the charge representation in pretraining?** Compare matched backbones with and without light at fine-tune and test time (ablation 3).

Earlier results show why these questions need answering before the paper:

- On MicroBooNE, CL barely reacts to light perturbations (prompt-only light: T1 −0.006; data-like light corrections: ≤ 0.002; `docs/technote_a1_round2.md`). C+XF loses 0.077 in T1 with prompt-only light.
- In pretraining, CL predicts all PMTs from charge alone in 40% of events (`MAECfg.light_p_all`, `qlfm/models/fm.py`). Its gain may come from that training signal rather than from the light tokens at inference.

Both outcomes support "light helps", but they lead to different claims in the paper.

## 2. Backbones

All backbones are qlfm-M with the SBND M CL recipe used in the architecture ablation (d 384, 12 layers, 34k steps, 64 events per GPU × 4 GPUs). Copy the arguments from the winning architecture-ablation checkpoint (`$W/abl1/pre/<arm>/args.json`), so that the only differences are the ones listed here.

| id | name | light in pretraining | pretraining | status |
|---|---|---|---|---|
| **CL\*** | winning architecture-ablation arm | yes, correct light | M CL recipe + winning stem | **reused**, no new pretraining |
| **C\*** | `lab1_c` | none (`--light 0`) | same recipe and stem | new |
| **CLs\*** | `lab1_clshuf` | yes, **shuffled between events** (section 6.2) | same recipe and stem, `--light-swap 1` | new |

"\*" marks the winning stem. Common settings:

- **Charge stem:** the winner of the architecture ablation (arm A `abl1_nostem` (`--charge-stem mlp`), B `abl1_hwstem` (`cnn`) or C `abl1_hybrid` (`hybrid`)), by that plan's rule (section 8 there): the seed ranges don't overlap and the means differ by more than about twice the typical seed range. If neither stem arm clearly beats arm A, use arm A (no stem). If the stem is B or C, keep `--stem-visible-only 1` in pretraining, for C\* and CLs\* too.
- **Light tokens:** the same as the architecture ablation. `--light-tok pmt` gives 120 per-PMT tokens, each with a 16-bin log1p PE time profile and log1p total PE. `--pmt-pos v2` uses the SBND geometry scales and adds the TPC-side embedding. OpFlash tokens are not used. C\* has no light tokens in the backbone, so `--pmt-pos` matters for it only through the late-fusion head (section 3, `--late-pmt-pos v2`).
- **No Wire-Cell 3D information:** `--pos3d 0 --blobs 0 --aux3d-weight 0`, as in the architecture ablation (its section 3). No run reads blob, hit–blob or truth-xyz arrays.
- **Width:** native simulation widths (`--width native`) in pretraining, fine-tuning and testing.
- **Fairness:** C\* and CLs\* use the same number of steps, batch size, learning-rate schedule and seed as CL\*. Before step 3, check that `args` in the three `fm.pt` files and `args.json` files agree, apart from `light`, `light_swap`, `out` and `time_limit`. The existing SBND M C (E2) has no stem and is therefore **not** reused. It can be quoted as a reference row.

## 3. Fine-tuned models

All models are fine-tuned with `train_multitask`, on all tasks T1–T5, with 1% labels (`lab_f0.01`, 7,380 events) and seeds 0, 1, 2. The recipe is the one in the architecture plan's "Outputs and interface" section (M1 = its fine-tunes `$W/abl1/down/<arm>_finetune_s{0,1,2}/`, with `metrics.json` and `best.pt`). Explicit command, because `train_multitask` defaults to `--n-test 20000`:

```
train_multitask --mode finetune --fm <fm.pt> --backbone qlfm --late-light 0 --pmt-pos v2 \
  --charge-stem <stem> --label-frac 0.01 --seed <s> --max-steps 6000 --n-test 10000 \
  --splits $W/cache/splits_sbnd_full.npz --domain sim --out ...
```

M2-M8 and M1f-M4f change only the flags stated in the table below. Light-ablation outputs go under `$W/lab1/{pre,down,eval}/`. T5 is trained so that the recipe stays identical, but T5 never sees light and is not used in ablations 1–2 (section 9).

| id | backbone | light at fine-tune / test | head options | mode | used in | status |
|---|---|---|---|---|---|---|
| **M1** | CL\* | early (in the encoder) | — | finetune | 1, 2, 3 | **reused** (architecture plan, `$W/abl1/down/<arm>_finetune_s{0,1,2}/`) |
| **M2** | C\* | late (head) | `--late-light 2 --late-pmt-pos v2` | finetune | 1, 2, 3 | new |
| **M3** | C\* | none | — | finetune | 3 | new |
| **M4** | CL\* | none | `--backbone-light 0` | finetune | 3 | new |
| **M5** | CL\* | late (head) only | `--backbone-light 0 --late-light 2 --late-pmt-pos v2` | finetune | 3 | new |
| **M6** | CLs\* | early, correct light | — | finetune | 2 (training) | new |
| **M7** | CL\* | early, **swapped** in fine-tuning | `--light-swap 1` | finetune | 2 (training) | new |
| **M8** | C\* | late, **swapped** in fine-tuning | `--late-light 2 --late-pmt-pos v2 --light-swap 1` | finetune | 2 (training) | new |
| **M1f–M4f** | as M1–M4 | as M1–M4 | as M1–M4 | **frozen** | 3 | new |

The frozen runs (M1f–M4f) isolate the representation itself. This matters because in MicroBooNE the CL vs C+XF gap was largest when frozen (T1 0.894 vs 0.663–0.721).

## 4. Ablation 1: light removed at inference

**Models:** M1 (CL) and M2 (C+XF), 3 seeds each. No retraining.

**Variants** (applied at test time only, on the T1–T4 test sets):

| variant | what | applies to |
|---|---|---|
| `nominal` | unchanged | M1, M2 |
| `l_zero` | drop every ophit of the event: all PMT tokens have zero features (log1p 0 = 0) but keep their position and PMT-id embeddings, i.e. a dark event | M1, M2 |
| `l_omit` | no light tokens at all (`backbone.light_on = False`) | M1 only (`XFusion` needs PMT tokens) |

- `l_omit` is in-distribution for CL. In pretraining, masked light tokens are left out of the encoder (`fm.py`, `xl[~ml]`), and in 40% of events every PMT is masked. `l_zero` is out-of-distribution for both models. The difference between the two tells you how much of a drop is just the model reacting to an unfamiliar input.
- For C+XF, `l_zero` is the only form of removal. Compare it with CL's `l_zero`, and use CL's `l_omit` as a cross-check.

**Report:** T1–T4 for each variant, as the mean and min–max over seeds. Also give the paired change from `nominal`, with a 95% event-bootstrap CI per seed (as `eval_perturb.py` does). For T2, report both all events and the bright subset. **The bright-subset cut uses the event's native light**, computed before any variant is applied.

**Bright-subset definition (SBND).** The cut removes the "bright flash ⇒ ν" shortcut in T2. `eval_perturb.py` hardcodes the MicroBooNE values (`BRIGHT_WIN = (3.0, 6.0)` µs, `BRIGHT_PE = 200`, line 99; `pe_win_native`, lines 203-208). For SBND use the detector-aware window `G.BEAM_WINDOW_US` (0-3 µs) and a PE threshold chosen on **validation** from `G.T2_PE_CUTS` (100 to 5000; the comment in `qlfm/geometry.py:94-95` gives a validation-best near 2.7k PE). The choice is made on the validation split, fixed and recorded (in `$W/lab1/eval/bright_cut.json`) before any variant is evaluated, not chosen on test (the round-4 audit flagged test-set choice, `docs/audit-round1.md`, section 4).

## 5. Ablation 2a: light swapped between events, at inference

**Models:** M1 (CL) and M2 (C+XF), 3 seeds. Also M6, M7 and M8 (section 6), so that every model is tested under the same variants. No retraining.

**Variants:** every event keeps its own charge, truth and labels, and gets **all** of its optical hits from a donor event in the same test set. The donor is never the event itself.

| variant | donor drawn from | tests |
|---|---|---|
| `l_omit` / `l_zero` | (ablation 1; reference) | light removed |
| `swap_any` | any other test event | does the light carry class information? (a cosmic-only event can receive a ν beam flash) |
| `swap_class` | an event with the same class key | does the model use the event-specific charge–light match? |
| `swap_class_pe` | same class key and similar total beam-window PE (nearest in log PE, within ±10%) | the same, with total brightness held fixed, so only the PMT pattern and timing change |

- **Class key:** the T2 class (`evt_nu`: 0 no-ν, 1 visible in-AV ν, 2 out-of-AV ν). For events in the T3/T4 sets, the T3 flavour (νμ CC / νe CC / NC) is added. Events outside every T2 class (low-visibility in-AV ν) form their own group. Every T1 test event is visible, so the T1 donors are always visible-ν events.
- **Beam-window PE** is summed over the SBND beam window (`G.BEAM_WINDOW_US`, 0–3 µs). `swap_class_pe` and the T2 bright cut must use the same window definition, through one shared function (section 8, item 5).
- **Swap maps:** built once by a new script, `scripts/make_light_swaps.py`, from the test split with a fixed seed. Each variant gets a gidx → donor-gidx map, saved to `$OUT/light_swaps.npz`, and every model uses the same maps. For `swap_class_pe`, record the fraction of events that found a donor within ±10%. Events without one are left out of that variant, and the same events are left out of its `nominal`.
- **Where the swap happens:** in the dataset. `EventDataset` reads the donor's `oph_*` slice instead of the event's own. Both fusion paths read `oph_*`: `FM.tokenize` for CL and `LateLight` for C+XF. So the swap acts identically on both, and before tokenization.

**Report:** T1–T4 per variant, model and seed, with paired bootstrap changes from `nominal`.

**Reading the results:**

- `swap_class` ≈ `nominal`: the model does not use the event-specific match. Any gain from light comes from class-level or global light information.
- `swap_class` clearly below `nominal`: the model uses the match. This directly supports the claim.
- `swap_class` ≈ `swap_class_pe`: the match it uses is mainly total brightness. If `swap_class_pe` drops more than `swap_class`, the PMT pattern and timing matter too.
- Swapped well below `l_omit`/`l_zero`: the model actively relies on the light, and wrong light misleads it. Swapped ≈ removed: wrong light just carries no information for it.

## 6. Ablation 2b: light swapped during training

### 6.1 Swap during fine-tuning only (M7, M8)

- **Setup:** backbones pretrained normally (CL\*, C\*). Fine-tune with `--light-swap 1`: in every training batch, the events' ophits are permuted by a random derangement, a new one each step. Validation for checkpoint selection uses correct light.
- **T5 target:** T5 keeps the event's **own** light as its target. The swap acts on the model input only, so T5 stays the same task as in M1/M2.
- **Test:** `nominal`, `l_zero`, `l_omit` (M7 only), and the section 5 swaps.

**Reading the results:**

- M7/M8 at `nominal` vs M1/M2 at `nominal` measures what matched light in fine-tuning adds, with everything else unchanged.
- For C+XF (M8), all fusion happens in the head, so M8 ≈ M3 (C, no light) is expected if late fusion's gain comes from the match.
- For CL (M7), the encoder already learned to combine charge and light in pretraining. M7 ≈ M1 would mean the fine-tuned head adds little light use of its own. M7 ≈ M4 (no light) would mean the light pathway is lost once the fine-tuning labels stop rewarding it.

### 6.2 CL-shuffled pretraining (CLs\*, M6)

- **Setup:** pretrain CLs\* with `--light-swap 1` in `train_pretrain`. In every batch (64 events per GPU), each event's ophits are taken from another event in the batch via a random derangement, drawn afresh each step. The light inputs keep the same distribution and statistics, but they no longer correlate with the charge, so masked-light and charge→light prediction can only learn the average light. Everything else is identical to CL\*.
- **Pretraining diagnostic:** compare the final validation losses of CLs\* and CL\*: masked charge, masked light, and light from charge only (`loss_l_all`). Validation for CLs\* uses the same shuffling. The size of the gap in `loss_l_all` is a direct measure of how much charge–light correlation CL\* learned.
- **Fine-tune** (M6) with **correct** light and the standard recipe, then test with all section 4 and 5 variants.

**Reading the results:**

- M6 ≈ M3 (C, no light): the benefit of light in pretraining comes from learning the charge–light correlation. This is the cleanest evidence for paper Sec. 3, "Light helps; learning the correlation is key".
- M6 ≈ M1 (CL): the gain comes from something else, such as extra tokens, regularisation or light statistics. The paper's wording then has to change.
- M6 between the two: report the fraction recovered, (M6 − M3) / (M1 − M3), per task.

## 7. Ablation 3: what carries CL's advantage

**Models:** M1–M5 (fine-tuned) and M1f–M4f (frozen), tested at `nominal` only.

| | light in pretraining | light at fine-tune / test | T1 hit F1 | T2 AUC | T3 macro-F1 | T4 energy resolution ↓ | T5 light MSE ↓ |
|---|---|---|---|---|---|---|---|
| M3: C | no | none | | | | | |
| M2: C+XF | no | late (head) | | | | | |
| M4: CL, light off | yes | none | | | | | |
| M1: CL | yes | early (encoder) | | | | | |
| M5: CL, light off + XF | yes | late (head) | | | | | |
| *M6: CL-shuffled (context)* | *shuffled* | *early* | | | | | |

The same table is repeated for the frozen runs M1f–M4f.

**Reading the results** (per task, with the significance rule of section 10):

- **M4 ≈ M1:** light helps through pretraining, as a training signal that shapes the charge features, not through the light tokens at inference. The paper should then claim "light in pretraining helps", not that "the encoder reads the light tokens".
- **M4 ≈ M3:** the light tokens are what CL uses at inference. Early fusion's advantage over C+XF (M1 vs M2) then comes from *how* the light is combined.
- **M4 between M3 and M1:** both matter. Report the split: M1 − M4 (light at inference) and M4 − M3 (light in pretraining).
- **M5 vs M4:** whether late fusion adds anything on top of a light-pretrained backbone. **M5 vs M1:** early vs late fusion with the *same* backbone, which separates the fusion point from the pretraining.
- **M1 vs M2:** the paper's headline comparison. Ablation 3 decomposes it into pretraining and fusion-point contributions.

M4 differs from M1 under `l_omit` (ablation 1): M4's heads are *trained* without light, while M1 `l_omit` takes light away only at test time. M4 measures what CL can do without light. M1 `l_omit` measures how much the trained CL depends on it.

## 8. Code changes (step 1)

All options default to the current behaviour. Old checkpoints (M CL, P3 and the architecture-ablation arms) must still load strictly.

The flags `--light-swap`, `--backbone-light`, `--late-pmt-pos`, `--stem-visible-only` and `--charge-stem hybrid` **do not exist yet**; the last two come from the architecture plan's step 1. `--late-pmt-pos v2` is required because `LateLight` builds `LightEmbed` with the v1 default positions (`qlfm/models/heads.py:70`). Every new arg must be added to `get_args` and written to `metrics.json`, because `load_run` restores args only by `setattr` when `hasattr(ns, k)`.

1. **`--backbone-light {1,0}`** in `train_multitask.py` and `train_downstream.py`. With 0, set `backbone.light_on = False` right after `build_backbone`, *before* `MultiTaskModel` is built (its `light_off_pass` is decided in `__init__`). Record the value in `metrics.json`, and have `eval_perturb.load_run` apply it after rebuilding the backbone.
2. **T5 light-off pass:** `MultiTaskModel.forward` (`train_multitask.py`, ~line 180–184) sets `backbone.light_on = True` in `finally`. Change it to restore the previous value. Do the same in `train_downstream.py`.
3. **`--late-pmt-pos {v1,v2}`** (default v1): pass `pmt_pos` through `LateLight` to `LightEmbed` (`qlfm/models/heads.py`). Without it, C+XF on SBND would use the MicroBooNE v1 PMT positions while CL\* uses v2, which is unfair. Update the docstring "32 per-PMT tokens" to say N_PMT.
4. **`--light-swap {0,1}`** in `train_pretrain.py` and `train_multitask.py`: a function `swap_light(b, generator)` in a new module `qlfm/light_ablation.py` applies a within-batch random derangement to the events' ophits, by remapping `oph_evt` and re-sorting so that each event's ophits stay contiguous. It runs after `to_device`, on the model input only. `train_multitask` keeps the original `oph_*` for `light_target` (T5). In pretraining, validation uses the same swap for CLs\*.
5. **Inference variants:** add `l_zero`, `l_omit`, `swap_any`, `swap_class` and `swap_class_pe` to a new script `qlfm/eval_light.py`. It reuses `load_run`, `test_sets` and the bootstrap functions from `eval_perturb.py`. The T2 bright cut is made detector-aware (`G.BEAM_WINDOW_US`; PE threshold from `G.T2_PE_CUTS`, chosen on validation and fixed first, see section 4), by one shared beam-window-PE function used by the bright cut, `swap_class_pe` and `make_light_swaps.py`; the hardcoded `BRIGHT_WIN`/`BRIGHT_PE` in `eval_perturb.py` stay as the MicroBooNE default. The swap variants read the donor map through a new `EventDataset(..., light_from=dict)` option that swaps only the `oph_*` slice.
6. **`scripts/make_light_swaps.py`:** builds the three swap maps from the test split (class keys from `event_labels`, beam-window PE from the cache's ophits), with a fixed seed, and writes them with matching statistics.
7. **CPU unit tests** (`tests/test_light_ablation.py`):
   - `swap_light` is a derangement, keeps every ophit and changes only `oph_*`;
   - swap maps respect the class key (and the PE tolerance), never map an event to itself, and are reproducible from the seed;
   - `--backbone-light 0` gives no light tokens, and the light-off pass leaves `light_on` as it was;
   - `--late-pmt-pos v1` reproduces the current `LateLight` output exactly;
   - T5 targets are unchanged when `--light-swap 1`;
   - old checkpoints load strictly;
   - the shared beam-window PE function follows `G.BEAM_WINDOW_US` for both detectors.

8. **Launch scripts:** `scripts/lab1_{common,submit,status}.sh` and `scripts/pbs/lab1_*.pbs`, on the `a1r3_*` pattern: preemptable queue, walltime 3:30, `--time-limit` = walltime − 10 min, resume from `ckpt.pt`, self-chaining. The debug queue is used for the step-2 smoke test. All jobs, `eval_light.py` included, run with `$W/tools/pimm/.venv/bin/python` and `QLFM_DETECTOR=sbnd`, as in the architecture plan.

**Open item:** verify that frozen runs (M1f-M4f) save their heads into `best.pt` in the form `load_run` expects; fix before step 5 if not.

## 9. Steps

| step | what | cost |
|---|---|---|
| 0 | **Wait** for the architecture ablation report. Fix the winning stem, and confirm that the CL\* pretrain `$W/abl1/pre/<arm>/` (`done` present) and its M1 fine-tunes (3 seeds) are complete and used `--pmt-pos v2` and `--light-tok pmt`. | — |
| 1 | **Code** (section 8), including the `lab1_*` launch scripts, and unit tests | — |
| 2 | **Smoke test** on GPU in the same pimm venv as the architecture ablation (debug queue), 200 steps each: C\* pretraining, CLs\* pretraining, one fine-tune for each new head option (M2, M4, M5, M7). Check that light tokens are absent with `--backbone-light 0`, that the swap derangement acts each step, and that no blob, hit–blob or truth-xyz arrays are loaded. Run `eval_light.py` on 500 test events with all variants. | < 0.5 node-h |
| 3 | **Pretrain** C\* and CLs\* with the M CL recipe | ≈ 7–9 node-h (3.5–4.5 node-h per arm in the architecture plan; C\* is a little cheaper: no light tokens) |
| 4 | **Fine-tune** M2–M8 (7 × 3 seeds) | ≈ 5–6 node-h |
| 5 | **Frozen** M1f–M4f (4 × 3 seeds) | ≈ 1.5–2 node-h |
| 6 | **Inference:** ablation 1 and ablation 2a variants on M1, M2, M6, M7, M8 (3 seeds each), plus nominal for all models | ≈ 1–1.5 node-h |
| 7 | **Report** (section 10) | — |

Total ≈ 15–20 node-h on `LArTPC_FM`, small against the balance of about 4,932 node-h. Run everything in the same environment as the architecture ablation (the pimm venv), so that the environment does not differ from M1.

## 10. Data

The same as the architecture ablation (its section 7):

- **Cache:** the merged SBND simulation cache `cache/sbnd_m/{bnb,nuecc,ncdr}`, with the path confirmed with Haiwang. The loader reads no blob columns, because no model uses them.
- **Splits:** `splits_sbnd_full.npz`: pretraining on `train` (737,991 events), validation on `val` (92,589), test on `test` (92,208), and fine-tuning labels from `lab_f0.01`. These are the same events as M CL, P3 and the architecture ablation.
- `QLFM_DETECTOR=sbnd` (2 TPCs, 120 PMTs, beam window 0–3 µs).
- **Swap donors:** drawn from `test` only, for inference. In training (`--light-swap 1`), donors come from the same training batch.

## 11. Report

1. **Ablation 1 table:** M1 and M2 × {`nominal`, `l_zero`, `l_omit`} × T1–T4.
2. **Ablation 2a table:** {M1, M2, M6, M7, M8} × {`nominal`, `l_omit`/`l_zero`, `swap_any`, `swap_class`, `swap_class_pe`} × T1–T4. Include the matched fraction for `swap_class_pe`.
3. **Ablation 2b:** CLs\* vs CL\* pretraining validation losses (masked charge, masked light, `loss_l_all`). M6, M7 and M8 at `nominal`, next to M1, M2 and M3.
4. **Ablation 3 table** (section 7): fine-tuned and frozen, with the decomposition M1 − M4 (light at inference) and M4 − M3 (light in pretraining) per task.
5. Pretraining throughput (events/s per node) and node-hours per step.

**Format:** the mean and the min–max over seeds, plus the paired event-bootstrap 95% CI per seed for every change from `nominal`.

**Significance:** as in the architecture ablation. A difference counts as real when the seed ranges don't overlap and the means differ by more than about twice the typical seed range (about 0.004 in T1 for M CL).

**Paper claims each outcome supports:**

| outcome | supports |
|---|---|
| M1 > M2, `swap_class` drop for M1, M4 < M1 | "Early fusion uses event-matched light at inference, and does so better than late fusion" |
| M1 > M2, M4 ≈ M1, M6 ≈ M3 | "Learning the charge–light correlation in pretraining is what helps; the light tokens matter less at inference" |
| M6 ≈ M1 | the correlation is not the ingredient; reword the light claim before writing |

## 12. Out of scope for this round, candidates for round 2

- Integrated-gradients attribution of predictions to light vs charge inputs (zero-light and mean-cosmic-flash baselines, fp32 attention path), and per-PMT attribution maps for ν events.
- Attention knockout: block charge→light attention in single encoder layers of CL\*.
- The data-like width test (`--width sbnd` at test time) and real SBND data. This matters because CL's T1 lead may partly rest on the simulated-width shortcut.
- Prompt-only light and other light-timing variants on SBND (`eval_perturb.py` light variants).
- OpFlash light tokens (`--light-tok flash | pmt_flash`).
- Repeating ablations 1–3 on MicroBooNE.
- 0.1% labels, where MicroBooNE showed the largest CL vs C+XF gap.
