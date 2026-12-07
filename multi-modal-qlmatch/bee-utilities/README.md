# bee-utilities: Wire-Cell vs FM in the BEE event display (fm4npp-lartpc #17)

One BEE event folder per event holds Wire-Cell's charge and light and the FM result, so the two can be compared directly.
The Wire-Cell content comes from the same step-1 qlmatching files (`<pair>.qlpctree.tar.gz`, WCT 0.38.0) our
sbnd-h5maker 0.6 HDF5 was made from.

## Steps

| step | tool | where | input | output |
|---|---|---|---|---|
| 1. FM scores | `fm_infer.py` | GPU node, `QLFM_DETECTOR=sbnd`, pimm venv for P3/R1rw | a finished run (e.g. R1rw), a qlfm cache, an event list | `<run>_<subrun>_<event>.npz`: per-hit p(ν) in hit_table order, event score |
| 2. FM → BEE | `fm2bee.py` | CPU | the 0.6 HDF5, step-1 output | `<rse>/fm.json`, `fm-nu.json`, `fm-summary.json` |
| 3. Wire-Cell → BEE | kept Bee zips (selected events), or production step 2 on the tar (`mabc-pr.zip`) + `qlpc2op.py` (light) | Aurora / FNAL | `<pair>.qlpctree.tar.gz` | BEE event folders with Wire-Cell charge and light |
| 3b. collect | `wc_collect.py` | CPU | per-pair step-2 `mabc-pr.zip` + `mabc-pr-order.tsv` + qlpctree tar | one Wire-Cell zip of the chosen events (renumbered) with `<k>-op.json` from `qlpc2op.py` |
| 4. merge | `bee_merge.py` | CPU | a Wire-Cell zip + the `fm2bee.py` dir | one BEE zip: every Wire-Cell file unchanged, `<n>-fm.json` and `<n>-fm-nu.json` added (matched by run/subrun/event) |

## FM points (`fm2bee.py`)
- **Blob score:** the FM ν probability of the blob's hits, weighted by hit charge × hit–blob weight (`wc_hit_blob_table`).
- **Points:** `npoints` per blob (Wire-Cell's own count, at least 1; Wire-Cell's Bee clusters have exactly this many points per blob).
  - x: uniform across the blob's slice span (4 ticks per slice × `drift_cm_per_tick`) around `center_x_t0cor` (default `--x t0cor`: Wire-Cell's `clustering-pr-global` uses t0-corrected x, matched to 0.1 cm per cluster; `--x raw` = imaging frame).
  - y, z: uniform inside the intersection of the blob's three wire strips (rejection sampling).
- **Wire index:** from `sbnd-h5maker/sbnd_detector.json`. TPC 0 is used as computed; TPC 1 is reversed (`n_wires − 1 − index`). This puts 97–100% of blob centres inside their own `u/v/w_wire_index_min/max` (half-open, LArSoft numbering).
- **`fm.json`:** every point, `cluster_id` = 1 (FM ν, blob score ≥ 0.5) or 0 (cosmic), `q` = blob charge / npoints, plus per-point `fm_score` and `wc_cluster_id`.
- **`fm-nu.json`:** only the ν points.
- **`wc12.json` / `wc13.json`** (#19): Wire-Cell stages 1–2 (ν candidate, the hit label R1/R1rw were fine-tuned on) and stages 1–3 (+ PR cosmic tagger).
  - The same blob points as the FM layer. A blob is kept if ≥ 0.5 of its hit charge (× hit–blob weight) carries the WC hit label, so the WC and FM layers compare point for point.
  - `cluster_id` = the Wire-Cell cluster. `--wc-layers 0` skips them.
- **`--layer NAME`:** names the FM files `NAME.json` / `NAME-nu.json`, so several models share one event folder. Use the same `--seed` and event list so the points coincide.

## Events (#17)
`LArTPC_FM/yuhw/fm4npp-lartpc-data/bee/requests/events.tsv`:
- the 40 R1rw display events (`p3/displays_r1rw`);
- the 67 selected data events (Lynn's 48 νe CC + 19 NC sideband).

## Example (the 67 selected events)
```bash
# GPU (pimm venv, QLFM_DETECTOR=sbnd)
python bee-utilities/fm_infer.py --run $L/p3/wcft/R1rw/f1_s0 --corpus $L/cache/v06test/data67 --out $L/bee/fm/R1rw_s0
# CPU
python bee-utilities/fm2bee.py --h5 nuecc_data.h5 --h5 ncsb_data.h5 --fm $L/bee/fm/R1rw_s0 --out $L/bee/fm2bee/R1rw_s0
python bee-utilities/bee_merge.py --wc nuecc-bee.zip --fm $L/bee/fm2bee/R1rw_s0 --out nuecc-selected-wc-fm-R1rw.zip
```

## Example (the 40 FermiGrid display events)
```bash
python bee-utilities/wc_collect.py --src $D/bee/src --events $D/bee/requests/events.tsv --match 'r1rw_display/*' --out display40-wc.zip
python bee-utilities/fm2bee.py --h5 <pair h5> ... --fm $L/bee/fm/R1rw_s0 --keys keys_display40.txt --out $L/bee/fm2bee/R1rw_s0
python bee-utilities/bee_merge.py --wc display40-wc.zip --fm $L/bee/fm2bee/R1rw_s0 --out display40-wc-fm-R1rw.zip
bee-utilities/upload-to-bee.sh display40-wc-fm-R1rw.zip
```

## Example (#19: R1rw and R1rwi side by side, with the Wire-Cell stage layers)
```bash
python bee-utilities/fm2bee.py --h5 ... --fm $L/bee/fm/R1rw_s0  --keys keys_display40.txt --out $L/bee/fm2bee/display40_v3 --layer fm
python bee-utilities/fm2bee.py --h5 ... --fm $L/bee/fm/R1rwi_s0 --keys keys_display40.txt --out $L/bee/fm2bee/display40_v3 --layer fmi --wc-layers 0
python bee-utilities/bee_merge.py --wc display40-wc.zip --fm $L/bee/fm2bee/display40_v3 --out display40-wc-fm-R1rw-R1rwi.zip \
       --layers fm,fm-nu,fmi,fmi-nu,wc12,wc13
```
Check on the 40 events: 647 Wire-Cell clusters. FM and Wire-Cell points of the same cluster agree in count (ratio 1.00 for all) and centroid (0.68 cm median, 1.0 cm max). The same ~0.7 cm offset is already between Wire-Cell's Bee points and the HDF5 blob centres.
