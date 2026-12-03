# How the 240 longitudinal (AS) registration pairs are built

The real-data evaluation sets `AS_baseline_prealign` and `AS_consecutive_prealign` in
`runs_reg/*/seed*/reg_eval_*` each contain **240 intra-patient pairs** from the Active
Surveillance (AS) prostate MRI cohort. They are built by four scripts.

```
AS-Data (raw T2)
  └─ 1. scripts/preprocess_longitudinal.py   ─> data_longitudinal/AS/           (316 scans, 76 patients)
       └─ 2. scripts/segment_longitudinal.py ─> data_longitudinal/AS_seg_mc/    (predicted masks + AS_<mode>.csv, 240 pairs each)
            └─ 3. scripts/prealign_longitudinal.py ─> data_longitudinal/AS_prealign/ + AS_<mode>_prealign.csv
                 └─ 4. scripts/evaluate_reg.py ─> runs_reg/<run>/seed*/reg_eval_AS_<mode>_prealign*/
```

Steps 1–2 are run by `run_longitudinal_seg.sh`. Steps 3–4 are run by `run_longitudinal_reg.sh`
(`prep`, then `eval`).

## 1. Scan selection and preprocessing (`scripts/preprocess_longitudinal.py`)

- Source: `/projects/u6aah/wen/ProstateDatasets/AS-Data/Patient<P>/Visit<V>/T2/`.
- Only the **axial T2** of each visit is used. Preferred series, in order:
  `t2_tse_tra_3mm_SFOV_TE_92`, `t2_tse_tra_3mm_SFOV`, `t2_tse_tra_SFOV`,
  `t2_tse_tra_3mm_TE_92`, `t2_tse_tra_3mm`, `T2W_TSE_ax`, then any other axial (`tra`/`ax`)
  series. Coronal, sagittal and localiser series are excluded.
- **42 visits have no axial T2 and are skipped.** They are listed in `data_longitudinal/AS/skipped.csv`.
- Each kept scan goes through the same preprocessing as the training data
  (`data_preprocessed/preprocess_meta.json`):
  - reorientation to RAS;
  - resampling to 1.036 × 1.036 × 2.417 mm;
  - centre crop or pad to 192 × 192 × 48.
- Result: **316 scans from 76 patients**, saved as `data_longitudinal/AS/AS<PPP>_v<VV>_img.nii.gz`
  and listed in `manifest.csv`.

Visits per patient (after skipping):

| visits | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| patients | 16 | 15 | 15 | 14 | 10 | 1 | 4 | 1 |

## 2. Organ masks and pair lists (`scripts/segment_longitudinal.py`)

- The AS data has **no manual labels**. The 8 organ masks (bladder, bone, obturator internus,
  PZ, TZ, rectum, SV, NVB) are **predicted** by an ensemble of the three multi-class
  segmentation models `runs/mc/seed{0,1,2}/best.pt`: the softmax outputs are averaged, then
  argmax is taken.
- Masks are saved in `data_longitudinal/AS_seg_mc/` (`*_mask.nii.gz`). Organ volumes per scan
  are in `volumes.csv`.
- Pairs are only formed **within a patient**. The moving image is always the earlier visit
  and the fixed image the later one (`make_pairs`):
  - **baseline**: first visit → every later visit (v1→v2, v1→v3, …). File: `AS_baseline.csv`.
  - **consecutive**: each visit → the next one (v1→v2, v2→v3, …). File: `AS_consecutive.csv`.
- A patient with *k* usable visits gives *k − 1* pairs in both modes. So both sets have the same
  size:

  **316 scans − 76 patients = 240 pairs** (1–9 pairs per patient, median 3).

  The two sets share the v1→v2 pairs (76 pairs). The others differ: baseline pairs span longer
  intervals, consecutive pairs span shorter ones.

## 3. Translation pre-alignment (`scripts/prealign_longitudinal.py`)

Each visit is centre-cropped from its own field of view, and the patient lies differently in
each session. So the moving and fixed grids do not correspond. Before deformable registration,
the moving image and mask are **shifted so that the prostate centroid (predicted PZ + TZ,
labels 4 and 5) matches the fixed one**:

- linear interpolation for the image, nearest-neighbour for the mask;
- resampled on the fixed grid;
- only automatic inputs (predicted masks) are used.

- Outputs:
  - shifted moving images and masks in `data_longitudinal/AS_prealign/AS_<mode>/`;
  - pair lists `data_longitudinal/AS_seg_mc/AS_<mode>_prealign.csv`, with the shift in mm
    (`shift_mm_x/y/z`, `shift_mm`).
- Shift size: baseline mean 10.2 mm (median 9.0, max 25.7). Consecutive mean 9.6 mm (median
  9.0, max 22.3). All 240 pairs had a prostate in both masks, so none was left unshifted.

Effect on the no-registration (identity) Dice, from `data_longitudinal/AS_reg_identity/`:

| pair set | raw | pre-aligned |
|---|---|---|
| AS_baseline | 0.454 | 0.679 |
| AS_consecutive | 0.487 | 0.719 |

All registration models are evaluated on the **pre-aligned** sets, so the deformable network
only has to recover the residual non-rigid motion.

## 4. Evaluation (`scripts/evaluate_reg.py`)

- `--pairs data_longitudinal/AS_seg_mc/AS_<mode>_prealign.csv`.
- Modes: `identity`, `all`, `composed`, `matrix`, `heldout`.
- λ-conditioned runs are evaluated at λ ∈ {0, 0.5, 0.8, 1}.
- Results go to `runs_reg/<run>/seed*/reg_eval_AS_<mode>_prealign[_lam<λ>]/`
  (`summary.json`, `per_pair.csv`). `agg.py` summarises them into `tables.md`.

## Caveats for reporting

- **The masks are predictions, not ground truth.** Dice on these pairs measures agreement
  between the propagated predicted mask of the moving visit and the predicted mask of the fixed
  visit. Segmentation errors (especially for SV and NVB) cap the achievable Dice and add noise.
  Describe the metric as "contour-propagation consistency", not accuracy against ground truth.
- **There is no displacement ground truth**, so EPE is not available (it is NaN in `summary.json`).
- Pairs from the same patient are correlated. 240 pairs ≠ 240 independent samples. Use
  patient-level aggregation or patient-clustered statistics for significance tests.
- The 76 v1→v2 pairs appear in both sets, so the baseline and consecutive results are not
  independent.
