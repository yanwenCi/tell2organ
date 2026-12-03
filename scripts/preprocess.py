"""Spacing-aware preprocessing (replaces scripts/data_interpolate.py).

What changed vs. the original:
  * volumes are reoriented to RAS and resampled to a common PHYSICAL spacing
    instead of being stretched to 192x192x48 regardless of their field of view;
  * labels are padded with 0 (original: 'edge' padding copied border labels);
  * the saved affine matches the resampled grid (original reused the old header);
  * intensities are NOT normalised here; z-scoring is done identically for all
    splits at load time (src/data.py).

Usage:
    python -m scripts.preprocess --in_dir ./data --out_dir ./data_preprocessed \
        --spacing auto --shape 192 192 48
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import (crop_or_pad, list_cases, resample_to_spacing, save_volume,  # noqa: E402
                          spacing_from_affine, to_canonical, write_json)


def choose_spacing(cases, shape, fov_percentile=90):
    spacings, fovs = [], []
    for c in cases:
        img = to_canonical(c["image"])
        sp = spacing_from_affine(img.affine)
        spacings.append(sp)
        fovs.append(sp * np.asarray(img.shape[:3]))
    spacings, fovs = np.asarray(spacings), np.asarray(fovs)
    med_sp = np.median(spacings, axis=0)
    fov = np.percentile(fovs, fov_percentile, axis=0)
    # finest spacing that still fits the (90th percentile) field of view
    chosen = np.maximum(med_sp, fov / np.asarray(shape))
    print("Median native spacing (mm):", np.round(med_sp, 3))
    print(f"{fov_percentile}th pct field of view (mm):", np.round(fov, 1))
    print("Chosen target spacing (mm):", np.round(chosen, 3))
    return chosen.tolist(), {"median_spacing": med_sp.tolist(), "fov_pct": fov.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="./data")
    ap.add_argument("--out_dir", default="./data_preprocessed")
    ap.add_argument("--spacing", nargs="+", default=["auto"],
                    help="'auto' or three floats in mm (RAS axis order)")
    ap.add_argument("--shape", nargs=3, type=int, default=[192, 192, 48])
    ap.add_argument("--center_on_labels", action="store_true",
                    help="Crop around the label bounding-box centre instead of the volume centre "
                         "(do NOT use for test data you treat as unseen).")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cases = list_cases(args.in_dir)
    print(f"Found {len(cases)} cases in {args.in_dir}")

    if args.spacing == ["auto"]:
        spacing, stats = choose_spacing(cases, args.shape)
    else:
        spacing, stats = [float(s) for s in args.spacing], {}

    log = []
    for i, c in enumerate(cases):
        img = to_canonical(c["image"])
        lab = to_canonical(c["label"])
        if not np.allclose(img.affine, lab.affine, atol=1e-3):
            print(f"  WARNING {c['case_id']}: image/label affines differ; using image affine")
        img_d, aff = resample_to_spacing(np.asanyarray(img.dataobj), img.affine, spacing, is_label=False)
        lab_d, _ = resample_to_spacing(np.asanyarray(lab.dataobj), img.affine, spacing, is_label=True)
        lab_d = np.rint(lab_d).astype(np.int16)
        center = None
        if args.center_on_labels and (lab_d > 0).any():
            idx = np.argwhere(lab_d > 0)
            center = (idx.min(0) + idx.max(0)) / 2.0
        img_c, aff_c = crop_or_pad(img_d, aff, args.shape, pad_value=0.0, center=center)
        lab_c, _ = crop_or_pad(lab_d, aff, args.shape, pad_value=0, center=center)
        lost = int((lab_d > 0).sum() - (lab_c > 0).sum())
        save_volume(img_c, aff_c, os.path.join(args.out_dir, f"{c['case_id']}_img.nii.gz"), np.float32)
        save_volume(lab_c, aff_c, os.path.join(args.out_dir, f"{c['case_id']}_mask.nii.gz"), np.uint8)
        log.append({"case_id": c["case_id"], "native_shape": list(img.shape[:3]),
                    "native_spacing": spacing_from_affine(img.affine).tolist(),
                    "label_voxels_cropped": lost})
        flag = f"  (!) {lost} label voxels cropped" if lost > 0 else ""
        print(f"[{i + 1}/{len(cases)}] {c['case_id']}{flag}")

    write_json({"target_spacing": spacing, "target_shape": args.shape, **stats, "cases": log},
               os.path.join(args.out_dir, "preprocess_meta.json"))
    n_lost = sum(1 for r in log if r["label_voxels_cropped"] > 0)
    print(f"Done. {n_lost} cases lost some label voxels to cropping "
          f"(increase --shape or spacing if this is large).")


if __name__ == "__main__":
    main()
