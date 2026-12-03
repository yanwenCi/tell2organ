"""Translation pre-alignment of longitudinal pairs before deformable registration.

Each visit is centre-cropped from its own field of view (scripts/preprocess_longitudinal.py),
so the moving and fixed grids do not correspond. Patient position also differs between
sessions, so scanner (world) coordinates do not help either. Here the moving image and
mask are shifted so that the centroid of the reference structure (default: prostate =
PZ + TZ of the predicted masks) matches the fixed one. The shift is resampled on the
fixed grid, so the result has the fixed affine. Only automatic inputs (predicted masks)
are used, and pairs where either mask has no reference structure keep a zero shift.

Inputs : pairs csv from scripts/segment_longitudinal.py (pair_id,moving_img,moving_lab,fixed_img,fixed_lab)
Outputs: <out_dir>/<pair_id>_moving_{img,mask}.nii.gz
         <out_csv> (default <in_csv stem>_prealign.csv next to the input), same columns +
         shift_mm_{x,y,z} and shift_mm (norm)

Usage:
    python -m scripts.prealign_longitudinal --pairs ./data_longitudinal/AS_seg_mc/AS_baseline.csv \
        --out_dir ./data_longitudinal/AS_prealign
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import load_volume, save_volume, spacing_from_affine  # noqa: E402


def centroid(lab, labels):
    m = np.isin(lab, labels)
    return np.argwhere(m).mean(0) if m.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out_dir", default="./data_longitudinal/AS_prealign")
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--ref_labels", nargs="+", type=int, default=[4, 5],
                    help="label ids whose joint centroid is matched (default prostate PZ+TZ)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = args.out_csv or str(Path(args.pairs).with_name(Path(args.pairs).stem + "_prealign.csv"))
    with open(args.pairs) as f:
        rows = list(csv.DictReader(f))

    out_rows = []
    for i, r in enumerate(rows):
        mi, maff = load_volume(r["moving_img"])
        ml, _ = load_volume(r["moving_lab"])
        fl, faff = load_volume(r["fixed_lab"])
        # the affine stores the spacing scipy's zoom actually produced, which depends on the native
        # slice count (e.g. 2.42 vs. 2.4167 mm), so visits on the same target grid differ by a few %
        if mi.shape != fl.shape or not np.allclose(spacing_from_affine(maff), spacing_from_affine(faff), rtol=0.05):
            sys.exit(f"{r['pair_id']}: moving/fixed grids differ in shape or spacing; re-run preprocessing")
        cm, cf = centroid(ml, args.ref_labels), centroid(fl, args.ref_labels)
        shift = np.zeros(3) if cm is None or cf is None else cf - cm       # voxels, moving -> fixed
        # ndimage.shift: out(x) = in(x - shift), i.e. moving structure at cm lands at cf
        img_s = ndimage.shift(mi.astype(np.float32), shift, order=1, mode="constant", cval=0.0)
        lab_s = ndimage.shift(np.rint(ml).astype(np.int16), shift, order=0, mode="constant", cval=0)
        pi = os.path.abspath(os.path.join(args.out_dir, f"{r['pair_id']}_moving_img.nii.gz"))
        pl = os.path.abspath(os.path.join(args.out_dir, f"{r['pair_id']}_moving_mask.nii.gz"))
        save_volume(img_s, faff, pi, np.float32)
        save_volume(lab_s, faff, pl, np.uint8)
        mm = shift * spacing_from_affine(faff)
        out_rows.append({"pair_id": r["pair_id"], "moving_img": pi, "moving_lab": pl,
                         "fixed_img": r["fixed_img"], "fixed_lab": r["fixed_lab"],
                         "shift_mm_x": f"{mm[0]:.2f}", "shift_mm_y": f"{mm[1]:.2f}", "shift_mm_z": f"{mm[2]:.2f}",
                         "shift_mm": f"{np.linalg.norm(mm):.2f}"})
        flag = "  (!) no reference structure, not shifted" if cm is None or cf is None else ""
        print(f"[{i + 1}/{len(rows)}] {r['pair_id']}  shift {np.round(mm, 1)} mm{flag}", flush=True)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    norms = np.array([float(r["shift_mm"]) for r in out_rows])
    print(f"Done. {len(out_rows)} pairs -> {out_csv}  (shift median {np.median(norms):.1f} mm, "
          f"max {norms.max():.1f} mm)")


if __name__ == "__main__":
    main()
