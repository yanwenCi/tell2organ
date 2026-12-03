"""Preprocess the AS longitudinal T2 scans exactly like the registration/segmentation data.

Raw layout (read-only, never modified):
    <in_dir>/Patient<P>/Visit<V>/T2/<axial T2>.nii[.gz]

Only the axial T2 is used (coronal-only visits are skipped and listed). Each scan
goes through the same steps as scripts/preprocess.py: RAS reorientation,
resampling to the target spacing of the training data, and a centre crop/pad to the
target shape. Spacing and shape are read from <ref_meta> (data_preprocessed/
preprocess_meta.json), so the grid matches the training data exactly. There are no labels.

Outputs (<out_dir>):
    AS<PPP>_v<VV>_img.nii.gz     preprocessed T2 (float32, not normalised)
    manifest.csv                 case_id, patient, visit, source file, native shape/spacing
    skipped.csv                  visits without an axial T2
    preprocess_meta.json

Usage:
    python -m scripts.preprocess_longitudinal \
        --in_dir /projects/u6aah/wen/ProstateDatasets/AS-Data --out_dir ./data_longitudinal/AS
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import (crop_or_pad, read_json, resample_to_spacing, save_volume,  # noqa: E402
                          spacing_from_affine, write_json)

# Preferred axial series first; anything else that looks axial comes after.
AXIAL_PRIORITY = ["t2_tse_tra_3mm_SFOV_TE_92", "t2_tse_tra_3mm_SFOV", "t2_tse_tra_SFOV",
                  "t2_tse_tra_3mm_TE_92", "t2_tse_tra_3mm", "T2W_TSE_ax"]
AXIAL_RE = re.compile(r"(tra|ax)", re.IGNORECASE)
EXCLUDE_RE = re.compile(r"(cor|sag|bounding|landmark|control)", re.IGNORECASE)


def pick_axial_t2(t2_dir):
    if not os.path.isdir(t2_dir):
        return None, []
    cands = [f for f in sorted(os.listdir(t2_dir))
             if f.endswith((".nii", ".nii.gz")) and AXIAL_RE.search(f) and not EXCLUDE_RE.search(f)]
    if not cands:
        return None, []

    def rank(f):
        stem = f.replace(".nii.gz", "").replace(".nii", "").rstrip("_")
        return AXIAL_PRIORITY.index(stem) if stem in AXIAL_PRIORITY else len(AXIAL_PRIORITY)
    cands.sort(key=lambda f: (rank(f), f))
    return os.path.join(t2_dir, cands[0]), cands


def list_visits(in_dir):
    out = []
    for p in os.listdir(in_dir):
        mp = re.fullmatch(r"Patient(\d+)", p)
        if not mp or not os.path.isdir(os.path.join(in_dir, p)):
            continue
        for v in os.listdir(os.path.join(in_dir, p)):
            mv = re.fullmatch(r"Visit(\d+)", v)
            if mv:
                out.append((int(mp.group(1)), int(mv.group(1)), os.path.join(in_dir, p, v)))
    return sorted(out)


def load_canonical_3d(path):
    img = nib.as_closest_canonical(nib.load(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        if data.shape[3] > 1:
            print(f"  WARNING {path}: 4D with {data.shape[3]} frames; using frame 0")
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 3D volume, got shape {data.shape}")
    return data, img.affine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="/projects/u6aah/wen/ProstateDatasets/AS-Data")
    ap.add_argument("--out_dir", default="./data_longitudinal/AS")
    ap.add_argument("--ref_meta", default="./data_preprocessed/preprocess_meta.json",
                    help="preprocess_meta.json of the training data (target spacing and shape)")
    args = ap.parse_args()

    in_dir, out_dir = os.path.realpath(args.in_dir), os.path.realpath(args.out_dir)
    if out_dir == in_dir or out_dir.startswith(in_dir + os.sep):
        sys.exit("out_dir must be outside in_dir (the raw data is never written to)")
    os.makedirs(out_dir, exist_ok=True)

    ref = read_json(args.ref_meta)
    spacing, shape = ref["target_spacing"], ref["target_shape"]
    print(f"Target spacing {np.round(spacing, 4)} mm, shape {shape} (from {args.ref_meta})")

    visits = list_visits(in_dir)
    print(f"Found {len(visits)} visits in {in_dir}")
    rows, skipped = [], []
    for i, (pid, vid, vdir) in enumerate(visits):
        src, cands = pick_axial_t2(os.path.join(vdir, "T2"))
        tag = f"Patient{pid}/Visit{vid}"
        if src is None:
            skipped.append({"patient": pid, "visit": vid, "reason": "no axial T2"})
            print(f"[{i + 1}/{len(visits)}] {tag}  SKIP (no axial T2)")
            continue
        case_id = f"AS{pid:03d}_v{vid:02d}"
        try:
            data, aff = load_canonical_3d(src)
        except Exception as e:  # corrupt / unreadable file
            skipped.append({"patient": pid, "visit": vid, "reason": f"load error: {e}"})
            print(f"[{i + 1}/{len(visits)}] {tag}  SKIP ({e})")
            continue
        img_d, aff_d = resample_to_spacing(data, aff, spacing, is_label=False)
        img_c, aff_c = crop_or_pad(img_d, aff_d, shape, pad_value=0.0)
        save_volume(img_c, aff_c, os.path.join(out_dir, f"{case_id}_img.nii.gz"), np.float32)
        sp = spacing_from_affine(aff)
        fov = sp * np.asarray(data.shape)
        rows.append({"case_id": case_id, "patient": pid, "visit": vid, "source": src,
                     "n_axial_candidates": len(cands),
                     "native_shape": "x".join(map(str, data.shape)),
                     "native_spacing": "x".join(f"{s:.4f}" for s in sp),
                     "native_fov_mm": "x".join(f"{f:.1f}" for f in fov)})
        extra = f"  ({len(cands)} axial candidates, used {os.path.basename(src)})" if len(cands) > 1 else ""
        print(f"[{i + 1}/{len(visits)}] {tag} -> {case_id}  native {rows[-1]['native_shape']} "
              f"@ {rows[-1]['native_spacing']}{extra}", flush=True)

    for name, table in (("manifest.csv", rows), ("skipped.csv", skipped)):
        if table:
            with open(os.path.join(out_dir, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
                w.writeheader()
                w.writerows(table)
    write_json({"source": in_dir, "ref_meta": os.path.abspath(args.ref_meta), "target_spacing": spacing,
                "target_shape": shape, "n_cases": len(rows), "n_skipped": len(skipped),
                "n_patients": len({r["patient"] for r in rows})},
               os.path.join(out_dir, "preprocess_meta.json"))
    print(f"Done. {len(rows)} scans from {len({r['patient'] for r in rows})} patients written; "
          f"{len(skipped)} visits skipped (see skipped.csv).")


if __name__ == "__main__":
    main()
