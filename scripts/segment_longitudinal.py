"""Predict organ masks for the preprocessed longitudinal scans with pretrained segmentation runs.

Default: ensemble of the three MC seeds (softmax averaged, then argmax). The label
indices match src/organs.py (0 background, 1 bladder, ..., 8 NVB). ML runs also work:
their sigmoids are averaged, and a voxel gets the label of its most probable organ if
that probability exceeds the threshold (the threshold from validation, i.e. 'auto', by default).
Do not mix MC and ML runs.

Inputs : <data_dir>/<case_id>_img.nii.gz  (from scripts/preprocess_longitudinal.py)
Outputs: <out_dir>/<case_id>_mask.nii.gz  (uint8, same grid/affine as the image)
         <out_dir>/volumes.csv            organ volumes (mL) per scan, for QC over visits
         <out_dir>/AS_<mode>.csv          pair list for scripts/evaluate_reg.py (predicted masks)
         <out_dir>/seg_meta.json

Usage:
    python -m scripts.segment_longitudinal --data_dir ./data_longitudinal/AS \
        --out_dir ./data_longitudinal/AS_seg_mc --runs runs/mc/seed0 runs/mc/seed1 runs/mc/seed2
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_seg import load_run  # noqa: E402
from src.io_utils import load_volume, save_volume, spacing_from_affine, write_json, zscore_nonzero  # noqa: E402
from src.organs import ORGAN_LIST  # noqa: E402


def list_images(data_dir):
    manifest = os.path.join(data_dir, "manifest.csv")
    if os.path.exists(manifest):
        with open(manifest) as f:
            rows = list(csv.DictReader(f))
        return [(r["case_id"], int(r["patient"]), int(r["visit"])) for r in rows]
    out = []
    for f in sorted(os.listdir(data_dir)):
        if f.endswith("_img.nii.gz"):
            cid = f[: -len("_img.nii.gz")]
            p, v = cid.split("_v")
            out.append((cid, int(p.lstrip("AS")), int(v)))
    return out


def make_pairs(cases, mode):
    """cases: [(case_id, patient, visit)] -> [(pair_id, moving_id, fixed_id)], moving = earlier visit."""
    by_patient = defaultdict(list)
    for cid, p, v in cases:
        by_patient[p].append((v, cid))
    pairs = []
    for p in sorted(by_patient):
        seq = [cid for _, cid in sorted(by_patient[p])]
        if mode == "baseline":
            pairs += [(f"{seq[0]}_to_{c}", seq[0], c) for c in seq[1:]]
        else:  # consecutive
            pairs += [(f"{a}_to_{b}", a, b) for a, b in zip(seq[:-1], seq[1:])]
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data_longitudinal/AS")
    ap.add_argument("--out_dir", default="./data_longitudinal/AS_seg_mc")
    ap.add_argument("--runs", nargs="+", default=["runs/mc/seed0", "runs/mc/seed1", "runs/mc/seed2"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--threshold", default="auto", help="ML runs only: float or 'auto'")
    ap.add_argument("--pairs", nargs="*", default=["baseline", "consecutive"],
                    choices=["baseline", "consecutive"])
    ap.add_argument("--save_probs", action="store_true", help="also save averaged probabilities (npz, fp16)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_run(r, device, args.ckpt)[0] for r in args.runs]
    kinds = {m.kind for m in models}
    if len(kinds) != 1 or kinds - {"mc", "ml"}:
        sys.exit(f"--runs must all be MC or all be ML runs, got kinds {sorted(kinds)}")
    kind = kinds.pop()
    tau = None
    if kind == "ml":
        if args.threshold == "auto":
            taus = []
            for r in args.runs:
                sel = os.path.join(r, "threshold_selection.json")
                taus.append(json.load(open(sel))["best_threshold"] if os.path.exists(sel) else 0.5)
            tau = float(np.mean(taus))
        else:
            tau = float(args.threshold)
    print(f"{len(models)} {kind.upper()} model(s) on {device}" + (f", threshold {tau}" if tau else ""))

    os.makedirs(args.out_dir, exist_ok=True)
    cases = list_images(args.data_dir)
    vol_rows = []
    for i, (cid, pid, vid) in enumerate(cases):
        img, aff = load_volume(os.path.join(args.data_dir, f"{cid}_img.nii.gz"))
        x = torch.from_numpy(zscore_nonzero(img)[None, None]).float().to(device)
        with torch.no_grad():
            if kind == "mc":
                P = torch.stack([torch.softmax(m(x), 1)[0] for m in models]).mean(0)   # (9, ...)
                lab = P.argmax(0)
            else:
                P = torch.stack([torch.sigmoid(m(x))[0] for m in models]).mean(0)      # (8, ...)
                pmax, amax = P.max(0)
                lab = torch.where(pmax > tau, amax + 1, torch.zeros_like(amax))
        lab = lab.cpu().numpy().astype(np.uint8)
        save_volume(lab, aff, os.path.join(args.out_dir, f"{cid}_mask.nii.gz"), np.uint8)
        if args.save_probs:
            np.savez_compressed(os.path.join(args.out_dir, f"{cid}_probs.npz"),
                                probs=P.cpu().numpy().astype(np.float16))
        voxel_ml = float(np.prod(spacing_from_affine(aff))) / 1000.0
        vols = {f"{name}_ml": float((lab == k).sum()) * voxel_ml for k, name in ORGAN_LIST}
        vol_rows.append({"case_id": cid, "patient": pid, "visit": vid, **vols})
        print(f"[{i + 1}/{len(cases)}] {cid}  " +
              "  ".join(f"{name[:4]}={v:.1f}" for (_, name), v in zip(ORGAN_LIST, vols.values())), flush=True)

    with open(os.path.join(args.out_dir, "volumes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vol_rows[0].keys()))
        w.writeheader()
        w.writerows(vol_rows)

    img_p = lambda c: os.path.abspath(os.path.join(args.data_dir, f"{c}_img.nii.gz"))  # noqa: E731
    lab_p = lambda c: os.path.abspath(os.path.join(args.out_dir, f"{c}_mask.nii.gz"))  # noqa: E731
    for mode in args.pairs:
        pairs = make_pairs(cases, mode)
        with open(os.path.join(args.out_dir, f"AS_{mode}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pair_id", "moving_img", "moving_lab", "fixed_img", "fixed_lab"])
            for pair_id, a, b in pairs:
                w.writerow([pair_id, img_p(a), lab_p(a), img_p(b), lab_p(b)])
        print(f"AS_{mode}.csv: {len(pairs)} pairs")

    write_json({"runs": args.runs, "ckpt": args.ckpt, "kind": kind, "threshold": tau,
                "data_dir": os.path.abspath(args.data_dir), "n_cases": len(cases),
                "labels": {str(k): n for k, n in ORGAN_LIST}},
               os.path.join(args.out_dir, "seg_meta.json"))
    print(f"Done. {len(cases)} masks in {args.out_dir}")


if __name__ == "__main__":
    main()
