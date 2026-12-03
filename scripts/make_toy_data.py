"""Create a tiny fake pelvic dataset (ellipsoid 'organs') for smoke-testing the
pipeline end-to-end. NOT for any reported result.

python -m scripts.make_toy_data --out toy/raw --n 24 --sites 3
Also writes toy/pairs.csv with fake longitudinal pairs (after preprocessing,
run with --make_pairs_from toy/pre).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import list_cases, load_volume, save_volume  # noqa: E402
from src.synthetic import make_synthetic_pair  # noqa: E402

# (label, centre as fraction of FOV (LR, PA, IS), radii in mm, intensity)
ORGANS = [
    (2, (0.18, 0.5, 0.5), (12, 30, 40), 0.9),   # bone (left)
    (2, (0.82, 0.5, 0.5), (12, 30, 40), 0.9),   # bone (right)
    (3, (0.27, 0.5, 0.45), (6, 22, 30), 0.35),  # OI left
    (3, (0.73, 0.5, 0.45), (6, 22, 30), 0.35),  # OI right
    (1, (0.5, 0.68, 0.7), (25, 20, 20), 1.0),   # bladder
    (5, (0.5, 0.52, 0.42), (11, 9, 12), 0.55),  # TZ
    (6, (0.5, 0.3, 0.45), (10, 10, 30), 0.25),  # rectum
    (7, (0.5, 0.4, 0.62), (16, 5, 5), 0.6),     # SV
    (8, (0.43, 0.42, 0.42), (2.5, 2.5, 10), 0.4),
    (8, (0.57, 0.42, 0.42), (2.5, 2.5, 10), 0.4),
]


def make_case(rng, shape, spacing):
    grid = np.stack(np.meshgrid(*[np.arange(s) * sp for s, sp in zip(shape, spacing)], indexing="ij"))
    fov = np.asarray(shape) * np.asarray(spacing)
    lab = np.zeros(shape, np.uint8)
    img = np.full(shape, 0.45, np.float32)
    body = (((grid - fov[:, None, None, None] / 2) / (fov[:, None, None, None] * np.array([0.48, 0.45, 2.0])[:, None, None, None])) ** 2).sum(0) < 1
    jitter = rng.normal(0, 2.0, 3)
    for k, c, r, inten in ORGANS:
        r = np.asarray(r) * rng.uniform(0.85, 1.15, 3)
        cc = np.asarray(c) * fov + jitter + rng.normal(0, 1.0, 3)
        m = (((grid - cc[:, None, None, None]) / r[:, None, None, None]) ** 2).sum(0) < 1
        lab[m] = k
        img[m] = inten
    # PZ = posterior shell of an ellipsoid around the TZ
    tz = lab == 5
    cz = np.asarray((0.5, 0.5, 0.42)) * fov + jitter
    shell = ((((grid - cz[:, None, None, None]) / np.array([15, 13, 14])[:, None, None, None]) ** 2).sum(0) < 1) & ~tz
    pz = shell & (grid[1] < cz[1] + 2) & (lab == 0)
    lab[pz] = 4
    img[pz] = 0.75
    img = (img + rng.normal(0, 0.05, shape)).astype(np.float32) * body * 1000
    lab[~body] = 0
    return img, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="toy/raw")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--sites", type=int, default=3)
    ap.add_argument("--make_pairs_from", default=None, help="preprocessed dir -> write fake longitudinal pairs")
    ap.add_argument("--pairs_out", default="toy/pairs")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    if args.make_pairs_from:
        os.makedirs(args.pairs_out, exist_ok=True)
        rows = []
        for c in list_cases(args.make_pairs_from)[:4]:
            img, aff = load_volume(c["image"])
            lab, _ = load_volume(c["label"])
            sp = np.sqrt((aff[:3, :3] ** 2).sum(0))
            p = make_synthetic_pair(np.asarray(img, np.float32), np.asarray(lab).astype(np.int16), sp, rng)
            fi = os.path.join(args.pairs_out, f"{c['case_id']}_fu_img.nii.gz")
            fl = os.path.join(args.pairs_out, f"{c['case_id']}_fu_mask.nii.gz")
            save_volume(p["fixed_img"], aff, fi, np.float32)
            save_volume(p["fixed_lab"], aff, fl, np.uint8)
            rows.append({"pair_id": c["case_id"], "moving_img": c["image"], "moving_lab": c["label"],
                         "fixed_img": fi, "fixed_lab": fl})
        with open(args.pairs_out + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} fake longitudinal pairs -> {args.pairs_out}.csv")
        return

    os.makedirs(args.out, exist_ok=True)
    for i in range(args.n):
        site = i % args.sites
        shape = tuple(int(s) for s in rng.integers([70, 70, 18], [90, 90, 26]))
        spacing = (rng.uniform(1.8, 2.2), rng.uniform(1.8, 2.2), rng.uniform(4.5, 5.5))
        img, lab = make_case(rng, shape, spacing)
        aff = np.diag(list(spacing) + [1.0])
        cid = f"{site:03d}{i:03d}"
        save_volume(img, aff, os.path.join(args.out, f"{cid}_img.nii.gz"), np.float32)
        save_volume(lab, aff, os.path.join(args.out, f"{cid}_mask.nii.gz"), np.uint8)
    print(f"wrote {args.n} toy cases to {args.out}")


if __name__ == "__main__":
    main()
