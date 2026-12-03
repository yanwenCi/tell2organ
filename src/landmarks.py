"""Landmark target registration error (TRE) for real longitudinal pairs.

Landmark pairs come from scripts/map_as_landmarks.py (<pairs stem>_landmarks.csv): per pair and
landmark, the moving and fixed positions as array indices of the volumes the pairs csv points to.

Field convention (as everywhere in this repo): u is a (3, D, H, W) displacement in voxels on the
fixed grid, warped(x) = moving(x + u(x)). A fixed landmark f is therefore predicted at f + u(f) in
the moving scan, and  TRE = || (f + u(f) - m) * spacing ||  in mm (u(f) trilinearly interpolated).
"""
import csv
import os
from pathlib import Path

import numpy as np
from scipy import ndimage

DEFAULT_DIR = "./data_longitudinal/AS_landmarks"


def default_landmark_csv(pairs_csv, ldmk_dir=DEFAULT_DIR):
    """<ldmk_dir>/<pairs stem>_landmarks.csv if it exists, else None."""
    p = os.path.join(ldmk_dir, f"{Path(pairs_csv).stem}_landmarks.csv")
    return p if os.path.isfile(p) else None


def load_landmark_pairs(path):
    """{pair_id: {"ids": (N,), "mov": (N, 3), "fix": (N, 3), "spacing": (3,)}}."""
    out = {}
    for r in csv.DictReader(open(path)):
        d = out.setdefault(r["pair_id"], {"ids": [], "mov": [], "fix": [],
                                          "spacing": np.array([float(r[f"sp_{a}"]) for a in "ijk"])})
        d["ids"].append(int(r["landmark"]))
        d["mov"].append([float(r[f"mov_{a}"]) for a in "ijk"])
        d["fix"].append([float(r[f"fix_{a}"]) for a in "ijk"])
    for d in out.values():
        d["ids"], d["mov"], d["fix"] = np.asarray(d["ids"]), np.asarray(d["mov"]), np.asarray(d["fix"])
    return out


def landmark_tre(u, lp):
    """TRE (mm) of each landmark of one pair under field u (3, D, H, W), voxel units."""
    fix, mov, sp = lp["fix"], lp["mov"], lp["spacing"]
    disp = np.stack([ndimage.map_coordinates(np.asarray(u[c], np.float64), fix.T, order=1, mode="nearest")
                     for c in range(3)], 1)
    return np.linalg.norm((fix + disp - mov) * sp, axis=1)
