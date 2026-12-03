"""Compare inter-visit motion of the real AS pairs with the synthetic generator (src/synthetic.py),
from the label maps only, so the synthetic profile can be calibrated against real data.

Per pair and per structure (moving -> fixed label maps, same grid):
  dice        Dice with no registration (what 'identity' scores in the eval tables)
  vr          volume ratio fixed / moving
  d{x,y,z}    centroid shift (mm, array axes) RELATIVE to the prostate (PZ+TZ) centroid shift;
              after the prostate pre-alignment this is how far the structure moved relative to
              the prostate (bone: the 'prostate vs bone' motion the generator simulates)
  bone_rot_deg  angle between the bone principal axes of the two scans (rough pelvic rotation)

Then prints, for real and synthetic, median [p10, p90] of each quantity and the generator
settings the real quantiles suggest. Caveats: the real masks are PREDICTED (segmentation noise
lowers real Dice and widens real volume ratios); each visit is centre-cropped from its own field
of view, so bone / bladder can be cut differently in the two scans (biases bone centroid / axes).

Run on a compute node (loads volumes one pair at a time):
python -m scripts.motion_stats --real data_longitudinal/AS_seg_mc/AS_baseline_prealign.csv \
    --profiles default as --n_synth 60 --out runs_reg/motion_stats.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SegDataset  # noqa: E402
from src.io_utils import load_volume, spacing_from_affine  # noqa: E402
from src.synthetic import SYNTH_PROFILES, get_synth_config, make_synthetic_pair  # noqa: E402

STRUCTS = {"prostate": (4, 5), "pz": (4,), "tz": (5,), "sv": (7,), "nvb": (8,), "bladder": (1,),
           "rectum": (6,), "bone": (2,), "oi": (3,)}


def centroid_mm(m, sp):
    return np.argwhere(m).mean(0) * sp if m.any() else None


def principal_axes(m, sp, max_pts=200000):
    p = np.argwhere(m).astype(np.float64)
    if len(p) > max_pts:
        p = p[np.random.default_rng(0).choice(len(p), max_pts, replace=False)]
    p = p * sp
    p -= p.mean(0)
    _, vec = np.linalg.eigh(p.T @ p)
    return vec[:, ::-1]                                   # columns: major -> minor


def bone_rotation_deg(ml, fl, sp):
    a, b = ml == 2, fl == 2
    if a.sum() < 1000 or b.sum() < 1000:
        return float("nan")
    A, B = principal_axes(a, sp), principal_axes(b, sp)
    B = B * np.sign((A * B).sum(0))                       # eigenvector signs are arbitrary
    R = B @ A.T
    return float(np.rad2deg(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def pair_stats(ml, fl, sp):
    sp = np.asarray(sp, np.float64)
    out = {}
    cp0, cp1 = centroid_mm(np.isin(ml, (4, 5)), sp), centroid_mm(np.isin(fl, (4, 5)), sp)
    dp = cp1 - cp0 if cp0 is not None and cp1 is not None else None
    for name, labs in STRUCTS.items():
        a, b = np.isin(ml, labs), np.isin(fl, labs)
        if not a.any() or not b.any():
            continue
        out[f"{name}_dice"] = float(2 * (a & b).sum() / (a.sum() + b.sum()))
        out[f"{name}_vr"] = float(b.sum() / a.sum())
        if dp is not None:
            d = centroid_mm(b, sp) - centroid_mm(a, sp) - (dp if name != "prostate" else 0)
            for k, ax in enumerate("xyz"):
                out[f"{name}_d{ax}"] = float(d[k])
    out["bone_rot_deg"] = bone_rotation_deg(ml, fl, sp)
    return out


def q(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if v.size == 0:
        return "-"
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    return f"{p50:7.3f} [{p10:7.3f},{p90:7.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="*", default=["data_longitudinal/AS_seg_mc/AS_baseline_prealign.csv"])
    ap.add_argument("--profiles", nargs="*", default=["default", "as"], choices=sorted(SYNTH_PROFILES))
    ap.add_argument("--data_dir", default="./data_preprocessed")
    ap.add_argument("--split", default="./splits/split.json")
    ap.add_argument("--phase", default="train")
    ap.add_argument("--n_synth", type=int, default=60)
    ap.add_argument("--max_real", type=int, default=0)
    ap.add_argument("--out", default="runs_reg/motion_stats.csv")
    args = ap.parse_args()

    rows = []
    for path in args.real:
        src = f"real:{Path(path).stem}"
        prs = list(csv.DictReader(open(path)))
        if args.max_real:
            prs = prs[: args.max_real]
        for i, r in enumerate(prs):
            ml, aff = load_volume(r["moving_lab"])
            fl, _ = load_volume(r["fixed_lab"])
            st = pair_stats(np.rint(ml).astype(np.int16), np.rint(fl).astype(np.int16), spacing_from_affine(aff))
            rows.append({"source": src, "pair_id": r["pair_id"], **st})
            print(f"[{src} {i + 1}/{len(prs)}] {r['pair_id']}", flush=True)

    if args.profiles:
        base = SegDataset(args.data_dir, args.split, args.phase)
        n = min(args.n_synth, len(base))
        for prof in args.profiles:
            cfg = get_synth_config(prof)
            for i in range(n):
                _, lab, sp = base._load(i)
                lab = lab[0]
                p = make_synthetic_pair(np.zeros(lab.shape, np.float32), lab, sp,
                                        np.random.default_rng([777, i]), cfg, change_appearance=False)
                st = pair_stats(p["moving_lab"], p["fixed_lab"], sp)
                rows.append({"source": f"synth:{prof}", "pair_id": base.cases[i]["case_id"], **st})
                print(f"[synth:{prof} {i + 1}/{n}]", flush=True)

    keys = sorted({k for r in rows for k in r} - {"source", "pair_id"})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "pair_id"] + keys)
        w.writeheader()
        w.writerows(rows)

    sources = list(dict.fromkeys(r["source"] for r in rows))
    print("\nmedian [p10, p90]")
    print(f"{'quantity':<16}" + "".join(f"{s:>28}" for s in sources))
    for k in keys:
        print(f"{k:<16}" + "".join(f"{q([r.get(k, np.nan) for r in rows if r['source'] == s]):>28}" for s in sources))

    real = [r for r in rows if r["source"].startswith("real")]
    if real:
        def vals(k):
            return np.asarray([r[k] for r in real if np.isfinite(r.get(k, np.nan))])

        def rng(k, power):
            v = vals(k)
            return tuple(np.round(np.percentile(v, [5, 95]) ** power, 3)) if v.size else None

        def sd(prefix):
            v = [vals(f"{prefix}_d{a}") for a in "xyz"]
            return round(float(np.mean([x.std() for x in v if x.size])), 2) if any(x.size for x in v) else None

        print("\nsettings suggested by the real pairs (5-95 % range; see caveats in the docstring):")
        print(f"  bladder_scale        ~ {rng('bladder_vr', 1 / 3)}   (volume ratio^(1/3))")
        print(f"  rectum_scale         ~ {rng('rectum_vr', 1 / 2)}   (ratio^(1/2): no cranio-caudal scaling)")
        print(f"  prostate_scale       ~ {rng('prostate_vr', 1 / 3)}")
        print(f"  prostate_trans_sd_mm ~ {sd('bone')}   (s.d. per axis of bone shift relative to the prostate)")
        print(f"  sv_trans_sd_mm       ~ {sd('sv')}   (s.d. per axis of SV shift relative to the prostate)")
        br = vals("bone_rot_deg")
        if br.size:
            print(f"  global_rot_deg       ~ {np.percentile(br, 90) / np.sqrt(3):.2f}   "
                  f"(p90 bone rotation {np.percentile(br, 90):.2f} deg spread over 3 axes)")
        print("  Then match the identity Dice rows (pz/tz/sv/nvb/bladder/rectum/bone/oi _dice) of synth:as to real.")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
