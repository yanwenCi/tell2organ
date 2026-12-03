"""Aggregate stiffness-conditioned evaluations (mean and s.d. across seeds), one row per setting.

Reads runs_reg/<config>/seed*/reg_stiff_eval_<pairs>/summary.json (scripts/evaluate_reg_stiff.py).

python -m scripts.aggregate_reg_stiff --pairs synthetic
python -m scripts.aggregate_reg_stiff --pairs AS_baseline_prealign --configs stiff
"""
import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import nanmean, nanstd  # noqa: E402

# (key, header, getter)
COLUMNS = [
    ("dice", "Dice", lambda v: v["dice"]),
    ("dice_pz", "PZ", lambda v: v["per_organ_dice"]["Peripheral Zone"]),
    ("dice_tz", "TZ", lambda v: v["per_organ_dice"]["Transition Zone"]),
    ("dice_sv", "SV", lambda v: v["per_organ_dice"]["Seminal Vesicle"]),
    ("dice_nvb", "NVB", lambda v: v["per_organ_dice"]["Neurovascular Bundle"]),
    ("dice_bladder", "Bladder", lambda v: v["per_organ_dice"]["Bladder"]),
    ("dice_rectum", "Rectum", lambda v: v["per_organ_dice"]["Rectum"]),
    ("dice_bone", "Bone", lambda v: v["per_organ_dice"]["Bone"]),
    ("dice_oi", "OI", lambda v: v["per_organ_dice"]["Obturator Internus"]),
    ("rig_prostate", "P rigRMS", lambda v: v["per_region"]["prostate"]["rigid_rms_mm"]),
    ("rig_sv", "SV rigRMS", lambda v: v["per_region"]["seminal_vesicles"]["rigid_rms_mm"]),
    ("rig_bladder", "B rigRMS", lambda v: v["per_region"]["bladder"]["rigid_rms_mm"]),
    ("rig_rectum", "R rigRMS", lambda v: v["per_region"]["rectum"]["rigid_rms_mm"]),
    ("rig_bone", "Bone rigRMS", lambda v: v["per_region"]["bone"]["rigid_rms_mm"]),
    ("rig_nvb", "NVB rigRMS", lambda v: v["per_region"]["nvb"]["rigid_rms_mm"]),
    ("aff_prostate", "P affRMS", lambda v: v["per_region"]["prostate"]["affine_rms_mm"]),
    ("aff_sv", "SV affRMS", lambda v: v["per_region"]["seminal_vesicles"]["affine_rms_mm"]),
    ("aff_bladder", "B affRMS", lambda v: v["per_region"]["bladder"]["affine_rms_mm"]),
    ("aff_rectum", "R affRMS", lambda v: v["per_region"]["rectum"]["affine_rms_mm"]),
    ("aff_bone", "Bone affRMS", lambda v: v["per_region"]["bone"]["affine_rms_mm"]),
    ("aff_nvb", "NVB affRMS", lambda v: v["per_region"]["nvb"]["affine_rms_mm"]),
    ("fold_pct", "Fold%", lambda v: v["fold_pct"]),
    ("epe_mm", "EPE", lambda v: v["epe_mm"]),
    ("tre_mm", "TRE", lambda v: v.get("tre_mm", float("nan"))),
    ("tre_median_mm", "TREmed", lambda v: v.get("tre_median_mm", float("nan"))),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs_reg")
    ap.add_argument("--configs", nargs="+", default=None, help="default: every config with model=stiff")
    ap.add_argument("--pairs", default="synthetic")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    configs = args.configs or sorted({Path(p).parent.parent.name for p in
                                      glob.glob(os.path.join(args.runs_dir, "*", "seed*", "config.json"))
                                      if json.load(open(p)).get("model") == "stiff"})
    rows = []
    for c in configs:
        per_setting = {}
        for run in sorted(glob.glob(os.path.join(args.runs_dir, c, "seed*"))):
            path = os.path.join(run, f"reg_stiff_eval_{args.pairs}", "summary.json")
            if not os.path.isfile(path):
                print(f"WARNING: missing {path}")
                continue
            for setting, v in json.load(open(path)).items():
                per_setting.setdefault(setting, []).append(v)
        for setting, vs in per_setting.items():
            row = {"config": c, "setting": setting, "n_seeds": len(vs)}
            for k, _, get in COLUMNS:
                x = [get(v) for v in vs]
                row[k], row[k + "_sd"] = nanmean(x), (nanstd(x) if len(x) > 1 else float("nan"))
            rows.append(row)
    if not rows:
        sys.exit("nothing to aggregate")

    out = args.out or os.path.join(args.runs_dir, f"table_reg_stiff_{args.pairs}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\npairs: {args.pairs}   (rigRMS / affRMS = RMS distance from the best rigid / affine map, mm; 0 = rigid / affine)")
    print(f"{'config':<14}{'setting':<24}{'n':>3}" + "".join(f"{h:>12}" for _, h, _ in COLUMNS))
    for r in rows:
        print(f"{r['config']:<14}{r['setting']:<24}{r['n_seeds']:>3}" + "".join(f"{r[k]:>12.3f}" for k, _, _ in COLUMNS))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
