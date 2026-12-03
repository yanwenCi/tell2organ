"""Mean and s.d. across seeds of instruction evaluations, one row per scenario.

python -m scripts.aggregate_reg_instruct --pairs synthetic [--configs instruct]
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

COLUMNS = [("dice", "Dice"), ("dice_sv", "SV"), ("dice_nvb", "NVB"),
           ("rigrms_prostate", "P rigRMS"), ("rigrms_seminal_vesicles", "SV rigRMS"), ("rigrms_bladder", "B rigRMS"),
           ("rigrms_rectum", "R rigRMS"), ("shear_prostate_rectum", "P-R shear"), ("volchg_bladder", "B vol%"),
           ("epe_mm", "EPE"), ("epe_art_mm", "EPE@art"), ("fold_pct", "Fold%")]
# columns read from the nested per_organ_dice dict of summary.json
ORGAN_COLUMNS = {"dice_sv": "Seminal Vesicle", "dice_nvb": "Neurovascular Bundle"}


def _get(v, k):
    if k in ORGAN_COLUMNS:
        return v.get("per_organ_dice", {}).get(ORGAN_COLUMNS[k], float("nan"))
    return v.get(k, float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs_reg")
    ap.add_argument("--configs", nargs="+", default=None, help="default: every config with model=instruct")
    ap.add_argument("--pairs", default="synthetic")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    configs = args.configs or sorted({Path(p).parent.parent.name for p in
                                      glob.glob(os.path.join(args.runs_dir, "*", "seed*", "config.json"))
                                      if json.load(open(p)).get("model") == "instruct"})
    rows = []
    for c in configs:
        per = {}
        for run in sorted(glob.glob(os.path.join(args.runs_dir, c, "seed*"))):
            path = os.path.join(run, f"reg_instruct_eval_{args.pairs}", "summary.json")
            if not os.path.isfile(path):
                print(f"WARNING: missing {path}")
                continue
            for name, v in json.load(open(path)).items():
                per.setdefault(name, []).append(v)
        for name, vs in per.items():
            row = {"config": c, "scenario": name, "task": vs[0]["task"], "n_seeds": len(vs)}
            for k, _ in COLUMNS:
                x = [_get(v, k) for v in vs]
                row[k], row[k + "_sd"] = nanmean(x), (nanstd(x) if len(x) > 1 else float("nan"))
            rows.append(row)
    if not rows:
        sys.exit("nothing to aggregate")
    out = args.out or os.path.join(args.runs_dir, f"table_reg_instruct_{args.pairs}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{'config':<12}{'scenario':<30}{'n':>3}" + "".join(f"{h:>11}" for _, h in COLUMNS))
    for r in rows:
        print(f"{r['config']:<12}{r['scenario']:<30}{r['n_seeds']:>3}" + "".join(f"{r[k]:>11.3f}" for k, _ in COLUMNS))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
