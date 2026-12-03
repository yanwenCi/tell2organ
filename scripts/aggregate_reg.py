"""Aggregate registration evaluations into the results table (mean and s.d. across seeds).

Expects runs laid out as   runs_reg/<config>/seed<k>/reg_eval_<pairs>[_lam<lam>]/summary.json
(scripts/evaluate_reg.py with modes all composed matrix heldout).

Columns:
  dice_identity  Dice without registration (mode 'identity'; '-' if not evaluated)
  dice_all       Dice, one field from the all-organ prompt                         (mode 'all')
  dice_composed  Dice, one field per organ, then fused                             (mode 'composed')
  dice_heldout   composed, with prompt wordings never seen in training             (mode 'heldout');
                 '-' for multi-hot banks, which have no language
  gain           Dice change of the prompted organ under "align the k" vs. the all-organ prompt
  nontarget      Dice change of the other organs under the same prompts (closer to 0 is better)
  fold_pct       % of voxels where the deformation folds (field of the all-organ prompt)
  epe_mm         end-point error in mm of that field, synthetic pairs only

python -m scripts.aggregate_reg --pairs synthetic
python -m scripts.aggregate_reg --pairs pairs        # real longitudinal pairs (longitudinal/pairs.csv)

lam-conditioned runs (train_reg.py --lam_cond) are read at --lam (default 0.8), i.e. from
reg_eval_<pairs>_lam0.8, so they must have been evaluated with --lam 0.8.
"""
import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import nanmean, nanstd  # noqa: E402

CONFIGS = ["vxm", "tm", "text_lam08", "text_lamcond", "multihot_lam08", "text_synthonly", "text_intersubj"]
# (key, header, decimals)
COLUMNS = [("dice_identity", "Dice id", 3),
           ("dice_all", "Dice all", 3), ("dice_composed", "Dice comp", 3), ("dice_heldout", "Dice HO", 3),
           ("gain", "Gain", 3), ("nontarget", "Non-tgt", 3), ("fold_pct", "Fold%", 3), ("epe_mm", "EPE", 2),
           ("tre_identity", "TRE id", 2), ("tre_all", "TRE all", 2)]


def bank_encoder(path):
    try:
        z = np.load(path, allow_pickle=False)
        return json.loads(str(z["meta_json"])).get("encoder", "")
    except (OSError, KeyError):
        return "multihot" if "multihot" in os.path.basename(path) else ""


def summary_values(s):
    nan = float("nan")
    a, sel = s.get("all", {}), s.get("selectivity", {})
    return {
        "dice_identity": s.get("identity", {}).get("dice", nan),
        "dice_all": a.get("dice", nan),
        "dice_composed": s.get("composed", {}).get("dice", nan),
        "dice_heldout": s.get("heldout", {}).get("dice", nan),
        "gain": sel.get("mean_target_gain", nan),
        "nontarget": sel.get("mean_nontarget_change", nan),
        "fold_pct": a.get("fold_pct", nan),
        "epe_mm": a.get("epe_mm", nan),
        "tre_identity": s.get("identity", {}).get("tre_mm", nan),
        "tre_all": a.get("tre_mm", nan),
    }


def load_config(runs_dir, config, pairs, lam):
    vals, multihot = [], False
    for run in sorted(glob.glob(os.path.join(runs_dir, config, "seed*"))):
        cfg = json.load(open(os.path.join(run, "config.json")))
        sfx = f"_lam{lam:g}" if cfg.get("lam_cond", False) else ""
        path = os.path.join(run, f"reg_eval_{pairs}{sfx}", "summary.json")
        if not os.path.isfile(path):
            print(f"WARNING: missing {path}")
            continue
        vals.append(summary_values(json.load(open(path))))
        multihot = bank_encoder(cfg["text_bank"]) == "multihot" if cfg.get("text_bank") else False
    return vals, multihot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs_reg")
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--pairs", default="synthetic", help="'synthetic' or the stem of the pairs csv")
    ap.add_argument("--lam", type=float, default=0.8, help="dial setting read for --lam_cond runs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for c in args.configs:
        vals, multihot = load_config(args.runs_dir, c, args.pairs, args.lam)
        if not vals:
            if os.path.isdir(os.path.join(args.runs_dir, c)):
                print(f"WARNING: no evaluations found for {c}")
            continue
        row = {"config": c, "n_seeds": len(vals)}
        for k, _, _ in COLUMNS:
            v = [x[k] for x in vals]
            row[k] = nanmean(v)
            row[k + "_sd"] = nanstd(v) if len(v) > 1 else float("nan")
        if multihot:   # no language: held-out wordings map to the same organ code
            row["dice_heldout"] = row["dice_heldout_sd"] = float("nan")
        rows.append(row)
    if not rows:
        sys.exit("nothing to aggregate")

    out = args.out or os.path.join(args.runs_dir, f"table_reg_{args.pairs}.csv")
    keys = ["config", "n_seeds"] + [k + s for k, _, _ in COLUMNS for s in ("", "_sd")]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def fmt(r, k, d, pm="±"):
        if np.isnan(r[k]):
            return "-"
        sd = r[k + "_sd"]
        return f"{r[k]:.{d}f}" + (f"{pm}{sd:.{d}f}" if not np.isnan(sd) else "")

    print(f"\npairs: {args.pairs}   (lam-conditioned runs at lam={args.lam:g})")
    print(f"{'config':<18}{'n':>3}" + "".join(f"{h:>15}" for _, h, _ in COLUMNS))
    for r in rows:
        print(f"{r['config']:<18}{r['n_seeds']:>3}" + "".join(f"{fmt(r, k, d):>15}" for k, _, d in COLUMNS))
    print("\nLaTeX rows:")
    pm = r"\pm"
    for r in rows:
        cells = " & ".join(f"${fmt(r, k, d, pm=pm)}$" if not np.isnan(r[k]) else "--" for k, _, d in COLUMNS)
        print(f"{r['config'].replace('_', ' ')} & {cells} \\\\")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
