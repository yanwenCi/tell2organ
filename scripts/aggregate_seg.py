"""Aggregate evaluations across seeds and test against a reference model.

Expects runs laid out as   runs/<config>/seed<k>/eval_<phase>_<control>/
Per config: mean and s.d. ACROSS SEEDS of each summary metric.
Statistics: per-case macro Dice (averaged over seeds first) compared with the
reference config by a paired Wilcoxon signed-rank test, Holm-corrected over
all comparisons.

python -m scripts.aggregate_seg --runs_dir runs --phase test --control correct --reference mc \
    --configs mc ml_all film_head_single film_head_all film_dec_single film_dec_all
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import nanmean, nanstd  # noqa: E402
from src.organs import ORGAN_LIST  # noqa: E402
from src.stats import holm, paired_wilcoxon  # noqa: E402

METRICS = ["target_dice", "hd95_mm", "off_target_dice", "volume_ratio", "empty_pct"]


def load_config(runs_dir, config, phase, control):
    evals = sorted(glob.glob(os.path.join(runs_dir, config, "seed*", f"eval_{phase}_{control}")))
    summaries, per_case = [], defaultdict(list)   # (case, organ) -> [dice per seed]
    for e in evals:
        summaries.append(json.load(open(os.path.join(e, "summary.json"))))
        with open(os.path.join(e, "per_case.csv")) as f:
            for r in csv.DictReader(f):
                per_case[(r["case_id"], r["organ"])].append(float(r["dice"]) if r["dice"] != "nan" else np.nan)
    return summaries, per_case


def case_macro(per_case):
    by_case = defaultdict(list)
    for (case, organ), vals in per_case.items():
        by_case[case].append(nanmean(vals))
    return {c: nanmean(v) for c, v in by_case.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--reference", default="mc")
    ap.add_argument("--phase", default="test")
    ap.add_argument("--control", default="correct")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = {c: load_config(args.runs_dir, c, args.phase, args.control) for c in args.configs}
    ref_macro = case_macro(data[args.reference][1]) if args.reference in data else None

    rows, pvals, comp_idx = [], [], []
    for c in args.configs:
        summ, per_case = data[c]
        if not summ:
            print(f"WARNING: no evaluations found for {c}")
            continue
        row = {"config": c, "n_seeds": len(summ)}
        for m in METRICS:
            vals = [s[m] for s in summ]
            row[m] = nanmean(vals)
            row[m + "_sd"] = nanstd(vals) if len(vals) > 1 else float("nan")
        for _, organ in ORGAN_LIST:
            row[f"dice_{organ}"] = nanmean([s["per_organ"][organ]["dice"] for s in summ])
        if ref_macro is not None and c != args.reference:
            mac = case_macro(per_case)
            common = sorted(set(mac) & set(ref_macro))
            t = paired_wilcoxon([mac[k] for k in common], [ref_macro[k] for k in common])
            row.update({"n_cases": t["n"], "median_diff_vs_ref": t["median_diff"], "p_raw": t["p"]})
            pvals.append(t["p"] if not np.isnan(t["p"]) else 1.0)
            comp_idx.append(len(rows))
        rows.append(row)
    for i, p in zip(comp_idx, holm(pvals) if pvals else []):
        rows[i]["p_holm"] = p

    out = args.out or os.path.join(args.runs_dir, f"table_{args.phase}_{args.control}.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "config", k))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'config':<22}{'Dice':>16}{'HD95':>16}{'Off':>10}{'Vol':>8}{'Empty%':>8}{'p_holm':>9}")
    for r in rows:
        def fmt(m, d=3):
            sd = r.get(m + "_sd", float("nan"))
            return f"{r[m]:.{d}f}" + (f"±{sd:.{d}f}" if not np.isnan(sd) else "")
        p = r.get("p_holm", float("nan"))
        print(f"{r['config']:<22}{fmt('target_dice'):>16}{fmt('hd95_mm', 2):>16}{r['off_target_dice']:>10.4f}"
              f"{r['volume_ratio']:>8.3f}{r['empty_pct']:>8.1f}{(f'{p:.3g}' if not np.isnan(p) else '-'):>9}")
    print("\nLaTeX rows:")
    for r in rows:
        print(f"{r['config'].replace('_', ' ')} & ${r['target_dice']:.3f}\\pm{np.nan_to_num(r['target_dice_sd']):.3f}$ "
              f"& ${r['hd95_mm']:.1f}$ & ${r['off_target_dice']:.4f}$ & ${r['volume_ratio']:.2f}$ "
              f"& ${r['empty_pct']:.1f}$ \\\\")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
