"""Per-organ evaluation table across seeds, with per-organ tests against a reference model.

Reads runs/<config>/seed<k>/eval_<phase>_<control>/per_case.csv (written by evaluate_seg.py).
Per (config, organ): mean and s.d. ACROSS SEEDS of the per-seed organ means of
Dice, HD95 (mm), volume ratio, off-target Dice and empty-prediction rate (% of
cases where the organ is present in the GT but the prediction is empty).
Statistics: per-case Dice and HD95 (averaged over seeds first) compared with the
reference config by a paired Wilcoxon signed-rank test, Holm-corrected over all
(config, organ) comparisons of the same metric.

python -m scripts.aggregate_seg_per_organ --runs_dir runs --phase test --control correct --reference mc \
    --configs mc ml_all film_head_single film_head_all film_dec_single film_dec_all ctrl_random
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import nanmean, nanstd  # noqa: E402
from src.organs import ORGAN_LIST  # noqa: E402
from src.stats import holm, paired_wilcoxon  # noqa: E402

METRICS = ["dice", "hd95_mm", "volume_ratio", "off_target_mean", "empty_pct"]
TESTED = ["dice", "hd95_mm"]


def _f(x):
    return np.nan if x in ("", "nan") else float(x)


def load_config(runs_dir, config, phase, control):
    """-> per_seed[organ][metric] = [seed means], per_case[metric][(case, organ)] = [per-seed values]"""
    evals = sorted(glob.glob(os.path.join(runs_dir, config, "seed*", f"eval_{phase}_{control}", "per_case.csv")))
    per_seed = defaultdict(lambda: defaultdict(list))
    per_case = defaultdict(lambda: defaultdict(list))
    for e in evals:
        rows = list(csv.DictReader(open(e)))
        for _, organ in ORGAN_LIST:
            rs = [r for r in rows if r["organ"] == organ]
            for m in METRICS[:-1]:
                per_seed[organ][m].append(nanmean([_f(r[m]) for r in rs]))
            present = [r for r in rs if r["gt_present"] == "1"]
            per_seed[organ]["empty_pct"].append(100 * nanmean([_f(r["pred_empty"]) for r in present]))
        for r in rows:
            for m in TESTED:
                per_case[m][(r["case_id"], r["organ"])].append(_f(r[m]))
    return len(evals), per_seed, per_case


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
    ref = data.get(args.reference)
    if ref is None or ref[0] == 0:
        print(f"WARNING: no reference evaluations for {args.reference}; skipping tests")
        ref = None

    rows, pvals = [], {m: [] for m in TESTED}
    for c in args.configs:
        n_seeds, per_seed, per_case = data[c]
        if not n_seeds:
            print(f"WARNING: no evaluations found for {c}")
            continue
        for _, organ in ORGAN_LIST:
            row = {"config": c, "organ": organ, "n_seeds": n_seeds}
            for m in METRICS:
                vals = per_seed[organ][m]
                row[m] = nanmean(vals)
                row[m + "_sd"] = nanstd(vals) if len(vals) > 1 else float("nan")
            if ref is not None and c != args.reference:
                for m in TESTED:
                    mine = {k[0]: nanmean(v) for k, v in per_case[m].items() if k[1] == organ}
                    theirs = {k[0]: nanmean(v) for k, v in ref[2][m].items() if k[1] == organ}
                    common = sorted(set(mine) & set(theirs))
                    t = paired_wilcoxon([mine[k] for k in common], [theirs[k] for k in common])
                    row.update({f"{m}_n_cases": t["n"], f"{m}_median_diff_vs_ref": t["median_diff"],
                                f"{m}_p_raw": t["p"]})
                    pvals[m].append((len(rows), t["p"] if not np.isnan(t["p"]) else 1.0))
            rows.append(row)
    for m in TESTED:
        if pvals[m]:
            for (i, _), p in zip(pvals[m], holm([p for _, p in pvals[m]])):
                rows[i][f"{m}_p_holm"] = p

    out = args.out or os.path.join(args.runs_dir, f"table_per_organ_{args.phase}_{args.control}.csv")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def fmt(r, m, d=3):
        sd = r[m + "_sd"]
        return f"{r[m]:.{d}f}" + (f"±{sd:.{d}f}" if not np.isnan(sd) else "")

    for _, organ in ORGAN_LIST:
        print(f"\n=== {organ} ===")
        print(f"{'config':<20}{'Dice':>14}{'p_holm':>9}{'HD95 (mm)':>14}{'p_holm':>9}{'Vol':>8}{'Off':>9}{'Empty%':>8}")
        for r in rows:
            if r["organ"] != organ:
                continue
            pd, ph = r.get("dice_p_holm", np.nan), r.get("hd95_mm_p_holm", np.nan)
            print(f"{r['config']:<20}{fmt(r, 'dice'):>14}{(f'{pd:.3g}' if not np.isnan(pd) else '-'):>9}"
                  f"{fmt(r, 'hd95_mm', 2):>14}{(f'{ph:.3g}' if not np.isnan(ph) else '-'):>9}"
                  f"{r['volume_ratio']:>8.3f}{r['off_target_mean']:>9.4f}{r['empty_pct']:>8.1f}")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
