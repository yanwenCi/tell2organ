"""Evaluate MC / ML / conditioned models with identical metrics
(replaces evaluate_baseline.py, evaluate_prompt.py and threshold_sensitivity.py).

Two modes
---------
1) Threshold selection on validation data (Dice / off-target / volume only):
   python -m scripts.evaluate_seg --run runs/film_dec_all/seed0 --phase valid --thresholds 0.3 0.4 0.5
   -> writes <run>/threshold_selection.json (best = highest mean target Dice)

2) Full evaluation at one threshold (or 'auto' = the validation-selected one):
   python -m scripts.evaluate_seg --run runs/film_dec_all/seed0 --phase test --threshold auto \
       --control correct            # or: null | shuffled | heldout
   -> <run>/eval_test_correct/{per_case.csv, matrix.csv, summary.json, matrix.png}

For every model the "prompt-organ matrix" C[i, j] = Dice(prediction for organ i,
GT organ j) is computed (for MC/ML, "prediction for organ i" = class/channel i),
so off-target Dice is comparable across all models.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SegDataset  # noqa: E402
from src.metrics import dice, hd95, nanmean, volume_ratio  # noqa: E402
from src.organs import ORGAN_IDS, ORGAN_LIST, safe_name  # noqa: E402
from src.prompts import PromptBank  # noqa: E402
from src.seg_infer import predict_probs  # noqa: E402
from src.seg_models import build_seg_model  # noqa: E402


def load_run(run_dir, device, ckpt="best.pt"):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    bank, text_dim = None, None
    if cfg["model"] == "cond" and cfg.get("prompt_mode") == "text":
        bank = PromptBank.load(cfg["text_bank"])
        text_dim = bank.dim
    model = build_seg_model(cfg["model"], cfg.get("film_levels", "head"), cfg.get("prompt_mode", "id"), text_dim)
    model.load_state_dict(torch.load(os.path.join(run_dir, ckpt), map_location="cpu"), strict=True)
    return model.to(device).eval(), cfg, bank


def matrix_from_cases(rows_by_case, n=len(ORGAN_IDS)):
    vals = [[[] for _ in range(n)] for _ in range(n)]
    for mat in rows_by_case:
        for i in range(n):
            for j in range(n):
                vals[i][j].append(mat[i][j])
    return np.array([[nanmean(vals[i][j]) for j in range(n)] for i in range(n)])


def summarize_matrix(C):
    n = C.shape[0]
    diag = [C[i, i] for i in range(n)]
    off = [C[i, j] for i in range(n) for j in range(n) if i != j]
    return nanmean(diag), nanmean(off)


def save_heatmap(C, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for _, n in ORGAN_LIST]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(np.nan_to_num(C), vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Ground-truth organ")
    ax.set_ylabel("Requested organ (prompt / channel)")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if C[i, j] < 0.5 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data_dir", default=None, help="defaults to the run's data_dir")
    ap.add_argument("--split", default=None, help="defaults to the run's split")
    ap.add_argument("--phase", choices=["valid", "test"], default="test")
    ap.add_argument("--thresholds", nargs="+", type=float, default=None)
    ap.add_argument("--threshold", default="auto")
    ap.add_argument("--control", choices=["correct", "null", "shuffled", "heldout"], default="correct")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--max_cases", type=int, default=0)
    ap.add_argument("--save_probs", action="store_true", help="save per-organ probability maps (npz)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, bank = load_run(args.run, device, args.ckpt)
    if model.kind != "cond" and args.control != "correct":
        sys.exit("prompt controls only apply to conditioned models")
    ds = SegDataset(args.data_dir or cfg["data_dir"], args.split or cfg["split"], args.phase)
    n = len(ds) if args.max_cases <= 0 else min(args.max_cases, len(ds))
    rng = np.random.default_rng(0)

    # ---------------- mode 1: threshold selection
    if args.thresholds:
        if args.phase != "valid":
            print("WARNING: selecting thresholds on the test set is not allowed for the paper.")
        mats = {t: [] for t in args.thresholds}
        vr = {t: [] for t in args.thresholds}
        for i in range(n):
            s = ds[i]
            gt = s["label"][0].numpy()
            P = predict_probs(model, s["image"][None].float().to(device), bank, args.control, rng)
            for t in args.thresholds:
                pred = P > t
                mats[t].append([[dice(pred[a], gt == kb) for kb in ORGAN_IDS] for a in range(len(ORGAN_IDS))])
                vr[t].append(nanmean([volume_ratio(pred[a], gt == k) for a, k in enumerate(ORGAN_IDS)]))
            print(f"[{i + 1}/{n}] {s['case_id']}", flush=True)
        res = []
        for t in args.thresholds:
            tgt, off = summarize_matrix(matrix_from_cases(mats[t]))
            res.append({"threshold": t, "target_dice": tgt, "off_target_dice": off,
                        "volume_ratio": nanmean(vr[t])})
            print(f"tau={t:.2f}  target={tgt:.4f}  off={off:.4f}  vol_ratio={nanmean(vr[t]):.3f}")
        best = max(res, key=lambda r: r["target_dice"])
        json.dump({"phase": args.phase, "results": res, "best_threshold": best["threshold"]},
                  open(os.path.join(args.run, "threshold_selection.json"), "w"), indent=2)
        print(f"best threshold = {best['threshold']}")
        return

    # ---------------- mode 2: full evaluation
    if args.threshold == "auto":
        sel = os.path.join(args.run, "threshold_selection.json")
        tau = json.load(open(sel))["best_threshold"] if os.path.exists(sel) else 0.5
        if not os.path.exists(sel) and model.kind != "mc":
            print("WARNING: no threshold_selection.json; using 0.5")
    else:
        tau = float(args.threshold)
    out_dir = os.path.join(args.run, f"eval_{args.phase}_{args.control}")
    os.makedirs(out_dir, exist_ok=True)

    rows, mats = [], []
    for i in range(n):
        s = ds[i]
        gt = s["label"][0].numpy()
        spacing = s["spacing"].numpy()
        P = predict_probs(model, s["image"][None].float().to(device), bank, args.control, rng)
        pred = P > tau
        if args.save_probs:
            np.savez_compressed(os.path.join(out_dir, f"{s['case_id']}_probs.npz"), probs=P.astype(np.float16))
        mat = [[dice(pred[a], gt == kb) for kb in ORGAN_IDS] for a in range(len(ORGAN_IDS))]
        mats.append(mat)
        for a, (k, name) in enumerate(ORGAN_LIST):
            g = gt == k
            off = [mat[a][b] for b in range(len(ORGAN_IDS)) if b != a]
            rows.append({
                "case_id": s["case_id"], "site": s["site"], "organ": name,
                "dice": mat[a][a], "hd95_mm": hd95(pred[a], g, spacing),
                "volume_ratio": volume_ratio(pred[a], g),
                "gt_present": int(g.any()), "pred_empty": int(not pred[a].any()),
                "off_target_mean": nanmean(off),
                **{f"dice_vs_{safe_name(nm)}": mat[a][b] for b, (_, nm) in enumerate(ORGAN_LIST)},
            })
        print(f"[{i + 1}/{n}] {s['case_id']}  mean target Dice "
              f"{nanmean([mat[a][a] for a in range(len(ORGAN_IDS))]):.3f}", flush=True)

    with open(os.path.join(out_dir, "per_case.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    C = matrix_from_cases(mats)
    with open(os.path.join(out_dir, "matrix.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["requested \\ gt"] + [nm for _, nm in ORGAN_LIST])
        for a, (_, nm) in enumerate(ORGAN_LIST):
            w.writerow([nm] + [f"{C[a, b]:.5f}" for b in range(len(ORGAN_IDS))])
    tgt, off = summarize_matrix(C)

    def organ_mean(key, organ, cond=lambda r: True):
        return nanmean([r[key] for r in rows if r["organ"] == organ and cond(r)])

    per_organ = {nm: {"dice": organ_mean("dice", nm),
                      "hd95_mm": organ_mean("hd95_mm", nm),
                      "volume_ratio": organ_mean("volume_ratio", nm),
                      "empty_pct": 100 * organ_mean("pred_empty", nm, lambda r: r["gt_present"] == 1)}
                 for _, nm in ORGAN_LIST}
    summary = {
        "run": args.run, "model": cfg["model"], "film_levels": cfg.get("film_levels"),
        "supervision": cfg.get("supervision"), "prompt_control_train": cfg.get("prompt_control"),
        "seed": cfg["seed"], "phase": args.phase, "control": args.control, "threshold": tau, "n_cases": n,
        "target_dice": tgt, "off_target_dice": off,
        "hd95_mm": nanmean([v["hd95_mm"] for v in per_organ.values()]),
        "volume_ratio": nanmean([v["volume_ratio"] for v in per_organ.values()]),
        "empty_pct": nanmean([v["empty_pct"] for v in per_organ.values()]),
        "per_organ": per_organ,
        "per_site_dice": {s: nanmean([r["dice"] for r in rows if r["site"] == s])
                          for s in sorted({r["site"] for r in rows})},
    }
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    save_heatmap(C, os.path.join(out_dir, "matrix.png"),
                 f"{os.path.basename(os.path.dirname(args.run.rstrip('/')))} ({args.control})")
    print(json.dumps({k: summary[k] for k in ("target_dice", "off_target_dice", "hd95_mm",
                                               "volume_ratio", "empty_pct", "threshold")}, indent=2))
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
