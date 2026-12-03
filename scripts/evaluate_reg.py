"""Evaluate organ-selective registration (contour propagation).

Pairs:
  --pairs synthetic          deterministic synthetic follow-ups of the TEST split (sanity / in-domain)
  --pairs path/to/pairs.csv  real longitudinal pairs (see src/data.py:LongitudinalPairs)

Modes (any subset):
  identity   no deformation (lower bound)
  all        one field from the prompt "align all organs"
  composed   one field per organ ("align the <organ>"); each organ is propagated
             with its own field, then fused (argmax of warped soft masks)
  matrix     selectivity: for each single-organ prompt k, Dice of every organ j
             -> 8x8 matrix; gain of k vs. 'all'; change of non-target organs
  heldout    composed, but with held-out prompt wordings (language generalisation)
  null       FiLM disabled (gamma=beta=0)
  external   DDFs from another method (ANTs, uniGradICON, ...) stored as
             <external_dir>/<pair_id>_ddf.nii.gz, shape (D,H,W,3), voxel units,
             backward convention fixed(x) = moving(x + u(x))

python -m scripts.evaluate_reg --run runs_reg/text_lam08/seed0 --pairs synthetic --modes identity all composed matrix

Unconditioned baselines (train_reg_vxm.py, U-Net or TransMorph backbone): only identity / all / external apply
('all' = its single field); prompt modes are skipped.

Landmarks (real pairs): if data_longitudinal/AS_landmarks/<pairs stem>_landmarks.csv exists
(scripts/map_as_landmarks.py) or --landmarks is given, the TRE of every landmark is computed for
each mode with a single field (identity, all, null, external): per_landmark.csv, summary tre_mm.
--landmark_pairs_only evaluates only the pairs with landmarks -> reg_eval_<pairs>_ldmk.

lam-conditioned runs (train_reg.py --lam_cond): --lam sets the organ-priority dial
(default: the run's --lam); results go to reg_eval_<pairs>_lam<lam>.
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
from src.data import LongitudinalPairs, SyntheticEvalPairs  # noqa: E402
from src.io_utils import load_volume  # noqa: E402
from src.landmarks import default_landmark_csv, landmark_tre, load_landmark_pairs  # noqa: E402
from src.metrics import dice, folding_stats, hd95, nanmean  # noqa: E402
from src.organs import NUM_CLASSES, ORGAN_IDS, ORGAN_LIST  # noqa: E402
from src.prompts import PromptBank  # noqa: E402
from src.reg_models import TextRegNet, build_unconditioned, one_hot  # noqa: E402
from src.synthetic import SYNTH_PROFILES, get_synth_config  # noqa: E402


def to_t(a, device):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None].to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="registration run dir (not needed for identity/external only)")
    ap.add_argument("--pairs", default="synthetic")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--modes", nargs="+", default=["identity", "all", "composed", "matrix"])
    ap.add_argument("--external_dir", default=None)
    ap.add_argument("--external_name", default="external")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--lam", type=float, default=None, help="organ-priority weight for --lam_cond runs")
    ap.add_argument("--synth_profile", choices=sorted(SYNTH_PROFILES), default="default",
                    help="generator for --pairs synthetic; non-default profiles go to reg_eval_synthetic_<profile>")
    ap.add_argument("--landmarks", default="auto",
                    help="landmark-pairs csv (scripts/map_as_landmarks.py); 'auto' = "
                         "data_longitudinal/AS_landmarks/<pairs stem>_landmarks.csv if present; 'none' = off")
    ap.add_argument("--landmark_pairs_only", action="store_true",
                    help="evaluate only pairs with landmarks (output dir gets the suffix _ldmk)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, bank, cfg = None, None, {}
    if args.run:
        cfg = json.load(open(os.path.join(args.run, "config.json")))
        if cfg.get("model") in ("stiff", "instruct"):
            sys.exit(f"{args.run} is a {cfg['model']} run: use scripts/evaluate_reg_{cfg['model']}.py")
        if cfg.get("model") == "vxm":
            model = build_unconditioned(cfg)
            dropped = [m for m in args.modes if m not in ("identity", "all", "external")]
            if dropped:
                print(f"VoxelMorph baseline has no prompt: skipping modes {dropped}")
            args.modes = [m for m in args.modes if m in ("identity", "all", "external")]
        else:
            bank = PromptBank.load(cfg["text_bank"])
            model = TextRegNet(text_dim=bank.dim, film_levels=cfg["film_levels"], int_steps=cfg["int_steps"],
                               lam_cond=cfg.get("lam_cond", False))
        model.load_state_dict(torch.load(os.path.join(args.run, args.ckpt), map_location="cpu"))
        model.to(device).eval()
    if args.pairs == "synthetic":
        data_dir, split = args.data_dir or cfg.get("data_dir"), args.split or cfg.get("split")
        if not data_dir or not split:
            sys.exit("--pairs synthetic needs --run or --data_dir/--split")
        ds = SyntheticEvalPairs(data_dir, split, "test", cfg=get_synth_config(args.synth_profile))
        tag = "synthetic" if args.synth_profile == "default" else f"synthetic_{args.synth_profile}"
    else:
        ds = LongitudinalPairs(args.pairs)
        tag = Path(args.pairs).stem
    ldmk_csv = None
    if args.pairs != "synthetic" and args.landmarks != "none":
        ldmk_csv = default_landmark_csv(args.pairs) if args.landmarks == "auto" else args.landmarks
    ldmk = load_landmark_pairs(ldmk_csv) if ldmk_csv else {}
    if ldmk:
        print(f"landmarks: {ldmk_csv} ({len(ldmk)} pairs, {sum(len(d['ids']) for d in ldmk.values())} landmarks)")
    if args.landmark_pairs_only:
        if not ldmk:
            sys.exit("--landmark_pairs_only: no landmark csv for these pairs")
        ds.rows = [r for r in ds.rows if r["pair_id"] in ldmk]
        tag += "_ldmk"
    lam_cond = cfg.get("lam_cond", False)
    lam = torch.tensor([args.lam if args.lam is not None else cfg.get("lam", 0.8)], device=device) if lam_cond else None
    if lam_cond:
        tag += f"_lam{lam.item():g}"
    out_dir = args.out or os.path.join(args.run or args.external_dir or ".", f"reg_eval_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    n = len(ds) if args.max_pairs <= 0 else min(args.max_pairs, len(ds))

    rows, matrices, tre_rows = [], [], []

    @torch.no_grad()
    def field(mv, fx, organs=None, row_idx=None, null=False):
        if cfg.get("model") == "vxm":
            return model(mv, fx)[0]
        if null:
            ddf, _ = model(mv, fx, None, null=True)
            return ddf
        idx = row_idx if row_idx is not None else bank.canonical(organs, kind=("all" if len(organs) == len(ORGAN_IDS) else None))
        ddf, _ = model(mv, fx, torch.from_numpy(bank.emb[[idx]]).to(device), lam=lam)
        return ddf

    @torch.no_grad()
    def warp_labels(m_oh, ddf):
        return model.warp_onehot(m_oh, ddf)[0].cpu().numpy()     # (C, D, H, W) soft

    def record(pair_id, mode, pred_lab, gt_lab, spacing, ddf_np=None, gt_ddf=None):
        fs = folding_stats(ddf_np) if ddf_np is not None else {"fold_pct": 0.0, "std_logjac": 0.0}
        if ddf_np is not None and pair_id in ldmk:
            for k, t in zip(ldmk[pair_id]["ids"], landmark_tre(ddf_np, ldmk[pair_id])):
                tre_rows.append({"pair_id": pair_id, "mode": mode, "landmark": int(k), "tre_mm": float(t)})
        epe = float("nan")
        if gt_ddf is not None and ddf_np is not None:
            epe = float(np.mean(np.sqrt((((ddf_np - gt_ddf) * spacing[:, None, None, None]) ** 2).sum(0))))
        for k, name in ORGAN_LIST:
            g = gt_lab == k
            if not g.any():
                continue
            p = pred_lab == k
            rows.append({"pair_id": pair_id, "mode": mode, "organ": name, "dice": dice(p, g),
                         "hd95_mm": hd95(p, g, spacing), **fs, "epe_mm": epe})

    rng = np.random.default_rng(0)
    for i in range(n):
        s = ds[i]
        pid, spacing = s["pair_id"], np.asarray(s["spacing"], dtype=np.float64)
        gt, mlab = s["fixed_lab"], s["moving_lab"]
        print(f"[{i + 1}/{n}] {pid}", flush=True)
        if "identity" in args.modes:
            record(pid, "identity", mlab, gt, spacing, np.zeros((3,) + gt.shape, np.float32), s.get("gt_ddf"))
        if "external" in args.modes:
            u, _ = load_volume(os.path.join(args.external_dir, f"{pid}_ddf.nii.gz"))
            u = np.moveaxis(np.asarray(u, np.float32).reshape(gt.shape + (3,)), -1, 0)
            from scipy import ndimage
            grid = np.stack(np.meshgrid(*[np.arange(d) for d in gt.shape], indexing="ij"))
            pred = ndimage.map_coordinates(mlab, grid + u, order=0, mode="constant")
            record(pid, args.external_name, pred, gt, spacing, u, s.get("gt_ddf"))
        if model is None:
            continue
        mv, fx = to_t(s["moving"], device), to_t(s["fixed"], device)
        m_oh = one_hot(torch.from_numpy(mlab.astype(np.int64))[None, None].to(device), NUM_CLASSES)

        ddf_all = None
        if {"all", "matrix"} & set(args.modes):
            ddf_all = field(mv, fx, list(ORGAN_IDS))
            pred_all = warp_labels(m_oh, ddf_all).argmax(0)
            if "all" in args.modes:
                record(pid, "all", pred_all, gt, spacing, ddf_all[0].cpu().numpy(), s.get("gt_ddf"))
        if "null" in args.modes:
            d = field(mv, fx, null=True)
            record(pid, "null", warp_labels(m_oh, d).argmax(0), gt, spacing, d[0].cpu().numpy(), s.get("gt_ddf"))

        for mode in ("composed", "heldout"):
            if mode not in args.modes:
                continue
            soft = np.zeros((len(ORGAN_IDS),) + gt.shape, np.float32)
            for j, k in enumerate(ORGAN_IDS):
                ridx = bank.sample_for_organ(k, rng, heldout=True) if mode == "heldout" else None
                d = field(mv, fx, [k], row_idx=ridx)
                soft[j] = warp_labels(m_oh, d)[k]
            fused = np.where(soft.max(0) > 0.5, soft.argmax(0) + 1, 0)
            record(pid, mode, fused, gt, spacing)

        if "matrix" in args.modes:
            all_d = {k: dice(pred_all == k, gt == k) for k in ORGAN_IDS}
            M = np.full((len(ORGAN_IDS), len(ORGAN_IDS)), np.nan)
            for a, k in enumerate(ORGAN_IDS):
                pred_k = warp_labels(m_oh, field(mv, fx, [k])).argmax(0)
                for b, j in enumerate(ORGAN_IDS):
                    if (gt == j).any():
                        M[a, b] = dice(pred_k == j, gt == j)
            matrices.append((M, np.array([all_d[k] for k in ORGAN_IDS])))

    # ---------------- save
    with open(os.path.join(out_dir, "per_pair.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if tre_rows:
        with open(os.path.join(out_dir, "per_landmark.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tre_rows[0].keys()))
            w.writeheader()
            w.writerows(tre_rows)
    summary = {}
    for mode in sorted({r["mode"] for r in rows}):
        rr = [r for r in rows if r["mode"] == mode]
        tr = [r["tre_mm"] for r in tre_rows if r["mode"] == mode]
        summary[mode] = {
            "dice": nanmean([r["dice"] for r in rr]),
            "hd95_mm": nanmean([r["hd95_mm"] for r in rr]),
            "fold_pct": nanmean([r["fold_pct"] for r in rr]),
            "std_logjac": nanmean([r["std_logjac"] for r in rr]),
            "epe_mm": nanmean([r["epe_mm"] for r in rr]),
            "tre_mm": nanmean(tr) if tr else float("nan"),
            "tre_median_mm": float(np.median(tr)) if tr else float("nan"),
            "n_landmarks": len(tr),
            "per_organ_dice": {nm: nanmean([r["dice"] for r in rr if r["organ"] == nm]) for _, nm in ORGAN_LIST},
        }
    if matrices:
        M = np.nanmean(np.stack([m for m, _ in matrices]), 0)
        A = np.nanmean(np.stack([a for _, a in matrices]), 0)
        gain = np.diag(M) - A
        nontarget = [nanmean([M[a, b] - A[b] for b in range(len(ORGAN_IDS)) if b != a]) for a in range(len(ORGAN_IDS))]
        summary["selectivity"] = {
            "matrix": M.tolist(), "all_prompt_dice": A.tolist(),
            "target_gain_vs_all": dict(zip([n for _, n in ORGAN_LIST], gain.tolist())),
            "nontarget_change_vs_all": dict(zip([n for _, n in ORGAN_LIST], nontarget)),
            "mean_target_gain": nanmean(gain), "mean_nontarget_change": nanmean(nontarget),
        }
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(f"\n{'mode':<12}{'Dice':>8}{'HD95':>8}{'fold%':>8}{'EPE':>8}{'TRE':>8}{'TREmed':>8}")
    for mode, v in summary.items():
        if mode == "selectivity":
            continue
        print(f"{mode:<12}{v['dice']:>8.4f}{v['hd95_mm']:>8.2f}{v['fold_pct']:>8.3f}{v['epe_mm']:>8.2f}"
              f"{v['tre_mm']:>8.2f}{v['tre_median_mm']:>8.2f}")
    if "selectivity" in summary:
        s = summary["selectivity"]
        print(f"selectivity: mean target gain vs 'all' = {s['mean_target_gain']:+.4f}, "
              f"mean non-target change = {s['mean_nontarget_change']:+.4f}")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
