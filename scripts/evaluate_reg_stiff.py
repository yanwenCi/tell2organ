"""Evaluate a stiffness-conditioned registration run (scripts/train_reg_stiff.py).

For every pair and every stiffness setting, one field is predicted and all organs are
propagated with it. Reported per setting:
  organ metrics   Dice, HD95 per organ (does stiffening the prostate cost bladder/rectum Dice?)
  field metrics   fold %, EPE (synthetic pairs only)
  region metrics  per stiffness region, on the fixed-space mask:
                  rigid_rms_mm (distance from the best rigid map; 0 = rigid), affine_rms_mm
                  (distance from the best affine map: the constraint of --rig_mode affine runs),
                  logjac_sd, vol_change_pct            (src/metrics.py:rigidity_stats)
Rows 'identity' (no deformation) and, for synthetic pairs, 'gt' (ground-truth DDF: how
rigid the simulated motion really is) are added as references.

Settings: preset names from src/stiffness.py:PRESETS or specs like "prostate=1,bone=0.5".
--sweep_region prostate --sweep_values 0 0.25 0.5 0.75 1 adds "prostate=<v>" settings
(the dial curve: stiffness vs. Dice vs. rigidity).

python -m scripts.evaluate_reg_stiff --run runs_reg/stiff/seed0 --pairs synthetic
python -m scripts.evaluate_reg_stiff --run runs_reg/stiff/seed0 --pairs synthetic --synth_profile as
python -m scripts.evaluate_reg_stiff --run runs_reg/stiff/seed0 --pairs path/to/pairs.csv --no_hd95
Outputs: <run>/reg_stiff_eval_<pairs>/{per_organ.csv, per_region.csv, summary.json}

Landmarks (real pairs): if data_longitudinal/AS_landmarks/<pairs stem>_landmarks.csv exists
(scripts/map_as_landmarks.py) or --landmarks is given, the TRE of every landmark is computed for
every setting (per_landmark.csv; summary tre_mm / tre_median_mm). --landmark_pairs_only
evaluates only the pairs that have landmarks (fast) and writes to reg_stiff_eval_<pairs>_ldmk.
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
from src.landmarks import default_landmark_csv, landmark_tre, load_landmark_pairs  # noqa: E402
from src.metrics import dice, hd95, jacobian_determinant, nanmean, rigidity_stats  # noqa: E402
from src.organs import NUM_CLASSES, ORGAN_IDS, ORGAN_LIST  # noqa: E402
from src.reg_models import StiffRegNet, one_hot  # noqa: E402
from src.stiffness import NUM_REGIONS, REGION_NAMES, parse_stiffness, region_mask_np  # noqa: E402
from src.synthetic import SYNTH_PROFILES, get_synth_config  # noqa: E402

DEFAULT_SETTINGS = ["free", "prostate_rigid", "prostate_sv_rigid", "prostate_bone_rigid",
                    "bladder_rectum_rigid", "all_rigid"]
REGION_KEYS = ["rigid_rms_mm", "affine_rms_mm", "logjac_sd", "vol_change_pct"]


def to_t(a, device):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None].to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pairs", default="synthetic")
    ap.add_argument("--synth_profile", choices=sorted(SYNTH_PROFILES), default="default",
                    help="generator for --pairs synthetic; results go to reg_stiff_eval_synthetic "
                         "('default') or reg_stiff_eval_synthetic_<profile>")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--settings", nargs="+", default=DEFAULT_SETTINGS)
    ap.add_argument("--sweep_region", default="prostate")
    ap.add_argument("--sweep_values", nargs="*", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--no_hd95", action="store_true", help="skip HD95 (the slowest metric)")
    ap.add_argument("--landmarks", default="auto",
                    help="landmark-pairs csv (scripts/map_as_landmarks.py); 'auto' = "
                         "data_longitudinal/AS_landmarks/<pairs stem>_landmarks.csv if present; 'none' = off")
    ap.add_argument("--landmark_pairs_only", action="store_true",
                    help="evaluate only pairs with landmarks (output dir gets the suffix _ldmk)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    settings = list(dict.fromkeys(args.settings + [f"{args.sweep_region}={v:g}" for v in args.sweep_values]))
    stiff = {name: parse_stiffness(name) for name in settings}     # validates every spec up front

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(os.path.join(args.run, "config.json")))
    if cfg.get("model") != "stiff":
        sys.exit(f"{args.run} is not a stiffness-conditioned run (use evaluate_reg.py)")
    if cfg.get("regions", REGION_NAMES) != REGION_NAMES:
        sys.exit(f"run was trained with regions {cfg['regions']}, code has {REGION_NAMES}")
    model = StiffRegNet(num_regions=NUM_REGIONS, film_levels=cfg["film_levels"], int_steps=cfg["int_steps"],
                        spatial=cfg.get("spatial", False))
    model.load_state_dict(torch.load(os.path.join(args.run, args.ckpt), map_location="cpu"))
    model.to(device).eval()

    if args.pairs == "synthetic":
        ds = SyntheticEvalPairs(args.data_dir or cfg["data_dir"], args.split or cfg["split"], "test",
                                cfg=get_synth_config(args.synth_profile))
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
    out_dir = args.out or os.path.join(args.run, f"reg_stiff_eval_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    n = len(ds) if args.max_pairs <= 0 else min(args.max_pairs, len(ds))

    organ_rows, region_rows, field_rows, tre_rows = [], [], [], []

    def record(pid, setting, pred_lab, gt, mlab_ok, spacing, u, gt_ddf):
        det = jacobian_determinant(u)
        epe = float("nan")
        if gt_ddf is not None:
            epe = float(np.mean(np.sqrt((((u - gt_ddf) * spacing[:, None, None, None]) ** 2).sum(0))))
        field_rows.append({"pair_id": pid, "setting": setting, "fold_pct": float(100.0 * np.mean(det <= 0)),
                           "epe_mm": epe})
        if pid in ldmk:
            for k, t in zip(ldmk[pid]["ids"], landmark_tre(u, ldmk[pid])):
                tre_rows.append({"pair_id": pid, "setting": setting, "landmark": int(k), "tre_mm": float(t)})
        if pred_lab is not None:
            for k, name in ORGAN_LIST:
                g = gt == k
                if not g.any():
                    continue
                p = pred_lab == k
                organ_rows.append({"pair_id": pid, "setting": setting, "organ": name, "dice": dice(p, g),
                                   "hd95_mm": float("nan") if args.no_hd95 else hd95(p, g, spacing)})
        for r in REGION_NAMES:
            m = region_mask_np(gt, r)
            if not m.any() or not mlab_ok[r]:
                continue
            region_rows.append({"pair_id": pid, "setting": setting, "region": r,
                                **rigidity_stats(u, m, spacing, det=det)})

    with torch.no_grad():
        for i in range(n):
            s = ds[i]
            pid, spacing = s["pair_id"], np.asarray(s["spacing"], np.float64)
            gt, mlab = s["fixed_lab"], s["moving_lab"]
            mlab_ok = {r: bool(region_mask_np(mlab, r).any()) for r in REGION_NAMES}   # organ in both scans
            print(f"[{i + 1}/{n}] {pid}", flush=True)
            zero = np.zeros((3,) + gt.shape, np.float32)
            record(pid, "identity", mlab, gt, mlab_ok, spacing, zero, s.get("gt_ddf"))
            if s.get("gt_ddf") is not None:
                record(pid, "gt", None, gt, mlab_ok, spacing, s["gt_ddf"], s["gt_ddf"])
            mv, fx = to_t(s["moving"], device), to_t(s["fixed"], device)
            m_oh = one_hot(torch.from_numpy(mlab.astype(np.int64))[None, None].to(device), NUM_CLASSES)
            for name in settings:
                ddf, _ = model(mv, fx, torch.from_numpy(stiff[name])[None].to(device), m_oh[:, 1:])
                ddf = ddf.float()
                pred = model.warp_onehot(m_oh, ddf).argmax(1)[0].cpu().numpy()
                record(pid, name, pred, gt, mlab_ok, spacing, ddf[0].cpu().numpy(), s.get("gt_ddf"))

    def dump(rows, fname):
        if rows:
            with open(os.path.join(out_dir, fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    dump(organ_rows, "per_organ.csv")
    dump(region_rows, "per_region.csv")
    dump(field_rows, "per_field.csv")
    dump(tre_rows, "per_landmark.csv")

    summary = {}
    for setting in ["identity", "gt"] + settings:
        fr = [r for r in field_rows if r["setting"] == setting]
        if not fr:
            continue
        orr = [r for r in organ_rows if r["setting"] == setting]
        rr = [r for r in region_rows if r["setting"] == setting]
        tr = [r["tre_mm"] for r in tre_rows if r["setting"] == setting]
        summary[setting] = {
            "stiffness": dict(zip(REGION_NAMES, stiff[setting].tolist())) if setting in stiff else None,
            "dice": nanmean([r["dice"] for r in orr]),
            "hd95_mm": nanmean([r["hd95_mm"] for r in orr]),
            "fold_pct": nanmean([r["fold_pct"] for r in fr]),
            "epe_mm": nanmean([r["epe_mm"] for r in fr]),
            "tre_mm": nanmean(tr) if tr else float("nan"),
            "tre_median_mm": float(np.median(tr)) if tr else float("nan"),
            "n_landmarks": len(tr),
            "per_organ_dice": {nm: nanmean([r["dice"] for r in orr if r["organ"] == nm]) for _, nm in ORGAN_LIST},
            "per_organ_hd95_mm": {nm: nanmean([r["hd95_mm"] for r in orr if r["organ"] == nm]) for _, nm in ORGAN_LIST},
            "per_region": {rg: {k: nanmean([r[k] for r in rr if r["region"] == rg]) for k in REGION_KEYS}
                           for rg in REGION_NAMES},
        }
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)

    # judge stiffness by the distance the run was trained to keep small (v1/v2 runs: rigid)
    mode = cfg.get("rig_mode", "rigid")
    rk, rh = ("affine_rms_mm", "affRMS") if mode == "affine" else ("rigid_rms_mm", "rigRMS")
    print(f"\n{'setting':<24}{'Dice':>7}{'PZ':>7}{'TZ':>7}{'Bla':>7}{'Rec':>7}"
          f"{'P ' + rh:>9}{'B ' + rh:>9}{'R ' + rh:>9}{'fold%':>7}{'EPE':>6}{'TRE':>7}{'TREmed':>7}")
    for setting, v in summary.items():
        pr = v["per_region"]
        po = v["per_organ_dice"]
        print(f"{setting:<24}{v['dice']:>7.3f}{po['Peripheral Zone']:>7.3f}{po['Transition Zone']:>7.3f}"
              f"{po['Bladder']:>7.3f}{po['Rectum']:>7.3f}{pr['prostate'][rk]:>9.3f}"
              f"{pr['bladder'][rk]:>9.3f}{pr['rectum'][rk]:>9.3f}"
              f"{v['fold_pct']:>7.3f}{v['epe_mm']:>6.2f}{v['tre_mm']:>7.2f}{v['tre_median_mm']:>7.2f}")
    print(f"({rh}: RMS distance in mm of the field from the best {mode} map inside the region; 0 = {mode})")
    if tre_rows:
        print(f"(TRE: landmark error in mm, mean / median over {summary['identity']['n_landmarks']} landmarks)")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
