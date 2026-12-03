"""Train the stiffness-conditioned registration network (per-organ control of stiffness).

The conditioning input is a stiffness vector s in [0, 1]^R over the regions of
src/stiffness.py (prostate, seminal_vesicles, bladder, rectum, bone, obturator, nvb).
s is sampled per pair, fed to the network (StiffRegNet, FiLM) and weights a region-wise
rigidity penalty rho(s_r) * dist_to_rigid_r^2 (src/reg_losses.py:StiffRegLoss; with
--rig_mode affine, the default, the distance to the best AFFINE map), so ONE
model produces, at test time, a near-rigid prostate with freely deforming bladder/rectum,
a fully deformable field, a bone-rigid field, ... All organs get the same Dice weight:
stiffness decides HOW each organ may move, not WHICH organ to prioritise.

Same data as train_reg.py (synthetic follow-ups + inter-subject pairs, no longitudinal data).

python -m scripts.train_reg_stiff --out runs_reg/stiff/seed0 --seed 0 --amp

Key options:
  --rho_max, --rho_decades   penalty weight at s=1 and the shape of rho(s) (see stiffness_to_weight)
  --p_all_free, --p_region_free, --p_region_rigid   stiffness sampling (see sample_stiffness)
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import RegTrainDataset, SyntheticEvalPairs  # noqa: E402
from src.metrics import dice, nanmean  # noqa: E402
from src.organs import NUM_CLASSES, ORGAN_IDS  # noqa: E402
from src.reg_losses import StiffRegLoss  # noqa: E402
from src.reg_models import StiffRegNet, one_hot  # noqa: E402
from src.seed import seed_everything, worker_init_fn  # noqa: E402
from src.synthetic import SYNTH_PROFILES, get_synth_config  # noqa: E402
from src.stiffness import (NUM_REGIONS, REGION_NAMES, parse_stiffness, region_masks, rho_schedule,  # noqa: E402
                           sample_stiffness)

# validation settings: (name, stiffness spec). Model selection uses the mean Dice over them.
VAL_SETTINGS = [("free", "free"), ("prigid", "prostate_rigid")]


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data_dir", default="./data_preprocessed")
    ap.add_argument("--split", default="./splits/split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--film_levels", default="dec3,dec2,dec1,bottom")
    ap.add_argument("--alpha", type=float, default=1.0, help="LNCC weight")
    ap.add_argument("--beta", type=float, default=1.0, help="global bending-energy weight (base smoothness)")
    ap.add_argument("--gamma", type=float, default=0.1, help="EPE weight (synthetic pairs only)")
    ap.add_argument("--rho_max", type=float, default=1.0,
                    help="rigidity weight at stiffness 1 (per mm^2 with --rig_norm abs; dimensionless with rel)")
    ap.add_argument("--rho_decades", type=float, default=3.0, help="0 = linear rho(s); >0 = log-like")
    ap.add_argument("--rig_norm", choices=["abs", "rel"], default="rel",
                    help="abs: penalty in mm^2 (original, collapses to the zero field); "
                         "rel: non-rigid fraction of the region's displacement variance (scale-invariant)")
    ap.add_argument("--rig_eps", type=float, default=0.1, help="eps (mm^2) in the rel penalty denominator")
    ap.add_argument("--rig_mode", choices=["affine", "rigid"], default="affine",
                    help="what a stiff region must stay close to: the best affine map (translation, rotation, "
                         "scaling, shear free) or the best rigid map (v1/v2 runs)")
    ap.add_argument("--rig_den", choices=["detached", "live"], default="detached",
                    help="rel penalty denominator var_u: 'detached' (no gradient, so the net cannot lower the "
                         "penalty by adding extra rotation/scaling) or 'live' (v2 runs)")
    ap.add_argument("--no_spatial", action="store_true",
                    help="do not feed the stiffness map as an input channel (FiLM only, original model)")
    ap.add_argument("--init", default="",
                    help="initialise the U-Net from this checkpoint (e.g. runs_reg/text_lam08/seed0/best.pt)")
    ap.add_argument("--rho_warmup", type=int, default=30, help="epochs with no rigidity penalty (plain registration)")
    ap.add_argument("--rho_ramp", type=int, default=20, help="epochs to ramp the rigidity penalty from 0 to full")
    ap.add_argument("--clip", type=float, default=10.0, help="gradient-norm clip (0 = off)")
    ap.add_argument("--ridge", type=float, default=1e-2, help="ridge (mm^2) in the per-region affine fit")
    ap.add_argument("--min_vox", type=int, default=50, help="regions smaller than this are not penalised")
    ap.add_argument("--p_all_free", type=float, default=0.2)
    ap.add_argument("--p_region_free", type=float, default=0.5)
    ap.add_argument("--p_region_rigid", type=float, default=0.15)
    ap.add_argument("--p_synthetic", type=float, default=0.5)
    ap.add_argument("--synth_profile", choices=sorted(SYNTH_PROFILES), default="default",
                    help="synthetic follow-up generator (src/synthetic.py): 'default' (all runs so far) or "
                         "'as' (closer to the real AS pairs: prostate-centred pre-alignment, organ shape changes)")
    ap.add_argument("--int_steps", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--val_cases", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--max_iters_per_epoch", type=int, default=0)
    return ap.parse_args()


@torch.no_grad()
def validate(model, ds, device, n, rigidity):
    """Per setting: mean organ Dice and the prostate's RMS distance (mm) from the best rigid or
    affine map (whichever --rig_mode the loss uses)."""
    model.eval()
    pi = REGION_NAMES.index("prostate")
    res = {}
    for name, spec in VAL_SETTINGS:
        s = torch.from_numpy(parse_stiffness(spec))[None].to(device)
        dices, rms = [], []
        for i in range(min(n, len(ds))):
            c = ds[i]
            mv = torch.from_numpy(c["moving"])[None, None].to(device)
            fx = torch.from_numpy(c["fixed"])[None, None].to(device)
            oh = one_hot(torch.from_numpy(c["moving_lab"].astype(np.int64))[None, None].to(device), NUM_CLASSES)
            ddf, _ = model(mv, fx, s, oh[:, 1:])
            ddf = ddf.float()
            pred = model.warp_onehot(oh, ddf).argmax(1)[0].cpu().numpy()
            dices.append(nanmean([dice(pred == k, c["fixed_lab"] == k) for k in ORGAN_IDS]))
            f_oh = one_hot(torch.from_numpy(c["fixed_lab"].astype(np.int64))[None, None].to(device), NUM_CLASSES)
            sp = torch.as_tensor(np.asarray(c["spacing"], np.float32))[None].to(device)
            pen, valid = rigidity(ddf, region_masks(f_oh[:, 1:]), sp)
            if valid[0, pi]:
                rms.append(float(pen[0, pi].sqrt()))
        res[name] = (nanmean(dices), nanmean(rms))
    model.train()
    return res


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(vars(args), model="stiff", regions=REGION_NAMES, spatial=not args.no_spatial)
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    gen = seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scfg = get_synth_config(args.synth_profile)
    train_ds = RegTrainDataset(args.data_dir, args.split, "train", p_synthetic=args.p_synthetic, seed=args.seed,
                               cfg=scfg)
    val_ds = SyntheticEvalPairs(args.data_dir, args.split, "valid", seed=999, cfg=scfg)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=gen, worker_init_fn=worker_init_fn, drop_last=True,
                        pin_memory=device.type == "cuda")

    model = StiffRegNet(num_regions=NUM_REGIONS, film_levels=args.film_levels, int_steps=args.int_steps,
                        spatial=not args.no_spatial)
    if args.init:
        print(f"init U-Net from {args.init}: {model.load_backbone(args.init)} tensors copied")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = StiffRegLoss(alpha=args.alpha, beta=args.beta, gamma=args.gamma, rho_max=args.rho_max,
                           rho_decades=args.rho_decades, ridge=args.ridge, min_vox=args.min_vox,
                           norm=args.rig_norm, eps=args.rig_eps, mode=args.rig_mode,
                           detach_den=args.rig_den == "detached").to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    keys = ["loss", "seg", "sim", "bend", "epe", "rigid", "rig_rms_mm", "rig_rel"]
    val_cols = [f"val_{m}_{n}" for n, _ in VAL_SETTINGS for m in ("dice", "prost_rms")]
    log = os.path.join(args.out, "log.csv")
    with open(log, "w", newline="") as f:
        csv.writer(f).writerow(["epoch"] + keys + val_cols + ["minutes"])
    best, t0 = -1.0, time.time()
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        loss_fn.rho_scale = rho_schedule(epoch, args.rho_warmup, args.rho_ramp)
        n_skip = 0
        model.train()
        agg = {k: [] for k in keys}
        for it, b in enumerate(loader):
            B = b["moving"].shape[0]
            stiff = torch.from_numpy(sample_stiffness(rng, B, args.p_all_free, args.p_region_free,
                                                      args.p_region_rigid)).to(device)
            mv, fx = b["moving"].to(device), b["fixed"].to(device)
            m_oh = one_hot(b["moving_lab"].to(device), NUM_CLASSES)
            f_oh = one_hot(b["fixed_lab"].to(device), NUM_CLASSES)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                ddf, warped = model(mv, fx, stiff, m_oh[:, 1:])
            ddf, warped = ddf.float(), warped.float()
            w_oh = model.warp_onehot(m_oh, ddf)
            loss, parts = loss_fn(w_oh[:, 1:], f_oh[:, 1:], m_oh[:, 1:], warped, fx, ddf, stiff,
                                  b["ddf"].to(device), b["has_ddf"].to(device), b["spacing"].to(device))
            if not torch.isfinite(loss):          # never step on a NaN/inf loss
                n_skip += 1
                continue
            scaler.scale(loss).backward()
            if args.clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            agg["loss"].append(loss.item())
            for k, v in parts.items():
                agg[k].append(v)
            if args.max_iters_per_epoch and it + 1 >= args.max_iters_per_epoch:
                break
        means = {k: float(np.mean(v)) if v else float("nan") for k, v in agg.items()}
        vals = [""] * len(val_cols)
        msg = f"epoch {epoch + 1}/{args.epochs} " + " ".join(f"{k}={v:.4f}" for k, v in means.items())
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            res = validate(model, val_ds, device, args.val_cases, loss_fn.rigidity)
            vals = [f"{res[n][i]:.5f}" for n, _ in VAL_SETTINGS for i in (0, 1)]
            score = nanmean([res[n][0] for n, _ in VAL_SETTINGS])
            msg += " | val " + " ".join(f"{n}: Dice {d:.4f} prostate-rigid-RMS {r:.3f}mm" for n, (d, r) in res.items())
            full = loss_fn.rho_scale >= 1.0 or epoch + 1 == args.epochs
            if full and np.isfinite(score) and score > best:
                best = score
                torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
                msg += " (best)"
        msg += f" | rho_scale={loss_fn.rho_scale:.2f}" + (f" skipped {n_skip} non-finite steps" if n_skip else "")
        torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))
        with open(log, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1] + [f"{means[k]:.5f}" for k in keys] + vals
                                   + [f"{(time.time() - t0) / 60:.1f}"])
        print(msg, flush=True)
    print(f"Done. best val Dice (mean over {[n for n, _ in VAL_SETTINGS]}) = {best:.4f}")


if __name__ == "__main__":
    main()
