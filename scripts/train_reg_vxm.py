"""Train an unconditioned registration baseline: VoxelMorph-style U-Net (src/reg_models.py:VoxelMorphNet)
or TransMorph-style Swin transformer (TransMorphNet, src/transmorph.py), chosen with --backbone.

No prompt, no language, no stiffness or other prior: the network sees only (moving, fixed).
Same data (synthetic follow-ups + inter-subject pairs, src/data.py:RegTrainDataset), backbone
and loss terms as the conditioned models, with all organs weighted equally:

  L = seg_weight * mean_k (1 - Dice_k) + alpha * LNCC + beta * bending + gamma * EPE (synthetic pairs)

  default (seg_weight 1, gamma 0.1)   same supervision as text_lam08 / stiff, minus the conditioning
  --seg_weight 0 --gamma 0            unsupervised VoxelMorph (image similarity + smoothness only)

python -m scripts.train_reg_vxm --out runs_reg/vxm/seed0 --seed 0 --amp
python -m scripts.train_reg_vxm --backbone transmorph --out runs_reg/tm/seed0 --seed 0 --amp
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
from src.reg_losses import RegLoss  # noqa: E402
from src.reg_models import BACKBONES, build_unconditioned, one_hot  # noqa: E402
from src.seed import seed_everything, worker_init_fn  # noqa: E402
from src.synthetic import SYNTH_PROFILES, get_synth_config  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data_dir", default="./data_preprocessed")
    ap.add_argument("--split", default="./splits/split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", choices=BACKBONES, default="unet",
                    help="unet: VoxelMorph-style U-Net (same as the conditioned models); "
                         "transmorph: Swin transformer encoder + conv decoder (TransMorph-style)")
    ap.add_argument("--tm_embed_dim", type=int, default=48, help="TransMorph: Swin embedding width (96 = full size)")
    ap.add_argument("--tm_window", type=int, default=5, help="TransMorph: Swin window size per axis")
    ap.add_argument("--tm_checkpoint", action="store_true",
                    help="TransMorph: gradient checkpointing in the Swin blocks (less GPU memory, slower)")
    ap.add_argument("--seg_weight", type=float, default=1.0, help="organ Dice weight (0 = unsupervised)")
    ap.add_argument("--alpha", type=float, default=1.0, help="LNCC weight")
    ap.add_argument("--beta", type=float, default=1.0, help="bending-energy weight")
    ap.add_argument("--gamma", type=float, default=0.1, help="EPE weight (synthetic pairs only)")
    ap.add_argument("--p_synthetic", type=float, default=0.5)
    ap.add_argument("--synth_profile", choices=sorted(SYNTH_PROFILES), default="default",
                    help="synthetic follow-up generator (src/synthetic.py)")
    ap.add_argument("--int_steps", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=10.0, help="gradient-norm clip (0 = off)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--val_cases", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--max_iters_per_epoch", type=int, default=0)
    return ap.parse_args()


@torch.no_grad()
def validate(model, ds, device, n):
    """Mean organ Dice on synthetic validation pairs."""
    model.eval()
    scores = []
    for i in range(min(n, len(ds))):
        s = ds[i]
        mv = torch.from_numpy(s["moving"])[None, None].to(device)
        fx = torch.from_numpy(s["fixed"])[None, None].to(device)
        ddf, _ = model(mv, fx)
        oh = one_hot(torch.from_numpy(s["moving_lab"].astype(np.int64))[None, None].to(device), NUM_CLASSES)
        pred = model.warp_onehot(oh, ddf.float()).argmax(1)[0].cpu().numpy()
        scores.append(nanmean([dice(pred == k, s["fixed_lab"] == k) for k in ORGAN_IDS]))
    model.train()
    return nanmean(scores)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(vars(args), model="vxm"), open(os.path.join(args.out, "config.json"), "w"), indent=2)
    gen = seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scfg = get_synth_config(args.synth_profile)
    train_ds = RegTrainDataset(args.data_dir, args.split, "train", p_synthetic=args.p_synthetic, seed=args.seed,
                               cfg=scfg)
    val_ds = SyntheticEvalPairs(args.data_dir, args.split, "valid", seed=999, cfg=scfg)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=gen, worker_init_fn=worker_init_fn, drop_last=True,
                        pin_memory=device.type == "cuda")

    cfg = dict(vars(args), model="vxm")
    model = build_unconditioned(cfg).to(device)
    print(f"backbone {args.backbone}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # lam=0 with an empty prompt mask = equal weights over the organs present in both scans
    loss_fn = RegLoss(lam=0.0, alpha=args.alpha, beta=args.beta, gamma=args.gamma,
                      seg_weight=args.seg_weight).to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    keys = ["loss", "seg", "sim", "bend", "epe"]
    log = os.path.join(args.out, "log.csv")
    with open(log, "w", newline="") as f:
        csv.writer(f).writerow(["epoch"] + keys + ["val_dice", "minutes"])
    best, t0 = -1.0, time.time()
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        agg = {k: [] for k in keys}
        n_skip = 0
        for it, b in enumerate(loader):
            mv, fx = b["moving"].to(device), b["fixed"].to(device)
            m_oh = one_hot(b["moving_lab"].to(device), NUM_CLASSES)
            f_oh = one_hot(b["fixed_lab"].to(device), NUM_CLASSES)
            no_prompt = f_oh.new_zeros((f_oh.shape[0], f_oh.shape[1] - 1))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                ddf, warped = model(mv, fx)
            ddf, warped = ddf.float(), warped.float()
            w_oh = model.warp_onehot(m_oh, ddf)
            loss, parts = loss_fn(w_oh[:, 1:], f_oh[:, 1:], m_oh[:, 1:], no_prompt, warped, fx, ddf,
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
        val = ""
        msg = f"epoch {epoch + 1}/{args.epochs} " + " ".join(f"{k}={v:.4f}" for k, v in means.items())
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            v = validate(model, val_ds, device, args.val_cases)
            val = f"{v:.5f}"
            msg += f" | val Dice {v:.4f}"
            if np.isfinite(v) and v > best:
                best = v
                torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
                msg += " (best)"
        if n_skip:
            msg += f" | skipped {n_skip} non-finite steps"
        torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))
        with open(log, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1] + [f"{means[k]:.5f}" for k in keys]
                                   + [val, f"{(time.time() - t0) / 60:.1f}"])
        print(msg, flush=True)
    print(f"Done. best val Dice = {best:.4f}")


if __name__ == "__main__":
    main()
