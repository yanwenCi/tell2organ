"""Unified trainer for the conditioning study (replaces scripts/main.py and
scripts/train_prompt.py).

Examples
--------
# 1) multiclass baseline from scratch (3 seeds)
python -m scripts.train_seg --model mc --epochs 100 --lr 1e-3 --seed 0 --out runs/mc/seed0

# 2) multi-label control, fine-tuned from the MC checkpoint of the same seed
python -m scripts.train_seg --model ml --init_from runs/mc/seed0/best.pt --epochs 50 \
    --backbone_lr 1e-5 --head_lr 1e-4 --seed 0 --out runs/ml_all/seed0

# 3) conditioned, FiLM at the head only, one sampled organ per step (original method)
python -m scripts.train_seg --model cond --film_levels head --supervision single \
    --init_from runs/mc/seed0/best.pt --epochs 50 --seed 0 --out runs/film_head_single/seed0

# 4) conditioned, decoder-level FiLM, all organs supervised every step
python -m scripts.train_seg --model cond --film_levels dec --supervision all \
    --init_from runs/mc/seed0/best.pt --epochs 50 --seed 0 --out runs/film_dec_all/seed0

# 5) prompt-randomised training control (prompt independent of the target)
python -m scripts.train_seg --model cond --film_levels dec --supervision single \
    --prompt_control random --init_from runs/mc/seed0/best.pt --seed 0 --out runs/ctrl_random/seed0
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
from monai.losses import DiceCELoss  # noqa: E402

from src.data import SegDataset, get_train_augmentation  # noqa: E402
from src.metrics import dice, nanmean  # noqa: E402
from src.organs import ORGAN_IDS, ORGAN_LIST  # noqa: E402
from src.prompts import PromptBank  # noqa: E402
from src.seed import seed_everything, worker_init_fn  # noqa: E402
from src.seg_infer import predict_probs  # noqa: E402
from src.seg_models import build_seg_model, load_compatible  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data_dir", default="./data_preprocessed")
    ap.add_argument("--split", default="./splits/split.json")
    ap.add_argument("--out", required=True, help="run directory, e.g. runs/film_dec_all/seed0")
    ap.add_argument("--model", choices=["mc", "ml", "cond"], required=True)
    ap.add_argument("--film_levels", default="head", help="head | dec | encdec | comma list (cond only)")
    ap.add_argument("--prompt_mode", choices=["id", "text"], default="id")
    ap.add_argument("--text_bank", default=None, help="npz from scripts/build_text_bank.py --task seg")
    ap.add_argument("--supervision", choices=["single", "all", "k"], default="single",
                    help="cond only: one organ per step, all 8, or k random organs")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--prompt_control", choices=["none", "random"], default="none",
                    help="'random' = prompt-randomised training control")
    ap.add_argument("--init_from", default=None, help="checkpoint to initialise the backbone (e.g. MC best.pt)")
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3, help="LR when training from scratch")
    ap.add_argument("--backbone_lr", type=float, default=1e-5, help="LR for loaded params (with --init_from)")
    ap.add_argument("--head_lr", type=float, default=1e-4, help="LR for new params (with --init_from)")
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--max_val_cases", type=int, default=0)
    ap.add_argument("--max_iters_per_epoch", type=int, default=0, help="0 = full epoch (debug only)")
    return ap.parse_args()


def make_optimizer(model, args, loaded_names):
    if args.init_from is None:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=args.lr)
    loaded, new = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        bn = n[len("backbone."):] if n.startswith("backbone.") else None
        (loaded if bn is not None and bn in loaded_names else new).append(p)
    print(f"Param groups: loaded={sum(p.numel() for p in loaded):,} @ {args.backbone_lr}, "
          f"new={sum(p.numel() for p in new):,} @ {args.head_lr}")
    groups = [{"params": new, "lr": args.head_lr}]
    if loaded:
        groups.append({"params": loaded, "lr": args.backbone_lr})
    return torch.optim.Adam(groups)


def sample_prompts(organs, model, bank, rng):
    """Prompt tensor for training: ids or a randomly chosen *training* sentence per organ."""
    if model.prompt_encoder.mode == "id":
        return torch.tensor(organs, dtype=torch.long)
    idx = [bank.sample_for_organ(k, rng, heldout=False) for k in organs]
    return torch.from_numpy(bank.emb[idx])


def train_step(model, batch, loss_fn, args, device, gen, rng, bank):
    x = batch["image"].float().to(device, non_blocking=True)
    y = batch["label"].long().to(device, non_blocking=True)        # (B,1,D,H,W)
    if model.kind == "mc":
        return loss_fn(model(x), y)
    if model.kind == "ml":
        target = torch.cat([(y == k).float() for k in ORGAN_IDS], dim=1)
        return loss_fn(model(x), target)
    # conditioned
    if args.supervision == "single":
        organs = [ORGAN_IDS[int(torch.randint(len(ORGAN_IDS), (1,), generator=gen))]]
    elif args.supervision == "all":
        organs = list(ORGAN_IDS)
    else:
        perm = torch.randperm(len(ORGAN_IDS), generator=gen)[: args.k]
        organs = [ORGAN_IDS[int(i)] for i in perm]
    fed = organs
    if args.prompt_control == "random":   # prompt carries no information about the target
        fed = [ORGAN_IDS[int(torch.randint(len(ORGAN_IDS), (1,), generator=gen))] for _ in organs]
    prompts = sample_prompts(fed, model, bank, rng).to(device)
    logits = model.forward_multi(x, prompts)                        # (B,K,...)
    target = torch.cat([(y == k).float() for k in organs], dim=1)    # (B,K,...)
    return loss_fn(logits, target)


@torch.no_grad()
def validate(model, ds, device, bank, max_cases=0):
    model.eval()
    per_organ = {k: [] for k in ORGAN_IDS}
    n = len(ds) if max_cases <= 0 else min(max_cases, len(ds))
    for i in range(n):
        s = ds[i]
        x = s["image"][None].float().to(device)
        gt = s["label"][0].numpy()
        probs = predict_probs(model, x, bank, control="correct")
        for j, k in enumerate(ORGAN_IDS):
            per_organ[k].append(dice(probs[j] > 0.5, gt == k))
    model.train()
    organ_means = {k: nanmean(v) for k, v in per_organ.items()}
    return nanmean(list(organ_means.values())), organ_means


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    gen = seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    bank, text_dim = None, None
    if args.model == "cond" and args.prompt_mode == "text":
        bank = PromptBank.load(args.text_bank)
        text_dim = bank.dim

    aug = None if args.no_augment else get_train_augmentation(args.seed)
    train_ds = SegDataset(args.data_dir, args.split, "train", augment=aug)
    val_ds = SegDataset(args.data_dir, args.split, "valid", augment=None)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=gen, worker_init_fn=worker_init_fn, drop_last=True,
                        persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")

    model = build_seg_model(args.model, args.film_levels, args.prompt_mode, text_dim).to(device)
    loaded = set()
    if args.init_from:
        loaded = load_compatible(model.backbone, args.init_from)
    if args.freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    opt = make_optimizer(model, args, loaded)

    if args.model == "mc":
        loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    else:
        loss_fn = DiceCELoss(sigmoid=True, batch=True)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_mean_dice"] + [n for _, n in ORGAN_LIST] + ["minutes"])

    best, t0 = -1.0, time.time()
    for epoch in range(args.epochs):
        model.train()
        total, nb = 0.0, 0
        for it, batch in enumerate(loader):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                loss = train_step(model, batch, loss_fn, args, device, gen, rng, bank)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            nb += 1
            if args.max_iters_per_epoch and it + 1 >= args.max_iters_per_epoch:
                break
        train_loss = total / max(nb, 1)
        row = [epoch + 1, f"{train_loss:.5f}"]
        msg = f"epoch {epoch + 1}/{args.epochs} loss {train_loss:.4f}"
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            vmean, organ = validate(model, val_ds, device, bank, args.max_val_cases)
            row += [f"{vmean:.5f}"] + [f"{organ[k]:.5f}" for k in ORGAN_IDS]
            msg += f" | val Dice {vmean:.4f}"
            if vmean > best:
                best = vmean
                torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
                msg += "  (best)"
        else:
            row += [""] * (1 + len(ORGAN_IDS))
        row.append(f"{(time.time() - t0) / 60:.1f}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))
        print(msg, flush=True)
    print(f"Done. best val mean foreground Dice = {best:.4f}")


if __name__ == "__main__":
    main()
