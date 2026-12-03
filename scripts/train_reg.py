"""Train the language-conditioned organ-selective registration network on
NON-longitudinal data (synthetic inter-fraction pairs + inter-subject pairs).

python -m scripts.train_reg --text_bank banks/reg_text.npz --lam 0.8 --seed 0 --out runs_reg/text_lam08/seed0

Ablations:
  --lam 0                     fixed equal organ weights (prompt ignored by the loss)
  --lam_cond                  condition on lam ~ U(lam_min, lam_max) per pair (one model for all lam;
                              --lam is then only the value used for validation)
  --text_bank banks/reg_multihot.npz   organ-set code instead of language
  --p_synthetic 1.0 / 0.0     synthetic-only / inter-subject-only training pairs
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
from src.organs import ORGAN_IDS, NUM_CLASSES  # noqa: E402
from src.prompts import PromptBank  # noqa: E402
from src.reg_losses import RegLoss  # noqa: E402
from src.reg_models import TextRegNet, one_hot  # noqa: E402
from src.seed import seed_everything, worker_init_fn  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data_dir", default="./data_preprocessed")
    ap.add_argument("--split", default="./splits/split.json")
    ap.add_argument("--text_bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--film_levels", default="dec3,dec2,dec1,bottom")
    ap.add_argument("--lam", type=float, default=0.8, help="selectivity weight in the organ-weighted Dice")
    ap.add_argument("--lam_cond", action="store_true", help="sample lam per pair and feed it to the network")
    ap.add_argument("--lam_min", type=float, default=0.0)
    ap.add_argument("--lam_max", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0, help="LNCC weight")
    ap.add_argument("--beta", type=float, default=1.0, help="bending-energy weight")
    ap.add_argument("--gamma", type=float, default=0.1, help="EPE weight (synthetic pairs only)")
    ap.add_argument("--p_synthetic", type=float, default=0.5)
    ap.add_argument("--p_all", type=float, default=0.25, help="prob. of an 'all organs' prompt")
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
def validate(model, ds, bank, device, n, lam):
    model.eval()
    all_idx = bank.canonical(list(ORGAN_IDS), kind="all")
    prompt = torch.from_numpy(bank.emb[[all_idx]]).to(device)
    lam = torch.tensor([lam], device=device)
    scores = []
    for i in range(min(n, len(ds))):
        s = ds[i]
        mv = torch.from_numpy(s["moving"])[None, None].to(device)
        fx = torch.from_numpy(s["fixed"])[None, None].to(device)
        ddf, _ = model(mv, fx, prompt, lam=lam)
        oh = one_hot(torch.from_numpy(s["moving_lab"].astype(np.int64))[None, None].to(device), NUM_CLASSES)
        pred = model.warp_onehot(oh, ddf).argmax(1)[0].cpu().numpy()
        scores.append(nanmean([dice(pred == k, s["fixed_lab"] == k) for k in ORGAN_IDS]))
    model.train()
    return nanmean(scores)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=2)
    gen = seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = PromptBank.load(args.text_bank)
    train_ds = RegTrainDataset(args.data_dir, args.split, "train", p_synthetic=args.p_synthetic, seed=args.seed)
    val_ds = SyntheticEvalPairs(args.data_dir, args.split, "valid", seed=999)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=gen, worker_init_fn=worker_init_fn, drop_last=True,
                        pin_memory=device.type == "cuda")

    model = TextRegNet(text_dim=bank.dim, film_levels=args.film_levels, int_steps=args.int_steps,
                       lam_cond=args.lam_cond).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = RegLoss(lam=args.lam, alpha=args.alpha, beta=args.beta, gamma=args.gamma).to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    log = os.path.join(args.out, "log.csv")
    with open(log, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "seg", "sim", "bend", "epe", "val_dice_all", "minutes"])
    best, t0 = -1.0, time.time()
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        agg = {"loss": [], "seg": [], "sim": [], "bend": [], "epe": []}
        for it, b in enumerate(loader):
            B = b["moving"].shape[0]
            idx = [bank.sample_reg(rng, args.p_all) for _ in range(B)]
            prompt = torch.from_numpy(bank.emb[idx]).to(device)
            pmask = torch.from_numpy(bank.masks[idx]).to(device)
            lam = (torch.from_numpy(rng.uniform(args.lam_min, args.lam_max, B).astype(np.float32)).to(device)
                   if args.lam_cond else None)
            mv, fx = b["moving"].to(device), b["fixed"].to(device)
            m_oh = one_hot(b["moving_lab"].to(device), NUM_CLASSES)
            f_oh = one_hot(b["fixed_lab"].to(device), NUM_CLASSES)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                ddf, warped = model(mv, fx, prompt, lam=lam)
            ddf, warped = ddf.float(), warped.float()
            w_oh = model.warp_onehot(m_oh, ddf)
            loss, parts = loss_fn(w_oh[:, 1:], f_oh[:, 1:], m_oh[:, 1:], pmask, warped, fx, ddf,
                                  b["ddf"].to(device), b["has_ddf"].to(device), b["spacing"].to(device), lam=lam)
            scaler.scale(loss).backward()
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
            v = validate(model, val_ds, bank, device, args.val_cases, args.lam)
            val = f"{v:.5f}"
            msg += f" | val Dice(all) {v:.4f}"
            if v > best:
                best = v
                torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
                msg += " (best)"
        torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))
        with open(log, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1] + [f"{means[k]:.5f}" for k in agg] + [val, f"{(time.time() - t0) / 60:.1f}"])
        print(msg, flush=True)
    print(f"Done. best val Dice = {best:.4f}")


if __name__ == "__main__":
    main()
