"""Train the instruction-driven registration network (three kinds of language instruction).

Each training pair gets a random set of clauses (src/instructions.py:sample_instruction):
  deform  "keep the prostate rigid", "allow the bladder to deform freely",
          "let the rectum slide along the prostate"                     (random, any pair)
  prior   "bladder much emptier than at planning", "rectum distended",
          "patient shifted about 3 mm to the left"   (TRUE for the pair: from labels / simulator)
  trust   "ignore rectal gas", "exclude the catheter", "low confidence in the seminal vesicles"
          (TRUE for the pair: mentions artefacts simulated on its fixed image, src/synthetic.py)
The clauses' ground-truth program defines the loss (src/reg_losses.py:InstructRegLoss). The
network is conditioned on the parsed program (LanguageHead) with probability p_parsed (ramped
up over parse_warmup epochs, gradient-stopped) and on the ground-truth program otherwise. The
language head is trained with a per-clause parse loss (gates: BCE; values: MSE on set fields).

python -m scripts.build_instruction_bank --out banks/reg_instruct.npz      # once, login node
python -m scripts.train_reg_instruct --text_bank banks/reg_instruct.npz --out runs_reg/instruct/seed0 --seed 0 --amp
"""
import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import RegTrainDataset, SyntheticEvalPairs, meta_to_instruction_meta  # noqa: E402
from src.instructions import (BOUNDED, DEFAULTS, FIELD_NAMES, InstructionBank, InstructionConfig,  # noqa: E402
                              parse_report, parse_texts, sample_instruction)
from src.metrics import dice, nanmean  # noqa: E402
from src.organs import NUM_CLASSES, ORGAN_IDS  # noqa: E402
from src.reg_losses import InstructRegLoss  # noqa: E402
from src.reg_models import InstructRegNet, one_hot  # noqa: E402
from src.seed import seed_everything, worker_init_fn  # noqa: E402
from src.stiffness import REGION_NAMES, region_masks, rho_schedule  # noqa: E402
from src.synthetic import ArtefactConfig  # noqa: E402

VAL_SETTINGS = [("none", []), ("prigid", ["keep the prostate rigid"])]


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data_dir", default="./data_preprocessed")
    ap.add_argument("--split", default="./splits/split.json")
    ap.add_argument("--text_bank", required=True, help="banks/reg_instruct.npz (build_instruction_bank.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--film_levels", default="dec3,dec2,dec1,bottom")
    # loss
    ap.add_argument("--alpha", type=float, default=1.0, help="LNCC weight")
    ap.add_argument("--beta", type=float, default=1.0, help="bending weight")
    ap.add_argument("--gamma", type=float, default=0.1, help="EPE weight (synthetic pairs)")
    ap.add_argument("--rho_max", type=float, default=1.0,
                    help="rigidity weight at stiffness 1 (per mm^2 with --rig_norm abs; dimensionless with rel)")
    ap.add_argument("--rig_norm", choices=["abs", "rel"], default="rel",
                    help="rel: penalise the non-rigid fraction of a region's motion (abs collapses to the zero field)")
    ap.add_argument("--rig_eps", type=float, default=0.1, help="eps (mm^2) in the rel penalty denominator")
    ap.add_argument("--rho_decades", type=float, default=3.0)
    ap.add_argument("--rho_warmup", type=int, default=30, help="epochs with no rigidity penalty (plain registration)")
    ap.add_argument("--rho_ramp", type=int, default=20, help="epochs to ramp the rigidity penalty from 0 to full")
    ap.add_argument("--clip", type=float, default=10.0, help="gradient-norm clip (0 = off)")
    ap.add_argument("--kappa", type=float, default=4.0, help="extra smoothness where the image is not trusted")
    ap.add_argument("--slide_eps", type=float, default=0.05, help="smoothness factor at a sliding interface")
    ap.add_argument("--slide_band_mm", type=float, default=4.0)
    ap.add_argument("--parse_weight", type=float, default=1.0)
    ap.add_argument("--parse_batch", type=int, default=64, help="extra random bank clauses per step for the parser")
    ap.add_argument("--p_parsed", type=float, default=0.5, help="prob. of conditioning on the parsed program")
    ap.add_argument("--parse_warmup", type=int, default=10, help="epochs to ramp p_parsed up from 0")
    # instruction sampling (InstructionConfig) and artefacts (ArtefactConfig)
    ap.add_argument("--p_empty", type=float, default=0.15)
    ap.add_argument("--p_deform", type=float, default=0.6)
    ap.add_argument("--p_prior", type=float, default=0.5)
    ap.add_argument("--p_gas", type=float, default=0.3)
    ap.add_argument("--p_catheter", type=float, default=0.2)
    ap.add_argument("--p_local_degrade", type=float, default=0.25)
    ap.add_argument("--p_global_degrade", type=float, default=0.25)
    # data / optimisation
    ap.add_argument("--p_synthetic", type=float, default=0.5)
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


def parse_loss(v, gl, ids, bank_vals, bank_gates):
    """Per-clause parse loss. v, gl: (N,M,F); ids: (N,M) bank rows (-1 = padding)."""
    valid = (ids >= 0).float()
    if valid.sum() == 0:
        return v.new_zeros(())
    tv, tg = bank_vals[ids.clamp(min=0)], bank_gates[ids.clamp(min=0)]
    l_gate = F.binary_cross_entropy_with_logits(gl.float(), tg, reduction="none").mean(-1)
    l_val = ((v.float() - tv) ** 2 * tg).sum(-1) / tg.sum(-1).clamp(min=1)
    return ((l_gate + l_val) * valid).sum() / valid.sum()


@torch.no_grad()
def validate(model, bank, ds, device, n, rigidity):
    model.eval()
    pi = REGION_NAMES.index("prostate")
    res = {}
    for name, texts in VAL_SETTINGS:
        if texts:
            c, spec = parse_texts(model, bank, [texts], device)
        else:
            c = torch.from_numpy(DEFAULTS)[None].to(device)
            spec = torch.zeros_like(c)
        dices, rms = [], []
        for i in range(min(n, len(ds))):
            s = ds[i]
            mv = torch.from_numpy(s["moving"])[None, None].to(device)
            fx = torch.from_numpy(s["fixed"])[None, None].to(device)
            ddf, _ = model(mv, fx, c, spec)
            ddf = ddf.float()
            oh = one_hot(torch.from_numpy(s["moving_lab"].astype(np.int64))[None, None].to(device), NUM_CLASSES)
            pred = model.warp_onehot(oh, ddf).argmax(1)[0].cpu().numpy()
            dices.append(nanmean([dice(pred == k, s["fixed_lab"] == k) for k in ORGAN_IDS]))
            f_oh = one_hot(torch.from_numpy(s["fixed_lab"].astype(np.int64))[None, None].to(device), NUM_CLASSES)
            sp = torch.as_tensor(np.asarray(s["spacing"], np.float32))[None].to(device)
            pen, valid = rigidity(ddf, region_masks(f_oh[:, 1:]), sp)
            if valid[0, pi]:
                rms.append(float(pen[0, pi].sqrt()))
        res[name] = (nanmean(dices), nanmean(rms))
    rep = parse_report(model, bank, device)
    model.train()
    return res, rep


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    icfg = InstructionConfig(p_empty=args.p_empty, p_deform=args.p_deform, p_prior=args.p_prior)
    acfg = ArtefactConfig(p_gas=args.p_gas, p_catheter=args.p_catheter, p_local_degrade=args.p_local_degrade,
                          p_global_degrade=args.p_global_degrade)
    cfg = dict(vars(args), model="instruct", fields=FIELD_NAMES, regions=REGION_NAMES,
               instruction_config=asdict(icfg), artefact_config=asdict(acfg))
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    gen = seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = InstructionBank.load(args.text_bank)
    bank_vals = torch.from_numpy(bank.values).to(device)
    bank_gates = torch.from_numpy(bank.gates).to(device)
    bank_emb = torch.from_numpy(bank.emb).to(device)
    train_rows = np.nonzero(~bank.heldout)[0]
    train_ds = RegTrainDataset(args.data_dir, args.split, "train", p_synthetic=args.p_synthetic, seed=args.seed,
                               artefacts=acfg, with_meta=True)
    val_ds = SyntheticEvalPairs(args.data_dir, args.split, "valid", seed=999)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=gen, worker_init_fn=worker_init_fn, drop_last=True,
                        pin_memory=device.type == "cuda")

    model = InstructRegNet(bank.dim, DEFAULTS, BOUNDED, film_levels=args.film_levels,
                           int_steps=args.int_steps).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = InstructRegLoss(alpha=args.alpha, beta=args.beta, gamma=args.gamma, rho_max=args.rho_max,
                              rho_decades=args.rho_decades, kappa=args.kappa, slide_eps=args.slide_eps,
                              slide_band_mm=args.slide_band_mm, norm=args.rig_norm, eps=args.rig_eps).to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    keys = ["loss", "seg", "sim", "bend", "epe", "rigid", "parse", "n_clauses"]
    val_cols = [f"val_{m}_{n}" for n, _ in VAL_SETTINGS for m in ("dice", "prost_rms")] + \
               [f"parse_heldout_{t}_exact" for t in ("deform", "prior", "trust")]
    log = os.path.join(args.out, "log.csv")
    with open(log, "w", newline="") as f:
        csv.writer(f).writerow(["epoch"] + keys + val_cols + ["minutes"])
    best, t0 = -1.0, time.time()
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        loss_fn.rho_scale = rho_schedule(epoch, args.rho_warmup, args.rho_ramp)
        n_skip = 0
        model.train()
        p_parsed = args.p_parsed * min(1.0, epoch / max(args.parse_warmup, 1))
        agg = {k: [] for k in keys}
        for it, b in enumerate(loader):
            B = b["moving"].shape[0]
            clause_idx = [[bank.row_for_key(k, rng) for k in sample_instruction(rng, meta_to_instruction_meta(b, i), icfg)]
                          for i in range(B)]
            emb, mask, ids, prog, spec = (torch.from_numpy(a).to(device)
                                          for a in bank.batch(clause_idx, icfg.max_clauses))
            extra = torch.from_numpy(rng.choice(train_rows, args.parse_batch)).to(device)[:, None]
            mv, fx = b["moving"].to(device), b["fixed"].to(device)
            m_oh = one_hot(b["moving_lab"].to(device), NUM_CLASSES)
            f_oh = one_hot(b["fixed_lab"].to(device), NUM_CLASSES)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                c_hat, s_hat, v, gl = model.parse(emb, mask)
                v_x, gl_x = model.language.parse_clauses(bank_emb[extra])
                use = torch.from_numpy(rng.random(B) < p_parsed).to(device)[:, None]
                cond_c = torch.where(use, c_hat.detach().float(), prog)
                cond_s = torch.where(use, s_hat.detach().float(), spec)
                ddf, warped = model(mv, fx, cond_c, cond_s)
            ddf, warped = ddf.float(), warped.float()
            w_oh = model.warp_onehot(m_oh, ddf)
            l_reg, parts = loss_fn(w_oh[:, 1:], f_oh[:, 1:], m_oh[:, 1:], warped, fx, ddf, prog, b["art"].to(device),
                                   b["ddf"].to(device), b["has_ddf"].to(device), b["spacing"].to(device))
            l_parse = (parse_loss(v, gl, ids, bank_vals, bank_gates)
                       + parse_loss(v_x, gl_x, extra, bank_vals, bank_gates))
            loss = l_reg + args.parse_weight * l_parse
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
            agg["parse"].append(l_parse.item())
            agg["n_clauses"].append(float(mask.sum().item()) / B)
            for k, val in parts.items():
                agg[k].append(val)
            if args.max_iters_per_epoch and it + 1 >= args.max_iters_per_epoch:
                break
        means = {k: float(np.mean(v)) if v else float("nan") for k, v in agg.items()}
        vals = [""] * len(val_cols)
        msg = f"epoch {epoch + 1}/{args.epochs} p_parsed={p_parsed:.2f} " + \
              " ".join(f"{k}={v:.4f}" for k, v in means.items())
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            res, rep = validate(model, bank, val_ds, device, args.val_cases, loss_fn.rigidity)
            ho = rep.get("heldout", {})
            vals = ([f"{res[n][i]:.5f}" for n, _ in VAL_SETTINGS for i in (0, 1)]
                    + [f"{ho.get(t, {}).get('exact', float('nan')):.4f}" for t in ("deform", "prior", "trust")])
            score = nanmean([res[n][0] for n, _ in VAL_SETTINGS])
            msg += (" | val " + " ".join(f"{n}: Dice {d:.4f} prostate-rigid-RMS {r:.3f}mm" for n, (d, r) in res.items())
                    + " | held-out parse exact " + " ".join(f"{t}={ho.get(t, {}).get('exact', float('nan')):.3f}"
                                                            for t in ("deform", "prior", "trust")))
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
