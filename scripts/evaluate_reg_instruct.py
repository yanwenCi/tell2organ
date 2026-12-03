"""Evaluate an instruction-driven registration run (scripts/train_reg_instruct.py), task by task.

Scenarios (each = a fixed-image condition + an instruction; images are identical within a family,
so 'none' / correct / wrong text are compared on the same pairs):

  task 1 deform (clean images)            measured directly: region rigidity, interface shear
    none, prostate_rigid, prostate_rigid_heldout (unseen wording), prostate_rigid_oars_free,
    rectum_slide, prostate_rigid_rectum_slide
  task 2 prior (globally degraded fixed image: low contrast + noise; text from labels/simulator)
    degraded_none, degraded_prior (correct), degraded_prior_wrong (opposite bins/direction), clean_prior
  task 3 trust (simulated artefact on the fixed image)
    gas_none, gas_ignore, gas_wrong ("exclude the catheter"),
    cath_none, cath_ignore, cath_wrong ("ignore rectal gas")

Plus parse_report.json: routing / exact-parse / value error of the language head on every bank
clause, training vs held-out wording.

python -m scripts.evaluate_reg_instruct --run runs_reg/instruct/seed0 --pairs synthetic
python -m scripts.evaluate_reg_instruct --run runs_reg/instruct/seed0 --pairs pairs.csv --no_hd95
Outputs: <run>/reg_instruct_eval_<pairs>/{per_organ.csv, per_pair.csv, summary.json, parse_report.json}
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import LongitudinalPairs, SyntheticEvalPairs, meta_to_instruction_meta, pair_meta  # noqa: E402
from src.instructions import (BOUNDED, DEFAULTS, FIELD_NAMES, INTERFACES, InstructionBank,  # noqa: E402
                              describe_program, parse_report, parse_texts, prior_keys, wrong_prior_keys)
from src.metrics import dice, hd95, interface_shear, jacobian_determinant, nanmean, rigidity_stats  # noqa: E402
from src.organs import NUM_CLASSES, ORGAN_LIST  # noqa: E402
from src.reg_models import InstructRegNet, one_hot  # noqa: E402
from src.stiffness import region_mask_np  # noqa: E402
from src.synthetic import ArtefactConfig, add_artefacts  # noqa: E402

_NONE = dict(p_gas=0.0, p_catheter=0.0, p_local_degrade=0.0, p_global_degrade=0.0)
CONDITIONS = {
    "clean": None,
    "degraded": ArtefactConfig(**{**_NONE, "p_global_degrade": 1.0}),
    "gas": ArtefactConfig(**{**_NONE, "p_gas": 1.0}),
    "catheter": ArtefactConfig(**{**_NONE, "p_catheter": 1.0}),
}
# name: (task, image condition, instruction: list of clause texts | "prior" | "prior_wrong")
SCENARIOS = {
    "none": ("deform", "clean", []),
    "prostate_rigid": ("deform", "clean", ["keep the prostate rigid"]),
    "prostate_rigid_heldout": ("deform", "clean", ["the prostate must stay rigid between fractions"]),
    "prostate_rigid_oars_free": ("deform", "clean", ["keep the prostate rigid", "allow the bladder to deform freely",
                                                     "allow the rectum to deform freely"]),
    "rectum_slide": ("deform", "clean", ["let the rectum slide along the prostate"]),
    "prostate_rigid_rectum_slide": ("deform", "clean", ["keep the prostate rigid",
                                                        "let the rectum slide along the prostate"]),
    "degraded_none": ("prior", "degraded", []),
    "degraded_prior": ("prior", "degraded", "prior"),
    "degraded_prior_wrong": ("prior", "degraded", "prior_wrong"),
    "clean_prior": ("prior", "clean", "prior"),
    "gas_none": ("trust", "gas", []),
    "gas_ignore": ("trust", "gas", ["ignore rectal gas"]),
    "gas_wrong": ("trust", "gas", ["exclude the catheter"]),
    "cath_none": ("trust", "catheter", []),
    "cath_ignore": ("trust", "catheter", ["exclude the catheter"]),
    "cath_wrong": ("trust", "catheter", ["ignore rectal gas"]),
}
RIGID_REGIONS = ["prostate", "seminal_vesicles", "bladder", "rectum"]


def to_t(a, device):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None].to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pairs", default="synthetic")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--band_mm", type=float, default=4.0, help="interface band half-width for the shear metric")
    ap.add_argument("--no_hd95", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    unknown = set(args.scenarios) - set(SCENARIOS)
    if unknown:
        sys.exit(f"unknown scenarios {unknown}; choose from {list(SCENARIOS)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(os.path.join(args.run, "config.json")))
    if cfg.get("model") != "instruct":
        sys.exit(f"{args.run} is not an instruction run")
    if cfg.get("fields") != FIELD_NAMES:
        sys.exit("run was trained with a different program layout (src/instructions.py:FIELDS changed)")
    bank = InstructionBank.load(cfg["text_bank"])
    model = InstructRegNet(bank.dim, DEFAULTS, BOUNDED, film_levels=cfg["film_levels"], int_steps=cfg["int_steps"])
    model.load_state_dict(torch.load(os.path.join(args.run, args.ckpt), map_location="cpu"))
    model.to(device).eval()

    if args.pairs == "synthetic":
        ds = SyntheticEvalPairs(args.data_dir or cfg["data_dir"], args.split or cfg["split"], "test", with_meta=True)
        tag = "synthetic"
    else:
        ds = LongitudinalPairs(args.pairs)
        tag = Path(args.pairs).stem
    out_dir = args.out or os.path.join(args.run, f"reg_instruct_eval_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    n = len(ds) if args.max_pairs <= 0 else min(args.max_pairs, len(ds))

    rep = parse_report(model, bank, device)
    json.dump(rep, open(os.path.join(out_dir, "parse_report.json"), "w"), indent=2)

    organ_rows, pair_rows, parses = [], [], {}
    for i in range(n):
        s = ds[i]
        pid, spacing = s["pair_id"], np.asarray(s["spacing"], np.float64)
        gt, mlab, gt_ddf = s["fixed_lab"], s["moving_lab"], s.get("gt_ddf")
        meta = meta_to_instruction_meta(s) if "bladder_vr" in s else meta_to_instruction_meta(pair_meta(mlab, gt))
        print(f"[{i + 1}/{n}] {pid}  prior clauses: {prior_keys(meta)}", flush=True)
        m_oh = one_hot(torch.from_numpy(mlab.astype(np.int64))[None, None].to(device), NUM_CLASSES)
        mv = to_t(s["moving"], device)
        regions = {r: region_mask_np(gt, r) & region_mask_np(mlab, r).any() for r in RIGID_REGIONS}
        dist = {r: ndimage.distance_transform_edt(~region_mask_np(gt, r), sampling=spacing)
                for r in {x for ab in INTERFACES.values() for x in ab}}
        bands = {k: (dist[a] <= args.band_mm) & (dist[b] <= args.band_mm) for k, (a, b) in INTERFACES.items()}
        images = {}
        rng = np.random.default_rng([4242, i])
        for name in args.scenarios:
            task, cond, instr = SCENARIOS[name]
            if cond not in images:
                if CONDITIONS[cond] is None:
                    images[cond] = (s["fixed"], np.zeros(gt.shape, bool))
                else:
                    img, masks, _, _ = add_artefacts(s["fixed"], gt, spacing, np.random.default_rng([777, i, list(CONDITIONS).index(cond)]),
                                                     CONDITIONS[cond])
                    images[cond] = (img, masks["gas"] | masks["catheter"])
            fixed_img, art = images[cond]
            if instr in ("prior", "prior_wrong"):
                keys = prior_keys(meta) if instr == "prior" else wrong_prior_keys(meta)
                texts = [bank.rows[bank.row_for_key(k, rng)]["text"] for k in keys]
            else:
                texts = list(instr)
            with torch.no_grad():
                if texts:
                    c, spec = parse_texts(model, bank, [texts], device)
                else:
                    c = torch.from_numpy(DEFAULTS)[None].to(device)
                    spec = torch.zeros_like(c)
                ddf, _ = model(mv, to_t(fixed_img, device), c, spec)
                ddf = ddf.float()
                pred = model.warp_onehot(m_oh, ddf).argmax(1)[0].cpu().numpy()
            u = ddf[0].cpu().numpy()
            parses.setdefault(name, describe_program(c[0].cpu().numpy(), spec[0].cpu().numpy()))
            det = jacobian_determinant(u)
            row = {"pair_id": pid, "scenario": name, "task": task, "text": " | ".join(texts),
                   "fold_pct": float(100 * np.mean(det <= 0)), "epe_mm": float("nan"), "epe_art_mm": float("nan")}
            if gt_ddf is not None:
                e = np.sqrt((((u - gt_ddf) * spacing[:, None, None, None]) ** 2).sum(0))
                row["epe_mm"] = float(e.mean())
                if art.any():
                    row["epe_art_mm"] = float(e[ndimage.binary_dilation(art, iterations=3)].mean())
            for r, m in regions.items():
                st = rigidity_stats(u, m, spacing, det=det) if m.any() else {}
                row[f"rigrms_{r}"] = st.get("rigid_rms_mm", float("nan"))
                row[f"volchg_{r}"] = st.get("vol_change_pct", float("nan"))
            for k, band in bands.items():
                row[f"shear_{k}"] = interface_shear(u, band, spacing)
            pair_rows.append(row)
            for k, oname in ORGAN_LIST:
                g = gt == k
                if g.any():
                    p = pred == k
                    organ_rows.append({"pair_id": pid, "scenario": name, "organ": oname, "dice": dice(p, g),
                                       "hd95_mm": float("nan") if args.no_hd95 else hd95(p, g, spacing)})

    for rows, fname in ((organ_rows, "per_organ.csv"), (pair_rows, "per_pair.csv")):
        with open(os.path.join(out_dir, fname), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    num_keys = [k for k in pair_rows[0] if k not in ("pair_id", "scenario", "task", "text")]
    summary = {}
    for name in args.scenarios:
        orr = [r for r in organ_rows if r["scenario"] == name]
        prr = [r for r in pair_rows if r["scenario"] == name]
        summary[name] = {"task": SCENARIOS[name][0], "condition": SCENARIOS[name][1], "parse": parses.get(name),
                         "dice": nanmean([r["dice"] for r in orr]),
                         "hd95_mm": nanmean([r["hd95_mm"] for r in orr]),
                         "per_organ_dice": {o: nanmean([r["dice"] for r in orr if r["organ"] == o]) for _, o in ORGAN_LIST},
                         **{k: nanmean([r[k] for r in prr]) for k in num_keys}}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)

    def table(task, cols):
        rows = [(k, v) for k, v in summary.items() if v["task"] == task]
        if not rows:
            return
        print(f"\n== {task}")
        print(f"{'scenario':<30}" + "".join(f"{h:>10}" for h, _ in cols))
        for k, v in rows:
            print(f"{k:<30}" + "".join(f"{get(v):>10.3f}" for _, get in cols))
    od = lambda o: (lambda v: v["per_organ_dice"][o])  # noqa: E731
    table("deform", [("Dice", lambda v: v["dice"]), ("PZ", od("Peripheral Zone")), ("TZ", od("Transition Zone")),
                     ("Bladder", od("Bladder")), ("Rectum", od("Rectum")),
                     ("P rigRMS", lambda v: v["rigrms_prostate"]), ("B rigRMS", lambda v: v["rigrms_bladder"]),
                     ("R rigRMS", lambda v: v["rigrms_rectum"]), ("P-R shear", lambda v: v["shear_prostate_rectum"]),
                     ("fold%", lambda v: v["fold_pct"])])
    table("prior", [("Dice", lambda v: v["dice"]), ("Bladder", od("Bladder")), ("Rectum", od("Rectum")),
                    ("SV", od("Seminal Vesicle")), ("NVB", od("Neurovascular Bundle")),
                    ("B vol%", lambda v: v["volchg_bladder"]), ("EPE", lambda v: v["epe_mm"])])
    table("trust", [("Dice", lambda v: v["dice"]), ("Rectum", od("Rectum")), ("Bladder", od("Bladder")),
                    ("PZ", od("Peripheral Zone")), ("TZ", od("Transition Zone")),
                    ("EPE", lambda v: v["epe_mm"]), ("EPE@art", lambda v: v["epe_art_mm"])])
    print("\nparsed programs:")
    for k, v in summary.items():
        print(f"  {k:<30} {v['parse']}")
    print("\nlanguage head (exact parse, train / held-out wording):")
    for t in ("deform", "prior", "trust"):
        tr, ho = rep.get("train", {}).get(t, {}), rep.get("heldout", {}).get(t, {})
        print(f"  {t:<7} routing {tr.get('routing', float('nan')):.3f}/{ho.get('routing', float('nan')):.3f}  "
              f"exact {tr.get('exact', float('nan')):.3f}/{ho.get('exact', float('nan')):.3f}  "
              f"mae {tr.get('mae', float('nan')):.3f}/{ho.get('mae', float('nan')):.3f}")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
