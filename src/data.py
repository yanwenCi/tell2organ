"""Datasets for segmentation and registration.

Key fixes vs. the original custom_dataloaders.py
  * splits come from splits/split.json (patient-level, site-stratified);
  * every split is z-scored identically (z-scoring is NOT part of the
    random augmentation pipeline any more);
  * random augmentation only for training and seeded through MONAI;
  * the random prompt choice moved out of the Dataset into the training loop,
    where it uses a seeded torch.Generator.
"""
import csv
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.io_utils import load_volume, read_json, spacing_from_affine, zscore_nonzero
from src.synthetic import ArtefactConfig, SyntheticConfig, add_artefacts, make_synthetic_pair


def volume_ratio_labels(ml: np.ndarray, fl: np.ndarray, ids, min_vox: int = 50) -> float:
    """fixed / moving volume of the structure with label ids; NaN if missing in either."""
    a, b = int(np.isin(ml, ids).sum()), int(np.isin(fl, ids).sum())
    return float(b) / a if a >= min_vox and b >= min_vox else float("nan")


def pair_meta(ml, fl, shift_mm=None, art=None, degraded=()) -> Dict[str, np.ndarray]:
    """Per-pair metadata for language instructions (src/instructions.py): bladder / rectum volume
    ratio from the labels, patient shift (synthetic pairs only), artefact masks and flags."""
    from src.stiffness import REGION_NAMES
    shape = fl.shape
    art = art or {}
    gas = art.get("gas", np.zeros(shape, bool))
    cath = art.get("catheter", np.zeros(shape, bool))
    return {
        "bladder_vr": np.float32(volume_ratio_labels(ml, fl, [1])),
        "rectum_vr": np.float32(volume_ratio_labels(ml, fl, [6])),
        "shift_mm": np.asarray(shift_mm if shift_mm is not None else np.zeros(3), np.float32),
        "has_shift": np.float32(shift_mm is not None),
        "art": np.stack([gas, cath]).astype(np.uint8),
        "has_gas": np.float32(gas.any()),
        "has_catheter": np.float32(cath.any()),
        "degraded": np.asarray([r in degraded for r in REGION_NAMES], np.float32),
    }


def meta_to_instruction_meta(m: Dict, b: Optional[int] = None) -> Dict:
    """Batched (b given) or single pair_meta -> the plain dict src/instructions.py expects."""
    from src.stiffness import REGION_NAMES

    def g(k):
        v = m[k] if b is None else m[k][b]
        return v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
    return {"bladder_vr": float(g("bladder_vr")), "rectum_vr": float(g("rectum_vr")),
            "shift_mm": g("shift_mm") if float(g("has_shift")) > 0 else None,
            "gas": float(g("has_gas")) > 0, "catheter": float(g("has_catheter")) > 0,
            "degraded": [r for r, f in zip(REGION_NAMES, g("degraded")) if f > 0]}


def split_cases(data_dir: str, split_json: str, phase: str) -> List[Dict[str, str]]:
    split = read_json(split_json)
    ids = split[phase]
    cases = []
    for cid in ids:
        img = None
        for ext in (".nii.gz", ".nii"):
            p = os.path.join(data_dir, f"{cid}_img{ext}")
            if os.path.exists(p):
                img, lab = p, os.path.join(data_dir, f"{cid}_mask{ext}")
                break
        if img is None:
            raise FileNotFoundError(f"{cid}_img.nii[.gz] not in {data_dir}")
        cases.append({"case_id": cid, "image": img, "label": lab,
                      "site": split.get("site_of", {}).get(cid, "unknown")})
    return cases


def get_train_augmentation(seed: int):
    """Spatial augmentation only (normalisation is done for all splits in the Dataset)."""
    from monai.transforms import Compose, RandAffined, RandFlipd
    t = Compose([
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),   # axis 0 = left-right (RAS)
        RandAffined(keys=["image", "label"], prob=0.5, rotate_range=(0.1, 0.1, 0.1),
                    translate_range=(5, 5, 2), mode=("bilinear", "nearest"), padding_mode="zeros"),
    ])
    t.set_random_state(seed=seed)
    return t


class SegDataset(Dataset):
    def __init__(self, data_dir: str, split_json: str, phase: str, augment=None, cache: bool = False):
        self.cases = split_cases(data_dir, split_json, phase)
        self.augment = augment
        self.cache = {} if cache else None
        print(f"[{phase}] {len(self.cases)} cases")

    def __len__(self):
        return len(self.cases)

    def _load(self, idx):
        if self.cache is not None and idx in self.cache:
            return self.cache[idx]
        c = self.cases[idx]
        img, aff = load_volume(c["image"])
        lab, _ = load_volume(c["label"])
        out = (zscore_nonzero(img)[None].astype(np.float32), np.rint(lab).astype(np.int16)[None],
               spacing_from_affine(aff).astype(np.float32))
        if self.cache is not None:
            self.cache[idx] = out
        return out

    def __getitem__(self, idx):
        img, lab, spacing = self._load(idx)
        sample = {"image": torch.from_numpy(img.copy()), "label": torch.from_numpy(lab.astype(np.int64))}
        if self.augment is not None:
            sample = self.augment(sample)
            sample["label"] = sample["label"].round().long()
            # strip MONAI MetaTensor metadata so default collation is plain tensors
            sample = {k: (v.as_tensor() if hasattr(v, "as_tensor") else torch.as_tensor(v))
                      for k, v in sample.items()}
        sample["case_id"] = self.cases[idx]["case_id"]
        sample["site"] = self.cases[idx]["site"]
        sample["spacing"] = torch.from_numpy(spacing)
        return sample


class RegTrainDataset(Dataset):
    """Training pairs for registration WITHOUT longitudinal data.

    With probability p_synthetic: an anatomy-informed synthetic follow-up of the
    same case (ground-truth DDF available). Otherwise: an inter-subject pair
    (two different training cases; no ground-truth DDF).
    Sampling is reproducible: rng = default_rng([seed, epoch, idx]).
    """

    def __init__(self, data_dir, split_json, phase="train", p_synthetic=0.5, seed=0,
                 cfg: SyntheticConfig = SyntheticConfig(), cache=False,
                 artefacts: Optional[ArtefactConfig] = None, with_meta: bool = False):
        """artefacts: add simulated artefacts to the fixed image; with_meta: also return
        pair_meta() (needed for language instructions, scripts/train_reg_instruct.py)."""
        # cache=False by default: with several workers each would hold its own copy
        self.base = SegDataset(data_dir, split_json, phase, augment=None, cache=cache)
        self.p_synthetic = p_synthetic
        self.seed = seed
        self.cfg = cfg
        self.artefacts, self.with_meta = artefacts, with_meta
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        img, lab, spacing = self.base._load(idx)
        if rng.random() < self.p_synthetic:
            p = make_synthetic_pair(img[0], lab[0], spacing, rng, self.cfg)
            ddf, has_ddf = p["ddf"], 1.0
            mi, fi, ml, fl = p["moving_img"], p["fixed_img"], p["moving_lab"], p["fixed_lab"]
            shift = p["params"]["global_t_mm"]
        else:
            j = int(rng.integers(len(self.base) - 1))
            j = j + 1 if j >= idx else j
            img2, lab2, _ = self.base._load(j)
            mi, ml, fi, fl = img[0], lab[0], img2[0], lab2[0]
            ddf, has_ddf = np.zeros((3,) + mi.shape, np.float32), 0.0
            shift = None
        art, degraded = None, ()
        if self.artefacts is not None:
            fi, art, degraded, _ = add_artefacts(fi, fl, spacing, rng, self.artefacts)
        out = {
            "moving": torch.from_numpy(np.ascontiguousarray(mi[None], dtype=np.float32)),
            "fixed": torch.from_numpy(np.ascontiguousarray(fi[None], dtype=np.float32)),
            "moving_lab": torch.from_numpy(np.ascontiguousarray(ml[None], dtype=np.int64)),
            "fixed_lab": torch.from_numpy(np.ascontiguousarray(fl[None], dtype=np.int64)),
            "ddf": torch.from_numpy(np.ascontiguousarray(ddf, dtype=np.float32)),
            "has_ddf": torch.tensor(has_ddf),
            "spacing": torch.from_numpy(spacing),
        }
        if self.with_meta:
            out.update({k: torch.as_tensor(v) for k, v in pair_meta(ml, fl, shift, art, degraded).items()})
        return out


class SyntheticEvalPairs(Dataset):
    """Deterministic synthetic follow-ups of held-out cases (in-domain sanity benchmark)."""

    def __init__(self, data_dir, split_json, phase="test", seed=12345, cfg: SyntheticConfig = SyntheticConfig(),
                 with_meta: bool = False):
        self.base = SegDataset(data_dir, split_json, phase)
        self.seed, self.cfg, self.with_meta = seed, cfg, with_meta

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, lab, spacing = self.base._load(idx)
        p = make_synthetic_pair(img[0], lab[0], spacing, np.random.default_rng([self.seed, idx]), self.cfg)
        out = {"pair_id": f"synth_{self.base.cases[idx]['case_id']}", "moving": p["moving_img"],
               "fixed": p["fixed_img"], "moving_lab": p["moving_lab"], "fixed_lab": p["fixed_lab"],
               "spacing": spacing, "gt_ddf": p["ddf"]}
        if self.with_meta:   # clean pair; artefacts are added by the evaluation scenario
            out.update(pair_meta(p["moving_lab"], p["fixed_lab"], p["params"]["global_t_mm"]))
        return out


class LongitudinalPairs(Dataset):
    """Real longitudinal pairs listed in a CSV.

    Columns: pair_id, moving_img, moving_lab, fixed_img, fixed_lab
    (paths to volumes preprocessed with scripts/preprocess.py; moving = earlier /
    planning scan, fixed = follow-up / fraction). Labels must use the same
    label indices as the training data; organs that were not contoured can be
    absent (they are skipped by the metrics).
    """

    def __init__(self, csv_path: str):
        with open(csv_path) as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        mi, aff = load_volume(r["moving_img"])
        fi, _ = load_volume(r["fixed_img"])
        ml, _ = load_volume(r["moving_lab"])
        fl, _ = load_volume(r["fixed_lab"])
        return {"pair_id": r["pair_id"], "moving": zscore_nonzero(mi), "fixed": zscore_nonzero(fi),
                "moving_lab": np.rint(ml).astype(np.int16), "fixed_lab": np.rint(fl).astype(np.int16),
                "spacing": spacing_from_affine(aff).astype(np.float32), "gt_ddf": None, "affine": aff}
