"""Per-region stiffness conditioning for registration (HyperMorph-style, one dial per organ).

Instead of asking the network to *prioritise* an organ, the user sets how STIFF each
region should move: s_r in [0, 1] per region r, where 0 = deform freely (only the
global smoothness prior) and 1 = move (near) rigidly. Clinically: prostate near-rigid
(dose accumulation, fiducial-based set-up) while bladder and rectum deform freely.

Training samples s per pair, feeds it to the network (src/reg_models.py:StiffRegNet)
and weights a region-wise rigidity penalty with rho(s_r) (src/reg_losses.py), so one
model covers every combination of per-region stiffness.
"""
from typing import Dict, List

import numpy as np
import torch

from src.organs import ORGAN_IDS

# Region -> label ids. The prostate is one region (PZ + TZ move together as a single
# rigid body); SVs are kept separate because they deform much more than the gland.
STIFF_REGIONS: Dict[str, List[int]] = {
    "prostate": [4, 5],
    "seminal_vesicles": [7],
    "bladder": [1],
    "rectum": [6],
    "bone": [2],
    "obturator": [3],
    "nvb": [8],
}
REGION_NAMES: List[str] = list(STIFF_REGIONS)
NUM_REGIONS = len(REGION_NAMES)

# Named settings for evaluation; anything else is parsed as "region=value,...".
PRESETS: Dict[str, str] = {
    "free": "",
    "prostate_semi": "prostate=0.5",
    "prostate_rigid": "prostate=1",
    "prostate_sv_rigid": "prostate=1,seminal_vesicles=1",
    "prostate_bone_rigid": "prostate=1,bone=1",
    "bladder_rectum_rigid": "bladder=1,rectum=1",
    "all_rigid": "all=1",
}


def parse_stiffness(spec: str) -> np.ndarray:
    """'prostate_rigid' | 'prostate=1,bone=0.5' | 'all=1,bladder=0' -> (R,) float32 in [0, 1].
    Items are applied left to right, so 'all=1,bladder=0' makes every region rigid except the bladder."""
    s = np.zeros(NUM_REGIONS, np.float32)
    for item in filter(None, (t.strip() for t in PRESETS.get(spec, spec).split(","))):
        if "=" not in item:
            raise ValueError(f"bad stiffness item {item!r} (expected region=value or a preset {list(PRESETS)})")
        name, val = (t.strip() for t in item.split("=", 1))
        v = float(val)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"stiffness must be in [0, 1], got {item!r}")
        if name == "all":
            s[:] = v
        elif name in STIFF_REGIONS:
            s[REGION_NAMES.index(name)] = v
        else:
            raise ValueError(f"unknown region {name!r}; regions: {REGION_NAMES}")
    return s


def sample_stiffness(rng: np.random.Generator, batch: int, p_all_free: float = 0.2,
                     p_region_free: float = 0.5, p_region_rigid: float = 0.15) -> np.ndarray:
    """(batch, R) training stiffness. Per region: 0 with p_region_free, 1 with p_region_rigid,
    otherwise U(0, 1). With p_all_free the whole pair is unconstrained (free baseline).
    The point masses at 0 and 1 make sure the two clinically used ends are trained well."""
    u = rng.random((batch, NUM_REGIONS))
    s = rng.uniform(0.0, 1.0, (batch, NUM_REGIONS))
    s[u < p_region_free] = 0.0
    s[(u >= p_region_free) & (u < p_region_free + p_region_rigid)] = 1.0
    s[rng.random(batch) < p_all_free] = 0.0
    return s.astype(np.float32)


def stiffness_to_weight(s: torch.Tensor, rho_max: float, decades: float) -> torch.Tensor:
    """Map the dial s in [0, 1] to the penalty weight rho in [0, rho_max].

    decades > 0: log-like, rho = rho_max (10^(d s) - 1) / (10^d - 1), so equal steps of s
    are roughly equal steps in log(rho) (as HyperMorph does for its lambda), and s = 0
    gives exactly 0. decades = 0: linear, rho = rho_max s."""
    if decades <= 0:
        return rho_max * s
    return rho_max * (torch.pow(10.0, decades * s) - 1.0) / (10.0 ** decades - 1.0)


def region_masks(onehot_fg: torch.Tensor) -> torch.Tensor:
    """(B, K, ...) foreground organ one-hot (channel j = ORGAN_IDS[j]) -> (B, R, ...) region masks."""
    chans = [[ORGAN_IDS.index(k) for k in STIFF_REGIONS[r]] for r in REGION_NAMES]
    return torch.stack([onehot_fg[:, c].sum(1).clamp(max=1) for c in chans], dim=1)


def stiffness_map(onehot_fg: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """(B, K, ...) foreground organ one-hot + (B, R) stiffness -> (B, 1, ...) map with s_r inside
    region r and 0 elsewhere (regions do not overlap). Built from the MOVING labels, so it is
    available at test time; it tells the network WHERE each stiffness applies, which the
    global FiLM vector alone cannot."""
    m = region_masks(onehot_fg).to(s.dtype)
    shape = s.shape + (1,) * (m.dim() - 2)
    return (m * s.view(shape)).sum(1, keepdim=True).clamp(max=1)


def region_mask_np(lab: np.ndarray, region: str) -> np.ndarray:
    return np.isin(lab, STIFF_REGIONS[region])


def rho_schedule(epoch: int, warmup: int, ramp: int) -> float:
    """Scale of the rigidity penalty at (0-based) `epoch`: 0 for `warmup` epochs, then linear to 1
    over `ramp` epochs. Without it the penalty, applied to a randomly initialised field from the
    first step, drives the network to the identity map (zero field = zero penalty) before the
    stiffness input can have any effect (FiLM starts at zero), and it never leaves it."""
    if epoch < warmup:
        return 0.0
    return 1.0 if ramp <= 0 else min(1.0, (epoch - warmup + 1) / ramp)
