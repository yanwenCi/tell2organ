"""Anatomy-informed synthetic inter-fraction deformations.

Given ONE labelled (cross-sectional) volume, simulate what the same patient
could look like at a later fraction:

  * global rigid set-up error (bone and everything else),
  * bladder filling / emptying (radial scaling about the bladder centroid),
  * rectal filling (radial scaling about the rectum centroid),
  * prostate + seminal vesicle (+NVB) displacement and rotation about the
    left-right axis, decaying smoothly into surrounding tissue,
  * low-amplitude smooth random deformation,
  * appearance changes (gamma, bias field, noise, blur) on the follow-up image.

Convention: displacement u has shape (3, D, H, W), voxel units, array-axis
order, and is a BACKWARD map:  fixed(x) = moving(x + u(x)).
This is the same convention as MONAI's Warp / DVF2DDF, so u can be used
directly as the ground-truth DDF for registration training.

Magnitude ranges are deliberately configurable (SyntheticConfig); set them
from the inter-fraction motion literature you cite in the paper.

Profiles (SYNTH_PROFILES / get_synth_config):
  default  the generator as used for all runs so far (unchanged, bit-identical pairs).
  as       closer to the real AS pairs (data_longitudinal/AS_seg_mc/*_prealign.csv):
           - the same prostate-centroid translation pre-alignment as
             scripts/prealign_longitudinal.py (real pairs are evaluated after it, so the
             prostate starts roughly in place and the residual is bone / organs moving
             RELATIVE to the prostate),
           - prostate volume change (AS visits are months apart),
           - seminal vesicles moving relative to the prostate,
           - organ-local smooth shape changes (prostate, SV, rectum, bladder),
           - wider bladder / rectum filling ranges.
           The ranges are a first guess; check them against the real pairs with
           scripts/motion_stats.py and adjust.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from src.metrics import jacobian_determinant

BLADDER, BONE, OI, PZ, TZ, RECTUM, SV, NVB = 1, 2, 3, 4, 5, 6, 7, 8
PROSTATE_COMPLEX = (PZ, TZ, SV, NVB)


@dataclass
class SyntheticConfig:
    # global set-up error
    global_trans_mm: float = 3.0          # uniform in [-a, a] per axis
    global_rot_deg: float = 3.0           # uniform in [-a, a] per axis
    # bladder filling: isotropic scale factor range (volume ratio = s^3)
    bladder_scale: Tuple[float, float] = (0.7, 1.5)
    bladder_decay_mm: float = 15.0
    # rectal filling
    rectum_scale: Tuple[float, float] = (0.8, 1.4)
    rectum_decay_mm: float = 10.0
    # prostate complex rigid motion
    prostate_trans_sd_mm: float = 4.0
    prostate_trans_max_mm: float = 8.0
    prostate_rot_deg: float = 6.0         # rotation about left-right axis
    prostate_decay_mm: float = 8.0
    # smooth random field
    random_amp_mm: float = 1.0
    random_grid: Tuple[int, int, int] = (6, 6, 4)
    # probability that each local component is active
    p_component: float = 0.85
    # appearance (applied to the follow-up image only)
    gamma_range: Tuple[float, float] = (0.8, 1.25)
    bias_strength: float = 0.25
    noise_sd: float = 0.03
    blur_sigma_max: float = 0.8
    # --- extra components (all off by default, so 'default' draws the same random numbers) ---
    # prostate (PZ+TZ) volume change: isotropic scale range about the prostate centroid
    prostate_scale: Tuple[float, float] = (1.0, 1.0)
    # seminal vesicles: extra translation relative to the prostate (0 = off)
    sv_trans_sd_mm: float = 0.0
    sv_trans_max_mm: float = 0.0
    sv_decay_mm: float = 5.0
    # organ-local smooth shape change: ((labels...), amplitude mm, decay mm) per entry
    local_random: Tuple[Tuple[Tuple[int, ...], float, float], ...] = ()
    local_grid: int = 4
    # translate the follow-up so the prostate centroids match, as scripts/prealign_longitudinal.py
    # does for the real pairs (the label ids it matches, default PZ+TZ)
    prealign: bool = False
    prealign_labels: Tuple[int, ...] = (PZ, TZ)
    # validity
    max_fold_fraction: float = 1e-3
    max_tries: int = 4
    lr_axis: int = 0                       # array axis that is left-right (RAS -> 0)


# Profile 'as': first guess for the real AS pairs (MRI visits months apart, prostate-centred
# pre-alignment). Calibrate with scripts/motion_stats.py, which prints these quantities for the
# real and the synthetic pairs side by side.
_LOCAL_AS = (((PZ, TZ), 1.5, 5.0),        # prostate gland shape change
             ((SV,), 2.0, 4.0),           # seminal vesicles bend / fill
             ((RECTUM,), 3.0, 8.0),       # gas / stool: non-radial rectal shape change
             ((BLADDER,), 3.0, 10.0))     # non-spherical bladder filling

SYNTH_PROFILES = {
    "default": SyntheticConfig(),
    "as": SyntheticConfig(
        global_rot_deg=4.0,               # repositioning between MRI sessions (pelvic tilt)
        bladder_scale=(0.7, 1.5),         # volume ratio 0.22 - 5.8
        rectum_scale=(0.7, 1.5),
        prostate_trans_sd_mm=4.0,         # after pre-alignment: bone / OI relative to the prostate
        prostate_trans_max_mm=8.0,
        prostate_scale=(0.90, 1.20),      # prostate volume ratio ~0.86 - 1.19
        sv_trans_sd_mm=3.5, sv_trans_max_mm=6.0,
        local_random=_LOCAL_AS,
        prealign=True,
    ),
}


def get_synth_config(name: str = "default") -> "SyntheticConfig":
    if name not in SYNTH_PROFILES:
        raise ValueError(f"unknown synthetic profile {name!r}; choose from {sorted(SYNTH_PROFILES)}")
    return SYNTH_PROFILES[name]


def _upsample(coarse: np.ndarray, shape) -> np.ndarray:
    """Trilinear upsampling of a small control grid to `shape` (corner-aligned)."""
    zoom = [(s - 1) / max(c - 1, 1) for s, c in zip(shape, coarse.shape)]
    out = ndimage.zoom(coarse.astype(np.float32), zoom, order=1, mode="nearest", grid_mode=False, prefilter=False)
    pad = [(0, max(0, s - o)) for s, o in zip(shape, out.shape)]
    out = np.pad(out, pad, mode="edge")
    return out[: shape[0], : shape[1], : shape[2]]


def _grid(shape) -> np.ndarray:
    return np.stack(np.meshgrid(*[np.arange(s, dtype=np.float32) for s in shape], indexing="ij"), axis=0)


def _rotation_matrix(angles_rad: Sequence[float]) -> np.ndarray:
    ax, ay, az = angles_rad
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rigid_backward_mm(xmm: np.ndarray, center_mm: np.ndarray, R: np.ndarray, t_mm: np.ndarray) -> np.ndarray:
    """Backward displacement (mm) of the forward rigid map y = R(x-c)+c+t.

    The follow-up voxel at y samples the moving image at x = R^T(y-c-t)+c.
    """
    rel = xmm - center_mm[:, None, None, None] - t_mm[:, None, None, None]
    src = np.einsum("ji,j...->i...", R, rel) + center_mm[:, None, None, None]   # R^T rel
    return src - xmm


def _decay_weight(mask: np.ndarray, spacing, decay_mm: float) -> np.ndarray:
    """1 inside the structure, Gaussian fall-off with distance outside."""
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    d = ndimage.distance_transform_edt(~mask, sampling=spacing)
    return np.exp(-0.5 * (d / decay_mm) ** 2).astype(np.float32)


def _scaling_backward_mm(xmm, center_mm, s) -> np.ndarray:
    """Backward displacement for isotropic scaling by s about center (s>1 = filling)."""
    return (xmm - center_mm[:, None, None, None]) * (1.0 / s - 1.0)


def _local_random_mm(mask: np.ndarray, spacing, rng: np.random.Generator, amp_mm: float, decay_mm: float,
                     grid: int) -> np.ndarray:
    """Smooth random displacement (mm, (3, D, H, W)) on a grid x grid x grid control grid over the
    organ's bounding box (+3 decay lengths), fading out with distance from the organ."""
    out = np.zeros((3,) + mask.shape, np.float32)
    idx = np.nonzero(mask)
    margin = [int(np.ceil(3 * decay_mm / sp)) for sp in spacing]
    lo = [max(0, int(i.min()) - m) for i, m in zip(idx, margin)]
    hi = [min(s, int(i.max()) + 1 + m) for i, s, m in zip(idx, mask.shape, margin)]
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    bshape = tuple(b - a for a, b in zip(lo, hi))
    coarse = rng.normal(0, amp_mm, (3, grid, grid, grid)).astype(np.float32)
    w = _decay_weight(mask, spacing, decay_mm)[box]
    for i in range(3):
        out[i][box] = _upsample(coarse[i], bshape) * w
    return out


def _centroid_mm(mask: np.ndarray, spacing) -> Optional[np.ndarray]:
    if not mask.any():
        return None
    return np.asarray(ndimage.center_of_mass(mask), dtype=np.float32) * np.asarray(spacing, np.float32)


def sample_displacement(label: np.ndarray, spacing: Sequence[float], rng: np.random.Generator,
                        cfg: SyntheticConfig = SyntheticConfig(), scale: float = 1.0
                        ) -> Tuple[np.ndarray, Dict]:
    """Return (u_vox (3,D,H,W) float32, params dict)."""
    spacing = np.asarray(spacing, dtype=np.float32)
    shape = label.shape
    xmm = _grid(shape) * spacing[:, None, None, None]
    vol_center = (np.asarray(shape, np.float32) - 1) / 2 * spacing
    u_mm = np.zeros((3,) + shape, np.float32)
    params: Dict = {}

    # 1) global set-up error (applies to everything, incl. bone)
    ang = np.deg2rad(rng.uniform(-cfg.global_rot_deg, cfg.global_rot_deg, 3)) * scale
    t = rng.uniform(-cfg.global_trans_mm, cfg.global_trans_mm, 3).astype(np.float32) * scale
    u_mm += _rigid_backward_mm(xmm, vol_center, _rotation_matrix(ang), t)
    params["global_t_mm"] = t.tolist()
    params["global_rot_deg"] = np.rad2deg(ang).tolist()

    # 2) bladder filling
    m = label == BLADDER
    c = _centroid_mm(m, spacing)
    if c is not None and rng.random() < cfg.p_component:
        s = 1.0 + (rng.uniform(*cfg.bladder_scale) - 1.0) * scale
        w = _decay_weight(m, spacing, cfg.bladder_decay_mm)
        u_mm += w[None] * _scaling_backward_mm(xmm, c, s)
        params["bladder_scale"] = float(s)

    # 3) rectal filling (anisotropic: no scaling along the cranio-caudal axis)
    m = label == RECTUM
    c = _centroid_mm(m, spacing)
    if c is not None and rng.random() < cfg.p_component:
        s = 1.0 + (rng.uniform(*cfg.rectum_scale) - 1.0) * scale
        w = _decay_weight(m, spacing, cfg.rectum_decay_mm)
        disp = _scaling_backward_mm(xmm, c, s)
        disp[2] = 0.0   # axis 2 = superior-inferior after RAS canonicalisation
        u_mm += w[None] * disp
        params["rectum_scale"] = float(s)

    # 4) prostate complex rigid motion
    m = np.isin(label, PROSTATE_COMPLEX)
    c = _centroid_mm(m, spacing)
    if c is not None and rng.random() < cfg.p_component:
        tp = np.clip(rng.normal(0, cfg.prostate_trans_sd_mm, 3), -cfg.prostate_trans_max_mm,
                     cfg.prostate_trans_max_mm).astype(np.float32) * scale
        rot = np.zeros(3)
        rot[cfg.lr_axis] = np.deg2rad(rng.uniform(-cfg.prostate_rot_deg, cfg.prostate_rot_deg)) * scale
        w = _decay_weight(m, spacing, cfg.prostate_decay_mm)
        u_mm += w[None] * _rigid_backward_mm(xmm, c, _rotation_matrix(rot), tp)
        params["prostate_t_mm"] = tp.tolist()
        params["prostate_rot_deg"] = float(np.rad2deg(rot[cfg.lr_axis]))

    # 4b) prostate volume change (no random draw when the range is degenerate)
    m = np.isin(label, (PZ, TZ))
    c = _centroid_mm(m, spacing)
    if c is not None and cfg.prostate_scale[0] != cfg.prostate_scale[1]:
        s = 1.0 + (rng.uniform(*cfg.prostate_scale) - 1.0) * scale
        w = _decay_weight(m, spacing, cfg.prostate_decay_mm)
        u_mm += w[None] * _scaling_backward_mm(xmm, c, s)
        params["prostate_scale"] = float(s)

    # 4c) seminal vesicles moving relative to the prostate
    m = label == SV
    if m.any() and cfg.sv_trans_sd_mm > 0:
        tsv = np.clip(rng.normal(0, cfg.sv_trans_sd_mm, 3), -cfg.sv_trans_max_mm,
                      cfg.sv_trans_max_mm).astype(np.float32) * scale
        w = _decay_weight(m, spacing, cfg.sv_decay_mm)
        u_mm -= w[None] * tsv[:, None, None, None]     # backward map of a forward shift by tsv
        params["sv_t_mm"] = tsv.tolist()

    # 4d) organ-local smooth shape changes
    for labels, amp, decay in cfg.local_random:
        m = np.isin(label, labels)
        if m.any() and amp > 0:
            u_mm += _local_random_mm(m, spacing, rng, amp * scale, decay, cfg.local_grid)

    # 5) smooth random field
    if cfg.random_amp_mm > 0:
        coarse = rng.normal(0, cfg.random_amp_mm * scale, (3,) + tuple(cfg.random_grid)).astype(np.float32)
        for i in range(3):
            # linear upsampling of a coarse control grid (cubic was ~0.5 s per component)
            u_mm[i] += _upsample(coarse[i], shape)

    u_vox = u_mm / spacing[:, None, None, None]
    return u_vox.astype(np.float32), params


def warp(volume: np.ndarray, u_vox: np.ndarray, order: int) -> np.ndarray:
    coords = _grid(volume.shape) + u_vox
    out = ndimage.map_coordinates(volume, coords, order=order, mode="nearest")
    return out.astype(volume.dtype)


def appearance_change(img: np.ndarray, rng: np.random.Generator, cfg: SyntheticConfig = SyntheticConfig()) -> np.ndarray:
    """Intensity changes for the follow-up scan; input assumed z-scored on nonzero voxels."""
    fg = img != 0
    lo, hi = np.percentile(img[fg], [0.5, 99.5]) if fg.any() else (img.min(), img.max())
    x = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    x = x ** rng.uniform(*cfg.gamma_range)
    if cfg.bias_strength > 0:
        coarse = rng.normal(0, cfg.bias_strength, (4, 4, 3))
        x = x * np.exp(_upsample(coarse, img.shape))
    if cfg.blur_sigma_max > 0:
        sig = rng.uniform(0, cfg.blur_sigma_max)
        if sig > 0.1:
            x = ndimage.gaussian_filter(x, sigma=(sig, sig, 0))
    x = x + rng.normal(0, cfg.noise_sd, x.shape)
    x = np.where(fg, x, 0.0)
    v = x[fg]
    if v.size > 1:
        x = np.where(fg, (x - v.mean()) / (v.std() + 1e-8), 0.0)
    return x.astype(np.float32)


def _prealign(u: np.ndarray, label: np.ndarray, labels: Sequence[int]):
    """Translate the follow-up so the centroid of `labels` is where it is in the moving scan
    (scripts/prealign_longitudinal.py does the same for the real pairs, moving onto fixed).
    The follow-up becomes fixed'(x) = fixed(x + e), e = c_fixed - c_moving (voxels), so the
    backward map becomes u'(x) = e + u(x + e). A translation adds no folding."""
    m0 = np.isin(label, labels)
    m1 = np.isin(warp(label.astype(np.int16), u, order=0), labels)
    if not m0.any() or not m1.any():
        return u, [0.0, 0.0, 0.0]
    e = (np.argwhere(m1).mean(0) - np.argwhere(m0).mean(0)).astype(np.float32)
    out = np.stack([ndimage.shift(u[i], -e, order=1, mode="nearest") + e[i] for i in range(3)])
    return out.astype(np.float32), e.tolist()


def make_synthetic_pair(image: np.ndarray, label: np.ndarray, spacing: Sequence[float],
                        rng: np.random.Generator, cfg: SyntheticConfig = SyntheticConfig(),
                        change_appearance: bool = True) -> Dict[str, np.ndarray]:
    """Build (moving=planning, fixed=synthetic follow-up) from one labelled volume.

    Returns dict with moving_img, fixed_img, moving_lab, fixed_lab, ddf (voxels),
    fold_fraction and the sampled parameters.
    """
    scale = 1.0
    for _ in range(cfg.max_tries):
        u, params = sample_displacement(label, spacing, rng, cfg, scale=scale)
        det = jacobian_determinant(u)
        fold = float(np.mean(det <= 0))
        if fold <= cfg.max_fold_fraction:
            break
        scale *= 0.7   # shrink and resample until diffeomorphic enough
    if cfg.prealign:
        u, params["prealign_vox"] = _prealign(u, label, cfg.prealign_labels)
    fixed_img = warp(image.astype(np.float32), u, order=1)
    fixed_lab = warp(label.astype(np.int16), u, order=0)
    if change_appearance:
        fixed_img = appearance_change(fixed_img, rng, cfg)
    return {
        "moving_img": image.astype(np.float32),
        "fixed_img": fixed_img,
        "moving_lab": label.astype(np.int16),
        "fixed_lab": fixed_lab,
        "ddf": u,
        "fold_fraction": fold,
        "params": params,
    }


# ---------------------------------------------------------------- image artefacts (instruction task 3)

@dataclass
class ArtefactConfig:
    """Artefacts added to the FIXED image only (the deformation and labels are unchanged).
    They give the 'trust / ignore' instructions something to act on, and global degradation
    makes the image ambiguous so that prior-knowledge instructions can help."""
    p_gas: float = 0.3
    gas_radius_mm: Tuple[float, float] = (5.0, 12.0)
    p_catheter: float = 0.2
    catheter_radius_mm: float = 2.5
    balloon_radius_mm: float = 9.0
    p_local_degrade: float = 0.25           # one random region gets heavy noise + blur
    local_regions: Tuple[str, ...] = ("seminal_vesicles", "prostate", "rectum", "bladder", "nvb")
    local_noise_sd: float = 1.0
    local_blur_sigma: float = 1.5
    p_global_degrade: float = 0.25          # low contrast + strong noise everywhere
    global_contrast: Tuple[float, float] = (0.3, 0.6)
    global_noise_sd: float = 0.6


def _ball_mm(shape, spacing, center_vox, radius_mm) -> np.ndarray:
    g = _grid(shape) - np.asarray(center_vox, np.float32)[:, None, None, None]
    return ((g * np.asarray(spacing, np.float32)[:, None, None, None]) ** 2).sum(0) <= radius_mm ** 2


def _segment_dist_mm(shape, spacing, p0, p1) -> np.ndarray:
    """Distance (mm) of every voxel to the segment p0-p1 (voxel coordinates)."""
    sp = np.asarray(spacing, np.float32)[:, None, None, None]
    x = _grid(shape) * sp
    a = np.asarray(p0, np.float32)[:, None, None, None] * sp
    d = (np.asarray(p1, np.float32) - np.asarray(p0, np.float32))[:, None, None, None] * sp
    t = np.clip(((x - a) * d).sum(0) / max(float((d ** 2).sum()), 1e-6), 0, 1)
    return np.sqrt(((x - a - t[None] * d) ** 2).sum(0))


def add_artefacts(img: np.ndarray, lab: np.ndarray, spacing, rng: np.random.Generator,
                  cfg: ArtefactConfig = ArtefactConfig()):
    """img: z-scored fixed image, lab: its label map. Returns (img, {'gas','catheter'} bool masks,
    list of degraded region names, globally_degraded flag)."""
    from src.stiffness import STIFF_REGIONS
    img = img.astype(np.float32).copy()
    fg = img != 0
    lo, hi = (np.percentile(img[fg], [1, 99]) if fg.any() else (-2.0, 2.0))
    masks = {"gas": np.zeros(lab.shape, bool), "catheter": np.zeros(lab.shape, bool)}
    degraded: List[str] = []
    glob = False

    if rng.random() < cfg.p_global_degrade:
        c = rng.uniform(*cfg.global_contrast)
        mu = img[fg].mean() if fg.any() else 0.0
        img = np.where(fg, mu + (img - mu) * c + rng.normal(0, cfg.global_noise_sd, img.shape), 0).astype(np.float32)
        glob = True

    if rng.random() < cfg.p_local_degrade:
        present = [r for r in cfg.local_regions if np.isin(lab, STIFF_REGIONS[r]).any()]
        if present:
            r = present[int(rng.integers(len(present)))]
            m = ndimage.binary_dilation(np.isin(lab, STIFF_REGIONS[r]), iterations=2)
            bad = ndimage.gaussian_filter(img, cfg.local_blur_sigma) + rng.normal(0, cfg.local_noise_sd, img.shape)
            img = np.where(m & fg, bad, img).astype(np.float32)
            degraded.append(r)

    rect = lab == RECTUM
    if rect.any() and rng.random() < cfg.p_gas:
        pts = np.argwhere(rect)
        c = pts[int(rng.integers(len(pts)))]
        gas = _ball_mm(lab.shape, spacing, c, rng.uniform(*cfg.gas_radius_mm)) & rect
        soft = ndimage.gaussian_filter(gas.astype(np.float32), 0.7)
        img = (img * (1 - soft) + soft * (lo - 0.5 + rng.normal(0, 0.1, img.shape))).astype(np.float32)
        masks["gas"] = soft > 0.1

    pro, bla = np.isin(lab, (PZ, TZ)), lab == BLADDER
    if pro.any() and bla.any() and rng.random() < cfg.p_catheter:
        p = np.asarray(ndimage.center_of_mass(pro))
        b = np.asarray(ndimage.center_of_mass(bla))
        start, q = p - 0.6 * (b - p), b - 0.3 * (b - p)          # urethra from the apex side to the bladder base
        tube = _segment_dist_mm(lab.shape, spacing, start, q) <= cfg.catheter_radius_mm
        balloon = _ball_mm(lab.shape, spacing, q, cfg.balloon_radius_mm) & ndimage.binary_dilation(bla, iterations=2)
        img = np.where(tube, lo - 0.3, img)                        # signal void of the tube
        img = np.where(balloon & ~tube, hi + 0.3, img).astype(np.float32)   # water-filled balloon (bright on T2)
        masks["catheter"] = tube | balloon
    return img, masks, degraded, glob
