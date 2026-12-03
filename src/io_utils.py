"""NIfTI I/O, spacing-aware preprocessing and normalisation (numpy/nibabel only)."""
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage


# ---------------------------------------------------------------- I/O
def case_id_from_image_name(name: str) -> str:
    base = name.replace(".nii.gz", "").replace(".nii", "")
    for suffix in ("_img", "img"):
        if base.endswith(suffix):
            return base[: -len(suffix)].rstrip("_")
    return base


def list_cases(data_dir: str) -> List[Dict[str, str]]:
    """Find image/mask pairs following the original naming (*img.nii[.gz] / *mask.nii[.gz])."""
    cases = []
    for f in sorted(os.listdir(data_dir)):
        if "img.nii" not in f:
            continue
        mask = f.replace("img.nii", "mask.nii")
        if not os.path.exists(os.path.join(data_dir, mask)):
            raise FileNotFoundError(f"Missing mask for {f}: expected {mask}")
        cases.append({
            "case_id": case_id_from_image_name(f),
            "image": os.path.join(data_dir, f),
            "label": os.path.join(data_dir, mask),
        })
    return cases


def load_volume(path: str) -> Tuple[np.ndarray, np.ndarray]:
    img = nib.load(path)
    return np.asanyarray(img.dataobj), img.affine


def spacing_from_affine(affine: np.ndarray) -> np.ndarray:
    return np.sqrt((affine[:3, :3] ** 2).sum(axis=0))


def save_volume(data: np.ndarray, affine: np.ndarray, path: str, dtype=None) -> None:
    if dtype is not None:
        data = data.astype(dtype)
    img = nib.Nifti1Image(data, affine)
    if dtype is not None:
        img.set_data_dtype(dtype)
    img.header.set_xyzt_units("mm")
    nib.save(img, path)


# ---------------------------------------------------------------- preprocessing
def to_canonical(path: str) -> nib.Nifti1Image:
    """Reorient to closest RAS+ (axis0 = L->R, axis1 = P->A, axis2 = I->S)."""
    return nib.as_closest_canonical(nib.load(path))


def resample_to_spacing(data: np.ndarray, affine: np.ndarray, new_spacing: Sequence[float],
                        is_label: bool) -> Tuple[np.ndarray, np.ndarray]:
    old_spacing = spacing_from_affine(affine)
    new_spacing = np.asarray(new_spacing, dtype=float)
    zoom = old_spacing / new_spacing
    order = 0 if is_label else 1
    out = ndimage.zoom(data.astype(np.float32), zoom, order=order, mode="nearest", grid_mode=False)
    # exact affine for scipy's corner-aligned (grid_mode=False) zoom
    real_zoom = (np.asarray(out.shape) - 1) / np.maximum(np.asarray(data.shape) - 1, 1)
    new_aff = affine.copy()
    new_aff[:3, :3] = affine[:3, :3] @ np.diag(1.0 / real_zoom)
    return out, new_aff


def crop_or_pad(data: np.ndarray, affine: np.ndarray, target_shape: Sequence[int],
                pad_value: float, center: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Centre crop/pad to target_shape, updating the affine origin accordingly.

    Labels must be padded with 0 (the original code used mode='edge', which
    replicated border labels into the padded region).
    """
    shape = np.asarray(data.shape)
    target = np.asarray(target_shape)
    if center is None:
        center = shape / 2.0
    start = np.round(np.asarray(center) - target / 2.0).astype(int)   # may be negative (=pad)
    out = np.full(tuple(target), pad_value, dtype=data.dtype)
    src_lo = np.maximum(start, 0)
    src_hi = np.minimum(start + target, shape)
    dst_lo = src_lo - start
    dst_hi = dst_lo + (src_hi - src_lo)
    if np.all(src_hi > src_lo):
        out[dst_lo[0]:dst_hi[0], dst_lo[1]:dst_hi[1], dst_lo[2]:dst_hi[2]] = \
            data[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1], src_lo[2]:src_hi[2]]
    new_aff = affine.copy()
    new_aff[:3, 3] = affine[:3, :3] @ start + affine[:3, 3]
    return out, new_aff


def zscore_nonzero(img: np.ndarray) -> np.ndarray:
    """Z-score using nonzero voxels; zeros (padding/background) stay 0.

    Applied identically to train, validation and test data (the original
    pipeline normalised only when training augmentation was enabled).
    """
    img = img.astype(np.float32)
    m = img != 0
    if m.sum() < 2:
        return img
    v = img[m]
    out = np.zeros_like(img)
    out[m] = (v - v.mean()) / (v.std() + 1e-8)
    return out


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def read_json(path):
    with open(path) as f:
        return json.load(f)
