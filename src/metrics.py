"""Numpy-only evaluation metrics (no torch dependency)."""
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Binary Dice.

    Convention (same as the original evaluation scripts):
      both empty            -> NaN (excluded from means)
      gt empty, pred not    -> 0.0 (false positive)
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    ps, gs = int(pred.sum()), int(gt.sum())
    if ps == 0 and gs == 0:
        return float("nan")
    if gs == 0:
        return 0.0
    inter = int(np.logical_and(pred, gt).sum())
    return 2.0 * inter / (ps + gs)


def _surface(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    eroded = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    return mask & ~eroded


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> float:
    """Symmetric 95th-percentile Hausdorff distance in mm.

    Returns NaN if either mask is empty (report the empty-prediction rate
    separately rather than imputing a distance).
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() or not gt.any():
        return float("nan")
    sp, sg = _surface(pred), _surface(gt)
    dt_gt = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dt_gt[sp], dt_pred[sg]])
    return float(np.percentile(d, 95))


def volume_ratio(pred: np.ndarray, gt: np.ndarray) -> float:
    gs = int(gt.astype(bool).sum())
    if gs == 0:
        return float("nan")
    return float(pred.astype(bool).sum()) / gs


def jacobian_determinant(disp: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Jacobian determinant of phi(x) = x + u(x).

    disp: (3, D, H, W) displacement in *voxel* units (axis order = array axes).
    spacing only matters if the displacement is in mm; for voxel units leave 1.
    """
    grads = []
    for c in range(3):
        g = np.gradient(disp[c], *spacing)
        grads.append(g)
    J = np.empty((3, 3) + disp.shape[1:], dtype=np.float64)
    for i in range(3):
        for j in range(3):
            J[i, j] = grads[i][j] + (1.0 if i == j else 0.0)
    det = (J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
           - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
           + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]))
    return det


def folding_stats(disp: np.ndarray, mask: Optional[np.ndarray] = None) -> dict:
    det = jacobian_determinant(disp)
    if mask is not None:
        det = det[mask.astype(bool)]
    det = det.ravel()
    pos = np.clip(det, 1e-9, None)
    return {
        "fold_pct": float(100.0 * np.mean(det <= 0)),
        "std_logjac": float(np.std(np.log(pos))),
    }


def nanmean(x) -> float:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0 or np.all(np.isnan(a)):
        return float("nan")
    return float(np.nanmean(a))


def nanstd(x) -> float:
    a = np.asarray(x, dtype=np.float64)
    a = a[~np.isnan(a)]
    return float(np.std(a, ddof=1)) if a.size > 1 else float("nan")


def rigidity_stats(disp: np.ndarray, mask: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0),
                   det: Optional[np.ndarray] = None, max_points: int = 50000) -> dict:
    """How rigidly a region moves under a backward DDF.

    disp: (3, D, H, W) voxel units, backward map fixed(x) = moving(x + u(x)); mask: region on the
    FIXED grid; det: precomputed jacobian_determinant(disp) (optional, saves time).
      rigid_rms_mm   RMS distance (mm) of x + u(x) from the best rigid fit (Kabsch); 0 = rigid
      affine_rms_mm  same for the best affine fit (non-linear part only)
      logjac_sd      s.d. of log|J| inside the region (local volume change heterogeneity)
      vol_change_pct mean volume change inside the region, % (rigid -> 0)
    """
    nan = float("nan")
    out = {"rigid_rms_mm": nan, "affine_rms_mm": nan, "logjac_sd": nan, "vol_change_pct": nan}
    idx = np.nonzero(mask)
    if idx[0].size < 10:
        return out
    if idx[0].size > max_points:   # deterministic subsample for the point fits
        keep = np.random.default_rng(0).choice(idx[0].size, max_points, replace=False)
        pts = tuple(i[keep] for i in idx)
    else:
        pts = idx
    sp = np.asarray(spacing, np.float64)
    x = np.stack(pts, 1).astype(np.float64) * sp
    y = x + np.stack([disp[c][pts] for c in range(3)], 1).astype(np.float64) * sp
    xc, yc = x - x.mean(0), y - y.mean(0)
    U, _, Vt = np.linalg.svd(xc.T @ yc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    out["rigid_rms_mm"] = float(np.sqrt(((yc - xc @ R.T) ** 2).sum(1).mean()))
    A, *_ = np.linalg.lstsq(xc, yc, rcond=None)
    out["affine_rms_mm"] = float(np.sqrt(((yc - xc @ A) ** 2).sum(1).mean()))
    if det is None:
        det = jacobian_determinant(disp)
    dj = det[mask.astype(bool)]
    out["logjac_sd"] = float(np.std(np.log(np.clip(dj, 1e-9, None))))
    out["vol_change_pct"] = float(100.0 * (dj.mean() - 1.0))
    return out


def interface_shear(disp: np.ndarray, band: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> float:
    """Mean Frobenius norm of the displacement gradient (mm/mm) inside an interface band.
    Higher = the field changes faster across the interface (sliding was allowed)."""
    if not band.any():
        return float("nan")
    sp = np.asarray(spacing, np.float64)
    sq = np.zeros(band.sum(), np.float64)
    for c in range(3):
        for g in np.gradient(disp[c].astype(np.float64) * sp[c], *sp):
            sq += g[band] ** 2
    return float(np.sqrt(sq).mean())
