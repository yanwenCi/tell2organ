"""Save PNGs of synthetic follow-up pairs to check the synthetic deformation visually.

python -m scripts.vis_synthetic --n_cases 8 --draws 2 --out runs_reg/vis_synthetic

One PNG per (case, draw). Rows: axial / coronal / sagittal slices through the
prostate (PZ+TZ) centroid of the moving label. Columns:
  moving + moving contours | fixed + fixed contours | fixed + moving contours (dashed)
  | |DDF| in mm with in-plane arrows | |fixed - moving|
The title lists the sampled parameters, fold fraction and per-organ volume change.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SegDataset  # noqa: E402
from src.organs import ORGAN_ID_TO_NAME, ORGAN_IDS  # noqa: E402
from src.synthetic import make_synthetic_pair  # noqa: E402

COLORS = plt.get_cmap("tab10")


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data_dir", default="./data_preprocessed")
    ap.add_argument("--split", default="./splits/split.json")
    ap.add_argument("--phase", default="train")
    ap.add_argument("--n_cases", type=int, default=8)
    ap.add_argument("--draws", type=int, default=2, help="synthetic follow-ups per case")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_appearance", action="store_true", help="geometry only (no intensity change)")
    ap.add_argument("--out", default="runs_reg/vis_synthetic")
    return ap.parse_args()


def _slices(vol, c, view):
    """2D slice (rows = display vertical) through voxel c; array axes are (x=LR, y=AP, z=SI)."""
    if view == "axial":
        return vol[..., c[2]].T
    if view == "coronal":
        return vol[:, c[1], :].T
    return vol[c[0], :, :].T


def _aspect(spacing, view):
    sx, sy, sz = spacing
    return {"axial": sy / sx, "coronal": sz / sx, "sagittal": sz / sy}[view]


def _contours(ax, lab2d, dashed=False):
    for i, k in enumerate(ORGAN_IDS):
        m = lab2d == k
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=[COLORS(i)], linewidths=1.9,
                       linestyles="--" if dashed else "-")


def plot_pair(p, spacing, title, path):
    mi, fi, ml, fl, u = p["moving_img"], p["fixed_img"], p["moving_lab"], p["fixed_lab"], p["ddf"]
    pros = np.isin(ml, [4, 5])
    c = (np.argwhere(pros).mean(0) if pros.any() else np.array(ml.shape) / 2).astype(int)
    u_mm = u * np.asarray(spacing, np.float32)[:, None, None, None]
    mag = np.sqrt((u_mm ** 2).sum(0))
    lo, hi = np.percentile(mi, [1, 99])
    views = ["axial", "coronal", "sagittal"]
    inplane = {"axial": (0, 1), "coronal": (0, 2), "sagittal": (1, 2)}
    fig, axes = plt.subplots(3, 5, figsize=(20, 12))
    for r, v in enumerate(views):
        asp = _aspect(spacing, v)
        kw = dict(cmap="gray", vmin=lo, vmax=hi, origin="lower", aspect=asp)
        a = axes[r]
        a[0].imshow(_slices(mi, c, v), **kw); _contours(a[0], _slices(ml, c, v))
        a[1].imshow(_slices(fi, c, v), **kw); _contours(a[1], _slices(fl, c, v))
        a[2].imshow(_slices(fi, c, v), **kw); _contours(a[2], _slices(fl, c, v))
        _contours(a[2], _slices(ml, c, v), dashed=True)
        im = a[3].imshow(_slices(mag, c, v), cmap="magma", origin="lower", aspect=asp, vmin=0, vmax=max(mag.max(), 1e-3))
        fig.colorbar(im, ax=a[3], fraction=0.046, label="|u| mm")
        h, w = _slices(mag, c, v).shape
        st = max(1, min(h, w) // 16)
        yy, xx = np.mgrid[0:h:st, 0:w:st]
        d0, d1 = inplane[v]
        a[3].quiver(xx, yy, _slices(u[d0], c, v)[::st, ::st], _slices(u[d1], c, v)[::st, ::st],
                    color="cyan", angles="xy", scale_units="xy", scale=1, width=0.003)
        im = a[4].imshow(_slices(np.abs(fi - mi), c, v), cmap="viridis", origin="lower", aspect=asp)
        fig.colorbar(im, ax=a[4], fraction=0.046)
        a[0].set_ylabel(v)
    for j, t in enumerate(["moving (planning)", "fixed (synthetic follow-up)", "fixed + moving contours (dashed)",
                           "displacement |u| (mm), arrows in-plane (vox)", "|fixed - moving|"]):
        axes[0, j].set_title(t)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Line2D([], [], color=COLORS(i), label=ORGAN_ID_TO_NAME[k]) for i, k in enumerate(ORGAN_IDS)]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False)
    fig.suptitle(title, fontsize=9, family="monospace")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = SegDataset(args.data_dir, args.split, args.phase)
    idxs = np.random.default_rng(args.seed).choice(len(ds), min(args.n_cases, len(ds)), replace=False)
    for idx in idxs:
        img, lab, spacing = ds._load(int(idx))
        cid = ds.cases[int(idx)]["case_id"]
        for d in range(args.draws):
            rng = np.random.default_rng([args.seed, int(idx), d])
            p = make_synthetic_pair(img[0], lab[0], spacing, rng, change_appearance=not args.no_appearance)
            vox = float(np.prod(spacing)) / 1000.0   # ml per voxel
            vols = []
            for k in ORGAN_IDS:
                vm, vf = (p["moving_lab"] == k).sum() * vox, (p["fixed_lab"] == k).sum() * vox
                if vm > 0:
                    vols.append(f"{ORGAN_ID_TO_NAME[k][:12]} {vm:.1f}->{vf:.1f}ml ({100 * (vf / vm - 1):+.0f}%)")
            mag = np.sqrt(((p["ddf"] * np.asarray(spacing, np.float32)[:, None, None, None]) ** 2).sum(0))
            params = ", ".join(f"{k}={np.round(v, 2).tolist() if isinstance(v, (np.ndarray, list, tuple)) else (round(v, 3) if isinstance(v, float) else v)}"
                               for k, v in p["params"].items())
            title = (f"{cid} draw {d} | spacing {np.round(spacing, 2).tolist()} | fold {p['fold_fraction']:.2e} | "
                     f"|u| mean {mag.mean():.2f} p99 {np.percentile(mag, 99):.2f} max {mag.max():.2f} mm\n"
                     f"{params}\n" + " | ".join(vols))
            path = os.path.join(args.out, f"{cid}_draw{d}.png")
            plot_pair(p, spacing, title, path)
            print(path, flush=True)


if __name__ == "__main__":
    main()
