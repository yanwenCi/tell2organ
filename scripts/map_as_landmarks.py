"""Map the AS landmarks into the grids the registration models are evaluated on.

The landmarks exist in the ORIGINAL scanner space, next to each axial T2:
    <raw>/Patient<P>/Visit<V>/T2/landmarks.nii.gz      (label k = landmark k)
so nothing has to be inverted from the cropped AS-morph-interp-ver copies. Every step of our
own preprocessing keeps a correct world affine (scripts/preprocess_longitudinal.py: RAS
reorientation, resampling, centre crop -> data_longitudinal/AS/AS<PPP>_v<VV>_img.nii.gz), so

    world (mm)       = A_landmark_file @ voxel centroid of label k
    processed index  = inv(A_processed_case) @ world

For a pre-aligned pair (scripts/prealign_longitudinal.py), the moving scan was translated by
`shift` voxels on the fixed grid (out(x) = in(x - shift)), so a moving landmark sits at
processed index + shift in <pair_id>_moving_img.nii.gz.

Outputs
  <out_dir>/landmarks_AS.csv          case_id, landmark, world mm, processed index, inside grid
  <out_dir>/<pairs stem>_landmarks.csv  one row per pair and shared landmark: moving / fixed
                                      index in the arrays the pairs csv points to, spacing,
                                      identity TRE (mm)
  <out_dir>/vis/<case_id>_ldmk.nii.gz   (--vis) small labelled spheres on the processed grid, to
                                      check the mapping over the processed T2 in ITK-SNAP

--check_processed compares the original landmarks with the AS-morph-interp-ver copies
(Patient<P>-Visit<V-1>-T2-ldmark-<k>.npy, 0.7 mm isotropic): the inter-landmark distance
matrices must agree if label k of the original is ldmark-k of the copy (a crop + resample
keeps distances). It loads the small .npy masks, so run it on a compute node.

python -m scripts.map_as_landmarks \
    --pairs data_longitudinal/AS_seg_mc/AS_baseline_prealign.csv \
            data_longitudinal/AS_seg_mc/AS_consecutive_prealign.csv --vis --check_processed
"""
import argparse
import csv
import itertools
import os
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import spacing_from_affine  # noqa: E402


def landmark_centroids(path):
    """{landmark id: world mm} from a label map (one label per landmark)."""
    img = nib.load(path)
    lab = np.rint(np.asanyarray(img.dataobj)).astype(np.int32)
    if lab.ndim == 4:
        lab = lab[..., 0]
    ids = [int(k) for k in np.unique(lab) if k > 0]
    note = ""
    if len(ids) == 1:
        # a binary mask with several blobs: the blob order is not a correspondence across visits
        cc, n = ndimage.label(lab > 0)
        if n > 1:
            lab, ids = cc, list(range(1, n + 1))
            note = f"binary mask with {n} blobs: ids are raster order, NOT matched across visits"
    cents = ndimage.center_of_mass(np.ones_like(lab), lab, ids)
    aff = img.affine
    out = {k: (aff @ np.r_[c, 1.0])[:3] for k, c in zip(ids, cents)}
    return out, note


def world_to_index(aff, xyz):
    return (np.linalg.inv(aff) @ np.r_[xyz, 1.0])[:3]


def check_processed(proc_dir, pid, vid, world):
    """Distance-matrix agreement between the original landmarks and the 0.7 mm cropped copies."""
    files = sorted(Path(proc_dir).glob(f"Patient{pid}-Visit{vid - 1}-T2-ldmark-*.npy"))
    if not files:
        return "no processed copy"
    proc = {}
    for f in files:
        k = int(re.search(r"ldmark-(\d+)\.npy$", f.name).group(1))
        m = np.load(f)
        if m.any():
            proc[k] = np.argwhere(m).mean(0) * 0.7
    common = sorted(set(proc) & set(world))
    if len(common) < 2:
        return f"processed ids {sorted(proc)}, original ids {sorted(world)}: < 2 shared"
    err = [abs(np.linalg.norm(world[a] - world[b]) - np.linalg.norm(proc[a] - proc[b]))
           for a, b in itertools.combinations(common, 2)]
    return (f"{len(proc)} processed / {len(world)} original landmarks, inter-landmark distance "
            f"mismatch median {np.median(err):.2f} mm, max {np.max(err):.2f} mm")


def write_vis(path, ref_path, idx, radius=2):
    ref = nib.load(ref_path)
    out = np.zeros(ref.shape[:3], np.uint8)
    for k, p in idx.items():
        lo = np.maximum(np.floor(p - radius).astype(int), 0)
        hi = np.minimum(np.ceil(p + radius).astype(int) + 1, out.shape)
        if np.any(hi <= lo):
            continue
        sub = np.indices(hi - lo).reshape(3, -1).T + lo
        sub = sub[np.linalg.norm(sub - p, axis=1) <= radius]
        out[tuple(sub.T)] = k
    img = nib.Nifti1Image(out, ref.affine)
    img.set_data_dtype(np.uint8)
    nib.save(img, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="./data_longitudinal/AS/manifest.csv",
                    help="from scripts/preprocess_longitudinal.py: case_id, patient, visit, source T2")
    ap.add_argument("--proc_dir", default="./data_longitudinal/AS", help="processed AS<PPP>_v<VV>_img.nii.gz")
    ap.add_argument("--pairs", nargs="*", default=[], help="pairs csv(s), plain or _prealign")
    ap.add_argument("--out_dir", default="./data_longitudinal/AS_landmarks")
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--check_processed", action="store_true")
    ap.add_argument("--morph_dir",
                    default="/projects/u6aah/wen/ProstateDatasets/AS-morph-interp-ver/0.7-0.7-0.7-64-64-51/images")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) landmarks per case, in world mm and processed index
    cases = {}
    rows = []
    for r in csv.DictReader(open(args.manifest)):
        lm = os.path.join(os.path.dirname(r["source"]), "landmarks.nii.gz")
        if not os.path.isfile(lm):
            continue
        cid = r["case_id"]
        world, note = landmark_centroids(lm)
        proc_path = os.path.join(args.proc_dir, f"{cid}_img.nii.gz")
        pimg = nib.load(proc_path)                         # header only
        shape = np.asarray(pimg.shape[:3])
        idx = {k: world_to_index(pimg.affine, w) for k, w in world.items()}
        cases[cid] = dict(patient=int(r["patient"]), world=world, idx=idx, aff=pimg.affine, ref=proc_path)
        for k in sorted(world):
            p = idx[k]
            rows.append({"case_id": cid, "landmark": k,
                         **{f"world_{a}": f"{v:.2f}" for a, v in zip("xyz", world[k])},
                         **{f"idx_{a}": f"{v:.2f}" for a, v in zip("ijk", p)},
                         "inside": int(np.all(p >= 0) and np.all(p <= shape - 1))})
        msg = f"{cid}: {len(world)} landmarks, {sum(r_['inside'] for r_ in rows if r_['case_id'] == cid)} inside grid"
        if note:
            msg += f"  WARNING {note}"
        if args.check_processed:
            msg += "  | " + check_processed(args.morph_dir, int(r["patient"]), int(r["visit"]), world)
        print(msg, flush=True)
        if args.vis:
            os.makedirs(os.path.join(args.out_dir, "vis"), exist_ok=True)
            write_vis(os.path.join(args.out_dir, "vis", f"{cid}_ldmk.nii.gz"), proc_path, idx)
    if not rows:
        sys.exit("no landmarks.nii.gz next to any source T2 in the manifest")
    with open(os.path.join(args.out_dir, "landmarks_AS.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 2) per pair: moving / fixed landmark indices in the arrays the pairs csv points to
    for pairs in args.pairs:
        out = []
        for r in csv.DictReader(open(pairs)):
            mid, fid = r["pair_id"].split("_to_")
            if mid not in cases or fid not in cases:
                continue
            mv, fx = cases[mid], cases[fid]
            sp = spacing_from_affine(fx["aff"])
            if "shift_mm_x" in r:      # pre-aligned: moving resampled on the fixed grid, shifted
                shift = np.array([float(r[f"shift_mm_{a}"]) for a in "xyz"]) / sp
                msp = sp
            else:                      # plain pair: moving array on its own grid
                shift = np.zeros(3)
                msp = spacing_from_affine(mv["aff"])
            for k in sorted(set(mv["idx"]) & set(fx["idx"])):
                pm, pf = mv["idx"][k] + shift, fx["idx"][k]
                out.append({"pair_id": r["pair_id"], "landmark": k,
                            **{f"mov_{a}": f"{v:.2f}" for a, v in zip("ijk", pm)},
                            **{f"fix_{a}": f"{v:.2f}" for a, v in zip("ijk", pf)},
                            **{f"sp_{a}": f"{v:.4f}" for a, v in zip("ijk", sp)},
                            "tre_identity_mm": f"{np.linalg.norm((pm - pf) * sp):.2f}"})
            if not np.allclose(msp, sp, rtol=0.05):
                print(f"  {r['pair_id']}: moving/fixed spacing differ, identity TRE uses the fixed spacing")
        dst = os.path.join(args.out_dir, f"{Path(pairs).stem}_landmarks.csv")
        if not out:
            print(f"{pairs}: no pair with landmarks in both visits")
            continue
        with open(dst, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
        tre = np.array([float(o["tre_identity_mm"]) for o in out])
        print(f"{Path(pairs).stem}: {len({o['pair_id'] for o in out})} pairs, {len(out)} landmark pairs, "
              f"identity TRE median {np.median(tre):.2f} mm (mean {tre.mean():.2f}) -> {dst}")


if __name__ == "__main__":
    main()
