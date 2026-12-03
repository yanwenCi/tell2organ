"""Patient-level, site-stratified train/valid/test split (replaces the
filename-order split in the original mydataloader).

The original code sorted file names and took the first 80% for training, so
if names encode the institution, the test set is essentially the last
site(s). This script:
  * groups cases by patient (no patient appears in two splits),
  * stratifies by site so each site contributes ~the same fraction to each split,
  * writes splits/split.json, which every training/evaluation script reads.

Site / patient information, in order of preference:
  1. --metadata CSV with columns case_id, patient_id, site
  2. --site_regex / --patient_regex applied to case_id (first capture group)
  3. otherwise: each case is its own patient and site is unknown (a warning is
     printed together with the distribution of filename prefixes, to help you
     work out whether the names encode the site).

Usage:
    python -m scripts.make_split --data_dir ./data_preprocessed --metadata meta.csv
    python -m scripts.make_split --data_dir ./data_preprocessed --site_regex '^(\\d{3})'
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import list_cases, write_json  # noqa: E402


def allocate(n, fracs):
    """Largest-remainder allocation of n items to len(fracs) bins."""
    raw = np.asarray(fracs) * n
    base = np.floor(raw).astype(int)
    rem = n - base.sum()
    order = np.argsort(-(raw - base))
    base[order[:rem]] += 1
    return base


def make_split(case_ids, patient_of, site_of, fracs=(0.8, 0.1, 0.1), seed=0):
    rng = np.random.default_rng(seed)
    site_patients = defaultdict(set)
    for c in case_ids:
        site_patients[site_of[c]].add(patient_of[c])
    split_patients = {"train": [], "valid": [], "test": []}
    for site in sorted(site_patients):
        pats = sorted(site_patients[site])
        rng.shuffle(pats)
        n_tr, n_va, n_te = allocate(len(pats), fracs)
        # ensure every site with >=3 patients appears in valid and test
        if len(pats) >= 3:
            if n_va == 0:
                n_va, n_tr = 1, n_tr - 1
            if n_te == 0:
                n_te, n_tr = 1, n_tr - 1
        split_patients["train"] += pats[:n_tr]
        split_patients["valid"] += pats[n_tr:n_tr + n_va]
        split_patients["test"] += pats[n_tr + n_va:]
    out = {}
    for k, pats in split_patients.items():
        ps = set(pats)
        out[k] = sorted(c for c in case_ids if patient_of[c] in ps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data_preprocessed")
    ap.add_argument("--out", default="./splits/split.json")
    ap.add_argument("--metadata", default=None, help="CSV with case_id,patient_id,site")
    ap.add_argument("--site_regex", default=None)
    ap.add_argument("--patient_regex", default=None)
    ap.add_argument("--fracs", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    case_ids = [c["case_id"] for c in list_cases(args.data_dir)]
    patient_of = {c: c for c in case_ids}
    site_of = {c: "unknown" for c in case_ids}
    source = "none"

    if args.metadata:
        with open(args.metadata) as f:
            for row in csv.DictReader(f):
                cid = row["case_id"]
                if cid in patient_of:
                    patient_of[cid] = row.get("patient_id") or cid
                    site_of[cid] = row.get("site") or "unknown"
        missing = [c for c in case_ids if site_of[c] == "unknown"]
        if missing:
            print(f"WARNING: {len(missing)} cases missing from metadata, e.g. {missing[:3]}")
        source = "metadata"
    else:
        if args.site_regex:
            for c in case_ids:
                m = re.search(args.site_regex, c)
                site_of[c] = m.group(1) if m else "unknown"
            source = "regex"
        if args.patient_regex:
            for c in case_ids:
                m = re.search(args.patient_regex, c)
                patient_of[c] = m.group(1) if m else c

    if source == "none":
        print("WARNING: no site information given; split is patient-level random, NOT site-stratified.")
        for k in (2, 3, 4):
            cnt = Counter(c[:k] for c in case_ids)
            if 2 <= len(cnt) <= 20:
                print(f"  Filename prefixes of length {k}: {dict(sorted(cnt.items()))}")
        print("  If one of these matches the institutions, rerun with e.g. --site_regex '^(.{%d})'" % 3)

    split = make_split(case_ids, patient_of, site_of, tuple(args.fracs), args.seed)

    # report
    sites = sorted(set(site_of.values()))
    print(f"\n{'site':<12}" + "".join(f"{k:>8}" for k in split))
    for s in sites:
        print(f"{s:<12}" + "".join(f"{sum(site_of[c] == s for c in split[k]):>8}" for k in split))
    print(f"{'total':<12}" + "".join(f"{len(split[k]):>8}" for k in split))
    pats = {k: {patient_of[c] for c in v} for k, v in split.items()}
    assert not (pats["train"] & pats["test"]) and not (pats["train"] & pats["valid"]) \
        and not (pats["valid"] & pats["test"]), "patient leakage!"

    write_json({
        **split,
        "site_of": site_of,
        "patient_of": patient_of,
        "meta": {"source": source, "seed": args.seed, "fracs": args.fracs, "data_dir": args.data_dir},
    }, args.out)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
