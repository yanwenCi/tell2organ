"""Prompt templates and organ-subset enumeration.

The network never sees an organ ID in `text` mode: it sees a sentence
embedding produced by a frozen text encoder (see scripts/build_text_bank.py).
To test language generalisation, some templates, synonyms and organ
combinations are held out from training and only used at evaluation.
"""
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.organs import ORGAN_GROUPS, ORGAN_IDS, ORGAN_SYNONYMS

# {target} is replaced by a rendered organ phrase.
SEG_TEMPLATES_TRAIN = [
    "segment the {target}",
    "delineate the {target}",
    "contour the {target}",
    "show me the {target}",
    "outline the {target} on this MRI",
    "please segment the {target}",
    "find the {target}",
    "mask of the {target}",
]
SEG_TEMPLATES_HELDOUT = [
    "where is the {target}?",
    "highlight the {target} in this pelvic scan",
    "I need a contour of the {target}",
]

REG_TEMPLATES_TRAIN = [
    "align the {target}",
    "register the {target}",
    "match on the {target}",
    "prioritise alignment of the {target}",
    "propagate the contour of the {target}",
    "deform the planning scan to match the {target}",
    "focus the registration on the {target}",
    "warp so that the {target} overlaps",
]
REG_TEMPLATES_HELDOUT = [
    "I care most about the {target}, align it",
    "make sure the {target} is accurately aligned between fractions",
    "soft-tissue match on the {target}",
]
ALL_ORGANS_PHRASES_TRAIN = ["pelvic organs", "whole pelvic anatomy", "structures in the pelvis"]
ALL_ORGANS_PHRASES_HELDOUT = ["organs at risk and the target"]

# Synonym index >= this value is held out (index 0 = canonical name).
N_TRAIN_SYNONYMS = 3

# Organ pairs whose *combination* is never seen in training.
HELDOUT_COMBINATIONS: List[Tuple[int, ...]] = [(1, 7), (3, 6), (2, 8)]


def join_phrases(parts: Sequence[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def organ_mask(organs: Sequence[int]) -> np.ndarray:
    m = np.zeros(len(ORGAN_IDS), dtype=np.float32)
    for k in organs:
        m[ORGAN_IDS.index(k)] = 1.0
    return m


def enumerate_subsets(max_size: int = 3) -> List[Tuple[int, ...]]:
    subsets: List[Tuple[int, ...]] = []
    for r in range(1, max_size + 1):
        subsets.extend(combinations(ORGAN_IDS, r))
    return subsets


def build_prompt_rows(task: str, max_subset: int = 3) -> List[Dict]:
    """Return a list of prompt rows: text, organ mask, held-out flag, metadata.

    task = "seg": single organs only.
    task = "reg": single organs, organ subsets up to `max_subset`, named groups
                  and "all organs".
    """
    if task == "seg":
        tmpl_tr, tmpl_ho = SEG_TEMPLATES_TRAIN, SEG_TEMPLATES_HELDOUT
        subsets = [(k,) for k in ORGAN_IDS]
    elif task == "reg":
        tmpl_tr, tmpl_ho = REG_TEMPLATES_TRAIN, REG_TEMPLATES_HELDOUT
        subsets = enumerate_subsets(max_subset)
    else:
        raise ValueError(task)

    rows: List[Dict] = []

    def add(text, organs, heldout, kind):
        rows.append({
            "text": text,
            "organs": list(organs),
            "mask": organ_mask(organs).tolist(),
            "heldout": bool(heldout),
            "kind": kind,
        })

    templates = [(t, False) for t in tmpl_tr] + [(t, True) for t in tmpl_ho]

    for subset in subsets:
        combo_heldout = tuple(sorted(subset)) in HELDOUT_COMBINATIONS
        # canonical names + train synonyms + held-out synonyms (only for singles,
        # to keep the bank size manageable)
        if len(subset) == 1:
            syn_lists = [(s, i >= N_TRAIN_SYNONYMS) for i, s in enumerate(ORGAN_SYNONYMS[subset[0]])]
            for t, t_ho in templates:
                for syn, s_ho in syn_lists:
                    add(t.format(target=syn), subset, t_ho or s_ho, "single")
        else:
            phrase = join_phrases([ORGAN_SYNONYMS[k][0] for k in subset])
            for t, t_ho in templates:
                add(t.format(target=phrase), subset, t_ho or combo_heldout, f"subset{len(subset)}")

    if task == "reg":
        for name, organs in ORGAN_GROUPS.items():
            for t, t_ho in templates:
                add(t.format(target=name), organs, t_ho, "group")
        all_organs = list(ORGAN_IDS)
        for t, t_ho in templates:
            for p in ALL_ORGANS_PHRASES_TRAIN:
                add(t.format(target=p), all_organs, t_ho, "all")
            for p in ALL_ORGANS_PHRASES_HELDOUT:
                add(t.format(target=p), all_organs, True, "all")
        # A clinically common phrasing without a template:
        add("bone match", [2], False, "group")
        add("rigid bony registration", [2], True, "group")
    return rows


class PromptBank:
    """Holds prompt rows and their (pre-computed) embeddings.

    Sampling is done with an explicit numpy Generator so it is reproducible.
    """

    def __init__(self, rows: List[Dict], embeddings: np.ndarray):
        assert len(rows) == embeddings.shape[0]
        self.rows = rows
        self.emb = embeddings.astype(np.float32)
        self.masks = np.asarray([r["mask"] for r in rows], dtype=np.float32)
        self.heldout = np.asarray([r["heldout"] for r in rows], dtype=bool)
        self.kind = np.asarray([r["kind"] for r in rows])

    @property
    def dim(self) -> int:
        return self.emb.shape[1]

    @classmethod
    def load(cls, npz_path: str) -> "PromptBank":
        import json
        z = np.load(npz_path, allow_pickle=False)
        rows = json.loads(str(z["rows_json"]))
        bank = cls(rows, z["embeddings"])
        bank.meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
        return bank

    def indices(self, organs: Sequence[int] = None, heldout: bool = None, kind: str = None) -> np.ndarray:
        sel = np.ones(len(self.rows), dtype=bool)
        if organs is not None:
            sel &= np.all(self.masks == organ_mask(organs)[None], axis=1)
        if heldout is not None:
            sel &= self.heldout == heldout
        if kind is not None:
            sel &= self.kind == kind
        return np.nonzero(sel)[0]

    def sample_for_organ(self, organ: int, rng: np.random.Generator, heldout: bool = False) -> int:
        idx = self.indices(organs=[organ], heldout=heldout)
        if idx.size == 0:
            raise ValueError(f"No prompt rows for organ {organ} (heldout={heldout})")
        return int(rng.choice(idx))

    def sample_reg(self, rng: np.random.Generator, p_all: float = 0.25) -> int:
        """Sample a training prompt for registration: 'all organs' with prob
        p_all, otherwise a uniformly chosen non-'all' training row."""
        if rng.random() < p_all:
            idx = self.indices(heldout=False, kind="all")
        else:
            # pick the prompt *type* uniformly first, so 3-organ subsets (the most
            # numerous rows) do not dominate training
            kinds = sorted({k for k in self.kind[~self.heldout] if k != "all"})
            kind = kinds[int(rng.integers(len(kinds)))]
            idx = self.indices(heldout=False, kind=kind)
        return int(rng.choice(idx))

    def canonical(self, organs: Sequence[int], kind: str = None) -> int:
        """First training row matching exactly these organs (deterministic)."""
        idx = self.indices(organs=organs, heldout=False, kind=kind)
        if idx.size == 0:
            idx = self.indices(organs=organs)
        return int(idx[0])
