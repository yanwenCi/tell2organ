"""Language instructions for registration: three tasks, one clause parser.

An instruction is a SET of clauses (short sentences), e.g.
    "keep the prostate rigid" + "bladder much emptier than at planning" + "ignore rectal gas".
Each clause sets some fields of a structured DEFORMATION PROGRAM c (FIELDS below); fields no
clause mentions keep their defaults. The language head (src/reg_models.py:LanguageHead)
parses every clause separately into (values, gates) over the fields, so clauses of
different tasks compose freely and the parse can be checked field by field.

Task 1  deform  how each organ may deform; always changes the field and can be checked
                directly (rigidity / Jacobian / interface shear):
                  stiff_<region>  in [0,1]  0 = free, 1 = rigid       (rigidity penalty)
                  slide_<iface>   in {0,1}  sliding allowed at the organ interface
                                            (smoothness relaxed in a band at the interface)
Task 2  prior   prior knowledge of the motion (therapist, treatment log, a look at the scan);
                generated automatically from the simulator / labels of each training pair:
                  prior_bladder   log bladder volume ratio (fixed / moving)
                  prior_rectum    log rectum volume ratio
                  prior_shift_a   patient shift along array axis a, cm (forward motion of the
                                  anatomy, RAS: axis0 L->R, axis1 P->A, axis2 I->S)
Task 3  trust   which regions to trust or ignore:
                  trust_<region|gas|catheter> in [0,1]  1 normal, 0.5 low confidence, 0 ignore
                (spatial weight on image similarity; the regulariser is raised there instead)

Continuous quantities are put into bins (text says "much emptier", not "0.57"), and the
program stores the bin's representative value, the same at training and test time.
"""
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.stiffness import REGION_NAMES

TASKS = ["deform", "prior", "trust"]

INTERFACES: Dict[str, tuple] = {
    "prostate_rectum": ("prostate", "rectum"),
    "bladder_prostate": ("bladder", "prostate"),
    "rectum_seminal_vesicles": ("rectum", "seminal_vesicles"),
}
INTERFACE_NAMES = list(INTERFACES)
ARTEFACTS = ["gas", "catheter"]
TRUST_TARGETS = REGION_NAMES + ARTEFACTS

# (name, task, default, bounded in [0,1])
FIELDS = ([(f"stiff_{r}", "deform", 0.0, True) for r in REGION_NAMES]
          + [(f"slide_{i}", "deform", 0.0, True) for i in INTERFACE_NAMES]
          + [("prior_bladder", "prior", 0.0, False), ("prior_rectum", "prior", 0.0, False)]
          + [(f"prior_shift_{a}", "prior", 0.0, False) for a in range(3)]
          + [(f"trust_{t}", "trust", 1.0, True) for t in TRUST_TARGETS])
FIELD_NAMES = [f[0] for f in FIELDS]
FIDX = {n: i for i, n in enumerate(FIELD_NAMES)}
FIELD_TASK = np.array([TASKS.index(f[1]) for f in FIELDS])
DEFAULTS = np.array([f[2] for f in FIELDS], np.float32)
BOUNDED = np.array([f[3] for f in FIELDS], bool)
NUM_FIELDS = len(FIELDS)

# ------------------------------------------------------------------ phrases
# region: (training synonyms, held-out synonyms)
REGION_PHRASES = {
    "prostate": (["prostate", "prostate gland"], ["prostatic gland"]),
    "seminal_vesicles": (["seminal vesicles", "SVs"], ["vesicular glands"]),
    "bladder": (["bladder", "urinary bladder"], ["vesica"]),
    "rectum": (["rectum", "rectal wall"], ["anorectum"]),
    "bone": (["pelvic bones", "bony pelvis"], ["pelvic skeleton"]),
    "obturator": (["obturator internus muscles", "obturator muscles"], ["internal obturators"]),
    "nvb": (["neurovascular bundles", "NVB"], ["periprostatic neurovascular bundles"]),
}

# stiffness level: (training templates, held-out templates)
STIFF_LEVELS = {
    1.0: (["keep the {r} rigid", "treat the {r} as a rigid body", "the {r} should move rigidly",
           "do not deform the {r}"],
          ["the {r} must stay rigid between fractions", "rigid match on the {r}"]),
    0.7: (["keep the {r} nearly rigid", "only allow small deformations of the {r}", "the {r} should be stiff"],
          ["the {r} may deform only slightly"]),
    0.4: (["allow moderate deformation of the {r}", "the {r} may deform somewhat"],
          ["partially constrain the {r}"]),
    0.0: (["allow the {r} to deform freely", "the {r} can deform freely", "no constraint on the {r}"],
          ["let the {r} change shape as needed"]),
}
SLIDE_TEMPLATES = {
    1: (["let the {a} slide along the {b}", "allow sliding between the {a} and the {b}",
         "the {a} may slide past the {b}"],
        ["permit sliding motion where the {a} meets the {b}"]),
    0: (["no sliding between the {a} and the {b}", "the {a} and the {b} move together"],
        ["do not let the {a} slide against the {b}"]),
}

# volume-ratio bins: (upper bound, representative ratio, training phrases, held-out phrases)
BLADDER_BINS = [
    (0.6, 0.5, ["bladder much emptier than at planning", "the bladder is much less full than in the planning scan",
                "patient has a nearly empty bladder today"], ["bladder volume clearly reduced since planning"]),
    (0.85, 0.72, ["bladder emptier than at planning", "the bladder is a little less full than at planning"],
     ["slightly reduced bladder filling"]),
    (1.18, 1.0, ["bladder filling similar to planning", "bladder about as full as at planning"],
     ["bladder volume unchanged"]),
    (1.6, 1.35, ["bladder fuller than at planning", "the bladder is a bit more full than in the planning scan"],
     ["slightly increased bladder filling"]),
    (np.inf, 1.8, ["bladder much fuller than at planning", "the bladder is much more full than in the planning scan"],
     ["bladder volume clearly increased since planning"]),
]
RECTUM_BINS = [
    (0.85, 0.75, ["rectum emptier than at planning", "less rectal filling than at planning"],
     ["the rectum has emptied since planning"]),
    (1.15, 1.0, ["rectal filling similar to planning", "rectum unchanged since planning"],
     ["no change in rectal filling"]),
    (1.5, 1.3, ["rectum distended", "more rectal filling than at planning", "rectum distended with gas"],
     ["the rectum is somewhat dilated"]),
    (np.inf, 1.7, ["rectum very distended", "rectum heavily distended with gas"], ["marked rectal distension"]),
]
SHIFT_MAGS = [1, 2, 3, 5, 7, 10]                       # mm
SHIFT_DIRS = [(0, +1, "to the right"), (0, -1, "to the left"), (1, +1, "anteriorly"),
              (1, -1, "posteriorly"), (2, +1, "superiorly"), (2, -1, "inferiorly")]
SHIFT_TEMPLATES = (["patient shifted about {m} mm {d}", "set-up shift of roughly {m} mm {d}"],
                   ["the patient moved approximately {m} mm {d}"])

TRUST_ARTEFACT = {
    "gas": (["ignore rectal gas", "rectal gas present, do not rely on the image there",
             "mask out the gas in the rectum"], ["disregard the air pocket in the rectum"]),
    "catheter": (["exclude the catheter", "ignore the urinary catheter", "mask out the Foley catheter"],
                 ["disregard the catheter and its balloon"]),
}
TRUST_ORGAN = {
    0.0: (["ignore the image in the {r}", "do not trust the {r} intensities"],
          ["disregard the {r}, the image there is unreadable"]),
    0.5: (["low confidence in the {r}", "poor visibility of the {r}"], ["the {r} can hardly be seen on this scan"]),
}


def _bin(vr: float, bins) -> int:
    for i, b in enumerate(bins):
        if vr < b[0]:
            return i
    return len(bins) - 1


def build_clause_rows() -> List[Dict]:
    """Every clause the bank contains: text, task, key (what it means), heldout flag, fields it sets."""
    rows: List[Dict] = []

    def add(text, task, key, fields, heldout):
        rows.append({"text": text, "task": task, "key": key, "fields": fields, "heldout": bool(heldout)})

    def variants(tmpl_pair, phrase_pair=None):
        """(template, synonym, heldout) combinations; held out if template or synonym is."""
        tr, ho = tmpl_pair
        out = []
        for t, t_ho in [(t, False) for t in tr] + [(t, True) for t in ho]:
            if phrase_pair is None:
                out.append((t, None, t_ho))
            else:
                ptr, pho = phrase_pair
                out += [(t, p, t_ho) for p in ptr] + [(t, p, True) for p in pho]
        return out

    for r in REGION_NAMES:
        for lvl, tmpl in STIFF_LEVELS.items():
            for t, p, ho in variants(tmpl, REGION_PHRASES[r]):
                add(t.format(r=p), "deform", f"stiff|{r}|{lvl:g}", {f"stiff_{r}": lvl}, ho)
    for iname, (a, b) in INTERFACES.items():
        pa, pb = REGION_PHRASES[a][0][0], REGION_PHRASES[b][0][0]
        for flag, tmpl in SLIDE_TEMPLATES.items():
            for t, _, ho in variants(tmpl):
                for x, y in ((pa, pb), (pb, pa)):
                    add(t.format(a=x, b=y), "deform", f"slide|{iname}|{flag}", {f"slide_{iname}": float(flag)}, ho)
    for i, (_, rep, tr, ho) in enumerate(BLADDER_BINS):
        for t, t_ho in [(t, False) for t in tr] + [(t, True) for t in ho]:
            add(t, "prior", f"bladder|{i}", {"prior_bladder": float(np.log(rep))}, t_ho)
    for i, (_, rep, tr, ho) in enumerate(RECTUM_BINS):
        for t, t_ho in [(t, False) for t in tr] + [(t, True) for t in ho]:
            add(t, "prior", f"rectum|{i}", {"prior_rectum": float(np.log(rep))}, t_ho)
    for m in SHIFT_MAGS:
        for axis, sign, d in SHIFT_DIRS:
            vals = {f"prior_shift_{a}": (sign * m / 10.0 if a == axis else 0.0) for a in range(3)}
            for t, _, ho in variants(SHIFT_TEMPLATES):
                add(t.format(m=m, d=d), "prior", f"shift|{axis}|{sign}|{m}", vals, ho)
    for art, tmpl in TRUST_ARTEFACT.items():
        for t, _, ho in variants(tmpl):
            add(t, "trust", f"trust|{art}|0", {f"trust_{art}": 0.0}, ho)
    for r in REGION_NAMES:
        for lvl, tmpl in TRUST_ORGAN.items():
            for t, p, ho in variants(tmpl, REGION_PHRASES[r]):
                add(t.format(r=p), "trust", f"trust|{r}|{lvl:g}", {f"trust_{r}": lvl}, ho)
    return rows


def row_targets(rows: Sequence[Dict]):
    """(N, F) values (defaults where not set) and (N, F) gates for the parse loss."""
    vals = np.tile(DEFAULTS, (len(rows), 1))
    gates = np.zeros((len(rows), NUM_FIELDS), np.float32)
    for i, r in enumerate(rows):
        for name, v in r["fields"].items():
            vals[i, FIDX[name]] = v
            gates[i, FIDX[name]] = 1.0
    return vals.astype(np.float32), gates


# ------------------------------------------------------------------ sampling from pair metadata

@dataclass
class InstructionConfig:
    p_empty: float = 0.15          # no text at all
    p_deform: float = 0.6
    max_deform: int = 3
    p_slide: float = 0.2           # a deform clause is about sliding (else stiffness)
    prostate_weight: float = 3.0   # prostate is picked this much more often for stiffness clauses
    p_prior: float = 0.5
    p_mention_artefact: float = 0.7
    p_spurious_trust: float = 0.1  # a low-confidence clause about an organ that is not degraded
    max_clauses: int = 6


def prior_keys(meta: Dict) -> List[str]:
    """Truthful prior clauses for a pair. meta: bladder_vr, rectum_vr (nan if unknown), shift_mm (3,) or None."""
    keys = []
    if np.isfinite(meta.get("bladder_vr", np.nan)):
        keys.append(f"bladder|{_bin(meta['bladder_vr'], BLADDER_BINS)}")
    if np.isfinite(meta.get("rectum_vr", np.nan)):
        keys.append(f"rectum|{_bin(meta['rectum_vr'], RECTUM_BINS)}")
    t = meta.get("shift_mm")
    if t is not None:
        t = np.asarray(t, float)
        a = int(np.argmax(np.abs(t)))
        if abs(t[a]) >= 0.75:
            m = min(SHIFT_MAGS, key=lambda v: abs(v - abs(t[a])))
            keys.append(f"shift|{a}|{int(np.sign(t[a]))}|{m}")
    return keys


def wrong_prior_keys(meta: Dict) -> List[str]:
    """Deliberately wrong priors (opposite bin / opposite direction), for the wrong-text control."""
    out = []
    for k in prior_keys(meta):
        p = k.split("|")
        if p[0] in ("bladder", "rectum"):
            n = len(BLADDER_BINS if p[0] == "bladder" else RECTUM_BINS)
            i = int(p[1])
            j = n - 1 - i if n - 1 - i != i else 0
            out.append(f"{p[0]}|{j}")
        else:
            out.append(f"shift|{p[1]}|{-int(p[2])}|{p[3]}")
    return out


def sample_instruction(rng: np.random.Generator, meta: Dict, cfg: InstructionConfig = InstructionConfig()) -> List[str]:
    """Clause keys for one training pair. meta additionally: gas, catheter (bool), degraded (list of regions)."""
    if rng.random() < cfg.p_empty:
        return []
    keys: List[str] = []
    if rng.random() < cfg.p_deform:
        w = np.array([cfg.prostate_weight if r == "prostate" else 1.0 for r in REGION_NAMES])
        for _ in range(int(rng.integers(1, cfg.max_deform + 1))):
            if rng.random() < cfg.p_slide:
                i = INTERFACE_NAMES[int(rng.integers(len(INTERFACE_NAMES)))]
                keys.append(f"slide|{i}|{int(rng.random() < 0.7)}")
            else:
                r = REGION_NAMES[int(rng.choice(len(REGION_NAMES), p=w / w.sum()))]
                lvl = list(STIFF_LEVELS)[int(rng.integers(len(STIFF_LEVELS)))]
                keys.append(f"stiff|{r}|{lvl:g}")
    if rng.random() < cfg.p_prior:
        pk = prior_keys(meta)
        if pk:
            n = int(rng.integers(1, len(pk) + 1))
            keys += [pk[i] for i in rng.choice(len(pk), n, replace=False)]
    for art in ARTEFACTS:
        if meta.get(art, False) and rng.random() < cfg.p_mention_artefact:
            keys.append(f"trust|{art}|0")
    for r in meta.get("degraded", []):
        if rng.random() < cfg.p_mention_artefact:
            keys.append(f"trust|{r}|{rng.choice([0.0, 0.5]):g}")
    if rng.random() < cfg.p_spurious_trust:
        keys.append(f"trust|{REGION_NAMES[int(rng.integers(len(REGION_NAMES)))]}|0.5")
    # one clause per field: a later clause about the same thing replaces an earlier one
    keys = list({k.rsplit("|", 1)[0] if not k.startswith("shift") else "shift": k for k in keys}.values())
    rng.shuffle(keys)
    return keys[: cfg.max_clauses]


# ------------------------------------------------------------------ bank

class InstructionBank:
    """Clause rows + frozen sentence embeddings (scripts/build_instruction_bank.py)."""

    def __init__(self, rows: List[Dict], emb: np.ndarray, meta: Optional[Dict] = None):
        self.rows, self.emb, self.meta = rows, emb.astype(np.float32), meta or {}
        self.values, self.gates = row_targets(rows)
        self.heldout = np.array([r["heldout"] for r in rows], bool)
        self.task = np.array([TASKS.index(r["task"]) for r in rows])
        self._by_key: Dict[str, Dict[bool, List[int]]] = {}
        for i, r in enumerate(rows):
            self._by_key.setdefault(r["key"], {False: [], True: []})[r["heldout"]].append(i)
        self._by_text = {r["text"]: i for i, r in enumerate(rows)}
        if self.meta.get("fields") not in (None, FIELD_NAMES):
            raise ValueError("bank was built with a different field layout; rebuild it")

    @property
    def dim(self) -> int:
        return self.emb.shape[1]

    @classmethod
    def load(cls, path: str) -> "InstructionBank":
        z = np.load(path, allow_pickle=False)
        return cls(json.loads(str(z["rows_json"])), z["embeddings"], json.loads(str(z["meta_json"])))

    def row_for_key(self, key: str, rng: np.random.Generator, heldout: bool = False) -> int:
        cand = self._by_key[key][heldout] or self._by_key[key][not heldout]
        return int(rng.choice(cand))

    def find(self, text: str) -> int:
        if text not in self._by_text:
            raise KeyError(f"clause not in bank: {text!r}")
        return self._by_text[text]

    def program(self, idx: Sequence[int]):
        """Ground-truth program of a clause set: (values (F,), specified (F,)). Later clauses win."""
        c, spec = DEFAULTS.copy(), np.zeros(NUM_FIELDS, np.float32)
        for i in idx:
            g = self.gates[i] > 0
            c[g], spec[g] = self.values[i][g], 1.0
        return c, spec

    def batch(self, clause_idx: List[List[int]], max_clauses: int):
        """Pad clause sets -> emb (B,M,D), mask (B,M), row ids (B,M) (-1 = pad), program (B,F), spec (B,F)."""
        B, M = len(clause_idx), max(max_clauses, 1)
        emb = np.zeros((B, M, self.dim), np.float32)
        mask = np.zeros((B, M), np.float32)
        ids = -np.ones((B, M), np.int64)
        prog = np.zeros((B, NUM_FIELDS), np.float32)
        spec = np.zeros((B, NUM_FIELDS), np.float32)
        for b, idx in enumerate(clause_idx):
            idx = list(idx)[:M]
            for m, i in enumerate(idx):
                emb[b, m], mask[b, m], ids[b, m] = self.emb[i], 1.0, i
            prog[b], spec[b] = self.program(idx)
        return emb, mask, ids, prog, spec


def describe_program(c: np.ndarray, spec: np.ndarray, thr: float = 0.5) -> str:
    """Human-readable parse, e.g. 'stiff_prostate=0.98 prior_bladder=-0.69'."""
    return " ".join(f"{FIELD_NAMES[i]}={c[i]:.2f}" for i in range(NUM_FIELDS) if spec[i] >= thr) or "(nothing)"


# ------------------------------------------------------------------ model helpers (torch)

def parse_texts(model, bank: InstructionBank, clause_sets: Sequence[Sequence], device):
    """Run the language head on clause sets (each a list of clause texts or bank row ids).
    Returns program (B,F), specified (B,F) as torch tensors on device."""
    import torch
    idx = [[bank.find(t) if isinstance(t, str) else int(t) for t in cs] for cs in clause_sets]
    emb, mask, _, _, _ = bank.batch(idx, max(1, max(len(i) for i in idx)))
    c, spec, _, _ = model.parse(torch.from_numpy(emb).to(device), torch.from_numpy(mask).to(device))
    return c.float(), spec.float()


def parse_report(model, bank: InstructionBank, device, batch: int = 512) -> Dict:
    """Score the language head on every bank clause, split by train / held-out wording:
      routing   the task with the largest total gate is the clause's task
      exact     the set of fields with gate > 0.5 is exactly the clause's set
      mae       mean |value - target| over the clause's fields (prior shift in cm, log ratios)"""
    import torch
    out: Dict = {}
    with torch.no_grad():
        G, V = [], []
        for s in range(0, len(bank.rows), batch):
            ids = list(range(s, min(s + batch, len(bank.rows))))
            v, gl = model.language.parse_clauses(torch.from_numpy(bank.emb[ids])[:, None].to(device))
            G.append(torch.sigmoid(gl[:, 0]).float().cpu().numpy())
            V.append(v[:, 0].float().cpu().numpy())
    G, V = np.concatenate(G), np.concatenate(V)
    task_score = np.stack([G[:, FIELD_TASK == t].sum(1) for t in range(len(TASKS))], 1)
    routed = task_score.argmax(1) == bank.task
    exact = ((G > 0.5) == (bank.gates > 0.5)).all(1)
    err = np.abs(V - bank.values) * bank.gates
    mae = err.sum(1) / np.clip(bank.gates.sum(1), 1, None)
    for split, sel in (("train", ~bank.heldout), ("heldout", bank.heldout)):
        out[split] = {}
        for t, name in enumerate(TASKS):
            m = sel & (bank.task == t)
            if m.any():
                out[split][name] = {"n": int(m.sum()), "routing": float(routed[m].mean()),
                                    "exact": float(exact[m].mean()), "mae": float(mae[m].mean())}
    return out
