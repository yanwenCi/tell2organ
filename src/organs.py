"""Label definitions shared by every script.

Label indices follow the original dataset annotation:
0 background, 1 bladder, 2 bone, 3 obturator internus, 4 peripheral zone,
5 transition zone, 6 rectum, 7 seminal vesicle, 8 neurovascular bundle.
"""
from typing import Dict, List, Tuple

ORGAN_LIST: List[Tuple[int, str]] = [
    (1, "Bladder"),
    (2, "Bone"),
    (3, "Obturator Internus"),
    (4, "Peripheral Zone"),
    (5, "Transition Zone"),
    (6, "Rectum"),
    (7, "Seminal Vesicle"),
    (8, "Neurovascular Bundle"),
]
ORGAN_IDS: List[int] = [k for k, _ in ORGAN_LIST]
ORGAN_ID_TO_NAME: Dict[int, str] = dict(ORGAN_LIST)
NUM_ORGANS = len(ORGAN_LIST)          # 8 foreground structures
NUM_CLASSES = NUM_ORGANS + 1          # incl. background

# Surface forms used to render prompts. The first entry of each list is the
# canonical name. Lists are split into "train" and "held-out" synonyms inside
# src/prompts.py so that language generalisation can be tested.
ORGAN_SYNONYMS: Dict[int, List[str]] = {
    1: ["bladder", "urinary bladder", "bladder wall and lumen", "vesica urinaria"],
    2: ["pelvic bones", "bone", "bony pelvis", "pelvic skeleton"],
    3: ["obturator internus", "obturator internus muscles", "obturator muscles", "internal obturator"],
    4: ["peripheral zone", "prostate peripheral zone", "PZ", "peripheral zone of the prostate"],
    5: ["transition zone", "prostate transition zone", "TZ", "central gland"],
    6: ["rectum", "rectal wall", "anorectum", "rectum and rectal lumen"],
    7: ["seminal vesicles", "seminal vesicle", "SV", "vesicular glands"],
    8: ["neurovascular bundles", "neurovascular bundle", "NVB", "periprostatic neurovascular bundles"],
}

# Clinically meaningful groups (used for multi-organ prompts in registration).
ORGAN_GROUPS: Dict[str, List[int]] = {
    "prostate": [4, 5],
    "prostate and seminal vesicles": [4, 5, 7],
    "organs at risk": [1, 6],
    "bladder and rectum": [1, 6],
    "bony anatomy": [2],
    "pelvic muscles": [3],
}


def safe_name(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_")
