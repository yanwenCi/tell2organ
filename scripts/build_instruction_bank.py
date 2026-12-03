"""Pre-compute the instruction clause bank (src/instructions.py) with frozen sentence embeddings.

python -m scripts.build_instruction_bank --encoder hf --out banks/reg_instruct.npz   # login node (downloads the model)
python -m scripts.build_instruction_bank --encoder random --out banks/reg_instruct_random.npz   # debugging only
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.instructions import FIELD_NAMES, build_clause_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["hf", "random"], default="hf")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = build_clause_rows()
    texts = [r["text"] for r in rows]
    dup = [t for t, n in Counter(texts).items() if n > 1]
    if dup:
        sys.exit(f"duplicate clause texts with possibly different meanings: {dup[:5]}")
    meta = {"encoder": args.encoder, "fields": FIELD_NAMES}
    if args.encoder == "hf":
        from src.text_encoder import DEFAULT_MODEL, encode_texts
        meta["model_name"] = args.model_name or DEFAULT_MODEL
        emb = encode_texts(texts, meta["model_name"])
    else:
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(len(texts), 64)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, embeddings=emb, rows_json=json.dumps(rows), meta_json=json.dumps(meta))
    by_task = Counter((r["task"], r["heldout"]) for r in rows)
    print(f"{len(rows)} clauses, dim={emb.shape[1]}; (task, heldout) counts: {dict(by_task)}")
    for task in ("deform", "prior", "trust"):
        ex = [r["text"] for r in rows if r["task"] == task]
        print(f"  {task}: {ex[:2]} ... held-out e.g. {[r['text'] for r in rows if r['task'] == task and r['heldout']][:2]}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
