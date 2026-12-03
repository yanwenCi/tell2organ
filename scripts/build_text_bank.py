"""Pre-compute the prompt bank (sentences + frozen embeddings).

python -m scripts.build_text_bank --task reg --encoder hf       --out banks/reg_text.npz
python -m scripts.build_text_bank --task reg --encoder multihot --out banks/reg_multihot.npz   # no-language ablation
python -m scripts.build_text_bank --task seg --encoder hf       --out banks/seg_text.npz

encoder:
  hf       : frozen biomedical sentence encoder (src/text_encoder.py)
  multihot : the organ multi-hot vector itself (equivalent to an ID / organ-set code)
  random   : random unit vectors per unique sentence (debugging only)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prompts import build_prompt_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["seg", "reg"], required=True)
    ap.add_argument("--encoder", choices=["hf", "multihot", "random"], default="hf")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--max_subset", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = build_prompt_rows(args.task, args.max_subset)
    texts = [r["text"] for r in rows]
    meta = {"task": args.task, "encoder": args.encoder}
    if args.encoder == "hf":
        from src.text_encoder import DEFAULT_MODEL, encode_texts
        name = args.model_name or DEFAULT_MODEL
        emb = encode_texts(texts, name)
        meta["model_name"] = name
    elif args.encoder == "multihot":
        emb = np.asarray([r["mask"] for r in rows], dtype=np.float32)
    else:
        rng = np.random.default_rng(0)
        uniq = {t: rng.normal(size=64) for t in dict.fromkeys(texts)}
        emb = np.stack([uniq[t] / np.linalg.norm(uniq[t]) for t in texts]).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, embeddings=emb, rows_json=json.dumps(rows), meta_json=json.dumps(meta))
    n_ho = sum(r["heldout"] for r in rows)
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{len(rows)} prompts ({n_ho} held out), dim={emb.shape[1]}, kinds={kinds}")
    print("examples:", [r["text"] for r in rows[:3]], "...", [r["text"] for r in rows if r["heldout"]][:3])
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
