#!/usr/bin/env bash
# End-to-end smoke test on a tiny fake dataset (~2-5 min on CPU, <1 min on GPU).
# Every stage of both pipelines runs for 1-2 epochs; numbers are meaningless.
# Run from the repo root:  bash scripts/smoke_test.sh
set -euo pipefail
T=toy_smoke
rm -rf $T
python -m scripts.make_toy_data --out $T/raw --n 18 --sites 3
python -m scripts.preprocess --in_dir $T/raw --out_dir $T/pre --spacing auto --shape 64 64 16
python -m scripts.make_split --data_dir $T/pre --out $T/split.json --site_regex '^(\d{3})'
python -m scripts.build_text_bank --task seg --encoder random --out $T/banks/seg.npz
python -m scripts.build_text_bank --task reg --encoder multihot --out $T/banks/reg.npz

COMMON="--data_dir $T/pre --split $T/split.json --batch_size 2 --workers 0 --val_every 1"
# ---- segmentation study
python -m scripts.train_seg --model mc   $COMMON --epochs 2 --out $T/runs/mc/seed0
python -m scripts.train_seg --model ml   $COMMON --epochs 1 --init_from $T/runs/mc/seed0/best.pt --out $T/runs/ml_all/seed0
python -m scripts.train_seg --model cond $COMMON --epochs 1 --film_levels head --supervision single --init_from $T/runs/mc/seed0/best.pt --out $T/runs/film_head_single/seed0
python -m scripts.train_seg --model cond $COMMON --epochs 1 --film_levels head --supervision all    --init_from $T/runs/mc/seed0/best.pt --out $T/runs/film_head_all/seed0
python -m scripts.train_seg --model cond $COMMON --epochs 1 --film_levels dec  --supervision k --k 3 --init_from $T/runs/mc/seed0/best.pt --out $T/runs/film_dec_all/seed0
python -m scripts.train_seg --model cond $COMMON --epochs 1 --film_levels dec  --supervision single --prompt_control random --init_from $T/runs/mc/seed0/best.pt --out $T/runs/ctrl_random/seed0
python -m scripts.train_seg --model cond $COMMON --epochs 1 --film_levels dec  --supervision all --prompt_mode text --text_bank $T/banks/seg.npz --init_from $T/runs/mc/seed0/best.pt --out $T/runs/film_dec_text/seed0

for R in mc ml_all film_head_single film_head_all film_dec_all ctrl_random film_dec_text; do
  if [ "$R" != "mc" ]; then python -m scripts.evaluate_seg --run $T/runs/$R/seed0 --phase valid --thresholds 0.3 0.5; fi
  python -m scripts.evaluate_seg --run $T/runs/$R/seed0 --phase test --threshold auto
done
for C in null shuffled; do python -m scripts.evaluate_seg --run $T/runs/film_dec_all/seed0 --phase test --control $C; done
python -m scripts.evaluate_seg --run $T/runs/film_dec_text/seed0 --phase test --control heldout
python -m scripts.aggregate_seg --runs_dir $T/runs --configs mc ml_all film_head_single film_head_all film_dec_all --reference mc

# ---- registration
python -m scripts.train_reg --data_dir $T/pre --split $T/split.json --text_bank $T/banks/reg.npz \
    --epochs 2 --workers 0 --val_every 1 --val_cases 2 --out $T/runs_reg/lam08/seed0
python -m scripts.make_toy_data --make_pairs_from $T/pre --pairs_out $T/pairs
python -m scripts.evaluate_reg --run $T/runs_reg/lam08/seed0 --pairs synthetic --max_pairs 2 \
    --modes identity all composed matrix heldout null
python -m scripts.evaluate_reg --run $T/runs_reg/lam08/seed0 --pairs $T/pairs.csv --modes identity all composed
python -m scripts.train_reg --data_dir $T/pre --split $T/split.json --text_bank $T/banks/reg.npz --lam_cond \
    --epochs 2 --workers 0 --val_every 1 --val_cases 2 --out $T/runs_reg/lamcond/seed0
for l in 0 1; do
  python -m scripts.evaluate_reg --run $T/runs_reg/lamcond/seed0 --lam $l --pairs synthetic --max_pairs 2 \
      --modes all matrix null
done
echo "SMOKE TEST PASSED"
