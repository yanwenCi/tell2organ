# Organ-conditioned segmentation and language-guided organ-selective registration for pelvic MRI

Revised code for the ISBI 2027 submission. Two stages share one data pipeline:

| Stage | Question | Entry points |
|---|---|---|
| **1. Conditioning study** (ISBI) | Where must the organ prompt enter, and what does conditioning cost relative to a multiclass model? Does the prompt actually drive the output? | `train_seg.py`, `evaluate_seg.py`, `aggregate_seg.py`, `run_seg_experiments.sh` |
| **2. Longitudinal OAR propagation** | Can a registration network trained only on cross-sectional data align language-specified organs between fractions, without hurting the other organs? | `build_text_bank.py`, `train_reg.py`, `evaluate_reg.py`, `run_reg_experiments.sh` |

The original MSc code is kept unchanged in `legacy/` for reference.

---

## What was fixed (mapped to the reviewer feedback)

| Feedback | Problem in the original code | Fix |
|---|---|---|
| Filename-based splitting | `mydataloader` sorted file names and took the first 80% as train and the last 10% as test. If names encode the institution, the test set is essentially one site; patients were not grouped. | `scripts/make_split.py`: **patient-level, site-stratified** split saved to `splits/split.json`, which every script reads. It asserts there is no patient leakage. |
| Inconsistent train/test preprocessing | `NormalizeIntensityd` lived inside `get_train_transforms()`, so **validation and test images were never normalised**. A baseline trained without `--augmentation` was never normalised at all. | z-scoring (nonzero voxels) happens in the Dataset for **every** split; augmentation is train-only. |
| (same) | `data_interpolate.py` stretched every volume to 192×192×48 regardless of voxel size, padded **labels with `edge` mode** (copying border labels into the padding), and saved the result with the **old header/affine**. | `scripts/preprocess.py`: RAS reorientation, resampling to a common **physical spacing** (auto-chosen from the data), 0-padding of labels, correct affine. Also logs how many label voxels the crop loses. |
| Incomplete seed control | No seeds were set; the prompt was drawn with Python's global `random` inside the Dataset. | `src/seed.py` seeds python/numpy/torch/MONAI and the DataLoader generator and workers. Prompt sampling uses a seeded `torch.Generator` in the training loop. Every configuration runs with seeds 0, 1, 2. |
| No prompt-control ablations | Only the correct prompt was evaluated. | `evaluate_seg.py --control {correct,null,shuffled,heldout}` and `train_seg.py --prompt_control random` (prompt-randomised training). |
| Limited investigation of the performance gap | One configuration. | A matched-capacity **multi-label** control (ML), FiLM at the **head / decoder / encoder+decoder**, and **single vs all-organ** supervision. |
| Metrics | Model selection used soft Dice **including background** (baseline) or counted empty-vs-empty as Dice = 1 (prompt model). | Hard foreground Dice with NaN for empty-vs-empty, plus HD95 (mm), volume ratio, empty-prediction rate, per-site Dice, the prompt–organ matrix for **all** models, and Wilcoxon tests with Holm correction across seeds. |

**Key remark for the paper.** FiLM on the final 16-channel map followed by a 1×1×1 conv is a class-specific linear head, i.e. the same function class as the ML control. Any gap between FiLM-head and ML is therefore due to supervision, not representation. `ConditionalUNet.forward_multi` uses this to supervise all 8 organs at almost no extra cost.

> **All previous numbers are invalid.** The old baseline checkpoint was trained on differently preprocessed, partly unnormalised data. Re-run MC first.

---

## Repository layout

```
src/
  organs.py         label ids, names, synonyms, organ groups
  prompts.py        prompt templates (train / held-out), organ subsets, PromptBank
  io_utils.py       NIfTI I/O, resampling, crop/pad with correct affine, z-scoring
  data.py           SegDataset, RegTrainDataset (synthetic + inter-subject pairs),
                    SyntheticEvalPairs, LongitudinalPairs
  seed.py           seed_everything, worker_init_fn
  film.py           FiLM at any level of a MONAI UNet via forward hooks; PromptEncoder
  seg_models.py     MC, ML and ConditionalUNet (+ forward_multi)
  seg_infer.py      shared inference incl. prompt controls
  synthetic.py      anatomy-informed synthetic inter-fraction deformations (numpy)
  reg_models.py     TextRegNet (FiLM-conditioned diffeomorphic registration U-Net)
  reg_losses.py     organ-weighted Dice (lambda) + LNCC + bending + EPE
  text_encoder.py   frozen HF sentence encoder (only for building the bank)
  metrics.py        Dice, HD95, volume ratio, Jacobian/folding
  stats.py          Wilcoxon signed-rank, Holm correction
scripts/
  preprocess.py  make_split.py  build_text_bank.py
  train_seg.py   evaluate_seg.py  aggregate_seg.py
  train_reg.py   evaluate_reg.py
  make_toy_data.py  smoke_test.sh
run_seg_experiments.sh   run_reg_experiments.sh
legacy/                  original MSc scripts (unchanged)
```

---

## 0. Smoke test first (≈ 2–5 min)

```bash
pip install -r requirements.txt
bash scripts/smoke_test.sh        # fake ellipsoid data; runs every stage for 1-2 epochs
```
It must end with `SMOKE TEST PASSED` before you start the real runs.

## 1. Data

```bash
# raw data: ./data/<id>_img.nii[.gz] + <id>_mask.nii[.gz]
python -m scripts.preprocess --in_dir ./data --out_dir ./data_preprocessed --spacing auto --shape 192 192 48
```
Check the printed spacing and the "label voxels cropped" count. If many cases lose labels, use a larger spacing or shape (each spatial dimension must stay divisible by 16).

```bash
# best: a metadata CSV with case_id,patient_id,site
python -m scripts.make_split --data_dir ./data_preprocessed --metadata meta.csv
# or, if the file names encode the site (the script prints prefix counts to help you decide):
python -m scripts.make_split --data_dir ./data_preprocessed --site_regex '^(\d{3})'
```

## 2. Stage 1: conditioning study

`bash run_seg_experiments.sh` trains the following (3 seeds each, P0 first):

| config | model | FiLM | supervision |
|---|---|---|---|
| `mc` | multiclass softmax | – | all (softmax) |
| `ml_all` | multi-label sigmoid (init from MC) | – | all |
| `film_head_single` | conditioned (original method) | head | 1 organ / step |
| `film_head_all` | conditioned | head | all 8 / step |
| `film_dec_all` | conditioned | decoder levels + head | all 8 / step |
| `film_dec_single` | conditioned | decoder levels + head | 1 organ / step |
| `ctrl_random` | conditioned, prompt independent of target | decoder | 1 / step |

Thresholds are selected on validation data (`threshold_selection.json`) and applied to test with `--threshold auto`. `aggregate_seg.py` prints mean ± s.d. across seeds, Holm-corrected p-values against MC, and LaTeX rows.

Optional: `--prompt_mode text --text_bank banks/seg_text.npz` replaces the ID table with frozen sentence embeddings. Evaluate with `--control heldout` to test unseen wordings.

## 3. Stage 2: language-guided organ-selective registration

Training uses **no longitudinal data**. Each pair is either:
* an anatomy-informed **synthetic follow-up** of one case (`src/synthetic.py`): global set-up error, bladder filling, rectal filling, prostate/SV rigid motion with smooth decay, a smooth random field, and intensity changes. The ground-truth DDF is known and folding is checked; or
* an **inter-subject** pair with label supervision.

The prompt ("align the rectum", "match on the prostate and seminal vesicles", "bone match", ...) is embedded by a frozen biomedical sentence encoder and modulates the decoder via FiLM. The loss weights organ Dice by
`w_k = lam·1[k∈S]/|S| + (1−lam)/K`. The floor keeps every organ aligned, and `lam` sets the selectivity (`lam=0` is the fixed-weight baseline).

**lam as a user dial** (`train_reg.py --lam_cond`): `lam ~ U(lam_min, lam_max)` is sampled per pair, embedded by a small MLP and added to the prompt context (`z = MLP(prompt) + MLP(lam)`), and the same value weights the loss. One model therefore covers the whole range from "prioritise this organ" (`lam=1`) to "align everything equally" (`lam=0`), in the spirit of HyperMorph (which conditions on the regularisation weight) and replaces the fixed-lam sweep (`text_lam00/05/10`). Evaluate at chosen dial settings with `evaluate_reg.py --lam <v>` (`LAMS="0 0.25 0.5 0.75 1"` in `eval_reg.sh`); results go to `reg_eval_<pairs>_lam<v>/`.

Evaluation (`evaluate_reg.py`) modes: `identity`, `all` (one field), **`composed`** (one field per organ, fused; handles sliding organs), `matrix` (8×8 selectivity: target gain and non-target change vs `all`), `heldout` (unseen wordings), `null`, and `external` (DDFs from ANTs / uniGradICON with the same metrics).

### Per-organ stiffness instead of priority (`train_reg_stiff.py`)
Clinically the request is usually "keep the prostate (near) rigid for dose accumulation and fiducials, let bladder and rectum deform", not "prioritise organ k". `StiffRegNet` is conditioned on a **stiffness vector** `s ∈ [0,1]^R` over regions `prostate (PZ+TZ), seminal_vesicles, bladder, rectum, bone, obturator, nvb` (`src/stiffness.py`), HyperMorph-style with one regularisation weight per region:

* `z = MLP(s)` drives the same decoder FiLM as before (no text prompt; all organs get the same Dice weight).
* Loss: `mean_k(1−Dice_k) + α·LNCC + β·bending + γ·EPE + Σ_r ρ(s_r)·dist_rigid_r²`. `dist_rigid_r²` (mm²) is the distance of the field from its best rigid map inside the region's fixed-space mask: residual of a closed-form weighted affine fit, plus the non-orthogonality of that affine part ‖AᵀA−I‖², scaled to mm². Translation and rotation stay free, so a stiff prostate still moves. `ρ(s) = ρ_max(10^{d·s}−1)/(10^d−1)`, so `s=0` means no constraint.
* `s` is sampled per pair: each region is 0 (p=0.5), 1 (p=0.15) or U(0,1), and 20% of pairs are fully free.
* The rigidity penalty is switched off for the first `--rho_warmup 10` epochs, then ramped to full strength over `--rho_ramp 20` epochs (`rho_schedule`). The same applies to `train_reg_instruct.py`. Without the ramp, the full-strength penalty on the random initial field drives the network to the identity map within 2 epochs. A zero field has zero penalty, and FiLM starts at zero, so the stiffness input cannot yet relax it. The network never left that state: Dice equalled identity, rigRMS was about 0.01 mm, and training later went NaN. `best.pt` is only selected once the penalty is at full strength. Steps with a non-finite loss are skipped, and gradients are clipped (`--clip 10`).

Evaluation (`evaluate_reg_stiff.py`) predicts one field per stiffness setting (presets `free`, `prostate_rigid`, `prostate_sv_rigid`, `prostate_bone_rigid`, `bladder_rectum_rigid`, `all_rigid`, any `region=value,...` spec, plus a `prostate=0…1` sweep). It reports per-organ Dice/HD95, fold %, EPE and, per region, `rigid_rms_mm` (Kabsch residual; 0 = rigid), `affine_rms_mm`, `logjac_sd` and `vol_change_pct`. The `gt` row gives the same region statistics for the true synthetic motion. Main claim to check: at `prostate=1`, prostate rigRMS → ~0 while bladder/rectum Dice and rigRMS stay at their `free` values. Run with `run_stiff_reg.sh` (`list | train <i> | eval`); the table comes from `aggregate_reg_stiff.py`.

### Language instructions for three tasks (`train_reg_instruct.py`)
The language head is now a **clause parser**. An instruction is a set of short clauses. Each clause is parsed on its own into a structured *deformation program* (`src/instructions.py:FIELDS`), and that program both conditions the network and defines the pair's loss:

| task | example clauses | program fields | effect in the loss | how it is checked |
|---|---|---|---|---|
| **deform**: how each organ may deform | "keep the prostate rigid", "allow the bladder to deform freely", "let the rectum slide along the prostate" | `stiff_<region>` ∈[0,1], `slide_<interface>` ∈{0,1} | rigidity penalty ρ(s)·dist_rigid²; bending weight lowered to ε in a band at a sliding interface | region rigRMS / volume change, interface shear |
| **prior**: what is known about the motion | "bladder much emptier than at planning", "rectum distended with gas", "patient shifted about 3 mm to the left" | `prior_bladder`, `prior_rectum` (log volume ratio), `prior_shift_{0,1,2}` (cm) | none (input only). Generated automatically from labels/simulator, using volume-ratio bins and the dominant shift axis | Dice/EPE on **degraded** images: correct vs wrong vs no text |
| **trust**: which regions to trust or ignore | "ignore rectal gas", "exclude the catheter", "low confidence in the seminal vesicles" | `trust_<region\|gas\|catheter>` ∈{0,0.5,1} | spatial weight W on LNCC; bending ×(1+κ(1−W)) there | Dice/EPE near **simulated** gas / catheter / local degradation: correct vs wrong vs no text |

* `LanguageHead`: each clause embedding (frozen sentence encoder) → field values + gates. Clauses compose by gated averaging, so clauses from different tasks combine freely and every parse can be read out (`describe_program`). It is trained with a per-clause parse loss and scored on held-out wordings (`parse_report.json`: task routing, exact parse, value error).
* The network sees the parsed program with probability `--p_parsed` (ramped up over `--parse_warmup` epochs) and the ground-truth program otherwise. The loss always uses the ground-truth program.
* The simulator now also adds rectal gas, a urinary catheter with its balloon, local degradation of one organ, and global low-contrast/noise degradation to the fixed image (`src/synthetic.py:add_artefacts`).
* `bash run_instruct_reg.sh bank | list | train <i> | eval`. Results go to `reg_instruct_eval_<pairs>/` and `aggregate_reg_instruct.py`.

### Real longitudinal test data
Preprocess the scans with `scripts/preprocess.py` (same spacing and shape), then list the pairs in a CSV:
```
pair_id,moving_img,moving_lab,fixed_img,fixed_lab
p001_fx1,longitudinal/pre/p001_plan_img.nii.gz,longitudinal/pre/p001_plan_mask.nii.gz,longitudinal/pre/p001_fx1_img.nii.gz,longitudinal/pre/p001_fx1_mask.nii.gz
```
Labels must use the same indices (organs that are not contoured can be missing). Run a rigid pre-alignment if the two scans have very different fields of view.

## Reproducibility notes
* Each run directory stores `config.json`, `log.csv`, `best.pt`, `last.pt`; evaluation outputs go into `eval_<phase>_<control>/`.
* `torch.backends.cudnn.deterministic=True` is set. Some 3D CUDA kernels are still non-deterministic, so report the s.d. across seeds rather than claiming bit-exact reproducibility.
