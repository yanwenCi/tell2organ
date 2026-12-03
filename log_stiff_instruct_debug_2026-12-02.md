# Debug log: stiffness / instruct registration (2026-12-02)

## 1. Why stiff looked much worse than text_lam08 on synthetic data

### 1a. The synthetic test set itself changed (benchmark mismatch)

| | text_lam08 (17-18 Oct) | stiff (2 Dec) |
|---|---|---|
| identity Dice (no registration) | 0.703 | 0.566 |
| identity EPE | 4.04 mm | 7.69 mm |

- Same 57 cases (synth_001001, ...), but per pair the no-registration EPE is 1.3-2.2x larger in the stiff eval.
- Every October run (text_lam08, multihot, lamcond, synthonly, intersubj) has identity 0.7025 / 4.04;
  every stiff run has 0.5658 / 7.69.
- Cause: `src/synthetic.py` and `src/data.py` were edited on 1 Dec (after all October evals).
  Data and split files are unchanged since 17 Oct. No git / backup, so the exact edit that made the
  motion larger can't be recovered.
- Training data changed too: training EPE at epoch 1 is ~3.8 mm (stiff) vs ~2.0 mm (text_lam08).
- => 0.90 vs 0.69 partly compares two different benchmarks.

Fair baseline on the current generator:
```
python -m scripts.evaluate_reg --run runs_reg/text_lam08/seed0 --pairs synthetic --modes identity all \
    --out runs_reg/text_lam08/seed0/reg_eval_synthetic_v2
```
(text_lam08 was also trained on the old, easier pairs.)

### 1b. The stiffness model collapsed to a near-zero (identity) field

From `runs_reg/stiff/seed0/log.csv`:
- `val_dice_free` stayed at the identity value (0.549-0.559) from epoch 5 to 30; `rig_rms_mm` ~0.002 mm.
- Started deforming only after ~epoch 50; final free val Dice 0.66 (text_lam08: 0.72 at epoch 10, 0.89 at end).
- Any stiffness > 0 freezes ALL deformation, not only the prostate:
  synthetic `prostate=0.25` -> bladder Dice 0.642 (identity 0.640), every region rigRMS ~0.03 mm.
  AS: `prostate_rigid` 0.677, identity 0.679, free 0.719.
- rho_max=1 still collapses (prostate_rigid Dice 0.603); rho_max=100 went NaN (hundreds of skipped
  steps per epoch, final val = identity).

Causes (`src/reg_losses.py` RegionRigidity / StiffRegLoss, `scripts/train_reg_stiff.py`):
1. Penalty far stronger than Dice: mm^2 x rho (up to 10), summed over 7 regions. The TRUE synthetic
   prostate motion is already 2.09 mm from rigid (`gt` row) -> ~4.4 x 10 = 44 vs Dice loss <= 1.
   The zero field is the cheapest answer. Strain term scales with region spread (tr(Sxx)/12), so
   bone / obturator add a lot.
2. Warm-up too short: at epoch 10 (before penalty) val Dice was still at identity (0.5585).
3. Stiffness only via global FiLM: the network can't make only the prostate rigid, so it shrinks the
   whole field.
4. Design conflict: the simulated prostate motion isn't rigid (global motion + bladder/rectum decay
   spill in), so `prostate=1` must lose Dice on synthetic data even for a perfect model.

## 2. Changes made to the stiff code (not yet run / tested)

Backups of the edited scripts (originals) are in the session scratchpad:
`/local/user/1483808511/claude-1483808511/-lus-lfs1aip2-projects-u6aah-wen-pelvic-prompt-seg-v2/d733160f-73bd-4eb7-873b-048d7aeb52f9/scratchpad/`
(may be cleared on reboot).

1. Relative rigidity penalty (`src/reg_losses.py`, StiffRegLoss, `--rig_norm rel`, default)
   - per region `pen / (var_u + eps)` = non-rigid fraction of the region's motion (~0..1),
     averaged over regions that are present and have stiffness > 0 (was: absolute mm^2, summed).
   - shrinking the whole field no longer lowers it.
   - `--rig_eps 0.1` (mm^2); `--rho_max` default now 1. Old behaviour: `--rig_norm abs`.
   - new `rig_rel` column in log.csv.
   - `RegionRigidity.forward(..., return_var=False)` added (default unchanged).
   - Risk: the net could lower the penalty by adding extra rotation to a stiff region (inflates
     var_u). Dice should oppose it; if prostate affine/rigid numbers look odd, change the denominator.
2. Spatial stiffness input (`src/stiffness.py:stiffness_map`, `src/reg_models.py`)
   - `StiffRegNet(spatial=True)`: 3rd input channel = s_r inside region r of the MOVING labels.
   - `_RegBackbone(extra_in=0)` (default unchanged); `--no_spatial` = old FiLM-only model.
3. Training (`scripts/train_reg_stiff.py`)
   - `--rho_warmup` default 30 (was 10).
   - `--init <ckpt>`: copy only U-Net weights (e.g. text_lam08 best.pt); extra channel starts at 0,
     FiLM neutral (`StiffRegNet.load_backbone`).
   - config.json now stores `spatial`.
4. Eval (`scripts/evaluate_reg_stiff.py`): builds model with `cfg.get("spatial", False)` and passes
   moving labels; old runs evaluate as before.
5. `run_stiff_reg.sh` JOBS
   - 0-6 new: stiff_v2 x3 seeds, stiff_v2_rho03, stiff_v2_rho3, stiff_v2_init (text_lam08, warm-up 5),
     stiff_v2_nospatial.
   - 7-11 old runs with their original flags written out (already DONE -> skipped).

Commands:
```bash
# smoke test (GPU node)
SMOKE=1 bash run_stiff_reg.sh train 0
SMOKE=1 bash run_stiff_reg.sh train 5     # --init path
python -m scripts.evaluate_reg_stiff --run runs_reg/_smoke_stiff --pairs synthetic --max_pairs 2 --no_hd95

# full training
sbatch --array=0-6 run_stiff_reg.sh train

# evaluate + aggregate
sbatch run_stiff_reg.sh eval
```

What to check:
- during warm-up: `val_dice_free` well above ~0.55 (identity on the current synthetic set).
- after the penalty starts: `val_dice_free` stays up; `val_prost_rms_prigid` < `val_prost_rms_free`.
- eval at `prostate=1`: bladder/rectum Dice and rigRMS stay near their `free` values (if they drop to
  identity, it's still freezing everything).

Still open: the 1 Dec synthetic-generator change is not touched. To keep October numbers comparable,
the old motion magnitudes need restoring.

## 3. instruct_reg: same problem, existing runs worse

Existing runs (`runs_reg/instruct/seed0-2`, `instruct_gtcond/seed0`):
- Never registered: val Dice 0.546-0.549 for both `none` and `prigid` (= identity); rigid penalty
  ~0.0001-0.001, prostate distance from rigid ~0.003-0.01 mm.
- Weights went NaN:

| run | first NaN epoch | end state |
|---|---|---|
| instruct seed0 | 23 | NaN from 25 on (DONE) |
| instruct seed1 | 19 | NaN, no DONE |
| instruct seed2 | - | no NaN, still identity; stopped at epoch 96 |
| instruct_gtcond seed0 | 36 | NaN from 50 on |

- Trained with an OLDER script: config.json (1 Dec 20:15) has no rho_warmup / rho_ramp / clip;
  `train_reg_instruct.py` edited 22:09. rigid = 0.34 at epoch 1 (penalty from step 1), no clipping,
  no NaN guard. => all four checkpoints unusable. No instruct eval outputs exist yet.

Current `train_reg_instruct.py`: NaN handling is now there (warm-up 10, clip, skip non-finite), but
the collapse causes remain:
- InstructRegLoss: same absolute mm^2 penalty, rho_max 10, summed over 7 regions; ~50% of pairs get a
  stiffness clause (p_deform 0.6, prostate picked 3x as often).
- Program reaches the network only via FiLM (no local conditioning).
- Warm-up 10 epochs (too short, as in stiff v1).
- Extra push toward small fields: smoothness weight up to 5x where the image isn't trusted (1 + kappa(1-W)).

Proposed fix (NOT done yet):
1. Relative penalty in InstructRegLoss (use `return_var`, add norm/eps).
2. Spatial stiffness map input in InstructRegNet (from program stiff fields + moving labels,
   reuse `stiffness_map`).
3. train_reg_instruct.py: `--rig_norm rel`, `--rig_eps`, `--no_spatial`, `--init`; rho_max 1,
   rho_warmup 30.
4. evaluate_reg_instruct.py builds model from config + passes moving labels; new run names in
   run_instruct_reg.sh so broken runs aren't overwritten.

## 4. Is instruct built on stiff?

Partly - shared building blocks, separate model/loss, trained from scratch.
- Shared: `_RegBackbone` (U-Net, FiLM, warping); `RegionRigidity`; from `src/stiffness.py`:
  REGION_NAMES, region_masks, stiffness_to_weight, rho_schedule. The first 7 program fields
  `stiff_<region>` are exactly stiff's stiffness vector and weight the same penalty.
- Separate: InstructRegNet / InstructRegLoss don't inherit from StiffRegNet / StiffRegLoss; penalty
  re-implemented (abs mm^2 sum); own training script (rho_max 10, warm-up 10); FiLM input is the whole
  program (stiffness, sliding, prior, trust + which fields set); extra trust / sliding loss terms.
- => the stiff fixes do NOT change instruct (shared parts only got additions with old defaults).

## 5. Does instruct need the text embedding? (keyword -> mask question)

The model never matches "prostate" to a mask ID directly, but the text is only used for one step.
1. Sentence -> frozen sentence-encoder vector (pre-computed bank, build_instruction_bank.py).
2. Vector -> program: LanguageHead (learned) gives a value + gate for each of 24 fields;
   "keep the prostate rigid" -> stiff_prostate = 1, gate on. Learned, not keyword lookup.
3. Field -> mask: FIXED in code: stiff_prostate -> region prostate -> STIFF_REGIONS labels [4, 5].
4. Program -> registration net via FiLM. The net never sees the text or embedding.

Does language add anything?
- Step 2 is a classifier over a small closed template set: per region 2 training synonyms + 1
  held-out ("prostate", "prostate gland" / "prostatic gland"); a handful of templates per level;
  held-out clauses only test new synonyms/templates for the same 24 fields.
- A regex/keyword parser would probably get nearly all right; the registration net can't tell the
  difference (same program). `instruct_gtcond` (GT programs only) is close to this already.
- Learned parser gives: some robustness to rewording (held-out exact-parse scores); one parser for
  deform / prior / trust with free composition.
- It doesn't give open language: nothing outside the 24 fields ("the apex", "move it 2 mm up").

Suggested ablations for the paper:
- keyword parser -> program vs learned parser, on held-out and free-form clauses;
- real clinician-style paraphrases outside the template bank.
If the learned parser doesn't beat keywords, frame it as "structured instructions (program) +
learned parser", not language understanding.
