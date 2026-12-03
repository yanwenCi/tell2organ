**Tell2Organ registration and stiffness code audit — 3 December 2026**

The uploaded code contains reproducible implementation defects and loss-design failure modes. The most relevant combination is: synthetic supervision does not consistently respect the intended rigid/affine motion, the relative penalty still permits motion suppression, and its normalisation couples otherwise independent organ controls. The affine-residual calculation has an additional ridge-related error. These findings justify correcting the mechanics before adding or evaluating language control. They do not identify a single proven cause of the trained model's behaviour.

Scope: the registration backbone, FiLM, stiffness and instruction losses, synthetic generation, training loops, registration evaluation, landmark mapping, and preprocessing helpers. All 45 Python files under `src/` and `scripts/` passed syntax parsing; 15 shell scripts passed `bash -n`. The 45 Python source files were verified unchanged against the uploaded archive. Checkpoints, image volumes, text banks, run configurations, and per-case CSV results were not included. Existing training/evaluation stdout logs were inspected; no patient-data training or checkpoint inference was run.

Numerical probes used the actual uploaded functions with PyTorch 2.5.1+cpu, MONAI 1.5.1, NumPy 2.3.5, and nibabel 5.3.2. These satisfy the broad project requirements but may differ from the original training environment. The accompanying script and JSON reproduce the measurements below.

**1. The relative penalty still rewards shrinking the displacement — high-priority objective issue.**

Locations: `src/reg_losses.py:237`, `src/reg_losses.py:204`, `src/reg_losses.py:334`.

The comment claims that shrinking the whole field no longer lowers relative rigidity. With positive epsilon this is false. In affine mode, for a fixed mask and field scaled by a scalar a, the forward loss has the form:

`L(a u) = a^2 P(u) / (a^2 Var(u) + eps)`.

It tends to zero as a tends to zero. Detaching the denominator changes gradients, not those forward values. The real loss, with the other terms disabled/zero for isolation, gave:

| Displacement amplitude | Relative stiffness loss |
|---|---:|
| 1.00 | 0.870601 |
| 0.30 | 0.400907 |
| 0.10 | 0.069809 |
| 0.01 | 0.000751 |
| 0.00 | 0.000000 |

Thus a network whose shared parameters scale both desired motion and unwanted deformation has a route to satisfy the penalty by suppressing both. This experiment isolates the stiffness term; it does not establish that the full registration objective or the trained checkpoint chooses this solution. Pure translation remains unpenalised (verified separately).

Recommended correction: remove the scale-invariance claim; choose and validate the normalisation explicitly. A fixed reference scale avoids gaming a prediction-dependent denominator, but does not by itself prevent under-registration. Explicitly separating pose from residual deformation and evaluating alignment versus constraint strength is more informative than changing epsilon alone.

**2. Organ controls interact discontinuously through the active-region count — confirmed implementation/design defect.**

Locations: `src/reg_losses.py:241`, `src/reg_losses.py:334`.

Relative rigidity is divided by the number of regions with any positive weight. With the prostate field held identical, and a perfectly affine/zero field in the bladder, changing bladder stiffness from zero to 0.0001 changes the number of active regions from one to two. This halves the prostate contribution:

| Setting | Stiffness loss |
|---|---:|
| prostate=1, bladder=0 | 0.870601 |
| prostate=1, bladder=0.0001 | 0.435300 |

The effect is a denominator change, not an anatomical interaction. As a result, the same prostate dial does not mean the same objective weight across organ combinations; random multi-organ training and prostate-only validation also see different scaling.

Recommended correction: normalise by a denominator independent of which stiffness entries are nonzero, such as a fixed region count or the number of valid regions, or use a calibrated sum. Changing this convention requires retuning the overall weight. Dividing by the sum of stiffness weights would also make independent organ weights interact and is not an equivalent fix.

**3. The synthetic 'rigid prostate' component is not rigid on the resulting prostate — confirmed generator issue.**

Locations: `src/synthetic.py:231`, `src/synthetic.py:238`, `src/synthetic.py:239`; training target use at `scripts/train_reg_stiff.py:180`.

The backward displacement is multiplied by a decay weight built from the original moving-label mask. Once the organ moves, parts of its fixed-space support lie outside that original mask and therefore receive attenuated motion. A test with only prostate translation enabled, with global motion, prostate rotation and random deformation disabled, found:

| Region used to inspect the same generated field | Rigid residual RMS | Affine residual RMS |
|---|---:|---:|
| Original moving prostate mask | approximately 0 mm | approximately 0 mm |
| Resulting fixed prostate mask | 0.543772 mm | 0.287849 mm |

The translation vector was (1.1891, -8.0000, 1.9342) mm. The fixed-space mask is the correct domain for testing a backward map, so this is not a reason to change the loss to the moving mask.

The normal generator additionally adds spatially varying bladder/rectum contributions and random deformation over the prostate. The `as` profile explicitly adds prostate shape change at `src/synthetic.py:97`. Independently sampled stiffness does not change these targets. Also, adding two rotational displacement fields is not in general equivalent to composing rigid transformations.

Recommended correction: build a controlled synthetic suite in which the desired rigid transformation is valid on the transformed organ, and compose transformations consistently. Keep genuine deforming-organ cases as separate tests; do not treat them as rigid ground truth. Image/label pairs produced by the current dense warp are internally related by that field, but the field does not satisfy its advertised local rigid property.

**4. The affine-residual formula includes an unintended penalty on affine coefficients — confirmed numerical bug.**

Locations: `src/reg_losses.py:178`, `src/reg_losses.py:179`; true evaluation fit at `src/metrics.py:131`.

The code solves `(Sxx + ridge I) G = Sxu`, then uses `var_u - <Sxu,G>` as the residual. With ridge, that quantity is the data residual PLUS `ridge * ||G||_F^2`. The actual residual of the fitted field is:

`var_u - 2 <Sxu,G> + <G, Sxx G>`.

Using the default ridge of 0.01 and an exactly affine 20% isotropic scale, the current calculation gave 0.001199412 mm^2. The actual residual of that same ridge fit was only 0.000000588394 mm^2; the remaining 0.001198823 mm^2 was the coefficient penalty. The unregularised evaluation affine RMS was essentially zero. For an exact 30-degree rotation, the extra coefficient penalty was 0.005353689 mm^2.

This means permitted rotation, scale and shear are not fully free in training, and validation's square-rooted training quantity differs from the evaluation metric. Translation itself remains free because the intercept is removed before fitting.

Recommended correction: compute the true residual, and use a stable unregularised fit on well-conditioned regions if exact affine invariance is required. Merely correcting the residual expression retains the much smaller bias from the ridge-fitted coefficients. At the default ridge this error is small, so fixing it alone should not be promised to recover lost registration accuracy.

**5. Synthetic labels and model-warped labels use different boundary conditions — confirmed target inconsistency.**

Locations: `src/synthetic.py:280`, `src/synthetic.py:338`, `src/reg_models.py:53`, `src/reg_models.py:77`.

The generator uses nearest/border extension for labels; the model uses zero padding for one-hot labels. For foreground touching the crop boundary, even the exact synthetic ground-truth DDF can fail to reproduce the target labels.

In a controlled constant-translation example, using the exact DDF produced Dice 0.666667 with the model's current zero padding and Dice 1.000000 when the warp padding matched the generator. This is a deliberately constructed boundary test, not a measured error rate on the real cohort.

Recommended correction: use consistent label padding, usually background outside the known label volume, or explicitly exclude out-of-support comparisons. Test 'warp moving labels by ground truth equals fixed labels', including cropped foreground. Any boundary choice must be applied consistently in data generation and training.

**6. Control-grid upsampling uses the wrong scipy zoom factor — confirmed generator bug.**

Location: `src/synthetic.py:126`.

The code supplies `(target_size-1)/(coarse_size-1)` to `ndimage.zoom`. SciPy determines the output size from `coarse_size * zoom`, so this creates an oversized array, which the code then crops. It does not implement the intended endpoint-aligned upsampling.

A coarse linear ramp from 0 to 3 on a 4-voxel axis, upsampled to 16 voxels, ended at 2.368421 instead of 3. The random motion and appearance fields therefore sample a truncated part of the intended control grid.

Recommended correction: produce the requested output shape directly, for example with size-based zoom factors and verified endpoint behaviour, or explicit linspace coordinates. Recalibrate synthetic deformation amplitudes after the correction; generated samples will change.

**7. The instruction model still uses the old rigid/live-denominator loss — confirmed code-path divergence.**

Locations: `src/reg_losses.py:285`, `src/reg_losses.py:334`, `scripts/train_reg_instruct.py:168`. Compare `scripts/train_reg_stiff.py:150`.

`StiffRegLoss` supports affine mode and a detached denominator. `InstructRegLoss` constructs `RegionRigidity` with its default rigid mode and always uses the live displacement variance in relative mode. The instruction training CLI does not expose the equivalent mode/denominator choices. Consequently, changing the numerical stiffness model's defaults does not transfer those changes to the text model.

The live denominator has a separate failure mode. Keeping a 1 mm RMS non-affine residual approximately constant while adding a rigid rotation produced:

| Added rotation | Raw rigidity penalty (mm^2) | Relative penalty |
|---|---:|---:|
| 0 degrees | 1.000000 | 0.909091 |
| 5 degrees | 1.000152 | 0.710392 |
| 15 degrees | 1.001362 | 0.259625 |
| 30 degrees | 1.005357 | 0.084201 |

At 15 degrees the live loss gradient with respect to angle was -1.40694 per radian, so the isolated penalty encourages more rotation even though deformation error has not improved. The image/segmentation losses may counteract this, but the incentive is real. The detached stiffness path removes that direct denominator gradient; it does not remove the shrinking-field forward-value effect in finding 1.

Recommended correction: share a single configurable regional constraint implementation between stiffness and instruction training, record those choices, and verify that equivalent numerical/text-derived controls induce the same loss and registration behaviour.

**Additional limitations relevant to the paper.**

- `src/reg_losses.py:184`: the rigid strain surrogate tests orthogonality, not proper rotation. With ridge zero, a reflection has zero orthogonality error. At the current default ridge, the test reflection received roughly 0.040000 mm^2 penalty while the proper Kabsch residual was 8.995017 mm RMS. This is an objective limitation; it does not show that a trained model outputs reflections. A proper-rotation fit/constraint is needed for that guarantee.
- `src/stiffness.py:26`: all voxels labelled bone are fitted as one body. This cannot express separate rigid motion of different bones at joints if they share label 2.
- `src/instructions.py:312`: the current inference helper accepts only phrases already in the embedding bank. Unseen free-form wording raises a KeyError; the existing held-out parser evaluation uses predefined held-out bank phrases.
- `scripts/train_reg_stiff.py:202`: checkpoint selection averages organs and free/stiff settings, and ordinarily begins only after full penalty strength. This can conceal organ-specific loss of accuracy, but is a selection-policy issue rather than the cause of the penalty turning on.
- `scripts/map_as_landmarks.py:57`: binary masks with multiple blobs receive raster-order IDs and are only warned about; those IDs must not be assumed to represent cross-visit correspondence. The archive does not establish whether this fallback occurred in the actual cohort.

**Checks that passed and claims the evidence does not support.**

- An exact 5 mm translation has zero affine and rigid training penalty. Therefore the loss does not directly charge for translation, and a near-zero rigidity residual is not proof of zero movement.
- A known backward displacement returned zero landmark TRE, supporting the sign/order convention in `src/landmarks.py` for this test. This is not a validation of the unavailable original landmark files or all preprocessing metadata.
- `StiffRegNet` constructed successfully and completed a CPU forward/backward pass. Output and gradients were finite, and FiLM parameters received nonzero gradients. There is no evidence from this test of a disconnected FiLM branch.
- Training rigidity is computed on the fixed-space mask, which is appropriate for the backward DDF convention.
- Bundled seed-0 `stiff_aff_as` stdout shows free/stiff validation Dice approximately 0.790/0.789 at epoch 30 and 0.795/0.739 at epoch 40. This supports deterioration during the penalty ramp but does not isolate its cause. The logged metric is mean organ Dice, not prostate-only Dice.
- No checkpoints or displacement fields were available to measure actual predicted prostate translation/rotation/magnitude. Identity collapse in the trained model is therefore still unverified.

**Recommended order of work.**

1. Correct the residual calculation, active-count coupling, label-padding inconsistency, and upsampling; retain invariant tests for known transformations.
2. Make the synthetic rigid-motion sanity case truly rigid on the final organ, then separately test legitimate nonrigid changes.
3. Reconsider the prediction-dependent normalisation and calibrate the constraint against alignment using controlled cases; record displacement magnitude and pose as well as residual error.
4. Use the same constraint implementation in numerical and text-conditioned models. Establish numerical control before testing language generalisation.
5. Retrain a short controlled experiment before a full sweep. Existing checkpoint inference is insufficient to measure the benefit of correcting training losses/data.

Reproduce the diagnostic results in the project's Python environment:

```bash
python reproduce_stiffness_findings.py /absolute/path/to/tell2organ --out results.json
```

The probes isolate computations; they do not alter the project or claim clinical performance. The report accompanies the executed script and its JSON output. Original archive SHA256: `407261baa07bb5892f56a9efcc8b6536c36734919adcd51d162430a4ab6588cf`.
