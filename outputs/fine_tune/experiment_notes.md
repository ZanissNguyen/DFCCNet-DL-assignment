# Experiment notes — decoder-only fine-tune of DFCCNet on Dense-Chicken (control branch)

Branch `fine-tune` (from `master@dff0537`, uncommitted work on top). Every number below states its split. **All results are on the
validation split (61 images). The test split was never evaluated or used** (protocol with Quân not confirmed; see §9).
Reasons for each design choice are in [`decisions.md`](decisions.md).

## 1. Hypothesis tested

> **H.** With the ResNet50-FPN backbone frozen, continuing to train the *original, unchanged* `DensityRegressor` on the Dense-Chicken train split
> (original MSE loss, GT density maps rendered from the point annotations) lowers the **validation count MAE** below the pretrained
> Dense-Chicken checkpoint's 9.04.

Prior expectation: little or no gain, because the released decoder was already trained on this data (the backbone's BatchNorm counters, 18304 = 416 × 44, are consistent with 44 epochs over
the 416 train images — an inference, not documented anywhere). This run is therefore a *control*: if a plain decoder fine-tune cannot beat the pretrained model, any later gain from a
changed decoder cannot be credited to "more training on the same data".

**Result: H is rejected.** The best epoch by validation MAE is epoch 0 — the pretrained decoder itself. Training moved the count the wrong way.

## 2. How to reproduce

```bash
# once: environment (Python 3.13, torch 2.11+cu128 here; see requirements.txt for the original 1.11/3.8) and data/checkpoints
#   chicken/{images,conv,annocation}, chicken/*.json  and  result/{backbone.pth,generate_density.pth}  (all gitignored)
python generate_conv.py   --config configs/default.yaml      # only if chicken/conv is missing (needs single_chick/, not in the Kaggle dataset)
python generate_density.py --config configs/default.yaml     # GT density maps for train+val (sigma 4 px @1280x720)
python test.py            --config configs/default.yaml      # baseline, split val (official script)
python eval_baseline.py   --config configs/baseline_eval.yaml     # + per-image CSV, metrics.json, plots, timing
python analyze_errors.py  --config configs/baseline_eval.yaml
python train.py           --config configs/finetune_decoder.yaml  # ~20 min for the 6 epochs that ran
python eval_baseline.py   --config configs/finetuned_eval.yaml    # selected checkpoint
python eval_baseline.py   --config configs/finetuned_last_eval.yaml   # last epoch (diagnostic)
python analyze_errors.py  --config configs/finetuned_last_eval.yaml
python compare_models.py  --config configs/finetuned_eval.yaml ; python compare_models.py --config configs/finetuned_last_eval.yaml
python plot_curves.py     --config configs/finetuned_eval.yaml
```

Init checkpoints (Kaggle model `zaniss/dfccnet`, variation `baseline-from-article`, v1): `backbone.pth` sha256 `2bce107f0f58bb8a…`,
`generate_density.pth` `304bd5b4c69fcf87…`. Split file `5d9c50ac2ff19e0f…`, annotation `f6086f5df23dd749…` (full hashes in `run_info.json`).

## 3. Setup actually used

| Item | Value |
|---|---|
| Backbone | pretrained Dense-Chicken ResNet50-FPN, `requires_grad=False`, `eval()` re-applied every epoch; SHA-256 of all tensors incl. BN running stats unchanged before/after each epoch (negative control proves the check detects BN drift) |
| Decoder | original `DensityRegressor(10)` (799,469 params), initialised from `generate_density.pth`, the only thing in the optimizer |
| Data / loss | train split (416) with GT density maps (Gaussian σ=4 px @1280×720, sum = #points), `MSELoss + 1e-9·ExtraLoss` (unchanged from the original) |
| Optimizer | Adam, batch 1, **lr 1e-8**, cosine → 0 over 20 planned epochs, seed 42, deterministic cuDNN |
| Selection | validation MAE, strict improvement, epoch 0 (pretrained) is a candidate; early stop patience 6 |
| Hardware | RTX 4050 Laptop 6 GB, torch 2.11.0+cu128, ~3.1 min/epoch of training + ~13 s val |

## 4. Results (split = **val**, 61 images, batch 1, 600×336 input)

| Model | MAE | RMSE | mean signed error (bias) | MAPE | ms/img end-to-end | FPS | ms/img model-only (GPU-synced) | FPS |
|---|---|---|---|---|---|---|---|---|
| Baseline = pretrained decoder | **9.04** | **12.31** | +2.46 | 6.8 % | 130.9 | 7.64 | 120.9 | 8.27 |
| **Fine-tuned (selected by val MAE = epoch 0)** | **9.04** | **12.31** | +2.46 | 6.8 % | 131.2 | 7.62 | 120.8 | 8.28 |
| Fine-tuned, last epoch 6 (not selected, diagnostic) | 11.27 | 14.99 | −8.19 | 8.9 % | 131.6 | 7.60 | 121.2 | 8.25 |

* Selected checkpoint's tensors are bit-identical to the pretrained decoder (verified); its file differs only in serialisation. Hence identical metrics.
* Excluding the two val images that are byte-identical to test images (471, 472; n=59): baseline MAE 8.91 / RMSE 12.28; last epoch 11.60 / 15.24.
* Timing: 5 warm-up images excluded, 56 timed. "Model-only" starts after the image is on the GPU and still reads the 10 kernel `.npy` files from disk per image
  (original behaviour); with kernels cached in RAM: 118.7 ms / 8.42 FPS. Timing is the same for all three rows because the architecture is identical.
* Paper comparison **(not verified — I could not open the paper: MDPI 403, PMC bot-check)**: a search summary reports MAE 4.26 / 9.85 / 19.17 for three density
  levels and 16.15 FPS, without hardware, split or the density-level definition. Our val MAE 9.04 (by GT-count tertile: 4.09 / 10.10 / 12.75) is in the same range,
  but the numbers are **not comparable**: different/unknown splits and level definitions; our FPS (7.6–8.4) was measured on a laptop GPU shared with the desktop.
  Please paste the paper's results/implementation sections to complete this comparison.

Paired change of the last epoch vs baseline (val, n=61): ΔMAE = +2.23, bootstrap 95 % CI [−0.21, +4.56], paired sign-flip permutation p = 0.078; 23 images better, 37 worse, 1 unchanged.
**Not statistically conclusive on 61 images**, but the direction is consistent across all six consecutive epochs (below) and the shift in bias (+2.46 → −8.19) is large.

## 5. Training dynamics (val, per epoch)

| epoch | 0 (pretrained) | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| val MAE | **9.04** | 9.22 | 10.11 | 10.87 | 11.14 | 11.22 | 11.27 |
| val RMSE | 12.31 | 12.90 | 14.12 | 14.95 | 15.08 | 15.03 | 14.99 |
| val MSE (×1e-5) | 1.792 | 1.750 | 1.727 | 1.711 | 1.701 | 1.695 | 1.689 |
| train MSE (×1e-5) | 1.258 | 1.251 | 1.241 | 1.235 | 1.231 | 1.228 | 1.225 |
| train MAE (running) | 16.78 | 17.38 | 18.95 | 19.89 | 20.11 | 20.19 | 20.23 |

Plots: `evaluation/plots/learning_curves.png`; numbers: `evaluation/plots/convergence.json`. Training stopped early after epoch 6 (no val-MAE improvement for 6 epochs).

* **Has it converged?** The *density loss* was still decreasing slowly (val MSE −0.3 %/epoch at the end; the cosine LR had only decayed to 0.85e-8), so it had not fully converged — but the quantity we select on, **val MAE, plateaued at ≈11.2–11.3** (epochs 4–6 differ by <0.15) and never came back below 9.04.
* **Would more training overfit?** Not in the classical sense: the val–train MSE gap *narrowed* (4.99e-6 → 4.64e-6) and the **train** count error also got worse (16.8 → 20.2). Both curves move together, so the problem is a mismatch between what the loss rewards and what we measure, not memorisation. More epochs at this LR would most likely keep lowering MSE while the count stays biased (extrapolation, not tested).
* **Best epoch and why:** epoch 0, because it is the only epoch with the lowest val MAE (9.04); every trained epoch was worse.
* Side finding: the pretrained decoder's **train** MAE (16.78) is *higher* than its val MAE (9.04). I did not resolve this (train images are somewhat denser — mean 170 vs 158 counts — but that does not obviously explain a ×1.9 gap). Treat as an open question for the data/EDA owner.

## 6. What changed and why (error analysis on val)

**Pretrained model (Step 3).** 37 images over-counted (mean +9.5), 24 under-counted (mean −8.4); net bias +2.5 (1.6 % of the mean count 158). Pred-vs-GT slope 0.998.
Absolute error grows with density (Spearman +0.43, p = 0.001; MAE 4.1 → 10.1 → 12.7 over low/mid/high tertiles) but relative error falls (MAPE 8.5 → 7.3 → 4.7 %; ρ = −0.27, p = 0.038) — several of the worst *relative*
errors are sparse images (465: 40 chickens, +32 %; 473, 469, 477 each 16–18 %). Spatially, the far (top) third is over-counted (+8.1 %) and the near (bottom) third under-counted (−19.8 %).
Brightness, contrast and sharpness show no association once density is controlled (all |partial ρ| ≤ 0.12, p > 0.35). The one robust association is with *density-map concentration*: images whose predicted map is more diffuse
(lower mass in its brightest 2 % of pixels relative to the GT rendering) are over-counted (ρ = −0.53, partial −0.58 given GT count, p < 0.001) — consistent with the visible thin, curved "ridge" structure of the predicted maps,
but an association, not proof of cause. See `evaluation/plots/error_overview_*`, `failure_gallery_*`.

**Fine-tuned (last epoch).** Over/under images 37/24 → **11/50**; bias +2.46 → −8.19; mean predicted count change **−10.65** (every image's count dropped, ratio 0.915 ± 0.037). The predicted density maps
are almost unchanged in shape (pixel correlation 0.995 with the baseline's) — the model was *rescaled down*, not made less able to localise. Consequences: images that were over-counted improved (e.g. 461, 463, 453), images that
were already accurate got worse by ≈ the shift (34 of the 37 degraded images had baseline |error| < 10; all 23 improved images were baseline over-counts; corr(change in |error|, baseline signed error) = −0.84), under-counting became worst in the near/bottom region (−30.6 % vs −19.8 %) and in the high-density tertile (MAE 12.7 → 16.8), while the mid tertile improved slightly (10.1 → 9.7).
A single global scale on the *baseline* would have been enough to gain at most ~0.3 MAE (best factor 0.98 → 8.78, in-sample), so the optimiser's −8.5 % shrink is far beyond a useful calibration.

**Likely mechanism (inference, supported by the above but not isolated by an experiment):** the loss is per-pixel MSE on a *rendered* density map whose shape differs from what the pretrained decoder outputs (relative MSE 0.75 even for the best Gaussian recipe).
Reducing MSE against a sharp-blob target rewards lowering diffuse/ridge mass, which lowers the *sum*, i.e. the count. The decoder's weights moved by < 2e-5 (≤ 1.5 % of mean |w|), yet the count is a sum over 201,600 pixels, so tiny weight/bias drifts matter. I could not test the alternative (the authors' true GT maps are unavailable).

## 7. Interpretation: can the original decoder adapt to Dense-Chicken with a frozen backbone?

**Not with this recipe, and not measurably better than where it already is.** The released decoder is already at (or near) the optimum our data and loss can offer: continued MSE training lowered the density loss by 5.7 % on val but
degraded the count metric the task is judged on (9.04 → 11.27). That is a legitimate **"no improvement"** result and a proper control for the enhancement branch: any decoder variant must be compared against 9.04 / 12.31 (val), and a
variant trained with this same recipe should also expect count-bias drift unless its objective constrains the total count. Important qualifier: the GT maps are *our* approximation (σ chosen by fit to the pretrained output), not the authors'; a different GT recipe, a count-aware loss term,
or a larger batch could change the picture — none of which was tried because the task fixes the loss and the decoder.

## 8. Limitations (be honest when quoting numbers)

* GT density maps are generated by us (dataset ships none); fit to the pretrained outputs is imperfect (relative MSE 0.75).
* 61 val images → SE of val MAE ≈ ±1.0 (std of |error| / √61); two val images are duplicated in test, two val pairs are duplicated within val. Selecting on this set is noisy and slightly optimistic for any non-baseline epoch.
* One seed, one LR path (a small LR probe on 3 passes × 60 images justified lr 1e-8); batch size 1 is inherited from the original code.
* The paper could not be read; no paper-vs-repo comparison beyond the search-summary numbers above.
* Timing is from a laptop GPU (shared with the display, Windows), so absolute FPS is not comparable to published values.

## 9. Acceptance checklist

| Criterion | Status | Evidence |
|---|---|---|
| Baseline uses the correct checkpoint | ✅ | hashes `2bce107f…`/`304bd5b4…` = those audited in Step 1; `metrics_baseline.json → provenance` |
| Split stated everywhere | ✅ | every table/JSON carries `split: val` |
| Timing reported | ✅ | §4; GPU, batch 1, 600×336, 5 warm-ups excluded, 3 definitions |
| Fine-tune starts from the right backbone + decoder | ✅ | `train.py` loads both, epoch-0 val MAE 9.0396 = baseline exactly; `run_info.json` |
| Backbone frozen / decoder updated | ✅ | 0/161 backbone params with grad; 10/10 decoder params with finite non-zero grad; backbone hash identical after training; decoder hash changed |
| Test not used for selection | ✅ | `eval_split=val`; `train.py` refuses `test`; test split never evaluated |
| `fine_tune_density.pth` loads in the eval pipeline | ✅ | `eval_baseline.py` (and `test.py` for a probe checkpoint) reproduce 9.04 / 12.31; changed decoders also round-trip (probe: 8.95 vs 8.9496 logged) |
| Metrics, logs, config, visualisations present | ✅ | `stats.txt`, `run_info.json`, `config.yaml`, `evaluation/{metrics.json, per_image_errors*.csv, plots/, visualizations/}` |
| Fixed seed | ✅ | seed 42, cuDNN deterministic |
| Test-set result for the final report | ⏸ not done | waiting for the protocol confirmed with Quân |

## 10. Hand-off to Quân

* Checkpoints: `outputs/fine_tune/fine_tune_density.pth` (**decoder state_dict only**; tensors identical to the pretrained decoder; file sha256 `be0bd6f79851a876…`) — load with
  `regressor = DensityRegressor(10, pool='mean'); regressor.load_state_dict(torch.load(path, map_location='cpu'))` and pair it with `result/backbone.pth` (full pickled `Resnet50FPN`; needs `model.py` importable and `weights_only=False`).
  `outputs/fine_tune/last_decoder.pth` (sha `cdbf361419cd5b72…`) is the epoch-6 diagnostic, not a selected model. `*.pth` are gitignored — share them as files.
* Config: `outputs/fine_tune/config.yaml` (resolved, reloadable) and `configs/finetune_decoder.yaml`; evaluation configs `configs/baseline_eval.yaml`, `configs/finetuned_eval.yaml`.
* Split: `Train_Test_Val_chicken.json` (416 / 61 / 123, sha `5d9c50ac…`); annotation file `chicken_annocation.json` (sha `f6086f5d…`; val/test identical to the original, train has +28 points in 19 images).
* Protocol used: batch 1, resize to 600×336 (max side 600, multiples of 8), count = sum of the density map vs number of points, MAE/RMSE over images, 5 warm-up images excluded from timing.
* For the final test number: `eval_baseline.py` refuses `test` unless `eval_baseline.allow_test: true`; run it **once** for each model with the agreed protocol. Because the selected checkpoint equals the pretrained decoder, its test result would equal the baseline's.
* Open protocol questions for Quân: (a) report val on 61 or 59 images (471/472 duplicated in test)? (b) report test with and without duplicate pairs 518=532, 537=547? (c) which annotation version?

## 11. Draft report paragraphs

**Baseline reproduction.** We evaluated the released Dense-Chicken checkpoint (ResNet50-FPN backbone and density regressor) on the validation split of 61 images (batch size 1, input 600×336). The predicted count is the sum of the density map. It reaches
MAE 9.04 and RMSE 12.31 (MAPE 6.8 %); excluding the two validation images that also appear in the test set the values are 8.91 and 12.28. Inference takes 131 ms/image end to end (7.6 FPS) and 121 ms/image for the network alone (8.3 FPS) on an RTX 4050 Laptop GPU,
after discarding five warm-up images. These numbers could not be compared quantitatively with the original paper because its split and density-level definitions were not accessible to us.

**Fine-tuning setup.** To isolate the effect of training the decoder, we kept the pretrained backbone frozen (no gradients, BatchNorm in evaluation mode, weights and running statistics verified identical before and after training) and fine-tuned only the original
`DensityRegressor`, initialised from the released weights. Because the dataset provides no ground-truth density maps, we rendered them from the point annotations with a fixed Gaussian (σ = 4 px at 1280×720), choosing σ by its fit to the pretrained decoder's output on training images.

**Training configuration.** Adam, batch size 1, learning rate 1e-8 with cosine decay (selected from {1e-5, 1e-6, 1e-7, 1e-8} by validation MAE in a short probe), MSE density loss as in the original code, seed 42. The checkpoint was chosen by validation MAE, with the pretrained weights as epoch 0, and
the test split was not used. Training was stopped after six epochs without improvement.

**Results and prediction analysis.** Fine-tuning did not improve validation counting accuracy: validation MAE rose from 9.04 (pretrained, the selected model) to 11.27 after six epochs, although the validation density loss fell by 5.7 %. The change was a near-uniform 8.5 % reduction of the predicted counts (bias +2.5 → −8.2)
with almost unchanged density-map shapes. Overall the pretrained model is accurate (Pearson r = 0.99) with errors that grow with density in absolute terms (MAE 4.1, 10.1 and 12.7 for low, medium and high-density tertiles) but shrink in relative terms; it over-counts the far, small, densely packed chickens and under-counts the near ones,
and no association with brightness, contrast or sharpness was found once density was controlled. We conclude that a plain MSE fine-tune of the original decoder on this data offers no benefit and slightly biases the counts, which makes the pretrained model (MAE 9.04, RMSE 12.31 on validation) the reference baseline for the decoder-enhancement study.
