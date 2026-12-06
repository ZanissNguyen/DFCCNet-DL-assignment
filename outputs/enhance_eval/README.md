# Evaluation of the `enhance` branch checkpoints on VAL (61 images)

Split: **validation only** (test not used). Same protocol as the baseline: batch 1, 600x336 input, count = sum of density, MAE/RMSE over images.
Checkpoints: Drive folder shared by the enhance owner (`residual/`, `multiscale/`, `both/`); decoders trained **from scratch** (`init_regressor_ckpt: null`, lr 1e-5, early stopping on val MAE). The epoch kept is the best val MAE, i.e. selected on these same 61 images, so their numbers are optimistic.
Evaluated with `eval_baseline.py` + `compare_models.py` (`configs/enhance_*_eval.yaml`); the enhanced decoder code is a verbatim copy of branch `enhance` commit 5d4f0e7 (`enhance_model.py`). The 20 exemplars are run in chunks of 4 (exact same maths, needed on a 6 GB GPU).

| Model (config) | val MAE | val RMSE | bias | dMAE vs pretrained baseline (paired CI95, perm. p) | images better / worse | model-only ms (cached) |
|---|---|---|---|---|---|---|
| pretrained baseline | 9.04 | 12.31 | +2.46 | - | - | 120 |
| fine-tuned decoder (our branch, epoch 2) | 8.76 | 12.12 | -1.62 | -0.28 [-1.39, +0.80], p=0.62 | - | ~120 |
| enhanced_r0_m1 (multiscale) | 9.42 | 12.42 | +0.40 | +0.38 [-1.01, +1.73], p=0.60 | 25 / 32 | 120 |
| enhanced_r1_m1 (residual + multiscale) | 13.46 | 16.45 | +2.72 | +4.42 [+2.17, +6.65], p=0.0005 | 16 / 45 | 240 |
| enhanced_r1_m0 (residual) | 13.14 | 18.38 | -8.41 | +4.10 [+1.27, +7.20], p=0.009 | 25 / 36 | 237 |

Reproduction check: my val MAE equals the owner's `stats.txt` best epoch within 0.004 (9.418 vs 9.415, 13.455 vs 13.453, 13.138 vs 13.142), RMSE identical to 2 decimals.

Reading (val only): no enhanced decoder beats the pretrained baseline; `r0_m1` is statistically indistinguishable from it; both residual variants are significantly worse (and about 2x slower), mostly on high-density images (r1_m0 under-counts them by ~21). Caveats: these decoders were stopped early (8-24 epochs; val MAE jumps by several counts between epochs), trained with a different (from-scratch) setup than our fine-tune control, and the GT density they used is not the one used here. Files: `metrics_*.json`, `per_image_errors_*.csv`, `compare_*.json`, `plots/`, `visualizations/` (checkpoints gitignored; Drive file ids in `ckpt/SOURCE.txt`).
