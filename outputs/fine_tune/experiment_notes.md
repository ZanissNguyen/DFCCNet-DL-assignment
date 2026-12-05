# Experiment notes — decoder-only fine-tune of DFCCNet on Dense-Chicken (control branch)

Branch `fine-tune` (from `master@dff0537`). Every number states its split. **All results are on the validation split (61 images). The test
split was never evaluated or used** (protocol with Quân not confirmed; see §9–10). The reasoning behind each design choice is in
[`decisions.md`](decisions.md). *Revision note:* the first version of this file (written before the paper PDF was available) concluded that fine-tuning
*degraded* counting. The paper's GT-density recipe changed that picture, so §1–§7 were rewritten; the old fixed-σ run is kept as an ablation.

## 1. Hypothesis tested

> **H.** With the ResNet50-FPN backbone frozen, continuing to train the *original, unchanged* `DensityRegressor` on the Dense-Chicken train split
> (original MSE loss; GT density maps rendered from the point annotations) lowers the **validation count MAE** below the released checkpoint's 9.04.

Prior expectation: little or no gain, because the released decoder was already trained on this data (the backbone's BatchNorm counters, 18304 = 416 × 44,
are consistent with 44 epochs over the 416 train images — an inference). The run is a *control* for the decoder-enhancement study.

**Result: H is not supported.** Best validation MAE after fine-tuning is **8.76** vs 9.04 (−0.28, bootstrap 95 % CI [−1.39, +0.80], paired permutation p = 0.62; SE of a 61-image MAE ≈ 1.08).
That difference is indistinguishable from zero, and it is explained by a **uniform 2.8 % shrink of every predicted count** (a one-scalar recalibration), not by better localisation (§6).
With a different GT recipe (fixed σ) the same fine-tune made counts clearly *worse* (val MAE 11.27 after 6 epochs): the size of the drift depends on the GT recipe, the absence of a real gain does not.

## 2. How to reproduce

```bash
# environment: Python 3.13, torch 2.11+cu128 (original: 3.8 / 1.11). Data/checkpoints (gitignored):
#   chicken/{images,conv}, chicken/*.json  and  result/{backbone.pth,generate_density.pth}  (Kaggle: zaniss/dense-chicken-from-dfccnet, zaniss/dfccnet)
python test.py             --config configs/default.yaml            # official baseline script, split val
python eval_baseline.py    --config configs/baseline_eval.yaml      # + per-image CSV, metrics.json, plots, timing
python analyze_errors.py   --config configs/baseline_eval.yaml
python generate_density.py --config configs/finetune_decoder.yaml   # paper-style GT maps -> chicken/annocation_imgnn (train+val)
python train.py            --config configs/finetune_decoder.yaml   # MAIN run (~17 min, 5 epochs before early stop)
python test.py             --config configs/finetune_decoder.yaml   # reload check of the fine-tuned checkpoint (val)
python eval_baseline.py / analyze_errors.py / compare_models.py / plot_curves.py  --config configs/finetuned_eval.yaml
# ablation (fixed-sigma GT) + diagnostic evaluation of its last epoch:
python generate_density.py --config configs/finetune_decoder_sigma4.yaml ; python train.py --config configs/finetune_decoder_sigma4.yaml
python eval_baseline.py / analyze_errors.py / compare_models.py / plot_curves.py  --config configs/diag_sigma4_eval.yaml
```

Init checkpoints (Kaggle model `zaniss/dfccnet`, `baseline-from-article` v1): `backbone.pth` sha256 `2bce107f0f58bb8a…`, `generate_density.pth` `304bd5b4c69fcf87…`;
split `5d9c50ac2ff19e0f…`; annotation `f6086f5df23dd749…` (full hashes in `run_info.json`).

## 3. Setup actually used

| Item | Main run (`configs/finetune_decoder.yaml`) | Ablation (`configs/finetune_decoder_sigma4.yaml`) |
|---|---|---|
| GT density | one Gaussian per image, σ = 0.1 × the image's **mean nearest-neighbour distance** (paper §3.1.2 style; β=0.1 chosen by fit to the pretrained output on TRAIN images), sum = #points | fixed Gaussian σ = 4 px @1280×720, sum = #points |
| Backbone | pretrained, `requires_grad=False`, `eval()` re-applied every epoch, SHA-256 of all tensors incl. BN running stats identical before/after (a negative control confirms the check detects BN drift) | same |
| Decoder | original `DensityRegressor(10)` (799,469 params) initialised from `generate_density.pth`; the only parameters in the optimizer | same |
| Loss | `MSELoss + 1e-9·ExtraLoss` (unchanged; the paper's λ is also 1e-9) | same |
| Optimizer | Adam, batch 1, **lr 1e-8**, cosine → 0 (20 planned epochs), seed 42, cuDNN deterministic flag (training is **not** bit-reproducible, §8) | same |
| Selection | **validation MAE**, strict improvement, epoch 0 (pretrained) is a candidate, early stop patience 3 | patience 6 |
| Hardware | RTX 4050 Laptop 6 GB, torch 2.11.0+cu128, ~3.5 min/epoch + ~13 s val | same |

The LR was chosen on *val* from a short probe with the fixed-σ recipe (`outputs/lr_probe`, decisions D14); it was not re-tuned for the paper-style GT.

## 4. Results (split = **val**, 61 images, batch 1, 600×336 input)

| Model | MAE | RMSE | bias (mean signed error) | MAPE | end-to-end ms/img (FPS) | model-only ms/img (FPS) |
|---|---|---|---|---|---|---|
| **Baseline = released pretrained decoder** | **9.04** | **12.31** | +2.46 | 6.8 % | 130.9 (7.64) | 120.9 (8.27) |
| **Fine-tuned, main run, best epoch 2 (selected by val MAE)** | **8.76** | **12.12** | −1.62 | 6.4 % | 136.0 (7.35) | 122.5 (8.16) |
| Ablation fixed-σ4, selected by val MAE = epoch 0 | 9.04 | 12.31 | +2.46 | 6.8 % | — (identical to baseline) | — |
| Ablation fixed-σ4, last epoch 6 (diagnostic, not selected) | 11.27 | 14.99 | −8.19 | 8.9 % | 144.5 (6.92) | 125.2 (7.99) |
| Paper, Tables 7/9 (val) | 9.03 | 12.09 | — | — | 16.15 FPS on RTX A5000, protocol not described | |

* Excluding the two val images byte-identical to test images (471, 472; n = 59): baseline 8.91 / 12.28, main fine-tuned 8.77 / 12.22.
* **Baseline reproduction:** paper val MAE 9.03 / RMSE 12.09 vs ours 9.04 / 12.31 (MAE within 0.01; RMSE +1.8 %). The paper's test numbers (MAE 12.07, RMSE 18.20) were **not** reproduced — test was not run.
* Timing: 5 warm-up images excluded, 56 timed, GPU-synchronised. "Model-only" starts with the image already on the GPU and still reads the 10 kernel `.npy` files from disk per image (original behaviour); with kernels cached ≈ 118–120 ms. The architecture is identical for all rows, so **differences between rows are measurement noise**: re-measuring the same checkpoint gave 130.9 → 136.0 ms (main model) and 132.4 → 144.5 ms (ablation), i.e. ±5–9 % run to run on this laptop GPU shared with the desktop. The table lists the values stored in each `metrics_*.json` (the baseline from its Step-2 run). Our ≈ 7–8.4 FPS is **not comparable** to the paper's 16.15 FPS (RTX A5000, protocol undisclosed).
* **Paper density levels** (Fig. 9: level1 < 100, level2 100–200, level3 > 200 chickens; 64 / 58 / 62 images = val + test pooled — I verified the thresholds by counting GT labels: 64/58/62). Table 8, DFCCNet, val+test: MAE 4.26 / 9.85 / 19.17, NAE 0.074 / 0.071 / 0.068. Ours on **val only** (n = 20 / 19 / 22): baseline MAE 4.09 / 9.36 / 13.27 (NAE 0.085 / 0.071 / 0.050); main fine-tuned 3.76 / 7.56 / 14.33 (NAE 0.080 / 0.059 / 0.054). Not directly comparable: the paper pools the 123 test images; the large level-3 gap is consistent with the test set being harder (paper test MAE 12.07 vs val 9.03) but I cannot verify that without running test. `evaluation/paper_density_levels_val.json`.

Paired change main fine-tuned vs baseline (val, n=61): ΔMAE −0.28 (CI95 [−1.39, +0.80], p = 0.62), ΔRMSE −0.19; 33 images better, 28 worse. **No reliable difference.**
(Ablation last epoch vs baseline: ΔMAE +2.23, CI95 [−0.21, +4.56], p = 0.078.)

## 5. Training dynamics (val, per epoch)

| epoch | 0 (pretrained) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| **Main**: val MAE | 9.04 | 8.78 | **8.76** | 8.88 | 8.95 | 9.03 |
| **Main**: val RMSE | 12.31 | 12.00 | 12.12 | 12.38 | 12.48 | 12.59 |
| **Main**: val MSE (×1e-5) | 2.794 | 2.780 | 2.773 | 2.765 | 2.762 | 2.759 |
| **Main**: train MSE (×1e-5) | – | 2.668 | 2.662 | 2.657 | 2.653 | 2.650 |
| **Main**: train MAE (running) | – | 16.97 | 17.44 | 17.68 | 17.71 | 17.79 |

Ablation (fixed σ4), val MAE epochs 0–6: 9.04, 9.22, 10.11, 10.87, 11.14, 11.22, 11.27 while val MSE fell 5.7 % (`runs/sigma4_fixed/stats.txt`, `evaluation/plots/sigma4_run/learning_curves.png`). Main curves: `evaluation/plots/learning_curves.png`, numbers `evaluation/plots/convergence.json`.

* **Has it converged?** The density loss was still falling very slowly (val MSE −0.1 %/epoch at the end; LR had only decayed to 0.9e-8), but **val MAE is U-shaped**: a shallow minimum at epoch 2, then a steady climb back to the starting value (9.03 at epoch 5). Early stopping fired after 3 epochs without improvement. So it did not "converge" to something better than the start; it passed through a slightly better calibration and left it.
* **Would more training overfit?** Not in the classical sense: the val–train MSE gap is flat (1.13e-6 → 1.08e-6) and the *train* count error also rises (16.97 → 17.79). The extra epochs keep shrinking counts beyond the calibration optimum (the bias is already −1.6 at the best epoch and the trend continues), exactly like the faster drift of the ablation. This extrapolation was not run further.
* **Best epoch and why:** epoch 2 (val MAE 8.755) — the lowest of all epochs 0–5. Because the choice was made on the same 61 images that are used to report it, and two runs/recipes were tried, 8.76 is optimistic.
* Side finding: the pretrained decoder's **train** MAE (16.78, measured in the ablation run) is *higher* than its val MAE (9.04). Unexplained; train images are denser (mean 170 vs 158) but that does not obviously account for a ×1.9 gap.

## 6. What changed and why (error analysis on val)

**Pretrained model.** 37 images over-counted (mean +9.5), 24 under-counted (mean −8.4); net bias +2.5; Pearson r = 0.99; pred-vs-GT slope 0.998.
Absolute error grows with density (Spearman +0.43, p = 0.001; MAE 4.1 → 10.1 → 12.7 over low/mid/high tertiles); relative error falls (MAPE 8.5 → 7.3 → 4.7 %, ρ = −0.27, p = 0.038); several of the worst *relative* errors are sparse images
(465: 40 chickens, +32 %; 473, 469, 477 at 16–18 %). The far (top) third is over-counted (+8.1 %), the near (bottom) third under-counted (−19.8 %). Brightness, contrast and sharpness show no association once density is controlled (|partial ρ| ≤ 0.12, p > 0.35).
The one robust association is with *density-map concentration*: images whose predicted map is more diffuse (less mass in the brightest 2 % of pixels relative to the GT rendering) are over-counted (ρ = −0.53, partial −0.58, p < 0.001) — an association, not proof of cause. Figures: `evaluation/plots/error_overview_*`, `failure_gallery_*`.

**Main fine-tuned model (epoch 2).** The predicted counts of **every** image shrank by a nearly constant factor: ratio fine-tuned/baseline = **0.972 ± 0.006**; density maps are almost identical in shape (pixel correlation 0.9992).
Over/under-counted images 37/24 → 29/32; bias +2.46 → −1.62. By tertile: low 4.09 → 3.76, **mid 10.10 → 8.62 (baseline bias +5.0 → +1.0)**, high 12.75 → 13.64 (bias +2.0 → −4.3). By region: far +5.7 %, middle −5.7 %, near −22.9 %.
So the gain comes from the over-counted mid-density images and is partly paid for in high-density images. The same effect is obtained *without any training* by multiplying the baseline's counts by **0.981**: val MAE 8.78 (fitted on val itself, optimistic) vs 8.755 for the fine-tuned model.
The fine-tune therefore learned a count recalibration, not a better counting function.

**Ablation (fixed σ4, last epoch).** Same mechanism, 3× stronger: ratio 0.915 ± 0.037, bias −8.19, over/under 11/50, pixel correlation 0.995, MAE 11.27; 34 of its 37 degraded images had baseline |error| < 10 and all 23 improved images were baseline over-counts (corr(change in |error|, baseline signed error) = −0.84).

**Likely mechanism (inference, consistent with all measurements, not isolated by an experiment):** the pretrained decoder outputs thin ridge-like density maps, so per-pixel MSE against *any* rendered Gaussian target stays high (relative MSE 0.75 for the best fixed σ, 0.89 for the paper-style recipe).
Reducing that MSE is easiest by lowering the diffuse mass, which lowers the *sum* — the count. The weights moved by < 2e-5, yet the count is a sum over 201,600 pixels, so tiny drifts matter. A sharper/larger GT mismatch (fixed σ4) drifts faster than the closer paper-style one. The authors' real GT maps were not available to test this.

## 7. Interpretation: can the original decoder adapt to Dense-Chicken with a frozen backbone?

**Not in a measurable way.** The released decoder is already at (or very near) the optimum this data and loss can give: continued MSE training only moves the global count scale. With the paper-style GT the best case is −0.28 MAE (−3 %), inside the sampling error and equal to a one-parameter post-hoc rescaling;
with a fixed-σ GT it is clearly harmful. This is a valid **"no improvement"** result and the right control for the enhancement branch: a modified decoder must beat **9.04 / 12.31 (val)**, and — importantly — any gain of ≲ 0.3 MAE should be checked against a simple global rescaling before it is credited to the architecture.
Qualifiers: GT maps are our approximation of the authors' (constants unspecified in the paper), one seed, one LR path, 61 val images.

## 8. Limitations (be honest when quoting numbers)

* GT density maps are generated by us; the paper states the recipe only qualitatively (adaptive Gaussian window from the mean nearest-neighbour distance), so β=0.1 was fitted to the pretrained output (relative MSE 0.89; a fixed σ≈2 px fits better, 0.75). The pretrained output is not Gaussian-blob-like, so no recipe fits well.
* 61 val images → SE of MAE ≈ 1.08; the two best-vs-baseline comparisons use the same 61 images used for selection; two recipes were tried (selection effect). Two val images are duplicated in test (471=540, 472=541) and two pairs are duplicated inside val (445=476, 448=456), although the paper says sets come from different videos.
* **Not bit-reproducible:** the seed makes runs similar, not identical (difference ≈ 1e-3 MAE after 24 steps — far below the ±0.28 effect discussed). `torch.use_deterministic_algorithms` was deliberately not enabled (it could change speed and numerics of the reported run).
* One seed; LR chosen on a short probe with the *other* GT recipe; batch size 1 inherited from the original code.
* The annotation file used has 28 more train points than the paper's Table 1 (70,805 vs 70,777; rebuilt polygons) — val/test are identical to the paper's counts.
* The released kernel code produces only 3 distinct kernel sizes per feature map although the paper describes 5 scales (0.8, 0.9, 1.0, 1.1, 1.2): `_08 == _09` and `_11 == _12` after floor/ceil rounding. The checkpoint was evaluated with these same files.
* Timing is from a laptop GPU shared with the desktop (Windows), so absolute FPS is not comparable to the paper's.

## 9. Acceptance checklist

| Criterion | Status | Evidence |
|---|---|---|
| Baseline uses the correct checkpoint | ✅ | hashes = Step-1 audit; reproduces paper val 9.03/12.09 within 0.01 MAE |
| Split stated everywhere | ✅ | `split: val` in every table/JSON |
| Timing reported | ✅ | §4: GPU, batch 1, 600×336, 5 warm-ups excluded, three definitions |
| Fine-tune starts from the right backbone + decoder | ✅ | epoch-0 val MAE 9.0396 = baseline exactly; `run_info.json` |
| Backbone frozen / decoder updated | ✅ | 0/161 backbone params with grad; 10/10 decoder params with finite non-zero grad; backbone hash unchanged; decoder hash changed |
| Test not used for selection | ✅ | `eval_split=val`; `train.py` refuses `test`; test never evaluated |
| `fine_tune_density.pth` loads in the eval pipeline | ✅ | `eval_baseline.py` **and the official `test.py`** give 8.76 / 12.12 |
| Metrics, logs, config, visualisations present | ✅ | `stats.txt`, `train_log.txt`, `run_info.json`, `config.yaml`, `evaluation/{metrics.json, per_image_errors*.csv, plots/, visualizations/}` |
| Fixed seed | ⚠️ seeded, not bit-reproducible | seed 42 + cuDNN deterministic flag; two identical 24-step runs gave different weights (val MAE after 24 steps 13.7442 vs 13.7433; loss differs ~1e-13 relative) — cause not investigated (likely non-deterministic backward kernels such as bilinear upsampling) |
| Test-set result for the final report | ⏸ not done | protocol with Quân not confirmed |
| Paper comparison | ✅ (val) / ⏸ (test, FPS, density levels) | §4 |

## 10. Hand-off to Quân

* **Checkpoints** (`*.pth` are gitignored — share as files): `outputs/fine_tune/fine_tune_density.pth` = decoder `state_dict` **only** (main run, epoch 2; file sha256 `c4ac0d92c0e764fc…`); load with
  `r = DensityRegressor(10, pool='mean'); r.load_state_dict(torch.load(p, map_location='cpu'))` and pair with `result/backbone.pth` (full pickled `Resnet50FPN`: `model.py` must be importable, `weights_only=False`).
  `outputs/fine_tune/last_decoder.pth` is epoch 5 of the same run (not selected). The ablation's checkpoints are under `outputs/fine_tune/runs/sigma4_fixed/` (its "selected" file equals the pretrained decoder).
* **Config:** `outputs/fine_tune/config.yaml` (resolved, reloadable; its `output_dir` still says `./outputs/fine_tune_gt_imgnn` because the run was launched before the folders were merged) and `configs/finetune_decoder.yaml`.
* **Split / data:** `Train_Test_Val_chicken.json` (416 / 61 / 123, sha `5d9c50ac…`); annotation `chicken_annocation.json` (sha `f6086f5d…`). Decision recorded: report val on the official **61** images.
* **Protocol:** batch 1, resize so the long side is 600 (multiples of 8; 1280×720 → 600×336), count = sum of the density map, MAE/RMSE over images, 5 warm-up images excluded from timing.
* **Final test number:** `eval_baseline.py` refuses `test` unless `eval_baseline.allow_test: true`. Evaluate each model **once**. Open items for Quân: (a) which models go to test (baseline and the epoch-2 checkpoint; the latter is optimistic on val); (b) report test with/without duplicate pairs 518=532, 537=547 (and 471/472↔540/541 for val).

## 11. Draft report paragraphs

**Baseline reproduction.** We evaluated the released Dense-Chicken checkpoint (ResNet50-FPN backbone and density regressor) on the 61-image validation split (batch size 1, input 600×336); the count is the sum of the predicted density map. It reaches MAE 9.04 and RMSE 12.31 (MAPE 6.8 %),
in line with the published validation values (MAE 9.03, RMSE 12.09). Inference takes 131 ms per image end to end (7.6 FPS) and 121 ms for the network alone (8.3 FPS) on an RTX 4050 Laptop GPU after discarding five warm-up images; this is not comparable to the paper's 16.15 FPS, which was obtained on a different GPU with an unspecified protocol.

**Fine-tuning setup.** To isolate the effect of training the decoder, we froze the pretrained backbone (no gradients, BatchNorm in evaluation mode, weights and running statistics verified identical before and after training) and fine-tuned only the original `DensityRegressor`, initialised from the released weights.
As the dataset ships no ground-truth density maps, we rendered them from the point annotations following the paper's description (a Gaussian whose size is set by the image's mean nearest-neighbour distance, scaled by β = 0.1, chosen by its fit to the pretrained decoder's output on training images); a fixed-σ recipe was run as an ablation.

**Training configuration.** Adam, batch size 1, learning rate 1e-8 with cosine decay (picked from {1e-5, …, 1e-8} by validation MAE in a short probe), the original MSE density loss, seed 42; the checkpoint was selected by validation MAE with the pretrained weights as epoch 0, and the test split was not used. Training stopped after three epochs without improvement.

**Results and prediction analysis.** Fine-tuning did not yield a reliable improvement: the best validation MAE was 8.76 versus 9.04 for the pretrained decoder (paired bootstrap 95 % CI [−1.39, +0.80]; p = 0.62), and it returned to 9.03 within three further epochs.
The change was a uniform 2.8 % reduction of all predicted counts with unchanged density-map shapes (pixel correlation 0.999); multiplying the baseline's counts by 0.981 gives the same MAE (8.78). With a fixed-σ ground truth the same procedure shrank counts by 8.5 % and raised validation MAE to 11.27, showing that density-MSE fine-tuning is sensitive to how the target maps are rendered.
The pretrained model is accurate (Pearson r = 0.99), its absolute error grows with density (MAE 4.1, 10.1, 12.7 across tertiles) while its relative error falls; it over-counts the far, densely packed chickens and under-counts the near ones, and no dependence on brightness, contrast or sharpness was found once density was controlled.
We conclude that a plain MSE fine-tune of the original decoder on Dense-Chicken offers no benefit beyond a global count recalibration, so the pretrained model (val MAE 9.04, RMSE 12.31) is the reference for the decoder-enhancement study.
