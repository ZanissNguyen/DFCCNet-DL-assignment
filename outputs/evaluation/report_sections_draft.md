# Final Report Sections for LNCS Paper (Quân — Evaluation, Ablation & Discussion)

> Bản thảo hoàn chỉnh (đã cập nhật đầy đủ số liệu mới nhất sau khi evaluate lại checkpoint `enhanced_r1_m0.pth` mới `LR=1e-4`), sẵn sàng đưa vào file LaTeX `main.tex` trên Prism cho 4 mục Quân phụ trách: **Experimental Setup**, **Quantitative Results**, **Ablation Study**, và **Discussion**.

---

## 1. Experimental Setup & Evaluation Protocol

All comparative and ablation experiments are conducted on the **Dense-Chicken** dataset comprising 600 RGB images (`1280 × 720` pixels) partitioned into the official split of **416 training**, **61 validation**, and **123 test** images (`Train_Test_Val_chicken.json`). Following strict experimental hygiene, all hyperparameter tuning, ground-truth density rendering choices, and checkpoint selections (via validation MAE early stopping) were performed exclusively using the training and validation splits; the test split was evaluated once under a locked protocol.

To isolate the contribution of the density regression decoder, all adapted configurations retain the identical Dense-Chicken pretrained **ResNet50-FPN** feature extractor (`backbone.pth`, frozen in `eval()` mode with `requires_grad=False`, `8.54M` active parameters across `conv1–conv4`) and the same 10-channel multi-scale exemplar correlation mechanism (`extract_features` over 20 foreground chicken exemplars). Input frames are resized such that the longer side equals 600 pixels and both dimensions are multiples of 8 (`336 × 600`), normalized with ImageNet statistics.

Counting accuracy is quantified on the test split using **Mean Absolute Error (MAE)** and **Root Mean Squared Error (RMSE)**:
$$
\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} |\hat{C}_i - C_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (\hat{C}_i - C_i)^2},
$$
where $C_i$ denotes the ground-truth point annotation count and $\hat{C}_i = \sum_{x,y}\hat{D}_i(x,y)$ is the integrated density prediction. All efficiency benchmarks are measured back-to-back in a single unified session on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** with PyTorch `2.14.1+cu126` at batch size 1, using 5 GPU warm-up iterations and explicit `torch.cuda.synchronize()` barriers. We report both **pure GPU network latency** (with exemplar kernels cached in RAM) and **end-to-end latency** (including JPEG decoding, image preprocessing, host-to-device transfer, and kernel loading), alongside active forward parameter counts and GFLOPs.

---

## 2. Quantitative Results (Comparative Experiments)

Table 1 summarizes the comparative performance across the baseline and decoder adaptation strategies on the held-out test split ($N = 123$):
* **Config A (Baseline):** Released pretrained backbone + pretrained original `DensityRegressor` (`799,469` parameters) without further training.
* **Config B (Fine-tuned Original Decoder):** Frozen pretrained backbone + original `DensityRegressor` initialized from `generate_density.pth` and fine-tuned (`lr = 10^{-8}`, cosine schedule, seed 42) on adaptive-Gaussian ground-truth maps ($\sigma = 0.1 \bar{d}_{\text{NN}}$), selected at Epoch 2 by validation MAE (`8.76` vs. `9.05`).
* **Config C (Enhanced Multi-scale Decoder):** Frozen pretrained backbone + `DensityRegressorEnhance` equipped with the parallel `3×3 / 5×5 / 7×7` Multi-scale Context Block (`enhanced_r0_m1`), trained from random initialization (`lr = 10^{-5}`) and selected at Epoch 19 by validation MAE (`9.42`).

| Exp | Configuration | Val MAE | Test MAE ↓ | Test RMSE ↓ | Signed Bias | Pure GPU Time (s/img) | Pure GPU FPS ↑ | E2E FPS ↑ | Active Decoder Params | Decoder GFLOPs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Pretrained Baseline (`Original`) | 9.05 | **12.06** | **18.17** | −2.47 | **0.1478** | **6.77** | **5.74** | 799,469 | 503.22 |
| **B** | Frozen Backbone + Fine-tuned Original | **8.76** | 12.37 | 19.59 | −6.57 | **0.1478** | **6.77** | 5.73 | 799,469 | 503.22 |
| **C** | Frozen Backbone + Enhanced (`Multi-scale`) | 9.42 | 12.50 | **18.92*** | −5.04 | 0.1506 | 6.64 | 5.68 | **796,481** | **493.22** |

*\*Best Test RMSE among **A/B/C** frozen-backbone trained decoders (**B** and **C**).*

**Key Observations:**
1. **Exact Baseline Reproduction:** Config **A** achieves a test MAE of `12.06` and RMSE of `18.17` (validation MAE `9.05`), reproducing the published DFCCNet metrics (`12.07` MAE / `18.20` RMSE on test; `9.03` MAE on validation) within `0.01` MAE.
2. **Decoder-Only Fine-Tuning (`B`) Shifts Global Calibration:** On the validation set (where **A** had a positive bias of `+2.46`), fine-tuning shrank predicted counts uniformly by `~2.8%`, lowering validation MAE to `8.76`. On the denser test split — where **A** already undercounted slightly (`bias = −2.47`) — this downward shift deepened undercounting (`bias = −6.57`), yielding `Test MAE = 12.37` (`ΔMAE = +0.31`, 95% CI `[−0.48, +1.10]`, $p = 0.455$) and worsening `Test RMSE` to `19.59` (`ΔRMSE = +1.42`, 95% CI `[+0.42, +2.26]`).
3. **Competitiveness of From-Scratch Multi-scale Decoder (`C`):** Despite random initialization on 416 images, **C** achieves statistical parity with **A** (`Test MAE = 12.50`, `ΔMAE = +0.44`, 95% CI `[−0.39, +1.25]`, $p = 0.304$), beats **B** on Test RMSE (`18.92` vs. `19.59`), and uses fewer active parameters (`796.5K` vs. `799.5K`) and lower compute (`493.22` vs. `503.22` GFLOPs) at comparable speed (`6.64` vs. `6.77` FPS). On dense flocks (`>120` chickens, $n=66$), **C** outperforms both **A** and **B** (`18.05` vs. `18.31` and `18.98`), and reduces MAE by **15.1%** on `100–200` chickens (`8.97` vs. `10.56`).

---

## 3. Ablation Study

Table 2 evaluates the architectural components of `DensityRegressorEnhance` under the identical frozen ResNet50-FPN backbone and test protocol: the original sequential decoder (**A**), Multi-scale context aggregation (**C**), four Residual blocks (**D1**, re-trained with `lr = 10^{-4}` cosine decay), and their combination (**D2**, trained under `lr = 10^{-5}`).

| Exp | Decoder Variant | Multi-scale (`3/5/7`) | Residual (`×4`) | Train LR | Best Val MAE (Ep) | Test MAE ↓ | Test RMSE ↓ | Pure GPU FPS ↑ | Active Decoder Params | Decoder GFLOPs | ΔMAE vs. A (95% CI) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A** | Original Sequential (Joint Pretrained) | — | — | — | 9.05 (—) | **12.06** | **18.17** | **6.77** | 799,469 | 503.22 | 0.00 (Ref) |
| **C** | Multi-scale Only (`enhanced_r0_m1`) | ✓ | — | `1e-5` | 9.42 (Ep 19) | **12.50** | 18.92 | 6.64 | **796,481** | **493.22** | +0.44 [−0.39, +1.25] |
| **D1** | Residual Only (`enhanced_r1_m0`) | — | ✓ | `1e-4` | **9.05** (Ep 9) | 12.74 | **18.39** | 3.87 | 1,878,869 | 1,026.65 | +0.68 [−0.36, +1.68] |
| **D2** | Residual + Multi-scale (`enhanced_r1_m1`) | ✓ | ✓ | `1e-5` | 13.46 (Ep 9) | 16.45 | 22.58 | 3.86 | 1,875,881 | 1,026.25 | +4.38 [+3.03, +5.73] |

*(Note: Execution-hook tracing revealed `35,552` inactive `1×1` skip-projection parameters instantiated in `DensityRegressorEnhance` when `use_skip=False`; Table 2 reports active forward parameters.)*

**Ablation Findings:**
* **Impact of Learning Rate on Deeper Residual Decoders (`D1`):** When trained with `lr = 10^{-4}` and cosine annealing, the 4-block Residual decoder (**D1**) achieves **Val MAE `9.05` / Val RMSE `11.82`** (surpassing Baseline **A**'s Val RMSE of `12.32`) and reaches **Test MAE `12.74` / Test RMSE `18.39`** (`p = 0.190` vs. **A** — statistically indistinguishable overall, and **outperforming both B and C on Test RMSE**). Furthermore, **D1** achieves the **lowest error of all five models on dense scenes (`>120` chickens: `17.28` MAE / `23.56` RMSE)** and `100–200` chickens (`8.91` MAE).
* **Accuracy–Efficiency Trade-off (`C` vs. `D1`):** While **D1** improves Test RMSE and dense-scene accuracy over **C**, adding four Residual blocks increases active decoder parameters by **2.35×** (`1.88M` vs. `0.80M`) and doubles FLOPs (`1,027` vs. `493` GFLOPs), reducing GPU throughput from **`6.64 FPS` down to `3.87 FPS`**. Thus, **C** offers a substantially better accuracy-per-FLOP balance for real-time deployment, while **D1** is preferable when maximizing dense-crowd RMSE is prioritized over latency.
* **Training-Budget Sensitivity of `D2`:** Under the smaller `lr = 10^{-5}` schedule, **D2** (`16.45` MAE) stopped early at Epoch 9 before full convergence (`03_ablation_convergence_curves.png`), highlighting that deeper residual decoders require a higher initial learning rate (`10^{-4}`) to converge on 416 training images.

---

## 4. Condition-Based Analysis & Discussion

### 4.1 Impact of Flock Density, Spatial Crowding, and Illumination
Stratified evaluation across our EDA subgroups (`eda/dataset_summary.csv`, thresholds fitted on `train`) reveals consistent patterns across the 123 test images:
1. **Flock Density & Crowding Dominate Counting Error:** Across **A / B / C / D1**, MAE rises sharply with density: `4.44 / 4.14 / 5.67 / 7.42` on `<100` chickens ($n=44$), `10.56 / 9.18 / 8.97 / 8.91` on `100–200` chickens ($n=39$), and `21.91 / 24.54 / 23.45 / 22.33` on `>200` chickens ($n=40$). Using mean 3-nearest-neighbour point distance as a crowding proxy (since `val`/`test` lack XML boxes), MAE climbs **3.2–5.7×** from Loose Crowding (`4.73–7.66`) to Tight Crowding (`24.26–26.51`), where **D1** (`24.43`) nearly matches **A** (`24.26`) and outperforms both **C** (`25.32`) and **B** (`26.51`).
2. **Invariance to Global Illumination:** Low-brightness ($n=44$, MAE `10.40–11.89`) and high-brightness ($n=43$, MAE `10.21–11.58`) subsets yield comparable errors (`C` achieves the lowest Low-Brightness RMSE at `14.57`), confirming that ResNet50-FPN exemplar correlation features are robust to mean illumination shifts.
3. **Overcount vs. Undercount Asymmetry:** In extreme crowding (`>200` chickens), occlusion and perspective foreshortening cause systematic undercounting (`539.jpg`, `GT = 386`, predicted `321.6 / 313.9 / 315.0 / 320.4`), whereas all models share the same worst overcount frame `578.jpg` (`GT = 150`, `+47.6` on **A**, reduced to `+35.7` on **C** and `+40.1` on **D1**).

### 4.2 Methodological Limitations & Data Audit Findings
* **Synthetic vs. Proprietary Ground-Truth Density Maps:** Because the original authors' `.npy` ground-truth maps were not published, decoders trained from scratch (**C, D1, D2**) regress smoother Gaussian blobs rather than the razor-thin ridges of **A** (`04_qualitative_comparison_grid.png`).
* **Dataset Duplicate Audit:** Excluding cross-split duplicates (`540.jpg`, `541.jpg`, $n=121$) or all duplicates plus flagged `582.jpg` ($n=118$) shifts MAE by less than `0.24` across all models, leaving every ranking unchanged.
* **Computational Bottleneck:** Executing the decoder independently across all 20 exemplar correlation maps consumes **82–91% of total pipeline FLOPs** (`503` of `611` GFLOPs in **A**; `1,027` of `1,134` GFLOPs in **D1**); pooling exemplars prior to upsampling is a key avenue for real-time deployment.
