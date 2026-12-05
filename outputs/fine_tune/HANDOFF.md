# Hand-off to Quân (evaluation) — decoder-only fine-tune, control branch

All numbers below are on the **validation split (61 images)**. The test split has not been evaluated. Details: [`experiment_notes.md`](experiment_notes.md); reasons: [`decisions.md`](decisions.md); integrity: [`SHA256SUMS.txt`](SHA256SUMS.txt) (`sha256sum -c SHA256SUMS.txt` from the repo root).

## 1. What you get
| Item | Path | Notes |
|---|---|---|
| Pretrained baseline | `result/backbone.pth`, `result/generate_density.pth` | Kaggle model `zaniss/dfccnet` (`baseline-from-article` v1) |
| Fine-tuned decoder (main run, epoch 2) | `outputs/fine_tune/fine_tune_density.pth` | **decoder `state_dict` only** (799,469 params); backbone is *not* inside; pair with the pretrained `backbone.pth` |
| Last epoch of the same run | `outputs/fine_tune/last_decoder.pth` | epoch 5, not selected |
| Ablation (fixed-σ GT) | `outputs/fine_tune/runs/sigma4_fixed/` | its "selected" file equals the pretrained decoder; `last_decoder.pth` is epoch 6 |
| Config (exact) | `outputs/fine_tune/config.yaml`, `configs/finetune_decoder.yaml` | `config.yaml` records `output_dir: ./outputs/fine_tune_gt_imgnn` (folder merged after the run) |
| Split / annotation | `chicken/Train_Test_Val_chicken.json` (416/61/123), `chicken/chicken_annocation.json` | hashes in `SHA256SUMS.txt` |
| Results | `outputs/fine_tune/evaluation/{metrics.json, per_image_errors*.csv, plots/, visualizations/}` | `metrics.json` = baseline vs fine-tuned side by side |

`*.pth` files are gitignored: send them as files.

## 2. How to load the fine-tuned model
```python
import torch
from model import DensityRegressor                # the original, unchanged decoder
from utils import load_checkpoint
backbone = load_checkpoint('result/backbone.pth').cuda().eval()        # pickled Resnet50FPN: model.py must be importable, weights_only=False
regressor = DensityRegressor(10, pool='mean')
regressor.load_state_dict(torch.load('outputs/fine_tune/fine_tune_density.pth', map_location='cpu'))
regressor.cuda().eval()
```
Or just: `python test.py --config configs/finetune_decoder.yaml` (val) — reproduces MAE 8.76 / RMSE 12.12.

## 3. Protocol used (keep it identical for test)
Batch 1; image resized so the long side is 600 and both sides are multiples of 8 (1280×720 → 600×336); predicted count = sum of the density map; ground truth = number of annotated points; MAE and RMSE over images;
timing excludes the first 5 images, GPU-synchronised, three definitions in `metrics.json`. Evaluation command (refuses `test` unless `allow_test: true`):
`python eval_baseline.py --config <yaml with eval_baseline.split: test, allow_test: true>` — run **once per model**.

## 4. Numbers you can quote (val, 61 images)
| Model | MAE | RMSE | Comment |
|---|---|---|---|
| Pretrained baseline | 9.04 | 12.31 | paper: 9.03 / 12.09 |
| Fine-tuned (epoch 2) | 8.76 | 12.12 | **not a reliable improvement** (ΔMAE −0.28, CI95 [−1.39, +0.80], p = 0.62); equals a ×0.981 rescale of the baseline's counts (8.78); selected on the same val images → optimistic |

## 5. Decisions needed from you / the team
1. Which models go to the one-shot test evaluation: baseline and the epoch-2 checkpoint? (The epoch-2 gain is within noise.)
2. Duplicate images: val 471=540 and 472=541 (val = test!), val 445=476 and 448=456, test 518=532 and 537=547. Report with and without them? (`metrics.json` lists the val ones.)
3. Which annotation version: the rebuilt file (train has +28 points in 19 images vs the paper's 70,777) — val/test are identical to the paper's counts.

## 6. Known issues in existing team code (documented, NOT fixed here)
* `notebooks/kaggle.ipynb` cell 8 picks `reg_test` **before** training runs; on a fresh session the fine-tuned file does not exist yet, so it silently falls back to the pretrained decoder and `test.py` evaluates the wrong model. (Found by code reading, not executed.)
* The notebook's data/kernel discovery does not match the Kaggle dataset layout (`dense-chicken/`, `conv/conv/`), and `TEST_SPLIT` is used for both selection and testing — setting it to `test` would leak test into selection.
* The released kernel files contain duplicates (`_08 == _09`, `_11 == _12` for both feature maps), i.e. 3 distinct kernel sizes instead of the paper's 5 scales; the checkpoint was trained/evaluated with these.
* `load_config` ignores unknown YAML keys silently — use `python check_configs.py`.
* `test.py` timing includes JPEG decoding and 10 kernel file reads per image; its "FPS" is not a pure network speed.
* `notebooks/annocation.ipynb`: some markdown text contradicts its own outputs (e.g. counts of polygon/point agreement).
* The paper says train/val/test come from different videos, yet exact duplicate images exist across val/test.
* The pretrained decoder's **train** MAE (16.78) is higher than its val MAE (9.04); unexplained (open question for the EDA owner).
