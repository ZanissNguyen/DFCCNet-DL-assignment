# Decoder Architecture Ablation Study (Frozen ResNet50-FPN Backbone, Test Split N = 123)

| Exp | Variant | Multi-scale (3×3/5×5/7×7) | Residual Blocks (×4) | Skip (1×1) | Init | Best Val MAE (Epoch) | Test MAE | Test RMSE | Pure GPU FPS | Active Decoder Params (Total Module) | Decoder GFLOPs | ΔMAE vs. A (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A** | Baseline (Pretrained Original) | — | — | — | Joint Pretrained | 9.05 (Pretrained) | **12.06** | **18.17** | 7.40 | 799,469 | 503.22 | 0.00 (Ref) |
| **C** | Enhanced Decoder (Multi-scale) | ✓ | — | — | Random (Scratch) | 9.42 (Ep 19) | **12.50** | **18.92** | 7.12 | 796,481 (832,033) | 493.22 | +0.44 [-0.39, +1.25] |
| **D1** | Enhanced Decoder (Residual Only) | — | ✓ | — | Random (Scratch) | 13.13 (Ep 3) | **17.56** | **26.10** | 4.05 | 1,878,869 (1,914,421) | 1026.65 | +5.49 [+3.70, +7.36] |
| **D2** | Enhanced Decoder (Residual + Multi-scale) | ✓ | ✓ | — | Random (Scratch) | 13.46 (Ep 9) | **16.45** | **22.58** | 4.03 | 1,875,881 (1,911,433) | 1026.25 | +4.38 [+3.03, +5.73] |
