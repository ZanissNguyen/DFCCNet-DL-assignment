# Comparative Evaluation Results (Test Split, N = 123)

| Exp | Backbone | Decoder | Val MAE | Test MAE | Test RMSE | Bias | Pure GPU Time (s/img) | Pure GPU FPS | E2E Time (s/img) | E2E FPS | Decoder Active Params (Total) | Decoder GFLOPs |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Dense-Chicken pretrained | Original pretrained | 9.05 | **12.06** | **18.17** | -2.47 | 0.1352 | 7.40 | 0.1595 | 6.27 | 799,469 | 503.22 |
| **B** | Dense-Chicken pretrained (frozen) | Original pretrained + fine-tune (epoch 2) | 8.76 | **12.37** | **19.59** | -6.57 | 0.1363 | 7.34 | 0.1614 | 6.19 | 799,469 | 503.22 |
| **C** | Dense-Chicken pretrained (frozen) | Enhanced (Multi-scale 3x3/5x5/7x7) | 9.42 | **12.50** | **18.92** | -5.04 | 0.1404 | 7.12 | 0.1619 | 6.18 | 796,481 (832,033) | 493.22 |
