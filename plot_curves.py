# -*- coding: utf-8 -*-
"""
Learning curves + convergence / over-fitting diagnostics from <output_dir>/stats.txt.

    python plot_curves.py --config configs/finetune_decoder.yaml

Writes <plots_dir>/learning_curves.png and <plots_dir>/convergence.json.
Row epoch 0 of stats.txt is the loaded (pretrained) checkpoint evaluated without training.
Caveats built into the numbers: 'train' MAE/loss are running averages over the epoch while the weights
change; val has only 61 images so its MAE has a sampling error of about +-1.
"""
import os
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import load_config

cfg = load_config("plot_curves")
rows = list(csv.DictReader(open(os.path.join(cfg.stats_dir, "stats.txt"))))
col = lambda k: np.array([float(r[k]) for r in rows])
ep = col("epoch").astype(int)
tl, tm, tmae, trmse = col("train_loss"), col("train_mse"), col("train_mae"), col("train_rmse")
vl, vmae, vrmse, lr = col("val_loss"), col("val_mae"), col("val_rmse"), col("lr")
os.makedirs(cfg.plots_dir, exist_ok=True)
tr = ep >= 1
base_val, base_train_mae = vmae[0], tmae[0]            # epoch-0 values (nan if not measured)

fig, ax = plt.subplots(2, 3, figsize=(18, 9))
ax[0, 0].plot(ep[tr], tm[tr], "o-", label="train MSE (running avg over epoch)")
ax[0, 0].plot(ep, vl, "s-", label="val MSE")
if not np.isnan(tl[0]) or True:
    ax[0, 0].axhline(0, color="none")
ax[0, 0].set_xlabel("epoch"); ax[0, 0].set_ylabel("density-map MSE"); ax[0, 0].set_title("Loss: train vs val"); ax[0, 0].legend()
ax[0, 1].plot(ep, tmae, "o-", label="train MAE (running)"); ax[0, 1].plot(ep, vmae, "s-", label="val MAE")
ax[0, 1].axhline(base_val, color="gray", ls="--", label="pretrained val MAE {:.2f}".format(base_val))
b = int(ep[np.argmin(vmae)]); ax[0, 1].axvline(b, color="green", ls=":", label="best val epoch {}".format(b))
ax[0, 1].set_xlabel("epoch"); ax[0, 1].set_ylabel("MAE (counts)"); ax[0, 1].set_title("MAE: train vs val"); ax[0, 1].legend()
ax[0, 2].plot(ep, trmse, "o-", label="train RMSE"); ax[0, 2].plot(ep, vrmse, "s-", label="val RMSE")
ax[0, 2].set_xlabel("epoch"); ax[0, 2].set_title("RMSE: train vs val"); ax[0, 2].legend()
ax[1, 0].plot(ep[tr], lr[tr], "o-"); ax[1, 0].set_xlabel("epoch"); ax[1, 0].set_title("learning rate (used in epoch)"); ax[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
gap = vl - tm
ax[1, 1].plot(ep[tr], gap[tr], "o-", label="val MSE - train MSE"); ax[1, 1].axhline(0, color="k", lw=.8)
ax2 = ax[1, 1].twinx(); ax2.plot(ep[tr], (vmae - tmae)[tr], "s--", color="C1", label="val MAE - train MAE (right)")
ax[1, 1].set_xlabel("epoch"); ax[1, 1].set_title("Generalisation gap"); ax[1, 1].legend(loc="upper left"); ax2.legend(loc="upper right")
ax[1, 2].plot(ep, vmae - base_val, "s-"); ax[1, 2].axhline(0, color="k", lw=.8)
ax[1, 2].set_xlabel("epoch"); ax[1, 2].set_ylabel("val MAE - pretrained val MAE"); ax[1, 2].set_title("Change vs pretrained (negative = better)")
fig.tight_layout(); fig.savefig(os.path.join(cfg.plots_dir, "learning_curves.png"), dpi=110); plt.close(fig)


SE_MAE = float("nan")
if cfg.per_image_csv and os.path.exists(cfg.per_image_csv):      # SE of the baseline val MAE from its per-image errors
    _ae = np.array([float(r["abs_error"]) for r in csv.DictReader(open(cfg.per_image_csv))])
    SE_MAE = float(_ae.std(ddof=1) / np.sqrt(len(_ae)))


def slope(y, x):
    return float(np.polyfit(x, y, 1)[0]) if len(y) >= 3 else float("nan")


k = int(cfg.tail_epochs)
last = slice(-k, None)
res = {
    "epochs_run": int(ep[-1]),
    "pretrained_epoch0": {"val_mae": float(vmae[0]), "val_rmse": float(vrmse[0]), "val_mse": float(vl[0]),
                          "train_mae": float(tmae[0]), "train_rmse": float(trmse[0]), "train_mse": float(tm[0])},
    "best_val_epoch": b, "best_val_mae": float(vmae.min()),
    "val_mae_change_vs_pretrained_at_best": float(vmae.min() - vmae[0]),
    "val_mae_sampling_error_note": "61 val images -> SE(MAE) ~ {:.2f}".format(
        SE_MAE),
    "tail_window_epochs": k,
    "val_mae_tail": {"mean": float(vmae[last].mean()), "std": float(vmae[last].std()), "slope_per_epoch": slope(vmae[last], ep[last])},
    "val_mse_tail_slope_per_epoch": slope(vl[last], ep[last]),
    "train_mse_tail_slope_per_epoch": slope(tm[last], ep[last]),
    "train_mse_first_to_last_epoch_pct": float(100 * (tm[tr][-1] - tm[tr][0]) / tm[tr][0]),
    "val_mse_epoch0_to_last_pct": float(100 * (vl[-1] - vl[0]) / vl[0]),
    "val_mae_last_minus_best": float(vmae[-1] - vmae.min()),
    "gap_val_minus_train_mse": {"epoch1": float(gap[tr][0]), "last": float(gap[tr][-1])},
    "stats_file": os.path.join(cfg.stats_dir, "stats.txt"),
}
json.dump(res, open(os.path.join(cfg.plots_dir, "convergence.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
