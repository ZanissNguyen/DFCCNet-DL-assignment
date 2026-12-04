import torch.nn as nn
from model import Resnet50FPN, DensityRegressor, weights_normal_init
from utils import (MAPS, Transform, TransformTrain, extract_features, ExtraLoss,
                   set_conv_dir, load_checkpoint)
from PIL import Image
import os
import torch
import json
import numpy as np
from tqdm import tqdm
from os.path import join
import random
import torch.optim as optim
import torch.nn.functional as F
from torch.optim import lr_scheduler

from config import load_config, save_config
from regressor_factory import build_regressor

# Mọi tham số đọc từ YAML -> chỉ còn 1 đối số dòng lệnh:  --config configs/xxx.yaml
cfg = load_config("train")
set_conv_dir(cfg.conv_dir)

data_path = cfg.data_path
anno_file = data_path + cfg.anno_file
data_split_file = data_path + cfg.split_file
im_dir = data_path + cfg.images_dir
gt_dir = data_path + cfg.density_dir

output_dir = cfg.output_dir
os.makedirs(output_dir, exist_ok=True)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)

criterion = nn.MSELoss().cuda()

FREEZE_BACKBONE = bool(cfg.freeze_backbone)

# ---------------------------------------------------------------------------
# 1) + 2) Load pretrained Dense-Chicken (nếu config trỏ checkpoint)
#     - init_backbone_ckpt  : backbone.pth  (torch.save cả object module)
#     - init_regressor_ckpt : generate_density.pth (state_dict của decoder)
#     ~ (null) => bỏ qua, giữ hành vi cũ: backbone ImageNet + decoder random.
# ---------------------------------------------------------------------------
resnet50_conv = Resnet50FPN()
if cfg.init_backbone_ckpt:
    resnet50_conv = load_checkpoint(cfg.init_backbone_ckpt)
    print("[init] backbone pretrained <- {}".format(cfg.init_backbone_ckpt))

regressor = build_regressor(cfg)
if cfg.init_regressor_ckpt:
    regressor.load_state_dict(load_checkpoint(cfg.init_regressor_ckpt))
    print("[init] decoder pretrained <- {}".format(cfg.init_regressor_ckpt))
else:
    weights_normal_init(regressor, dev=0.001)

# ---------------------------------------------------------------------------
# 3) SAU khi load xong 2 checkpoint mới freeze backbone
# ---------------------------------------------------------------------------
if FREEZE_BACKBONE:
    # Đóng băng backbone: không tính gradient, không cập nhật weight.
    # Giữ ở eval() để BatchNorm dùng statistics của pretrained thay vì
    # cập nhật running mean/var trên batch train.
    for param in resnet50_conv.parameters():
        param.requires_grad = False
    resnet50_conv.eval()
    n_frozen = sum(p.numel() for p in resnet50_conv.parameters())
    print("[freeze] Đóng băng ResNet50-FPN ({:,} trọng số) -> chỉ train DensityRegressor "
          "(generate_density.pth)".format(n_frozen))
else:
    resnet50_conv.train()
resnet50_conv.cuda()

optimizer0 = None   # optimizer của backbone (None khi freeze_backbone)
scheduler0 = None
if not FREEZE_BACKBONE:
    optimizer0 = optim.Adam(resnet50_conv.parameters(), lr=cfg.learning_rate)
    scheduler0 = lr_scheduler.StepLR(optimizer0, step_size=cfg.step_size, gamma=cfg.step_gamma)

# 4) optimizer chỉ chứa tham số của DECODER (DensityRegressor)
regressor.train()
regressor.cuda()
optimizer = optim.Adam(regressor.parameters(), lr=cfg.learning_rate)
scheduler = lr_scheduler.StepLR(optimizer, step_size=cfg.step_size, gamma=cfg.step_gamma)
n_opt = sum(p.numel() for g in optimizer.param_groups for p in g["params"])
print("[optim] optimizer chứa {:,} trọng số (chỉ decoder); optimizer0 = {}".format(
    n_opt, "None (freeze)" if optimizer0 is None else "Adam (backbone)"))

# ~ (null) trong YAML => tự quyết định: freeze thì khỏi lưu backbone cho đỡ nặng
SAVE_BACKBONE = cfg.save_backbone if cfg.save_backbone is not None else (not FREEZE_BACKBONE)

with open(anno_file) as f:
    annotations = json.load(f)

with open(data_split_file) as f:
    data_split = json.load(f)


# Early Stopping
PATIENCE = cfg.patience       # Ví dụ: 15
MIN_DELTA = cfg.min_delta     # Ví dụ: 0.01
early_stop_counter = 0
regressor_name = cfg.regressor_name if cfg.regressor_name else "generate_density"

# Ghi lại config đã resolve để có thể tái lập experiment
save_config(cfg, join(output_dir, regressor_name + "_config.yaml"))
print("[config]", cfg)


def train():
    if optimizer0 is not None:
        optimizer0.zero_grad()
    print("Training on chicken train set data")
    im_ids = data_split['train']
    random.shuffle(im_ids)
    train_mae = 0
    train_rmse = 0
    train_loss = 0
    pbar = tqdm(im_ids)
    cnt = 0
    for im_id in pbar:
        cnt += 1
        anno = annotations[im_id]
        boxes = anno['boxs']

        rects = list()
        for bbox in boxes:
            x1 = bbox[0][0]
            y1 = bbox[0][1]
            x2 = bbox[1][0]
            y2 = bbox[1][1]
            rects.append([y1, x1, y2, x2])

        image = Image.open('{}/{}'.format(im_dir, im_id))
        image.load()

        density_path = gt_dir + '/' + im_id.split(".jpg")[0] + ".npy"
        density = np.load(density_path).astype('float32')
        sample = {'image': image, 'boxes': rects, 'gt_density': density}
        sample = TransformTrain(sample)
        image, boxes, gt_density = sample['image'].cuda(), sample['boxes'].cuda(), sample['gt_density'].cuda()

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

        # backbone đã requires_grad=False -> autograd không dựng graph qua nó,
        # gradient chỉ chạy tới regressor (tiết kiệm VRAM + thời gian)
        features = extract_features(resnet50_conv, image.unsqueeze(0), MAPS)

        optimizer.zero_grad()

        output = regressor(features)

        if output.shape[2] != gt_density.shape[2] or output.shape[3] != gt_density.shape[3]:
            orig_count = gt_density.sum().detach().item()
            gt_density = F.interpolate(gt_density, size=(output.shape[2], output.shape[3]), mode='bilinear')
            new_count = gt_density.sum().detach().item()
            if new_count > 0:
                gt_density = gt_density * (orig_count / new_count)

        loss = criterion(output, gt_density)
        extraloss = cfg.extra_loss_weight * ExtraLoss(output, gt_density, boxes)
        loss = loss + extraloss
        loss.backward()
        if optimizer0 is not None:
            optimizer0.step()
        optimizer.step()
        train_loss += loss.item()
        pred_cnt = torch.sum(output).item()
        gt_cnt = torch.sum(gt_density).item()
        cnt_err = abs(pred_cnt - gt_cnt)
        train_mae += cnt_err
        train_rmse += cnt_err ** 2
        pbar.set_description('actual-predicted: {:6.1f}, {:6.1f}, error: {:6.1f}. Current MAE: {:5.2f}, RMSE: {:5.2f} Best VAL MAE: {:5.2f}, RMSE: {:5.2f}'.format(
                gt_cnt, pred_cnt, abs(pred_cnt - gt_cnt), train_mae / cnt, (train_rmse / cnt) ** 0.5, best_mae, best_rmse))
        print("")
    train_loss = train_loss / len(im_ids)
    train_mae = (train_mae / len(im_ids))
    train_rmse = (train_rmse / len(im_ids)) ** 0.5
    return train_loss, train_mae, train_rmse


def eval():
    cnt = 0
    SAE = 0
    SSE = 0

    print("Evaluation on {} data".format(cfg.eval_split))
    im_ids = data_split[cfg.eval_split]
    pbar = tqdm(im_ids)
    for im_id in pbar:
        anno = annotations[im_id]
        dots = np.array(anno['points'])

        image = Image.open('{}/{}'.format(im_dir, im_id))
        image.load()
        sample = {'image': image}
        sample = Transform(sample)
        image = sample['image'].cuda()

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()
        with torch.no_grad():
            output = regressor(extract_features(resnet50_conv, image.unsqueeze(0), MAPS))

        gt_cnt = dots.shape[0]
        pred_cnt = output.sum().item()
        cnt = cnt + 1
        err = abs(gt_cnt - pred_cnt)
        SAE += err
        SSE += err ** 2

        pbar.set_description(
            '{:<8}: actual-predicted: {:6d}, {:6.1f}, error: {:6.1f}. Current MAE: {:5.2f}, RMSE: {:5.2f}'. \
            format(im_id, gt_cnt, pred_cnt, abs(pred_cnt - gt_cnt), SAE / cnt, (SSE / cnt) ** 0.5))
        print("")

    print('On {} data, MAE: {:6.2f}, RMSE: {:6.2f}'.format(cfg.eval_split, SAE / cnt, (SSE / cnt) ** 0.5))
    return SAE / cnt, (SSE / cnt) ** 0.5


best_mae, best_rmse = 1e7, 1e7
stats = list()
for epoch in range(1, cfg.epochs + 1):
    if FREEZE_BACKBONE:
        resnet50_conv.eval()
    else:
        resnet50_conv.train()

    regressor.train()

    train_loss, train_mae, train_rmse = train()

    if scheduler0 is not None:
        scheduler0.step()
    scheduler.step()

    resnet50_conv.eval()
    regressor.eval()

    val_mae, val_rmse = eval()

    saved = val_mae < best_mae - MIN_DELTA

    if saved:
        best_mae = val_mae
        best_rmse = val_rmse
        early_stop_counter = 0

        if SAVE_BACKBONE:
            torch.save(
                resnet50_conv,
                join(output_dir, "backbone.pth")
            )

        torch.save(
            regressor.state_dict(),
            join(output_dir, regressor_name + ".pth")
        )
    else:
        early_stop_counter += 1

    stats.append((
        train_loss, train_mae, train_rmse,
        val_mae, val_rmse, saved
    ))

    print(f"Early stopping counter: {early_stop_counter}/{PATIENCE}")

    print(
        f"Epoch {epoch}, "
        f"Train Loss: {train_loss:.6f}, "
        f"Train MAE: {train_mae:.6f}, "
        f"Train RMSE: {train_rmse:.6f}, "
        f"Val MAE: {val_mae:.6f}, "
        f"Val RMSE: {val_rmse:.6f}, "
        f"Best Val MAE: {best_mae:.6f}, "
        f"Best Val RMSE: {best_rmse:.6f}"
    )

    stats_file = join(output_dir, "stats.txt")

    with open(stats_file, "w") as f:
        f.write(
            f"{'Epoch':>6} | {'Saved':>6} | {'Train Loss':>12} | "
            f"{'Train MAE':>12} | {'Train RMSE':>12} | "
            f"{'Val MAE':>12} | {'Val RMSE':>12}\n"
        )
        f.write("-" * 91 + "\n")

        for epoch_idx, s in enumerate(stats, 1):
            train_loss, train_mae, train_rmse, val_mae, val_rmse, saved = s

            f.write(
                f"{epoch_idx:6d} | {str(saved):>6} | "
                f"{train_loss:12.6f} | {train_mae:12.6f} | "
                f"{train_rmse:12.6f} | {val_mae:12.6f} | "
                f"{val_rmse:12.6f}\n"
            )

    if early_stop_counter >= PATIENCE:
        print(f"Early stopping triggered at epoch {epoch}.")
        break