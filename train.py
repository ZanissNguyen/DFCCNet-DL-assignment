import torch.nn as nn
from model import Resnet50FPN, DensityRegressor, weights_normal_init
from utils import (MAPS, Transform, TransformTrain, extract_features, ExtraLoss,
                   set_conv_dir, load_checkpoint)
from PIL import Image
import os
import time
import json
import hashlib
import platform
import subprocess
import random
import numpy as np
import torch
from tqdm import tqdm
from os.path import join, exists
import torch.optim as optim
import torch.nn.functional as F
from torch.optim import lr_scheduler

from config import load_config, save_config
from regressor_factory import build_regressor

# All parameters come from YAML:  python train.py --config configs/xxx.yaml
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

# ---------------------------------------------------------------------------
# Selection safety: the test split must never choose an epoch / checkpoint.
# ---------------------------------------------------------------------------
if cfg.eval_split == "test" and not cfg.allow_test_selection:
    raise SystemExit("Refusing eval_split=test for model selection (set train.allow_test_selection: true "
                     "only if you really mean it). Select on 'val'.")

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
if cfg.seed is not None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
if cfg.deterministic:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

criterion = nn.MSELoss().cuda()
FREEZE_BACKBONE = bool(cfg.freeze_backbone)


def state_hash(module):
    """SHA-256 over every tensor of state_dict(): parameters AND BatchNorm running stats / counters."""
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*a):
    try:
        return subprocess.check_output(["git", *a], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1) + 2) Load pretrained Dense-Chicken (if the config points to checkpoints)
#     init_backbone_ckpt  : backbone.pth  (torch.save of the whole module)
#     init_regressor_ckpt : generate_density.pth (state_dict of the decoder)
#     ~ (null) => ImageNet backbone + random decoder (original behaviour).
# ---------------------------------------------------------------------------
if cfg.init_backbone_ckpt:
    resnet50_conv = load_checkpoint(cfg.init_backbone_ckpt)      # no ImageNet download needed
    print("[init] backbone pretrained <- {}".format(cfg.init_backbone_ckpt))
else:
    resnet50_conv = Resnet50FPN()

regressor = build_regressor(cfg)
if cfg.init_regressor_ckpt:
    regressor.load_state_dict(load_checkpoint(cfg.init_regressor_ckpt))
    print("[init] decoder pretrained <- {}".format(cfg.init_regressor_ckpt))
else:
    weights_normal_init(regressor, dev=0.001)

# ---------------------------------------------------------------------------
# 3) freeze the backbone only AFTER both checkpoints are loaded
# ---------------------------------------------------------------------------
if FREEZE_BACKBONE:
    for param in resnet50_conv.parameters():
        param.requires_grad = False
    resnet50_conv.eval()      # BatchNorm uses pretrained running stats and never updates them
    n_frozen = sum(p.numel() for p in resnet50_conv.parameters())
    print("[freeze] ResNet50-FPN frozen ({:,} weights) -> only DensityRegressor is trained".format(n_frozen))
else:
    resnet50_conv.train()
resnet50_conv.cuda()

optimizer0 = None   # backbone optimizer (None when frozen)
scheduler0 = None


def make_scheduler(opt):
    if cfg.scheduler == "cosine":
        return lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs), eta_min=cfg.cosine_eta_min)
    return lr_scheduler.StepLR(opt, step_size=cfg.step_size, gamma=cfg.step_gamma)


if not FREEZE_BACKBONE:
    optimizer0 = optim.Adam(resnet50_conv.parameters(), lr=cfg.learning_rate)
    scheduler0 = make_scheduler(optimizer0)

# 4) the optimizer holds DECODER parameters only
regressor.train()
regressor.cuda()
optimizer = optim.Adam(regressor.parameters(), lr=cfg.learning_rate)
scheduler = make_scheduler(optimizer)
n_opt = sum(p.numel() for g in optimizer.param_groups for p in g["params"])
print("[optim] optimizer holds {:,} weights (decoder only); optimizer0 = {}".format(
    n_opt, "None (frozen)" if optimizer0 is None else "Adam (backbone)"))

SAVE_BACKBONE = cfg.save_backbone if cfg.save_backbone is not None else (not FREEZE_BACKBONE)

with open(anno_file) as f:
    annotations = json.load(f)
with open(data_split_file) as f:
    data_split = json.load(f)

save_config(cfg, join(output_dir, "config.yaml"))     # nested, reloadable (see config.save_config)
print("[config]", cfg)

backbone_hash0 = state_hash(resnet50_conv)
decoder_hash0 = state_hash(regressor)
SANITY = {"backbone_sha256_initial": backbone_hash0, "decoder_sha256_initial": decoder_hash0}
best_name = cfg.best_ckpt_name


def has_gt(im_id):
    return exists(gt_dir + '/' + im_id.split(".jpg")[0] + ".npy")


def match_size(output, gt_density):
    """Same fallback as the original: resize GT to the output size and keep its sum."""
    if output.shape[2] != gt_density.shape[2] or output.shape[3] != gt_density.shape[3]:
        orig_count = gt_density.sum().detach().item()
        gt_density = F.interpolate(gt_density, size=(output.shape[2], output.shape[3]), mode='bilinear')
        new_count = gt_density.sum().detach().item()
        if new_count > 0:
            gt_density = gt_density * (orig_count / new_count)
    return gt_density


def train():
    if optimizer0 is not None:
        optimizer0.zero_grad()
    print("Training on chicken train set data")
    im_ids = list(data_split['train'])
    random.shuffle(im_ids)
    if cfg.max_train_images:
        im_ids = im_ids[:int(cfg.max_train_images)]
    train_mae = train_rmse = train_loss = train_mse = 0
    pbar = tqdm(im_ids, leave=False)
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

        if cfg.empty_cache_each_step and hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

        # frozen backbone: requires_grad=False -> no autograd graph through it
        features = extract_features(resnet50_conv, image.unsqueeze(0), MAPS)

        optimizer.zero_grad()

        output = regressor(features)
        gt_density = match_size(output, gt_density)

        mse = criterion(output, gt_density)
        extraloss = cfg.extra_loss_weight * ExtraLoss(output, gt_density, boxes)
        loss = mse + extraloss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss ({}) on {} - aborting".format(loss.item(), im_id))
        loss.backward()

        if cnt == 1 and "grad_check" not in SANITY:       # one-off gradient sanity check
            dec_g = [p.grad for p in regressor.parameters()]
            bb_g = [p.grad for p in resnet50_conv.parameters()]
            SANITY["grad_check"] = {
                "output_shape": list(output.shape), "gt_density_shape": list(gt_density.shape),
                "shapes_match": list(output.shape) == list(gt_density.shape),
                "loss_finite": bool(torch.isfinite(loss)),
                "decoder_params": len(dec_g),
                "decoder_params_with_finite_grad": int(sum(g is not None and bool(torch.isfinite(g).all()) for g in dec_g)),
                "decoder_params_with_nonzero_grad": int(sum(g is not None and bool((g != 0).any()) for g in dec_g)),
                "backbone_params": len(bb_g),
                "backbone_params_with_grad": int(sum(g is not None for g in bb_g)) if FREEZE_BACKBONE else None,
                "backbone_requires_grad_any": any(p.requires_grad for p in resnet50_conv.parameters()),
                "backbone_any_module_in_train_mode": any(m.training for m in resnet50_conv.modules()),
                "optimizer_param_count": n_opt,
                "decoder_param_count": sum(p.numel() for p in regressor.parameters()),
            }
        if optimizer0 is not None:
            optimizer0.step()
        optimizer.step()
        train_loss += loss.item()
        train_mse += mse.item()
        pred_cnt = torch.sum(output).item()
        gt_cnt = torch.sum(gt_density).item()
        cnt_err = abs(pred_cnt - gt_cnt)
        train_mae += cnt_err
        train_rmse += cnt_err ** 2
        pbar.set_description('train MAE {:5.2f} RMSE {:5.2f} | best val MAE {:5.2f}'.format(
            train_mae / cnt, (train_rmse / cnt) ** 0.5, best_mae))
    n = len(im_ids)
    return train_loss / n, train_mse / n, train_mae / n, (train_rmse / n) ** 0.5


def eval(split_name, with_loss=False):
    cnt = 0
    SAE = 0
    SSE = 0
    loss_sum = 0.0
    n_loss = 0

    print("Evaluation on {} data".format(split_name))
    im_ids = data_split[split_name]
    pbar = tqdm(im_ids, leave=False)
    for im_id in pbar:
        anno = annotations[im_id]
        dots = np.array(anno['points'])

        image = Image.open('{}/{}'.format(im_dir, im_id))
        image.load()
        gt_density = None
        if with_loss and has_gt(im_id):
            density = np.load(gt_dir + '/' + im_id.split(".jpg")[0] + ".npy").astype('float32')
            s = TransformTrain({'image': image, 'boxes': [], 'gt_density': density})
            image, gt_density = s['image'].cuda(), s['gt_density'].cuda()
        else:
            image = Transform({'image': image})['image'].cuda()

        if cfg.empty_cache_each_step and hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()
        with torch.no_grad():
            output = regressor(extract_features(resnet50_conv, image.unsqueeze(0), MAPS))
            if gt_density is not None:
                loss_sum += criterion(output, match_size(output, gt_density)).item()
                n_loss += 1

        gt_cnt = dots.shape[0]
        pred_cnt = output.sum().item()
        cnt = cnt + 1
        err = abs(gt_cnt - pred_cnt)
        SAE += err
        SSE += err ** 2
        pbar.set_description('{} MAE {:5.2f} RMSE {:5.2f}'.format(split_name, SAE / cnt, (SSE / cnt) ** 0.5))

    mae, rmse = SAE / cnt, (SSE / cnt) ** 0.5
    vloss = loss_sum / n_loss if n_loss else float("nan")
    print('On {} data, MAE: {:6.2f}, RMSE: {:6.2f}, MSE loss: {}'.format(split_name, mae, rmse, vloss))
    return mae, rmse, vloss


def backbone_unchanged():
    return state_hash(resnet50_conv) == backbone_hash0


def save_best(epoch_idx):
    if SAVE_BACKBONE:
        torch.save(resnet50_conv, output_dir + '/' + "backbone.pth")
    torch.save(regressor.state_dict(), output_dir + '/' + best_name)


STATS_COLS = ["epoch", "train_loss", "train_mse", "train_mae", "train_rmse", "val_loss", "val_mae", "val_rmse",
              "lr", "epoch_time_s", "is_best"]
stats = list()


def write_stats():
    with open(join(output_dir, "stats.txt"), 'w') as f:
        f.write(','.join(STATS_COLS) + "\n")
        for s in stats:
            f.write(','.join(str(x) for x in s) + "\n")


def lr_now():
    return optimizer.param_groups[0]["lr"]


best_mae, best_rmse, best_epoch = 1e7, 1e7, -1
run_start = time.time()

# ---- epoch 0: the loaded checkpoint itself (no update) ----------------------------------------------
if cfg.eval_before_train:
    resnet50_conv.eval()
    regressor.eval()
    tr0 = (float("nan"),) * 4
    if cfg.eval_train_at_epoch0:
        t_mae, t_rmse, t_loss = eval("train", with_loss=True)
        tr0 = (t_loss, t_loss, t_mae, t_rmse)
    v_mae, v_rmse, v_loss = eval(cfg.eval_split, with_loss=cfg.val_loss)
    best_mae, best_rmse, best_epoch = v_mae, v_rmse, 0
    stats.append((0, *tr0, v_loss, v_mae, v_rmse, lr_now(), 0.0, 1))
    write_stats()
    save_best(0)
    SANITY["epoch0"] = {"split": cfg.eval_split, "val_mae": v_mae, "val_rmse": v_rmse}
    print("[epoch 0] checkpoint as loaded: {} MAE {:.3f} RMSE {:.3f}".format(cfg.eval_split, v_mae, v_rmse))
    assert state_hash(regressor) == decoder_hash0, "evaluation must not change the decoder"

since_best = 0
stopped_early = False
for epoch in range(0, cfg.epochs):
    t_ep = time.time()
    if FREEZE_BACKBONE:
        resnet50_conv.eval()      # re-applied EVERY epoch (after regressor.train() etc.) - BN never updates
    else:
        resnet50_conv.train()

    regressor.train()
    lr_used = lr_now()
    train_loss, train_mse, train_mae, train_rmse = train()
    if FREEZE_BACKBONE and not backbone_unchanged():
        raise RuntimeError("Backbone weights/BN statistics changed during epoch {} - freeze is broken".format(epoch + 1))
    if scheduler0 is not None:
        scheduler0.step()
    scheduler.step()

    resnet50_conv.eval()
    regressor.eval()
    val_mae, val_rmse, val_loss = eval(cfg.eval_split, with_loss=cfg.val_loss)

    improved = val_mae < best_mae - cfg.early_stop_min_delta
    if improved or best_epoch < 0:
        best_mae, best_rmse, best_epoch = val_mae, val_rmse, epoch + 1
        save_best(epoch + 1)
        since_best = 0
    else:
        since_best += 1
    if cfg.save_last:
        torch.save(regressor.state_dict(), output_dir + '/' + "last_decoder.pth")
    stats.append((epoch + 1, train_loss, train_mse, train_mae, train_rmse, val_loss, val_mae, val_rmse,
                  lr_used, round(time.time() - t_ep, 1), int(improved or best_epoch == epoch + 1)))
    write_stats()

    print("Epoch {}/{}  loss {:.3e} (mse {:.3e})  train MAE {:.3f} RMSE {:.3f} | {} loss {:.3e} MAE {:.3f} RMSE {:.3f} "
          "| lr {:.2e} | best {} MAE {:.3f} @ epoch {} | {:.0f}s".format(
              epoch + 1, cfg.epochs, train_loss, train_mse, train_mae, train_rmse, cfg.eval_split, val_loss,
              val_mae, val_rmse, lr_used, cfg.eval_split, best_mae, best_epoch, time.time() - t_ep))
    if cfg.early_stop_patience and since_best >= cfg.early_stop_patience:
        print("[early stop] no {} MAE improvement for {} epochs".format(cfg.eval_split, since_best))
        stopped_early = True
        break

# ---- provenance / sanity report --------------------------------------------------------------------
SANITY["backbone_sha256_final"] = state_hash(resnet50_conv)
SANITY["backbone_unchanged"] = SANITY["backbone_sha256_final"] == backbone_hash0
SANITY["decoder_sha256_final"] = state_hash(regressor)
SANITY["decoder_changed"] = SANITY["decoder_sha256_final"] != decoder_hash0
info = {
    "best_epoch": best_epoch, "best_%s_mae" % cfg.eval_split: best_mae, "best_%s_rmse" % cfg.eval_split: best_rmse,
    "epochs_run": len(stats) - (1 if cfg.eval_before_train else 0), "epochs_planned": cfg.epochs,
    "stopped_early": stopped_early, "selection_split": cfg.eval_split, "train_seconds": round(time.time() - run_start, 1),
    "best_ckpt": best_name, "best_ckpt_sha256": file_sha256(output_dir + '/' + best_name),
    "best_ckpt_contains": "DensityRegressor state_dict only (decoder weights; backbone NOT included)",
    "init_backbone_ckpt": cfg.init_backbone_ckpt,
    "init_backbone_sha256": file_sha256(cfg.init_backbone_ckpt) if cfg.init_backbone_ckpt else None,
    "init_regressor_ckpt": cfg.init_regressor_ckpt,
    "init_regressor_sha256": file_sha256(cfg.init_regressor_ckpt) if cfg.init_regressor_ckpt else None,
    "split_sha256": file_sha256(data_split_file), "annotation_sha256": file_sha256(anno_file),
    "seed": cfg.seed, "torch": torch.__version__, "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
    "git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
    "sanity": SANITY,
}
with open(join(output_dir, "run_info.json"), "w") as f:
    json.dump(info, f, indent=2)
print("[done] best {} MAE {:.3f} (epoch {}); run_info.json written; backbone_unchanged={}".format(
    cfg.eval_split, best_mae, best_epoch, SANITY["backbone_unchanged"]))
