# -*- coding: utf-8 -*-
"""
Which ground-truth density-map recipe is the PRETRAINED decoder consistent with?

The dataset ships no GT density maps (train.py:131 needs <data>/annocation/<id>.npy).  The pretrained
decoder was trained on the authors' maps, so its output on TRAIN images (which it has seen) is the
best available evidence of that recipe.  This script renders candidate maps from the point
annotations of N TRAIN images (validation/test are never touched) and reports how close each is to
the decoder's output (all at network resolution, counts preserved):

    python probe_gt_density.py --config configs/gt_density.yaml

Candidates: fixed Gaussians (sigma in network px), geometry-adaptive Gaussians (sigma_i = beta * mean
distance to k nearest neighbours), and box-size Gaussians (sigma = frac * box side, train boxes only).
Metrics: relative MSE (sum (a-b)^2 / sum b^2) and Pearson r of 8/24/48 px block counts and of the
smoothed pixel maps.  Writes <output_dir>/gt_density_probe.json and a figure.
"""
import os
import json

import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import load_config
from model import Resnet50FPN, DensityRegressor  # noqa: F401
from utils import MAPS, Transform, extract_features, set_conv_dir, load_checkpoint

cfg = load_config("gt_density")
set_conv_dir(cfg.conv_dir)
os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
os.makedirs(cfg.output_dir, exist_ok=True)

ann = json.load(open(cfg.data_path + cfg.anno_file))
split = json.load(open(cfg.data_path + cfg.split_file))
ids = sorted(split["train"])
rng = np.random.default_rng(cfg.seed)
ids = [ids[i] for i in sorted(rng.choice(len(ids), cfg.n_images, replace=False))]

bb = load_checkpoint(cfg.backbone_ckpt).cuda().eval()
reg = DensityRegressor(10, pool="mean"); reg.load_state_dict(load_checkpoint(cfg.regressor_ckpt)); reg.cuda().eval()

H, W = 336, 600
sx, sy = W / 1280.0, H / 720.0


def pts_net(im_id):
    p = np.array(ann[im_id]["points"], float)
    return np.stack([np.clip(np.round(p[:, 0] * sx), 0, W - 1), np.clip(np.round(p[:, 1] * sy), 0, H - 1)], 1).astype(int)


def fixed(im_id, sigma):
    d = np.zeros((H, W), np.float32)
    for x, y in pts_net(im_id):
        d[y, x] += 1
    return cv2.GaussianBlur(d, (0, 0), sigma)


def adaptive(im_id, beta, k=3):
    p = pts_net(im_id).astype(np.float32)
    dist = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)); np.fill_diagonal(dist, np.inf)
    md = np.sort(dist, 1)[:, :k].mean(1)
    d = np.zeros((H, W), np.float32)
    for (x, y), m in zip(p.astype(int), md):
        s = float(np.clip(beta * m, 0.7, 8.0)); r = int(np.ceil(3 * s))
        x0, x1, y0, y1 = max(0, x - r), min(W, x + r + 1), max(0, y - r), min(H, y + r + 1)
        gx = np.exp(-((np.arange(x0, x1) - x) ** 2) / (2 * s * s)); gy = np.exp(-((np.arange(y0, y1) - y) ** 2) / (2 * s * s))
        g = np.outer(gy, gx); d[y0:y1, x0:x1] += g / g.sum() if g.sum() > 0 else 0
    return d


def boxed(im_id, frac):
    d = np.zeros((H, W), np.float32)
    for (x1, y1), (x2, y2) in ann[im_id]["boxs"]:
        cx, cy = (x1 + x2) / 2 * sx, (y1 + y2) / 2 * sy
        s = float(np.clip(frac * 0.5 * (abs(x2 - x1) * sx + abs(y2 - y1) * sy) / 2, 0.7, 12))
        x, y = int(np.clip(round(cx), 0, W - 1)), int(np.clip(round(cy), 0, H - 1)); r = int(np.ceil(3 * s))
        x0, x1_, y0, y1_ = max(0, x - r), min(W, x + r + 1), max(0, y - r), min(H, y + r + 1)
        gx = np.exp(-((np.arange(x0, x1_) - x) ** 2) / (2 * s * s)); gy = np.exp(-((np.arange(y0, y1_) - y) ** 2) / (2 * s * s))
        g = np.outer(gy, gx); d[y0:y1_, x0:x1_] += g / g.sum()
    return d


def nn1(im_id):
    """distance of every point to its nearest neighbour, in network px"""
    p = pts_net(im_id).astype(np.float32)
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
    return p, d.min(1)


def render_sigmas(p, sig):
    d = np.zeros((H, W), np.float32)
    for (x, y), s_ in zip(p.astype(int), sig):
        s_ = float(max(s_, 0.5)); r = int(np.ceil(3 * s_))
        x0, x1, y0, y1 = max(0, x - r), min(W, x + r + 1), max(0, y - r), min(H, y + r + 1)
        gx = np.exp(-((np.arange(x0, x1) - x) ** 2) / (2 * s_ * s_)); gy = np.exp(-((np.arange(y0, y1) - y) ** 2) / (2 * s_ * s_))
        g = np.outer(gy, gx); d[y0:y1, x0:x1] += g / g.sum()
    return d


def paper_img_nn(im_id, beta):
    """Paper 3.1.2: mean nearest-neighbour distance of the image -> ONE Gaussian size per image (sigma = beta * mean NN dist)."""
    p, d = nn1(im_id); return render_sigmas(p, np.full(len(p), beta * d.mean()))


def paper_cv_window(im_id):
    """Same, but the mean NN distance is the odd WINDOW size and sigma follows OpenCV's rule sigma=0.3*((k-1)/2-1)+0.8."""
    p, d = nn1(im_id); k = max(3, int(round(d.mean())) // 2 * 2 + 1); sig = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    return render_sigmas(p, np.full(len(p), sig))


def pt_nn1(im_id, beta):
    p, d = nn1(im_id); return render_sigmas(p, beta * d)


def blocks(a, b):
    h, w = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:h, :w].reshape(h // b, b, w // b, b).sum((1, 3))


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


cands = {"fixed_s{}".format(s): (lambda i, s=s: fixed(i, s)) for s in cfg.fixed_sigmas}
cands.update({"adaptive_b{}".format(b): (lambda i, b=b: adaptive(i, b)) for b in cfg.adaptive_betas})
cands.update({"box_f{}".format(f): (lambda i, f=f: boxed(i, f)) for f in cfg.box_fracs})
for b in cfg.img_nn_betas:
    cands["paper_imgNN_b{}".format(b)] = (lambda i, b=b: paper_img_nn(i, b))
cands["paper_cvwindow"] = paper_cv_window
for b in cfg.pt_nn1_betas:
    cands["pt_NN1_b{}".format(b)] = (lambda i, b=b: pt_nn1(i, b))
stats = {k: {"rel_mse": [], "r_pix_smooth": [], "r_blk8": [], "r_blk24": [], "r_blk48": [], "count_ratio": []} for k in cands}
preds = {}
for im_id in ids:
    img = Transform({"image": Image.open("{}/{}".format(cfg.data_path + cfg.images_dir, im_id))})["image"].cuda()
    with torch.no_grad():
        p = reg(extract_features(bb, img.unsqueeze(0), MAPS))[0, 0].cpu().numpy()
    preds[im_id] = p
    ps = cv2.GaussianBlur(p, (0, 0), 3)
    for name, fn in cands.items():
        g = fn(im_id); s = stats[name]
        s["rel_mse"].append(float(((p - g) ** 2).sum() / (g ** 2).sum()))
        s["r_pix_smooth"].append(corr(ps, cv2.GaussianBlur(g, (0, 0), 3)))
        for b in (8, 24, 48):
            s["r_blk%d" % b].append(corr(blocks(p, b), blocks(g, b)))
        s["count_ratio"].append(float(p.sum() / g.sum()))

summ = {k: {m: float(np.nanmean(v)) for m, v in d.items()} for k, d in stats.items()}
order = sorted(summ, key=lambda k: summ[k]["rel_mse"])
res = {"n_train_images": len(ids), "image_ids": ids,
       "ranking_by_rel_mse": [(k, round(summ[k]["rel_mse"], 3), round(summ[k]["r_blk8"], 3), round(summ[k]["r_blk24"], 3),
                               round(summ[k]["r_pix_smooth"], 3)) for k in order],
       "all": summ,
       "pred_sharpness": {"max_pred_density": float(np.mean([p.max() for p in preds.values()])),
                          "note": "pretrained output has thin, curved ridges rather than one blob per chicken"}}
json.dump(res, open(os.path.join(cfg.output_dir, "gt_density_probe.json"), "w"), indent=1)
print("{:14s} {:>8s} {:>8s} {:>8s} {:>10s}".format("candidate", "relMSE", "r_blk8", "r_blk24", "r_pix_sm"))
for k in order:
    s = summ[k]; print("{:14s} {:8.3f} {:8.3f} {:8.3f} {:10.3f}".format(k, s["rel_mse"], s["r_blk8"], s["r_blk24"], s["r_pix_smooth"]))

im_id = ids[0]; show = [order[0], order[len(order) // 2], order[-1]]
fig, ax = plt.subplots(1, 2 + len(show), figsize=(26, 3.4))
ax[0].imshow(Transform({"image": Image.open("{}/{}".format(cfg.data_path + cfg.images_dir, im_id))})["image"].permute(1, 2, 0).mul(torch.tensor([.229, .224, .225])).add(torch.tensor([.485, .456, .406])).clamp(0, 1).numpy()); ax[0].set_title(im_id)
ax[1].imshow(preds[im_id], cmap="jet"); ax[1].set_title("pretrained pred, sum={:.0f}".format(preds[im_id].sum()))
for a, k in zip(ax[2:], show):
    g = cands[k](im_id); a.imshow(g, cmap="jet", vmax=preds[im_id].max()); a.set_title("{} sum={:.0f} relMSE={:.2f}".format(k, g.sum(), summ[k]["rel_mse"]))
for a in ax: a.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(cfg.output_dir, "gt_density_probe.png"), dpi=80)
