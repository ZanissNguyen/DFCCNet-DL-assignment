# -*- coding: utf-8 -*-
"""
Generate ground-truth density maps from the point annotations (the dataset ships none).

    python generate_density.py --config configs/finetune_decoder.yaml

Fixed isotropic Gaussian at the ORIGINAL 1280x720 resolution (what resizeImageWithGT in utils.py
expects), re-normalised so that sum(map) == number of points exactly.  Written to
<data_path><density_dir>/<id>.npy (float32).  Only the splits in generate_density.splits are made
(default train + val; test is never needed for training and is not generated).
The sigma was chosen with probe_gt_density.py on TRAIN images only (see outputs/fine_tune/gt_density).
"""
import os
import json

import numpy as np
import cv2

from config import load_config

cfg = load_config("generate_density")
ann = json.load(open(cfg.data_path + cfg.anno_file))
split = json.load(open(cfg.data_path + cfg.split_file))
out = cfg.data_path + (cfg.out_dir or cfg.density_dir)
os.makedirs(out, exist_ok=True)
W, H = 1280, 720
n = 0
for s in cfg.splits:
    for im_id in split[s]:
        dst = os.path.join(out, im_id.split(".jpg")[0] + ".npy")
        if os.path.exists(dst) and not cfg.overwrite:
            continue
        d = np.zeros((H, W), np.float32)
        pts = np.array(ann[im_id]["points"], float)
        x = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1); y = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
        np.add.at(d, (y, x), 1.0)
        if cfg.recipe == "img_nn":
            # paper 3.1.2: mean nearest-neighbour distance of the image sets the Gaussian size (one sigma per image)
            dist = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)); np.fill_diagonal(dist, np.inf)
            sigma = max(0.5, cfg.beta * float(dist.min(1).mean()))
        else:
            sigma = cfg.sigma
        d = cv2.GaussianBlur(d, (0, 0), sigma)
        d *= len(pts) / d.sum()                     # exact count (kernel mass lost at borders is restored)
        np.save(dst, d); n += 1
print("[density] wrote {} maps to {} (recipe={}, sigma={}px @1280x720, splits={})".format(n, out, cfg.recipe, cfg.sigma if cfg.recipe != "img_nn" else "beta*meanNN", list(cfg.splits)))
