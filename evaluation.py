# -*- coding: utf-8 -*-
"""
Generic checkpoint evaluation: MAE/RMSE, timing, per-image errors, plots.

    python evaluation.py --config configs/baseline_eval.yaml

Config section -- whichever the --config file defines wins:
    evaluation:     (current name; base defaults live in configs/default.yaml)
    eval_baseline:  (legacy name, still accepted for old configs)

Split is chosen by config:
    evaluation.split: val | test
`test` is refused unless evaluation.allow_test: true (test must never select
epochs / hyper-parameters; run it once at the end, after the protocol is fixed).

Artifacts -- ONLY the names listed in `evaluation.artifacts` are written:
    metrics          metrics<file_suffix>.json          MAE/RMSE + timing + provenance
    csv              per_image_errors<file_suffix>.csv  (input of analyze_errors.py)
    plots            plots/pred_vs_gt_<split>.png
    visualizations   visualizations/                    (mode = evaluation.vis_mode)
    pred_density     pred_density_<model>_<split>/*.npy (input of analyze_errors / compare_models)
`eval_config.resolved<file_suffix>.yaml` is always written (provenance).

vis_mode (used when `visualizations` is listed):
    panels   n_vis 3-column panels: image | GT density | predicted | counts
    overlay   <im_id>_myout.png for EVERY image -- same style as test.py
    none      write no images at all

Metrics always use len(points) as ground truth (exactly like test.py); the
"GT density" panel is DISPLAY ONLY (a Gaussian rendering of the points that is
never used in metrics).
"""
import os
import csv
import json
import time
import hashlib
import platform
import subprocess
import collections

import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

from config import load_config, save_config, _read
from model import Resnet50FPN, DensityRegressor  # noqa: F401  (Resnet50FPN: needed to unpickle backbone.pth)
import utils
from utils import (MAPS, Transform, extract_features, set_conv_dir, load_checkpoint,
                   denormalize, visualize)
from regressor_factory import build_regressor

# ----------------------------------------------------------------------------
# config: pick the section the --config file actually defines
# ----------------------------------------------------------------------------
tree = load_config()                      # full tree: default.yaml merged with --config
user_cfg = _read(tree["_config_path"])    # the raw --config file (what YOU wrote)
SECTION = next((s for s in ("evaluation", "eval_baseline")
                if isinstance(user_cfg.get(s), dict)), None)
if SECTION is None:
    raise SystemExit(
        "Config {} has no 'evaluation:' section (legacy 'eval_baseline:' also accepted).\n"
        "Use e.g. configs/baseline_eval.yaml, configs/finetuned_eval.yaml "
        "or configs/diag_sigma4_eval.yaml.".format(tree["_config_path"]))
cfg = load_config(SECTION)

# artifact budget + visualization mode (optional keys -> safe defaults for old configs)
ARTIFACTS_ALL = ("metrics", "csv", "plots", "visualizations", "pred_density")
artifacts = list(cfg["artifacts"]) if "artifacts" in cfg else list(ARTIFACTS_ALL)
bad = sorted(set(artifacts) - set(ARTIFACTS_ALL))
if bad:
    raise SystemExit("Unknown name(s) in {}.artifacts: {} (valid: {})".format(
        SECTION, bad, list(ARTIFACTS_ALL)))
want = set(artifacts)

VIS_MODES = ("panels", "overlay", "none")
vis_mode = cfg["vis_mode"] if "vis_mode" in cfg else "panels"
if vis_mode not in VIS_MODES:
    raise SystemExit("{}.vis_mode must be one of {}".format(SECTION, VIS_MODES))

set_conv_dir(cfg.conv_dir)

if cfg.split == "test" and not cfg.allow_test:
    raise SystemExit("Refusing to evaluate on 'test': set {}.allow_test: true only after the "
                     "final protocol is agreed (test must never be used to select "
                     "epochs/hyper-parameters).".format(SECTION))

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required (utils.extract_features calls .cuda()).")

out_dir = cfg.output_dir
vis_dir = os.path.join(out_dir, "visualizations")
plot_dir = os.path.join(out_dir, "plots")
dens_dir = os.path.join(out_dir, "pred_density_{}_{}".format(cfg.model_name, cfg.split))
os.makedirs(out_dir, exist_ok=True)
if "visualizations" in want:
    os.makedirs(vis_dir, exist_ok=True)
if "plots" in want:
    os.makedirs(plot_dir, exist_ok=True)
if "pred_density" in want:
    os.makedirs(dens_dir, exist_ok=True)

data_path = cfg.data_path
anno_file = data_path + cfg.anno_file
split_file = data_path + cfg.split_file
im_dir = data_path + cfg.images_dir


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


with open(anno_file) as f:
    annotations = json.load(f)
with open(split_file) as f:
    data_split = json.load(f)
im_ids = list(data_split[cfg.split])

# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
backbone = load_checkpoint(cfg.backbone_ckpt).cuda().eval()
regressor = build_regressor(cfg)
regressor.load_state_dict(load_checkpoint(cfg.regressor_ckpt))
regressor.cuda().eval()
for p in list(backbone.parameters()) + list(regressor.parameters()):
    p.requires_grad = False


def forward(img_gpu):
    return regressor(extract_features(backbone, img_gpu.unsqueeze(0), MAPS))


def load_image(im_id):
    image = Image.open("{}/{}".format(im_dir, im_id))
    image.load()
    return Transform({"image": image})["image"]


def sync():
    torch.cuda.synchronize()

# ----------------------------------------------------------------------------
# pass A: accuracy + end-to-end timing (same work per image as test.py, minus plotting)
# ----------------------------------------------------------------------------
rows, t_e2e, t_model_disk = [], [], []
tensors = {}
torch.cuda.reset_peak_memory_stats()
for im_id in tqdm(im_ids, desc="pass A (accuracy + e2e timing)"):
    dots = np.array(annotations[im_id]["points"])
    sync()
    t0 = time.perf_counter()
    img = load_image(im_id).cuda()
    sync()
    t1 = time.perf_counter()
    with torch.no_grad():
        out = forward(img)
    pred = out.sum().item()          # .item() synchronizes
    t2 = time.perf_counter()
    t_e2e.append(t2 - t0)
    t_model_disk.append(t2 - t1)
    tensors[im_id] = img.cpu()
    if "pred_density" in want:
        np.save(os.path.join(dens_dir, im_id.split(".")[0] + ".npy"),
                out[0, 0].cpu().numpy().astype(np.float32))
    gt = int(dots.shape[0])
    err = pred - gt
    rows.append({"image_id": im_id, "gt_count": gt, "pred_count": pred, "error": err,
                 "abs_error": abs(err), "rel_error": abs(err) / gt if gt else float("nan")})
input_hw = tuple(next(iter(tensors.values())).shape[1:])
out_hw = tuple(out.shape[2:])
peak_mem_mb = torch.cuda.max_memory_allocated() / 2 ** 20

# ----------------------------------------------------------------------------
# pass B: model-only timing with the 10 kernel .npy files cached in RAM
# (the original code re-reads them from disk on EVERY image: utils.py:68-80)
# ----------------------------------------------------------------------------
_orig_np_load, _cache = np.load, {}


def _cached_load(path, *a, **k):
    if path not in _cache:
        _cache[path] = _orig_np_load(path, *a, **k)
    return _cache[path]


np.load = _cached_load
t_model_cached, pred_check = [], []
for im_id in tqdm(im_ids, desc="pass B (model-only timing, cached kernels)"):
    img = tensors[im_id].cuda()
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = forward(img)
    sync()
    t_model_cached.append(time.perf_counter() - t0)
    pred_check.append(out.sum().item())
np.load = _orig_np_load
max_pass_diff = float(np.max(np.abs(np.array(pred_check) - np.array([r["pred_count"] for r in rows]))))

# ----------------------------------------------------------------------------
# metrics (always computed; written only if "metrics" is in artifacts)
# ----------------------------------------------------------------------------
def count_metrics(rs):
    e = np.array([r["error"] for r in rs])
    g = np.array([r["gt_count"] for r in rs], float)
    p = np.array([r["pred_count"] for r in rs])
    return {
        "n_images": len(rs),
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "mean_signed_error_bias": float(np.mean(e)),
        "median_abs_error": float(np.median(np.abs(e))),
        "MAPE_percent": float(np.mean(np.abs(e) / g) * 100),
        "pearson_r": float(np.corrcoef(g, p)[0, 1]) if len(rs) > 1 else None,
        "gt_total": int(g.sum()), "pred_total": float(p.sum()),
    }


def timing(ts, warmup):
    t = np.array(ts[warmup:]) * 1000.0
    return {"n_timed": int(t.size), "n_warmup_excluded": int(min(warmup, len(ts))),
            "ms_per_image_mean": float(t.mean()), "ms_per_image_median": float(np.median(t)),
            "ms_per_image_std": float(t.std()), "ms_per_image_p95": float(np.percentile(t, 95)),
            "fps_from_mean": float(1000.0 / t.mean())}


# images with a byte-identical twin in ANOTHER split (leakage check, computed, not hard-coded)
md5 = {i: hashlib.md5(open("{}/{}".format(im_dir, i), "rb").read()).hexdigest()
       for s in data_split for i in data_split[s]}
split_of = {i: s for s in data_split for i in data_split[s]}
by_hash = collections.defaultdict(list)
for i, h in md5.items():
    by_hash[h].append(i)
cross_dup = sorted(i for i in im_ids
                   if any(split_of[j] != cfg.split for j in by_hash[md5[i]] if j != i))
within_dup_groups = [g for g in by_hash.values() if len(g) > 1 and all(split_of[j] == cfg.split for j in g)]

metrics = {
    "model": cfg.model_name,
    "split": cfg.split,
    "artifacts": sorted(want),
    "vis_mode": vis_mode if "visualizations" in want else None,
    "all_images": count_metrics(rows),
    "excluding_images_duplicated_in_another_split": {
        "excluded": cross_dup, **count_metrics([r for r in rows if r["image_id"] not in cross_dup])},
    "within_split_exact_duplicate_groups": within_dup_groups,
    "timing": {
        "batch_size": 1,
        "input_resolution_HxW": list(input_hw),
        "output_density_resolution_HxW": list(out_hw),
        "original_image_resolution_HxW": [720, 1280],
        "warmup_iterations_excluded": int(cfg.warmup),
        "end_to_end_incl_jpeg_decode_resize_kernel_disk_reads": timing(t_e2e, cfg.warmup),
        "model_only_gpu_synchronized_kernels_read_from_disk_per_image": timing(t_model_disk, cfg.warmup),
        "model_only_gpu_synchronized_kernels_cached_in_ram": timing(t_model_cached, cfg.warmup),
        "peak_gpu_memory_allocated_MB": peak_mem_mb,
        "note": ("end_to_end = open+decode+resize+normalise+H2D+forward (like test.py's t2-t1, which also "
                 "includes the 10 kernel .npy reads in utils.extract_features). model_only_* start after the "
                 "image is on the GPU. Pass A and pass B predictions differ by at most "
                 "{:.3g} counts.".format(max_pass_diff)),
    },
    "environment": {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_MB": torch.cuda.get_device_properties(0).total_memory // 2 ** 20,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "python": platform.python_version(),
        "os": platform.platform(), "nvidia_smi": None,
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
    },
    "provenance": {
        "backbone_ckpt": cfg.backbone_ckpt, "backbone_sha256": sha256(cfg.backbone_ckpt),
        "regressor_ckpt": cfg.regressor_ckpt, "regressor_sha256": sha256(cfg.regressor_ckpt),
        "annotation_file": anno_file, "annotation_sha256": sha256(anno_file),
        "split_file": split_file, "split_sha256": sha256(split_file),
        "ground_truth_for_metrics": "len(points) from the annotation file",
    },
}
try:
    metrics["environment"]["nvidia_smi"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
except Exception:
    metrics["environment"]["nvidia_smi"] = None

if "csv" in want:
    with open(os.path.join(out_dir, "per_image_errors{}.csv".format(cfg.file_suffix)), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "gt_count", "pred_count", "error", "abs_error", "rel_error"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
if "metrics" in want:
    with open(os.path.join(out_dir, "metrics{}.json".format(cfg.file_suffix)), "w") as f:
        json.dump(metrics, f, indent=2)
save_config(cfg, os.path.join(out_dir, "eval_config.resolved{}.yaml".format(cfg.file_suffix)))

# ----------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------
if "plots" in want:
    g = np.array([r["gt_count"] for r in rows]); p = np.array([r["pred_count"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(g, p, s=18)
    lim = [0, max(g.max(), p.max()) * 1.05]
    ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("GT count"); ax[0].set_ylabel("Predicted count")
    ax[0].set_title("{} / {}: MAE {:.2f}, RMSE {:.2f}".format(cfg.model_name, cfg.split,
                    metrics["all_images"]["MAE"], metrics["all_images"]["RMSE"]))
    ax[1].hist(p - g, bins=20); ax[1].axvline(0, color="k", lw=1)
    ax[1].set_xlabel("pred - GT"); ax[1].set_ylabel("images"); ax[1].set_title("Signed error")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "pred_vs_gt_{}.png".format(cfg.split)), dpi=120)
    plt.close(fig)

# ----------------------------------------------------------------------------
# visualizations
#   panels  -> image | GT density (display only) | predicted density | GT vs pred
#   overlay  -> <im_id>_myout.png for every image, same style as test.py
# ----------------------------------------------------------------------------
def pick(rows, n):
    """3 best + 3 worst by |error|, rest spread over the GT-count range (deterministic)."""
    by_err = sorted(rows, key=lambda r: r["abs_error"])
    chosen = by_err[:3] + by_err[-3:]
    rest = sorted([r for r in rows if r not in chosen], key=lambda r: r["gt_count"])
    k = max(0, n - len(chosen))
    if k and rest:
        chosen += [rest[int(round(i * (len(rest) - 1) / max(k - 1, 1)))] for i in range(k)]
    seen, out = set(), []
    for r in chosen:
        if r["image_id"] not in seen:
            seen.add(r["image_id"]); out.append(r)
    return out[:n]


def render_gt_density(dots, H, W, orig_hw, sigma):
    dm = np.zeros((H, W), np.float32)
    for x, y in dots:
        xi = min(W - 1, max(0, int(round(x * W / orig_hw[1]))))
        yi = min(H - 1, max(0, int(round(y * H / orig_hw[0]))))
        dm[yi, xi] += 1.0
    return cv2.GaussianBlur(dm, (0, 0), sigma)


if "visualizations" in want and vis_mode == "panels":
    for r in pick(rows, int(cfg.n_vis)):
        im_id = r["image_id"]
        img = tensors[im_id]
        with torch.no_grad():
            dens = forward(img.cuda())[0, 0].cpu().numpy()
        H, W = dens.shape
        gt_d = render_gt_density(np.array(annotations[im_id]["points"], float), H, W, (720, 1280), cfg.vis_sigma)
        rgb = denormalize(img).permute(1, 2, 0).clamp(0, 1).numpy()
        vmax = max(gt_d.max(), dens.max())
        fig, ax = plt.subplots(1, 4, figsize=(24, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 0.55]})
        ax[0].imshow(rgb); ax[0].set_title("{} ({}x{})".format(im_id, W, H)); ax[0].axis("off")
        ax[1].imshow(gt_d, cmap="jet", vmin=0, vmax=vmax); ax[1].axis("off")
        ax[1].set_title("GT density (display only, sigma={}px)\nsum={:.1f}".format(cfg.vis_sigma, gt_d.sum()))
        im = ax[2].imshow(dens, cmap="jet", vmin=0, vmax=vmax); ax[2].axis("off")
        ax[2].set_title("Predicted density\nsum={:.1f}".format(r["pred_count"]))
        fig.colorbar(im, ax=ax[2], fraction=0.035)
        ax[3].bar(["GT", "Pred"], [r["gt_count"], r["pred_count"]], color=["#4c78a8", "#e45756"])
        for i, v in enumerate([r["gt_count"], r["pred_count"]]):
            ax[3].text(i, v, "{:.1f}".format(v), ha="center", va="bottom")
        ax[3].set_title("err {:+.1f} (|e|={:.1f}, {:.1f}%)".format(r["error"], r["abs_error"], 100 * r["rel_error"]))
        ax[3].set_ylim(0, max(r["gt_count"], r["pred_count"]) * 1.15)
        fig.tight_layout()
        fig.savefig(os.path.join(vis_dir, "{}_{}_{}.png".format(cfg.model_name, cfg.split, im_id.split(".")[0])), dpi=90)
        plt.close(fig)

if "visualizations" in want and vis_mode == "overlay":
    # same artifact as test.py: <output_dir>/visualizations/<im_id>_myout.png, one per image
    for im_id in tqdm(im_ids, desc="overlay visualizations"):
        img = tensors[im_id]
        with torch.no_grad():
            out = forward(img.cuda())
        dots = np.array(annotations[im_id]["points"], float)
        visualize(img, out.detach().cpu(),
                  os.path.join(vis_dir, "{}_myout.png".format(os.path.splitext(im_id)[0])), dots)

a = metrics["all_images"]; t = metrics["timing"]
print("\n[{}] split={}  section={}  n={}  MAE={:.2f}  RMSE={:.2f}  bias={:+.2f}".format(
    cfg.model_name, cfg.split, SECTION, a["n_images"], a["MAE"], a["RMSE"], a["mean_signed_error_bias"]))
b = metrics["excluding_images_duplicated_in_another_split"]
print("  excluding cross-split duplicates {}: n={} MAE={:.2f} RMSE={:.2f}".format(
    b["excluded"], b["n_images"], b["MAE"], b["RMSE"]))
for k in ("end_to_end_incl_jpeg_decode_resize_kernel_disk_reads",
          "model_only_gpu_synchronized_kernels_read_from_disk_per_image",
          "model_only_gpu_synchronized_kernels_cached_in_ram"):
    print("  {:62s} {:7.1f} ms  {:6.2f} FPS".format(k, t[k]["ms_per_image_mean"], t[k]["fps_from_mean"]))
print("  artifacts: {} | vis_mode: {}".format(
    ", ".join(sorted(want)) if want else "(none)",
    vis_mode if "visualizations" in want else "-"))
print("  outputs ->", out_dir)
