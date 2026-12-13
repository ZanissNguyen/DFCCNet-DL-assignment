# -*- coding: utf-8 -*-
"""
Unified Evaluation, Comparative Experiments & Ablation Study Runner (Branch: evaluation)

Usage:
    # Run the entire comparison + ablation suite under a single consistent GPU session:
    python evaluate_suite.py --config configs/evaluation/suite_test.yaml

    # Or run a single experiment config:
    python evaluate_suite.py --config configs/evaluation/A_baseline.yaml
"""
import copy
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
import collections
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.spatial
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

from config import load_config, save_config
from model import Resnet50FPN, DensityRegressor, DensityRegressorEnhance  # noqa: F401 (needed for unpickling backbone.pth)
from regressor_factory import build_regressor
from utils import MAPS, Transform, extract_features, set_conv_dir, load_checkpoint, denormalize

try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None


# ============================================================================
# Utilities: Provenance, Parameter Counting, FLOPs, Statistical Tests
# ============================================================================

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    def _run(*args):
        try:
            return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    return {
        "branch": _run("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": _run("rev-parse", "--short", "HEAD"),
        "dirty": bool(_run("status", "--porcelain")),
    }


def count_total_and_active_params(module: nn.Module, sample_input: torch.Tensor):
    """Return (total_params, active_forward_params) by tracing leaf modules invoked in forward."""
    total_params = sum(p.numel() for p in module.parameters())
    used_param_ids = set()
    hooks = []

    def make_hook(mod):
        def _hook(_m, _inp, _out):
            for p in mod.parameters(recurse=False):
                used_param_ids.add(id(p))
        return _hook

    for m in module.modules():
        if any(True for _ in m.parameters(recurse=False)):
            hooks.append(m.register_forward_hook(make_hook(m)))

    with torch.no_grad():
        _ = module(sample_input)

    for h in hooks:
        h.remove()

    active_params = sum(p.numel() for p in module.parameters() if id(p) in used_param_ids)
    return int(total_params), int(active_params)


def measure_gflops(module: nn.Module, sample_input: torch.Tensor):
    """Measure MACs / FLOPs cleanly on a deep copy so buffers are never added to live model."""
    if thop_profile is None:
        return None, None
    try:
        cloned = copy.deepcopy(module).eval()
        with torch.no_grad():
            macs, _ = thop_profile(cloned, inputs=(sample_input.clone(),), verbose=False)
        del cloned
        # 1 MAC = 2 FLOPs convention, report both GMACs and GFLOPs
        return float(macs / 1e9), float(2.0 * macs / 1e9)
    except Exception:
        return None, None


def compute_count_metrics(rows):
    if not rows:
        return {"n_images": 0, "MAE": None, "RMSE": None, "NAE": None, "MAPE_percent": None,
                "bias": None, "median_abs_error": None, "pearson_r": None}
    err = np.array([r["signed_error"] for r in rows], dtype=np.float64)
    gt = np.array([r["gt_count"] for r in rows], dtype=np.float64)
    pred = np.array([r["pred_count"] for r in rows], dtype=np.float64)
    abs_err = np.abs(err)
    over = err[err > 0]
    under = err[err < 0]
    return {
        "n_images": int(len(rows)),
        "MAE": float(np.mean(abs_err)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "NAE": float(np.sum(abs_err) / np.sum(gt)) if np.sum(gt) > 0 else None,
        "MAPE_percent": float(np.mean(abs_err / np.maximum(gt, 1.0)) * 100.0),
        "bias": float(np.mean(err)),
        "median_abs_error": float(np.median(abs_err)),
        "pearson_r": float(np.corrcoef(gt, pred)[0, 1]) if len(rows) > 1 else None,
        "gt_total": int(np.sum(gt)),
        "pred_total": float(np.sum(pred)),
        "n_overcount": int(over.size),
        "mean_overcount": float(np.mean(over)) if over.size > 0 else 0.0,
        "n_undercount": int(under.size),
        "mean_undercount": float(np.mean(under)) if under.size > 0 else 0.0,
    }


def summarize_timing_seconds(times_sec, warmup_n: int):
    arr = np.array(times_sec[warmup_n:], dtype=np.float64)
    mean_s = float(np.mean(arr))
    return {
        "n_timed": int(arr.size),
        "n_warmup_excluded": int(min(warmup_n, len(times_sec))),
        "sec_per_image_mean": mean_s,
        "ms_per_image_mean": float(mean_s * 1000.0),
        "ms_per_image_median": float(np.median(arr) * 1000.0),
        "ms_per_image_std": float(np.std(arr) * 1000.0),
        "ms_per_image_p95": float(np.percentile(arr, 95) * 1000.0),
        "fps": float(1.0 / mean_s) if mean_s > 0 else 0.0,
    }


def paired_significance_vs_baseline(base_rows, cand_rows, n_boot=10000, seed=42):
    """Paired bootstrap 95% CI and sign-flip permutation p-value on per-image |error|."""
    base_map = {r["image_id"]: r for r in base_rows}
    cand_map = {r["image_id"]: r for r in cand_rows}
    common_ids = [i for i in base_map if i in cand_map]
    e_base = np.array([abs(base_map[i]["signed_error"]) for i in common_ids], dtype=np.float64)
    e_cand = np.array([abs(cand_map[i]["signed_error"]) for i in common_ids], dtype=np.float64)
    se_base = np.array([base_map[i]["signed_error"] ** 2 for i in common_ids], dtype=np.float64)
    se_cand = np.array([cand_map[i]["signed_error"] ** 2 for i in common_ids], dtype=np.float64)

    diff_ae = e_cand - e_base
    obs_dmae = float(np.mean(diff_ae))
    obs_drmse = float(np.sqrt(np.mean(se_cand)) - np.sqrt(np.mean(se_base)))

    rng = np.random.default_rng(seed)
    n = len(common_ids)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_dmae = np.mean(diff_ae[idx], axis=1)
    boot_drmse = np.sqrt(np.mean(se_cand[idx], axis=1)) - np.sqrt(np.mean(se_base[idx], axis=1))

    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_dmae = np.mean(diff_ae[None, :] * signs, axis=1)
    p_val = float(np.mean(np.abs(perm_dmae) >= abs(obs_dmae)))

    return {
        "n_paired": n,
        "delta_MAE": obs_dmae,
        "delta_MAE_ci95": [float(np.percentile(boot_dmae, 2.5)), float(np.percentile(boot_dmae, 97.5))],
        "delta_RMSE": obs_drmse,
        "delta_RMSE_ci95": [float(np.percentile(boot_drmse, 2.5)), float(np.percentile(boot_drmse, 97.5))],
        "permutation_p_value_MAE": p_val,
        "n_cand_better": int(np.sum(e_cand < e_base)),
        "n_cand_worse": int(np.sum(e_cand > e_base)),
        "n_tied": int(np.sum(e_cand == e_base)),
    }


# ============================================================================
# Metadata & Subgroup Enrichment (Joining Đ. Phát's EDA + Point Crowding Proxy)
# ============================================================================

def build_image_metadata(annotations, data_split, im_dir, eda_dir="eda"):
    """Load EDA labels (count_group, brightness_group, quality_flags) + compute k-NN point distance proxy."""
    eda_csv = Path(eda_dir) / "dataset_summary.csv"
    eda_by_stem = {}
    if eda_csv.exists():
        df_eda = pd.read_csv(eda_csv)
        for _, row in df_eda.iterrows():
            stem = str(row["image_id"])
            eda_by_stem[stem] = {
                "count_group": str(row["count_group"]),
                "brightness_group": str(row["brightness_group"]),
                "brightness_mean": float(row["brightness_mean"]),
                "overlap_group": str(row["overlap_group"]) if pd.notna(row["overlap_group"]) else "NA",
                "is_duplicate_content": bool(row["is_duplicate_content"]),
                "duplicate_of": str(int(row["duplicate_of"])) + ".jpg" if pd.notna(row["duplicate_of"]) and str(row["duplicate_of"]).strip() != "" else "",
                "quality_flags": str(row["quality_flags"]) if pd.notna(row["quality_flags"]) else "",
            }

    # Exact byte-level duplicate check across splits
    md5_map = {}
    split_of = {}
    by_hash = collections.defaultdict(list)
    for sp, ids in data_split.items():
        for im_id in ids:
            p = os.path.join(im_dir, im_id)
            if os.path.exists(p):
                h = hashlib.md5(open(p, "rb").read()).hexdigest()
                md5_map[im_id] = h
                split_of[im_id] = sp
                by_hash[h].append(im_id)

    # Compute mean k=3 nearest-neighbour point distance (in 1280x720 px) as crowding proxy
    nn_dist_map = {}
    for im_id, anno in annotations.items():
        pts = np.asarray(anno["points"], dtype=np.float64)
        if len(pts) >= 4:
            tree = scipy.spatial.cKDTree(pts)
            dists, _ = tree.query(pts, k=4)  # col 0 is self (0.0), cols 1..3 are 3 nearest neighbours
            nn_dist_map[im_id] = float(np.mean(dists[:, 1:]))
        elif len(pts) >= 2:
            tree = scipy.spatial.cKDTree(pts)
            dists, _ = tree.query(pts, k=len(pts))
            nn_dist_map[im_id] = float(np.mean(dists[:, 1:]))
        else:
            nn_dist_map[im_id] = float("nan")

    # Fit crowding tertiles on TRAIN split (consistent with Đ. Phát's protocol: fit thresholds on train!)
    train_nn = np.array([nn_dist_map[i] for i in data_split["train"] if not np.isnan(nn_dist_map.get(i, np.nan))])
    q33, q67 = np.percentile(train_nn, [33.333, 66.667])

    meta = {}
    for sp, ids in data_split.items():
        for im_id in ids:
            stem = os.path.splitext(im_id)[0]
            gt_cnt = len(annotations[im_id]["points"])
            eda_info = eda_by_stem.get(stem, {})
            count_grp = eda_info.get("count_group") or ("<100" if gt_cnt < 100 else ("100-120" if gt_cnt <= 120 else ">120"))
            paper_level = "Level 1 (<100)" if gt_cnt < 100 else ("Level 2 (100-200)" if gt_cnt <= 200 else "Level 3 (>200)")
            nn_d = nn_dist_map.get(im_id, float("nan"))
            if np.isnan(nn_d):
                crowding = "NA"
            elif nn_d <= q33:
                crowding = "High Crowding (Tight NN)"
            elif nn_d <= q67:
                crowding = "Medium Crowding"
            else:
                crowding = "Low Crowding (Loose NN)"

            h = md5_map.get(im_id)
            twins = [j for j in by_hash.get(h, []) if j != im_id]
            cross_split_dup = any(split_of[j] != sp for j in twins)
            within_split_twins = sorted([j for j in twins if split_of[j] == sp])
            is_within_dup_secondary = bool(within_split_twins and im_id > min([im_id] + within_split_twins))

            meta[im_id] = {
                "split": sp,
                "gt_count": gt_cnt,
                "count_group": count_grp,
                "paper_density_level": paper_level,
                "brightness_group": eda_info.get("brightness_group", "NA"),
                "brightness_mean": eda_info.get("brightness_mean", None),
                "mean_3nn_px": round(nn_d, 3) if not np.isnan(nn_d) else None,
                "crowding_proxy_group": crowding,
                "crowding_train_tertiles_px": [round(float(q33), 2), round(float(q67), 2)],
                "cross_split_duplicate": cross_split_dup,
                "within_split_duplicate_secondary": is_within_dup_secondary,
                "twins": twins,
                "quality_flags": eda_info.get("quality_flags", ""),
            }
    return meta


# ============================================================================
# Single-Experiment Evaluation Engine
# ============================================================================

def evaluate_single_experiment(cfg_path: str, shared_backbone_cache: dict, metadata_cache: dict):
    cfg = load_config("evaluation", path=cfg_path, argv=[])
    set_conv_dir(cfg.conv_dir)

    exp_id = cfg.exp_id
    slug = cfg.slug
    display_name = cfg.display_name
    split = cfg.split
    warmup_n = int(getattr(cfg, "warmup_images", 5))

    if split == "test" and not getattr(cfg, "allow_test", False):
        raise RuntimeError(f"[{exp_id}] Refusing to evaluate on test split without allow_test: true")

    backbone_path = cfg.backbone_ckpt
    regressor_path = cfg.regressor_ckpt

    # Step 1 — Artifact check
    if not os.path.exists(backbone_path):
        raise FileNotFoundError(f"[{exp_id}] Missing backbone checkpoint: {backbone_path}")
    if not os.path.exists(regressor_path):
        if getattr(cfg, "optional_if_missing", False):
            print(f"\n[SKIP] Experiment {exp_id} ({display_name}): checkpoint not yet placed at {regressor_path}")
            return {"status": "missing_checkpoint", "exp_id": exp_id, "slug": slug,
                    "display_name": display_name, "expected_ckpt": regressor_path,
                    "backbone_desc": cfg.backbone_desc, "decoder_desc": cfg.decoder_desc,
                    "training_desc": cfg.training_desc, "role": cfg.role,
                    "in_comparison": bool(cfg.in_comparison), "in_ablation": bool(cfg.in_ablation)}
        raise FileNotFoundError(f"[{exp_id}] Missing regressor checkpoint: {regressor_path}")

    bb_sha = sha256_file(backbone_path)
    reg_sha = sha256_file(regressor_path)
    exp_bb_sha = getattr(cfg, "expected_backbone_sha256", None)
    exp_reg_sha = getattr(cfg, "expected_regressor_sha256", None)
    if exp_bb_sha and bb_sha != exp_bb_sha:
        print(f"  [WARN] Backbone SHA256 {bb_sha} != expected {exp_bb_sha}")
    if exp_reg_sha and reg_sha != exp_reg_sha:
        print(f"  [WARN] Regressor SHA256 {reg_sha} != expected {exp_reg_sha}")

    data_path = cfg.data_path
    anno_file = data_path + cfg.anno_file
    split_file = data_path + cfg.split_file
    im_dir = data_path + cfg.images_dir

    with open(anno_file, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    with open(split_file, "r", encoding="utf-8") as f:
        data_split = json.load(f)

    if "meta" not in metadata_cache:
        metadata_cache["meta"] = build_image_metadata(annotations, data_split, im_dir)
        metadata_cache["anno_sha256"] = sha256_file(anno_file)
        metadata_cache["split_sha256"] = sha256_file(split_file)
        metadata_cache["split_counts"] = {k: len(v) for k, v in data_split.items()}
    img_meta = metadata_cache["meta"]

    print(f"\n{'=' * 76}")
    print(f"EXPERIMENT {exp_id}: {display_name} ({slug})")
    print(f"  Config:    {cfg_path}")
    print(f"  Backbone:  {backbone_path} (sha256: {bb_sha[:16]}...)")
    print(f"  Decoder:   {regressor_path} (sha256: {reg_sha[:16]}...)")
    print(f"{'=' * 76}")

    # Load Backbone (reuse across runs if identical SHA256, verify immutability)
    if bb_sha not in shared_backbone_cache:
        bb = load_checkpoint(backbone_path).cuda().eval()
        for p in bb.parameters():
            p.requires_grad = False
        shared_backbone_cache[bb_sha] = bb
    backbone = shared_backbone_cache[bb_sha]
    backbone.eval()

    # Build & load Decoder strictly
    regressor = build_regressor(cfg)
    state_dict = load_checkpoint(regressor_path)
    regressor.load_state_dict(state_dict, strict=True)
    regressor.cuda().eval()
    for p in regressor.parameters():
        p.requires_grad = False

    def load_img_tensor(im_id: str) -> torch.Tensor:
        im = Image.open(f"{im_dir}/{im_id}")
        im.load()
        return Transform({"image": im})["image"]

    def forward_full(img_gpu_3d: torch.Tensor) -> torch.Tensor:
        feats = extract_features(backbone, img_gpu_3d.unsqueeze(0), MAPS)
        return regressor(feats)

    # Step 2 — Smoke Test (3 images) + Parameter & FLOPs Profiling
    smoke_ids = data_split[split][:3]
    sample_img = load_img_tensor(smoke_ids[0]).cuda()
    with torch.no_grad():
        sample_corr = extract_features(backbone, sample_img.unsqueeze(0), MAPS)
        bb_total_params, bb_active_params = count_total_and_active_params(backbone, sample_img.unsqueeze(0))
        dec_total_params, dec_active_params = count_total_and_active_params(regressor, sample_corr)
        bb_gmacs, bb_gflops = measure_gflops(backbone, sample_img.unsqueeze(0))
        dec_gmacs, dec_gflops = measure_gflops(regressor, sample_corr)

    for sid in smoke_ids:
        t_img = load_img_tensor(sid).cuda()
        with torch.no_grad():
            s_out = forward_full(t_img)
        if not torch.isfinite(s_out).all():
            raise RuntimeError(f"[{exp_id}] Smoke test FAILED: NaN/Inf in output for {sid}")
        if s_out.ndim != 4 or s_out.shape[0] != 1 or s_out.shape[1] != 1:
            raise RuntimeError(f"[{exp_id}] Smoke test FAILED: unexpected shape {tuple(s_out.shape)}")
    print(f"  [SMOKE TEST OK] Output shape={tuple(s_out.shape)} | Decoder Params: active={dec_active_params:,} (total module={dec_total_params:,})")

    # Optional Validation Sanity Verification (cached kernels for speed, strictly read-only verification)
    val_summary = None
    if getattr(cfg, "verify_val", True) and "val" in data_split:
        _orig_load, _kcache = np.load, {}
        def _cload(p, *a, **k):
            if p not in _kcache:
                _kcache[p] = _orig_load(p, *a, **k)
            return _kcache[p]
        np.load = _cload
        val_rows = []
        for vid in tqdm(data_split["val"], desc=f"[{exp_id}] verify val (61 imgs)", leave=False):
            v_gt = len(annotations[vid]["points"])
            v_img = load_img_tensor(vid).cuda()
            with torch.no_grad():
                v_pred = float(forward_full(v_img).sum().item())
            val_rows.append({"image_id": vid, "gt_count": v_gt, "pred_count": v_pred, "signed_error": v_pred - v_gt})
        np.load = _orig_load
        val_summary = compute_count_metrics(val_rows)
        print(f"  [VAL VERIFY] n={val_summary['n_images']} | Val MAE={val_summary['MAE']:.4f} | Val RMSE={val_summary['RMSE']:.4f}")

    # Step 3 — Official Evaluation on Target Split (test = 123 images)
    im_ids = list(data_split[split])

    # Explicit GPU Warm-up before timing!
    torch.cuda.synchronize()
    for wid in im_ids[:warmup_n]:
        w_img = load_img_tensor(wid).cuda()
        with torch.no_grad():
            _ = forward_full(w_img)
    torch.cuda.synchronize()

    # Pass A: Accuracy + End-to-End timing + Disk-Kernel Model timing
    rows = []
    t_e2e = []
    t_model_disk = []
    cpu_tensors = {}
    pred_maps = {}

    torch.cuda.reset_peak_memory_stats()
    for im_id in tqdm(im_ids, desc=f"[{exp_id}] {split} pass A (e2e + disk kernels)"):
        gt_cnt = int(len(annotations[im_id]["points"]))
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        img_gpu = load_img_tensor(im_id).cuda()
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        with torch.no_grad():
            out = forward_full(img_gpu)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        pred_cnt = float(out.sum().item())
        t_e2e.append(t2 - t0)
        t_model_disk.append(t2 - t1)

        cpu_tensors[im_id] = img_gpu.detach().cpu()
        pred_maps[im_id] = out[0, 0].detach().cpu().numpy().astype(np.float32)

        signed_err = pred_cnt - gt_cnt
        abs_err = abs(signed_err)
        m = img_meta[im_id]
        rows.append({
            "image_id": im_id,
            "gt_count": gt_cnt,
            "pred_count": pred_cnt,
            "signed_error": signed_err,
            "abs_error": abs_err,
            "rel_error": abs_err / gt_cnt if gt_cnt > 0 else float("nan"),
            "count_group": m["count_group"],
            "paper_density_level": m["paper_density_level"],
            "brightness_group": m["brightness_group"],
            "crowding_proxy_group": m["crowding_proxy_group"],
            "mean_3nn_px": m["mean_3nn_px"],
            "cross_split_duplicate": m["cross_split_duplicate"],
            "within_split_duplicate_secondary": m["within_split_duplicate_secondary"],
            "quality_flags": m["quality_flags"],
            "model_disk_ms": (t2 - t1) * 1000.0,
            "e2e_ms": (t2 - t0) * 1000.0,
        })

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))

    # Pass B: Pure Network Forward Timing (kernels cached in RAM, tensor already on GPU)
    _orig_np_load, _ram_cache = np.load, {}
    def _ram_cached_load(p, *a, **k):
        if p not in _ram_cache:
            _ram_cache[p] = _orig_np_load(p, *a, **k)
        return _ram_cache[p]

    np.load = _ram_cached_load
    # Prime RAM cache + warm-up
    for wid in im_ids[:warmup_n]:
        with torch.no_grad():
            _ = forward_full(cpu_tensors[wid].cuda())
    torch.cuda.synchronize()

    t_model_cached = []
    check_preds = []
    for im_id in tqdm(im_ids, desc=f"[{exp_id}] {split} pass B (pure GPU forward, cached kernels)"):
        img_gpu = cpu_tensors[im_id].cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = forward_full(img_gpu)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        t_model_cached.append(t1 - t0)
        check_preds.append(float(out.sum().item()))
    np.load = _orig_np_load

    for idx_r, r in enumerate(rows):
        r["model_cached_ms"] = t_model_cached[idx_r] * 1000.0

    max_pass_diff = float(np.max(np.abs(np.array(check_preds) - np.array([r["pred_count"] for r in rows]))))

    # Save Per-Image CSV(s) under outputs/evaluation/per_image_results/
    out_root = Path(cfg.output_root)
    per_img_dir = out_root / "per_image_results"
    per_img_dir.mkdir(parents=True, exist_ok=True)
    per_model_dir = out_root / "per_model" / slug
    per_model_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, per_model_dir / "resolved_config.yaml")

    csv_fields = [
        "image_id", "gt_count", "pred_count", "signed_error", "abs_error", "rel_error",
        "count_group", "paper_density_level", "brightness_group", "crowding_proxy_group",
        "mean_3nn_px", "cross_split_duplicate", "within_split_duplicate_secondary",
        "quality_flags", "model_cached_ms", "model_disk_ms", "e2e_ms",
    ]
    csv_targets = [per_img_dir / cfg.csv_name]
    for alias in getattr(cfg, "alias_csv_names", []) or []:
        csv_targets.append(per_img_dir / alias)

    for cpath in csv_targets:
        with open(cpath, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    # Subgroup aggregations
    def group_breakdown(key_name, order):
        out_g = {}
        for grp in order:
            sub = [r for r in rows if r[key_name] == grp]
            out_g[grp] = compute_count_metrics(sub)
        return out_g

    overall = compute_count_metrics(rows)
    no_cross_dup = compute_count_metrics([r for r in rows if not r["cross_split_duplicate"]])
    strict_clean = compute_count_metrics([
        r for r in rows
        if not r["cross_split_duplicate"]
        and not r["within_split_duplicate_secondary"]
        and "embedded_pairing_review" not in (r["quality_flags"] or "")
    ])

    subgroups = {
        "count_group_eda": group_breakdown("count_group", ["<100", "100-120", ">120"]),
        "paper_density_level": group_breakdown("paper_density_level", ["Level 1 (<100)", "Level 2 (100-200)", "Level 3 (>200)"]),
        "brightness_group_eda": group_breakdown("brightness_group", ["Low", "Medium", "High"]),
        "crowding_proxy_3nn": group_breakdown("crowding_proxy_group", ["Low Crowding (Loose NN)", "Medium Crowding", "High Crowding (Tight NN)"]),
    }

    sorted_by_signed = sorted(rows, key=lambda r: r["signed_error"])
    worst_undercount = sorted_by_signed[:5]
    worst_overcount = list(reversed(sorted_by_signed[-5:]))
    best_cases = sorted(rows, key=lambda r: r["abs_error"])[:5]

    timing_summary = {
        "pure_model_cached_kernels": summarize_timing_seconds(t_model_cached, warmup_n),
        "model_with_disk_kernels": summarize_timing_seconds(t_model_disk, warmup_n),
        "end_to_end_from_jpeg": summarize_timing_seconds(t_e2e, warmup_n),
        "peak_vram_mb": peak_vram_mb,
        "pass_a_vs_b_max_count_diff": max_pass_diff,
    }

    complexity = {
        "backbone_total_params": bb_total_params,
        "backbone_active_params": bb_active_params,
        "decoder_total_params": dec_total_params,
        "decoder_active_params": dec_active_params,
        "pipeline_active_params": bb_active_params + dec_active_params,
        "pipeline_total_params": bb_total_params + dec_total_params,
        "backbone_gflops": bb_gflops,
        "decoder_gflops": dec_gflops,
        "total_gflops": (bb_gflops + dec_gflops) if (bb_gflops is not None and dec_gflops is not None) else None,
        "regressor_ckpt_size_mb": round(os.path.getsize(regressor_path) / (1024 ** 2), 3),
    }

    print(
        f"  [TEST RESULT] MAE={overall['MAE']:.4f} | RMSE={overall['RMSE']:.4f} | "
        f"Pure GPU={timing_summary['pure_model_cached_kernels']['ms_per_image_mean']:.2f} ms "
        f"({timing_summary['pure_model_cached_kernels']['fps']:.2f} FPS) | "
        f"E2E={timing_summary['end_to_end_from_jpeg']['ms_per_image_mean']:.2f} ms "
        f"({timing_summary['end_to_end_from_jpeg']['fps']:.2f} FPS)"
    )

    result_obj = {
        "status": "completed",
        "exp_id": exp_id,
        "slug": slug,
        "display_name": display_name,
        "backbone_desc": cfg.backbone_desc,
        "decoder_desc": cfg.decoder_desc,
        "training_desc": cfg.training_desc,
        "role": cfg.role,
        "in_comparison": bool(cfg.in_comparison),
        "in_ablation": bool(cfg.in_ablation),
        "architecture": cfg.model["architecture"],
        "enhancement_flags": (
            {"use_residual": False, "use_multiscale": False, "use_skip": False}
            if cfg.model["architecture"] == "baseline"
            else cfg.model.get("enhancement", {"use_residual": False, "use_multiscale": False, "use_skip": False})
        ),
        "split": split,
        "val_verification": val_summary,
        "test_overall": overall,
        "test_excluding_cross_split_duplicates": no_cross_dup,
        "test_strict_dedup_and_clean": strict_clean,
        "subgroups": subgroups,
        "timing": timing_summary,
        "complexity": complexity,
        "provenance": {
            "config_path": cfg_path,
            "backbone_ckpt": backbone_path,
            "backbone_sha256": bb_sha,
            "regressor_ckpt": regressor_path,
            "regressor_sha256": reg_sha,
            "stats_path": getattr(cfg, "stats_path", None),
        },
        "extremes": {
            "best_5": [{k: r[k] for k in ("image_id", "gt_count", "pred_count", "signed_error", "abs_error")} for r in best_cases],
            "worst_5_overcount": [{k: r[k] for k in ("image_id", "gt_count", "pred_count", "signed_error", "abs_error")} for r in worst_overcount],
            "worst_5_undercount": [{k: r[k] for k in ("image_id", "gt_count", "pred_count", "signed_error", "abs_error")} for r in worst_undercount],
        },
        "_rows": rows,
        "_pred_maps": pred_maps,
        "_cpu_tensors": cpu_tensors,
        "_annotations": annotations,
    }

    # Save per-model metrics json (without raw numpy maps)
    clean_per_model = {k: v for k, v in result_obj.items() if not k.startswith("_")}
    with open(per_model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(clean_per_model, f, indent=2, ensure_ascii=False)

    return result_obj


# ============================================================================
# Visualizations & Markdown Tables Generator
# ============================================================================

def render_gt_density_display(dots: np.ndarray, H: int, W: int, orig_hw=(720, 1280), sigma=4.0):
    dm = np.zeros((H, W), dtype=np.float32)
    for x, y in dots:
        xi = min(W - 1, max(0, int(round(x * W / orig_hw[1]))))
        yi = min(H - 1, max(0, int(round(y * H / orig_hw[0]))))
        dm[yi, xi] += 1.0
    return cv2.GaussianBlur(dm, (0, 0), sigma)


def parse_stats_txt(path_str):
    if not path_str or not os.path.exists(path_str):
        return None
    epochs, tr_mae, va_mae, va_rmse = [], [], [], []
    with open(path_str, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("Epoch") or line.startswith("-"):
                continue
            if "|" in line:
                parts = [p.strip() for p in line.split("|")]
                # Epoch | Saved | Train Loss | Train MAE | Train RMSE | Val MAE | Val RMSE
                epochs.append(int(parts[0]))
                tr_mae.append(float(parts[3]))
                va_mae.append(float(parts[5]))
                va_rmse.append(float(parts[6]))
            elif "," in line:
                # stats.txt format in fine-tune: epoch,train_loss,train_mse,train_mae,train_rmse,val_loss,val_mae,val_rmse,...
                parts = [p.strip() for p in line.split(",")]
                if parts[0].isdigit():
                    ep_i = int(parts[0])
                    if ep_i == 0:
                        continue
                    epochs.append(ep_i)
                    tr_mae.append(float(parts[3]))
                    va_mae.append(float(parts[6]))
                    va_rmse.append(float(parts[7]))
    if not epochs:
        return None
    return {"epochs": epochs, "train_mae": tr_mae, "val_mae": va_mae, "val_rmse": va_rmse}


def generate_plots_and_visualizations(completed_runs, out_root: Path, vis_sigma: float = 4.0):
    vis_dir = out_root / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    if not completed_runs:
        return

    colors = {
        "A": "#1f77b4",
        "B": "#2ca02c",
        "C": "#d62728",
        "D1": "#ff7f0e",
        "D2": "#9467bd",
    }

    # 1. Pred vs GT Scatter + Signed Error Box/Violin Plot
    n_runs = len(completed_runs)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    max_val = 0
    for r in completed_runs:
        rows = r["_rows"]
        gt = np.array([x["gt_count"] for x in rows])
        pr = np.array([x["pred_count"] for x in rows])
        max_val = max(max_val, float(gt.max()), float(pr.max()))
        c = colors.get(r["exp_id"], None)
        axes[0].scatter(
            gt, pr, s=22, alpha=0.72, color=c,
            label=f"{r['exp_id']}: {r['display_name']} (MAE {r['test_overall']['MAE']:.2f})"
        )
    lim = [0, max_val * 1.06]
    axes[0].plot(lim, lim, "k--", lw=1.2, label="Ideal (Pred = GT)")
    axes[0].set_xlim(lim)
    axes[0].set_ylim(lim)
    axes[0].set_xlabel("Ground-Truth Chicken Count")
    axes[0].set_ylabel("Predicted Chicken Count")
    axes[0].set_title("Test Set (n=123): Predicted vs. Ground-Truth Count")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(alpha=0.25)

    signed_data = [[x["signed_error"] for x in r["_rows"]] for r in completed_runs]
    labels_short = [f"{r['exp_id']}\n({r['slug']})" for r in completed_runs]
    bp = axes[1].boxplot(signed_data, tick_labels=labels_short, patch_artist=True, showmeans=True)
    for patch, r in zip(bp["boxes"], completed_runs):
        patch.set_facecolor(colors.get(r["exp_id"], "#cccccc"))
        patch.set_alpha(0.55)
    axes[1].axhline(0.0, color="k", linestyle="--", lw=1.1)
    axes[1].set_ylabel("Signed Error (Pred − GT)")
    axes[1].set_title("Signed Error Distribution (Overcount > 0, Undercount < 0)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(vis_dir / "01_pred_vs_gt_and_error_dist.png")
    plt.close(fig)

    # 2. Subgroup MAE Bar Charts (Count Group, Paper Density, Brightness, Crowding Proxy)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    subgroup_specs = [
        (axes[0, 0], "count_group_eda", ["<100", "100-120", ">120"], "MAE by EDA Count Group"),
        (axes[0, 1], "paper_density_level", ["Level 1 (<100)", "Level 2 (100-200)", "Level 3 (>200)"], "MAE by Paper Density Level"),
        (axes[1, 0], "brightness_group_eda", ["Low", "Medium", "High"], "MAE by EDA Brightness Group"),
        (axes[1, 1], "crowding_proxy_3nn", ["Low Crowding (Loose NN)", "Medium Crowding", "High Crowding (Tight NN)"], "MAE by Point Crowding Proxy (3-NN Distance)"),
    ]
    for ax, sg_key, groups, title in subgroup_specs:
        x = np.arange(len(groups))
        width = 0.8 / max(n_runs, 1)
        for idx, r in enumerate(completed_runs):
            vals = [r["subgroups"][sg_key][g]["MAE"] or 0.0 for g in groups]
            ns = [r["subgroups"][sg_key][g]["n_images"] for g in groups]
            offset = (idx - (n_runs - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width * 0.92, color=colors.get(r["exp_id"]),
                          label=f"{r['exp_id']}: {r['display_name']}")
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.3,
                        f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7)
        x_labels = [f"{g}\n(n={completed_runs[0]['subgroups'][sg_key][g]['n_images']})" for g in groups]
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_ylabel("Test MAE")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(vis_dir / "02_subgroup_mae_comparison.png")
    plt.close(fig)

    # 3. Ablation Training Curves from stats.txt
    curves = []
    for r in completed_runs:
        st = parse_stats_txt(r["provenance"].get("stats_path"))
        if st:
            curves.append((r, st))
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
        for r, st in curves:
            c = colors.get(r["exp_id"])
            axes[0].plot(st["epochs"], st["val_mae"], marker="o", ms=4, lw=1.6, color=c,
                         label=f"{r['exp_id']}: {r['display_name']} (min {min(st['val_mae']):.2f})")
            axes[1].plot(st["epochs"], st["train_mae"], marker="s", ms=3.5, lw=1.5, color=c,
                         label=f"{r['exp_id']}: {r['display_name']}")
        base_run = next((r for r in completed_runs if r["exp_id"] == "A"), None)
        if base_run and base_run.get("val_verification"):
            axes[0].axhline(base_run["val_verification"]["MAE"], color="#1f77b4", linestyle="--", lw=1.3,
                            label=f"A: Pretrained Baseline Val MAE ({base_run['val_verification']['MAE']:.2f})")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Validation MAE")
        axes[0].set_title("Validation MAE Convergence Across Decoder Variants")
        axes[0].set_ylim(bottom=0)
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.25)

        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Training MAE")
        axes[1].set_title("Training MAE Progression")
        axes[1].set_ylim(bottom=0)
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(vis_dir / "03_ablation_convergence_curves.png")
        plt.close(fig)

    # 4. Side-by-Side Qualitative Density Map Comparison on Representative Cases
    primary_runs = [r for r in completed_runs if r["in_comparison"]]
    if not primary_runs:
        primary_runs = completed_runs[:3]
    ref_run = primary_runs[0]
    ref_rows = ref_run["_rows"]
    annotations = ref_run["_annotations"]
    cpu_tensors = ref_run["_cpu_tensors"]

    # Pick 5 informative test images:
    # (1) Most accurate baseline prediction, (2) High-density (>200 chickens),
    # (3) Low-brightness image, (4) Worst baseline overcount, (5) Worst baseline undercount
    used_ids = set()
    selected_cases = []

    def pick_one(label, candidates):
        for c in candidates:
            if c["image_id"] not in used_ids:
                used_ids.add(c["image_id"])
                selected_cases.append((label, c["image_id"]))
                return

    pick_one("Best_Accurate", sorted(ref_rows, key=lambda x: x["abs_error"]))
    pick_one("Extreme_High_Density", sorted(ref_rows, key=lambda x: -x["gt_count"]))
    pick_one("Low_Illumination", sorted([x for x in ref_rows if x["brightness_group"] == "Low"], key=lambda x: -x["abs_error"]))
    pick_one("Worst_Overcount", sorted(ref_rows, key=lambda x: -x["signed_error"]))
    pick_one("Worst_Undercount", sorted(ref_rows, key=lambda x: x["signed_error"]))

    n_cols = 2 + len(primary_runs)
    fig_grid, axes_grid = plt.subplots(len(selected_cases), n_cols, figsize=(4.2 * n_cols, 3.3 * len(selected_cases)), dpi=150)
    if len(selected_cases) == 1:
        axes_grid = np.expand_dims(axes_grid, 0)

    for row_idx, (case_label, im_id) in enumerate(selected_cases):
        rgb = denormalize(cpu_tensors[im_id]).permute(1, 2, 0).clamp(0, 1).numpy()
        dots = np.array(annotations[im_id]["points"], dtype=np.float64)
        gt_cnt = len(dots)
        sample_map = primary_runs[0]["_pred_maps"][im_id]
        H, W = sample_map.shape
        gt_d = render_gt_density_display(dots, H, W, orig_hw=(720, 1280), sigma=vis_sigma)
        vmax = max(float(gt_d.max()), max(float(r["_pred_maps"][im_id].max()) for r in primary_runs), 1e-6)

        # Col 0: RGB + GT points
        ax0 = axes_grid[row_idx, 0]
        ax0.imshow(rgb)
        if len(dots) > 0:
            ax0.scatter(dots[:, 0] * W / 1280.0, dots[:, 1] * H / 720.0, s=4, c="lime", alpha=0.75)
        ax0.set_title(f"[{case_label}]\n{im_id} | GT = {gt_cnt}", fontsize=9)
        ax0.axis("off")

        # Col 1: GT Density (display rendering)
        ax1 = axes_grid[row_idx, 1]
        gt_vmax = max(float(np.percentile(gt_d, 99.7)), 1e-6)
        ax1.imshow(gt_d, cmap="jet", vmin=0, vmax=gt_vmax)
        ax1.set_title(f"GT Density (display σ={vis_sigma})\nSum = {gt_d.sum():.1f}", fontsize=9)
        ax1.axis("off")

        # Cols 2..: Each Comparison Model's Predicted Density Map (per-map 99.7th pct contrast so ridge vs Gaussian maps are both clear)
        for m_idx, r in enumerate(primary_runs):
            axm = axes_grid[row_idx, 2 + m_idx]
            pmap = r["_pred_maps"][im_id]
            prow = next(x for x in r["_rows"] if x["image_id"] == im_id)
            p_vmax = max(float(np.percentile(pmap, 99.7)), 1e-6)
            axm.imshow(pmap, cmap="jet", vmin=0, vmax=p_vmax)
            axm.set_title(
                f"{r['exp_id']}: {r['slug']}\nPred={prow['pred_count']:.1f} (Err {prow['signed_error']:+.1f})",
                fontsize=9
            )
            axm.axis("off")

    fig_grid.tight_layout()
    fig_grid.savefig(vis_dir / "04_qualitative_comparison_grid.png")
    plt.close(fig_grid)


def write_summary_tables_and_files(all_results, metadata_cache, env_info, out_root: Path):
    tables_dir = out_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    completed = [r for r in all_results if r["status"] == "completed"]
    baseline_run = next((r for r in completed if r["exp_id"] == "A"), None)

    # Compute statistical comparisons vs Baseline A
    for r in completed:
        if baseline_run and r["exp_id"] != "A":
            r["vs_baseline_stats"] = paired_significance_vs_baseline(baseline_run["_rows"], r["_rows"])
        else:
            r["vs_baseline_stats"] = None

    # 1. metrics_summary.csv & metrics_summary.json
    summary_rows = []
    for r in all_results:
        if r["status"] != "completed":
            summary_rows.append({
                "exp_id": r["exp_id"],
                "slug": r["slug"],
                "status": r["status"],
                "backbone": r["backbone_desc"],
                "decoder": r["decoder_desc"],
                "training": r["training_desc"],
                "role": r["role"],
                "val_MAE": None, "val_RMSE": None,
                "test_MAE": None, "test_RMSE": None, "test_NAE": None, "test_MAPE_pct": None, "test_bias": None,
                "test_no_cross_dup_MAE": None, "test_no_cross_dup_RMSE": None,
                "pure_gpu_ms": None, "pure_gpu_FPS": None,
                "disk_kernel_ms": None, "disk_kernel_FPS": None,
                "e2e_ms": None, "e2e_FPS": None,
                "decoder_active_params": None, "decoder_total_params": None,
                "pipeline_active_params": None, "decoder_GFLOPs": None, "total_GFLOPs": None,
                "delta_MAE_vs_A": None, "p_value_vs_A": None,
            })
            continue
        ov = r["test_overall"]
        ncd = r["test_excluding_cross_split_duplicates"]
        val_v = r.get("val_verification") or {}
        tm_pure = r["timing"]["pure_model_cached_kernels"]
        tm_disk = r["timing"]["model_with_disk_kernels"]
        tm_e2e = r["timing"]["end_to_end_from_jpeg"]
        cx = r["complexity"]
        vs_a = r.get("vs_baseline_stats") or {}
        summary_rows.append({
            "exp_id": r["exp_id"],
            "slug": r["slug"],
            "status": "completed",
            "backbone": r["backbone_desc"],
            "decoder": r["decoder_desc"],
            "training": r["training_desc"],
            "role": r["role"],
            "val_MAE": round(val_v["MAE"], 4) if val_v.get("MAE") is not None else None,
            "val_RMSE": round(val_v["RMSE"], 4) if val_v.get("RMSE") is not None else None,
            "test_MAE": round(ov["MAE"], 4),
            "test_RMSE": round(ov["RMSE"], 4),
            "test_NAE": round(ov["NAE"], 4),
            "test_MAPE_pct": round(ov["MAPE_percent"], 2),
            "test_bias": round(ov["bias"], 4),
            "test_no_cross_dup_MAE": round(ncd["MAE"], 4),
            "test_no_cross_dup_RMSE": round(ncd["RMSE"], 4),
            "pure_gpu_ms": round(tm_pure["ms_per_image_mean"], 3),
            "pure_gpu_FPS": round(tm_pure["fps"], 2),
            "disk_kernel_ms": round(tm_disk["ms_per_image_mean"], 3),
            "disk_kernel_FPS": round(tm_disk["fps"], 2),
            "e2e_ms": round(tm_e2e["ms_per_image_mean"], 3),
            "e2e_FPS": round(tm_e2e["fps"], 2),
            "decoder_active_params": cx["decoder_active_params"],
            "decoder_total_params": cx["decoder_total_params"],
            "pipeline_active_params": cx["pipeline_active_params"],
            "decoder_GFLOPs": round(cx["decoder_gflops"], 3) if cx["decoder_gflops"] is not None else None,
            "total_GFLOPs": round(cx["total_gflops"], 3) if cx["total_gflops"] is not None else None,
            "delta_MAE_vs_A": round(vs_a["delta_MAE"], 4) if vs_a.get("delta_MAE") is not None else 0.0,
            "p_value_vs_A": round(vs_a["permutation_p_value_MAE"], 4) if vs_a.get("permutation_p_value_MAE") is not None else None,
        })

    pd.DataFrame(summary_rows).to_csv(out_root / "metrics_summary.csv", index=False)

    full_json = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": env_info,
        "dataset": {
            "split_counts": metadata_cache.get("split_counts"),
            "annotation_sha256": metadata_cache.get("anno_sha256"),
            "split_sha256": metadata_cache.get("split_sha256"),
        },
        "experiments": [{k: v for k, v in r.items() if not k.startswith("_")} for r in all_results],
    }
    with open(out_root / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_json, f, indent=2, ensure_ascii=False)

    # 2. tables/comparison.md (Experiments A, B, C)
    comp_lines = [
        "# Comparative Evaluation Results (Test Split, N = 123)",
        "",
        "| Exp | Backbone | Decoder | Val MAE | Test MAE | Test RMSE | Bias | Pure GPU Time (s/img) | Pure GPU FPS | E2E Time (s/img) | E2E FPS | Decoder Active Params (Total) | Decoder GFLOPs |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in [x for x in all_results if x.get("in_comparison")]:
        if r["status"] != "completed":
            comp_lines.append(
                f"| {r['exp_id']} | {r['backbone_desc']} | {r['decoder_desc']} | *(pending ckpt)* | *(pending ckpt)* | — | — | — | — | — | — | — | — |"
            )
            continue
        ov = r["test_overall"]
        vv = r.get("val_verification") or {}
        tp = r["timing"]["pure_model_cached_kernels"]
        te = r["timing"]["end_to_end_from_jpeg"]
        cx = r["complexity"]
        gf = f"{cx['decoder_gflops']:.2f}" if cx["decoder_gflops"] is not None else "—"
        p_str = f"{cx['decoder_active_params']:,}" if cx["decoder_active_params"] == cx["decoder_total_params"] else f"{cx['decoder_active_params']:,} ({cx['decoder_total_params']:,})"
        comp_lines.append(
            f"| **{r['exp_id']}** | {r['backbone_desc']} | {r['decoder_desc']} | {vv.get('MAE', 0):.2f} | "
            f"**{ov['MAE']:.2f}** | **{ov['RMSE']:.2f}** | {ov['bias']:+.2f} | "
            f"{tp['sec_per_image_mean']:.4f} | {tp['fps']:.2f} | {te['sec_per_image_mean']:.4f} | {te['fps']:.2f} | "
            f"{p_str} | {gf} |"
        )
    (tables_dir / "comparison.md").write_text("\n".join(comp_lines) + "\n", encoding="utf-8")

    # 3. tables/ablation.md (Decoder Architecture Ablation: Original vs Multi-scale vs Residual vs Residual+Multi-scale)
    abl_lines = [
        "# Decoder Architecture Ablation Study (Frozen ResNet50-FPN Backbone, Test Split N = 123)",
        "",
        "| Exp | Variant | Multi-scale (3×3/5×5/7×7) | Residual Blocks (×4) | Skip (1×1) | Init | Best Val MAE (Epoch) | Test MAE | Test RMSE | Pure GPU FPS | Active Decoder Params (Total Module) | Decoder GFLOPs | ΔMAE vs. A (95% CI) |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    best_epochs = {"A": "Pretrained", "C": "Ep 19", "D1": "Ep 9", "D2": "Ep 9"}
    init_types = {"A": "Joint Pretrained", "C": "Random (Scratch)", "D1": "Random (Scratch)", "D2": "Random (Scratch)"}
    for r in [x for x in all_results if x.get("in_ablation") and x["status"] == "completed"]:
        flags = r["enhancement_flags"]
        ov = r["test_overall"]
        vv = r.get("val_verification") or {}
        tp = r["timing"]["pure_model_cached_kernels"]
        cx = r["complexity"]
        gf = f"{cx['decoder_gflops']:.2f}" if cx["decoder_gflops"] is not None else "—"
        p_str = f"{cx['decoder_active_params']:,}" if cx["decoder_active_params"] == cx["decoder_total_params"] else f"{cx['decoder_active_params']:,} ({cx['decoder_total_params']:,})"
        vs_a = r.get("vs_baseline_stats")
        if vs_a:
            d_str = f"{vs_a['delta_MAE']:+.2f} [{vs_a['delta_MAE_ci95'][0]:+.2f}, {vs_a['delta_MAE_ci95'][1]:+.2f}]"
        else:
            d_str = "0.00 (Ref)"
        ms_tick = "✓" if flags.get("use_multiscale") else "—"
        rs_tick = "✓" if flags.get("use_residual") else "—"
        sk_tick = "✓" if flags.get("use_skip") else "—"
        abl_lines.append(
            f"| **{r['exp_id']}** | {r['display_name']} | {ms_tick} | {rs_tick} | {sk_tick} | {init_types.get(r['exp_id'], 'Scratch')} | "
            f"{vv.get('MAE', 0):.2f} ({best_epochs.get(r['exp_id'], '')}) | **{ov['MAE']:.2f}** | **{ov['RMSE']:.2f}** | "
            f"{tp['fps']:.2f} | {p_str} | {gf} | {d_str} |"
        )
    (tables_dir / "ablation.md").write_text("\n".join(abl_lines) + "\n", encoding="utf-8")

    # 4. tables/subgroup_analysis.md
    sg_lines = [
        "# Condition-Based & Subgroup Evaluation on Test Split (N = 123)",
        "",
        "## 1. Duplicate & Data-Quality Sensitivity",
        "",
        "| Subset | N | " + " | ".join(f"{r['exp_id']} ({r['slug']}) MAE / RMSE" for r in completed) + " |",
        "| :--- | ---: | " + " | ".join("---:" for _ in completed) + " |",
        "| Full Test Split | 123 | " + " | ".join(f"{r['test_overall']['MAE']:.2f} / {r['test_overall']['RMSE']:.2f}" for r in completed) + " |",
        "| Excl. Cross-Split Duplicates (`540.jpg`, `541.jpg`) | 121 | " + " | ".join(f"{r['test_excluding_cross_split_duplicates']['MAE']:.2f} / {r['test_excluding_cross_split_duplicates']['RMSE']:.2f}" for r in completed) + " |",
        "| Excl. All Duplicates & Flagged `582.jpg` | 118 | " + " | ".join(f"{r['test_strict_dedup_and_clean']['MAE']:.2f} / {r['test_strict_dedup_and_clean']['RMSE']:.2f}" for r in completed) + " |",
        "",
    ]

    for title, sg_key, groups in [
        ("## 2. By EDA Count Group (`eda/count_labels.json`)", "count_group_eda", ["<100", "100-120", ">120"]),
        ("## 3. By Paper Density Level (DFCCNet Fig. 9)", "paper_density_level", ["Level 1 (<100)", "Level 2 (100-200)", "Level 3 (>200)"]),
        ("## 4. By Illumination / Brightness Group (`eda/brightness_labels.json`)", "brightness_group_eda", ["Low", "Medium", "High"]),
        ("## 5. By Spatial Crowding Proxy (Mean 3-NN Point Distance, Train Tertiles)", "crowding_proxy_3nn", ["Low Crowding (Loose NN)", "Medium Crowding", "High Crowding (Tight NN)"]),
    ]:
        sg_lines.append(title)
        sg_lines.append("")
        sg_lines.append("| Group | N | " + " | ".join(f"{r['exp_id']} MAE / RMSE (Bias)" for r in completed) + " |")
        sg_lines.append("| :--- | ---: | " + " | ".join("---:" for _ in completed) + " |")
        for g in groups:
            n_g = completed[0]["subgroups"][sg_key][g]["n_images"]
            cells = []
            for r in completed:
                m = r["subgroups"][sg_key][g]
                cells.append(f"{m['MAE']:.2f} / {m['RMSE']:.2f} ({m['bias']:+.1f})")
            sg_lines.append(f"| {g} | {n_g} | " + " | ".join(cells) + " |")
        sg_lines.append("")

    sg_lines.append("## 6. Overcount vs. Undercount Breakdown (Test Split, N = 123)")
    sg_lines.append("")
    sg_lines.append("| Exp | Model | Overcounted Imgs (Mean +Err) | Undercounted Imgs (Mean −Err) | Net Bias | Worst Overcount | Worst Undercount |")
    sg_lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for r in completed:
        ov = r["test_overall"]
        wo = r["extremes"]["worst_5_overcount"][0]
        wu = r["extremes"]["worst_5_undercount"][0]
        sg_lines.append(
            f"| **{r['exp_id']}** | {r['display_name']} | {ov['n_overcount']} (+{ov['mean_overcount']:.2f}) | "
            f"{ov['n_undercount']} ({ov['mean_undercount']:.2f}) | {ov['bias']:+.2f} | "
            f"`{wo['image_id']}` (GT {wo['gt_count']}, Pred {wo['pred_count']:.1f}, {wo['signed_error']:+.1f}) | "
            f"`{wu['image_id']}` (GT {wu['gt_count']}, Pred {wu['pred_count']:.1f}, {wu['signed_error']:+.1f}) |"
        )
    (tables_dir / "subgroup_analysis.md").write_text("\n".join(sg_lines) + "\n", encoding="utf-8")


# ============================================================================
# Entrypoint
# ============================================================================

def main():
    top_cfg = load_config("evaluation")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(top_cfg.gpu)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for unified DFCCNet evaluation.")

    suite_list = getattr(top_cfg, "suite_configs", None)
    if suite_list:
        config_paths = list(suite_list)
    else:
        config_paths = [top_cfg._config_path]

    env_info = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "git": git_info(),
    }
    print(f"[ENV] GPU: {env_info['gpu_name']} ({env_info['gpu_total_vram_mb']} MB) | PyTorch {env_info['torch_version']}")

    shared_backbone_cache = {}
    metadata_cache = {}
    all_results = []

    for cpath in config_paths:
        res = evaluate_single_experiment(cpath, shared_backbone_cache, metadata_cache)
        all_results.append(res)

    out_root = Path(top_cfg.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    completed = [r for r in all_results if r["status"] == "completed"]
    write_summary_tables_and_files(all_results, metadata_cache, env_info, out_root)
    generate_plots_and_visualizations(completed, out_root, vis_sigma=float(getattr(top_cfg, "vis_sigma", 4.0)))

    print(f"\n{'=' * 76}")
    print(f"EVALUATION SUITE COMPLETE -> {out_root.resolve()}")
    print(f"  - Summary CSV/JSON: {out_root / 'metrics_summary.csv'}")
    print(f"  - Per-image CSVs:   {out_root / 'per_image_results'}")
    print(f"  - Markdown Tables:  {out_root / 'tables'}")
    print(f"  - Visualizations:   {out_root / 'visualizations'}")
    print(f"{'=' * 76}")


if __name__ == "__main__":
    main()
