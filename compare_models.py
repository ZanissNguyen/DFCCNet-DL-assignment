# -*- coding: utf-8 -*-
"""
Compare two evaluated models (A = baseline, B = fine-tuned) on the SAME split and protocol.

    python compare_models.py --config configs/finetuned_eval.yaml

Inputs : per_image_errors CSVs, metrics JSONs (from eval_baseline.py), saved predicted density maps.
Outputs (under output_dir): metrics.json (side by side), compare_<A>_vs_<B>_<split>.json,
        plots/compare_*.png, visualizations/compare_*.png
Statistics: paired sign-flip permutation test and bootstrap CI on the per-image change in |error|
(n is small, so these are indicative, not conclusive).
"""
import os
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import load_config

cfg = load_config("compare_models")
out = cfg.output_dir
os.makedirs(os.path.join(out, "plots"), exist_ok=True)
os.makedirs(os.path.join(out, "visualizations"), exist_ok=True)
rng = np.random.default_rng(0)


def read(p):
    rows = list(csv.DictReader(open(p)))
    return {r["image_id"]: {k: float(v) for k, v in r.items() if k != "image_id"} for r in rows}


A, B = read(cfg.csv_a), read(cfg.csv_b)
ids = sorted(set(A) & set(B), key=lambda s: int(s.split(".")[0]))
assert len(ids) == len(A) == len(B), "models must be evaluated on the same images"
gt = np.array([A[i]["gt_count"] for i in ids]); pa = np.array([A[i]["pred_count"] for i in ids]); pb = np.array([B[i]["pred_count"] for i in ids])
ea, eb = pa - gt, pb - gt; aa, ab = np.abs(ea), np.abs(eb); d = ab - aa            # d<0: B better on that image
mA, mB = json.load(open(cfg.metrics_a)), json.load(open(cfg.metrics_b))


def stats(e, g=None):
    g = gt if g is None else g
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()),
            "MAPE_pct": float(100 * (np.abs(e) / g).mean())}


def perm_p(x, n=20000):
    obs = abs(x.mean()); s = rng.choice([-1, 1], size=(n, x.size))
    return float(((np.abs((s * x).mean(1)) >= obs).mean()))


def boot_ci(x, n=10000):
    m = np.array([rng.choice(x, x.size).mean() for _ in range(n)]); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


tol = float(cfg.unchanged_tol)
res = {
    "split": cfg.split, "n_images": len(ids),
    cfg.name_a: stats(ea), cfg.name_b: stats(eb),
    "delta_MAE_b_minus_a": float(d.mean()), "delta_MAE_ci95_bootstrap": boot_ci(d), "delta_MAE_perm_p": perm_p(d),
    "delta_RMSE_b_minus_a": stats(eb)["RMSE"] - stats(ea)["RMSE"],
    "images_improved(|err| down > %.2f)" % tol: int((d < -tol).sum()), "images_worse(|err| up > %.2f)" % tol: int((d > tol).sum()),
    "images_unchanged": int((np.abs(d) <= tol).sum()),
    "over_counting_images": {cfg.name_a: int((ea > 0).sum()), cfg.name_b: int((eb > 0).sum())},
    "under_counting_images": {cfg.name_a: int((ea < 0).sum()), cfg.name_b: int((eb < 0).sum())},
    "mean_pred_count_change": float((pb - pa).mean()), "max_abs_pred_count_change": float(np.abs(pb - pa).max()),
    "largest_improvements": [(ids[i], round(float(d[i]), 2)) for i in np.argsort(d)[:5]],
    "largest_degradations": [(ids[i], round(float(d[i]), 2)) for i in np.argsort(-d)[:5]],
}
edges = np.quantile(gt, [0, 1 / 3, 2 / 3, 1]); res["by_density_tertile"] = []
for t, name in enumerate(("low", "mid", "high")):
    m = (gt >= edges[t]) & ((gt <= edges[t + 1]) if t == 2 else (gt < edges[t + 1]))
    res["by_density_tertile"].append({"tertile": name, "n": int(m.sum()), cfg.name_a: stats(ea[m], gt[m]), cfg.name_b: stats(eb[m], gt[m])})

# timing side by side (from each model's own metrics file)
def tm(m):
    t = m["timing"]; return {k: {"ms_per_image": round(t[k]["ms_per_image_mean"], 2), "fps": round(t[k]["fps_from_mean"], 2)}
                             for k in t if isinstance(t[k], dict) and "ms_per_image_mean" in t[k]}
combined = {
    "split": cfg.split, "n_images": len(ids), "note": cfg.note,
    cfg.name_a: {"MAE": mA["all_images"]["MAE"], "RMSE": mA["all_images"]["RMSE"], "bias": mA["all_images"]["mean_signed_error_bias"],
                 "MAPE_pct": mA["all_images"]["MAPE_percent"], "timing": tm(mA),
                 "excluding_cross_split_duplicates": {k: mA["excluding_images_duplicated_in_another_split"][k] for k in ("n_images", "MAE", "RMSE")},
                 "checkpoint_sha256": mA["provenance"]["regressor_sha256"], "backbone_sha256": mA["provenance"]["backbone_sha256"]},
    cfg.name_b: {"MAE": mB["all_images"]["MAE"], "RMSE": mB["all_images"]["RMSE"], "bias": mB["all_images"]["mean_signed_error_bias"],
                 "MAPE_pct": mB["all_images"]["MAPE_percent"], "timing": tm(mB),
                 "excluding_cross_split_duplicates": {k: mB["excluding_images_duplicated_in_another_split"][k] for k in ("n_images", "MAE", "RMSE")},
                 "checkpoint_sha256": mB["provenance"]["regressor_sha256"], "backbone_sha256": mB["provenance"]["backbone_sha256"]},
    "comparison": res,
    "environment": mB["environment"],
}
json.dump(combined, open(os.path.join(out, cfg.metrics_out), "w"), indent=2)
json.dump(res, open(os.path.join(out, "compare_{}_vs_{}_{}.json".format(cfg.name_a, cfg.name_b, cfg.split)), "w"), indent=2)

# ---- plots
fig, ax = plt.subplots(1, 4, figsize=(24, 5.2))
lim = [0, max(gt.max(), pa.max(), pb.max()) * 1.05]
ax[0].scatter(gt, pa, s=16, alpha=.7, label=cfg.name_a); ax[0].scatter(gt, pb, s=16, alpha=.7, label=cfg.name_b)
ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xlabel("GT count"); ax[0].set_ylabel("pred count"); ax[0].legend(); ax[0].set_title("Pred vs GT")
mx = max(aa.max(), ab.max()) * 1.05
ax[1].scatter(aa, ab, s=18, c=np.where(d < 0, "#4c78a8", "#e45756")); ax[1].plot([0, mx], [0, mx], "k--", lw=1)
ax[1].set_xlabel("|error| " + cfg.name_a); ax[1].set_ylabel("|error| " + cfg.name_b); ax[1].set_title("Per-image |error| (below line = {} better)".format(cfg.name_b))
ax[2].hist(d, bins=21, color="#72b7b2"); ax[2].axvline(0, color="k", lw=1); ax[2].axvline(d.mean(), color="r", ls="--", label="mean {:+.3f}".format(d.mean()))
ax[2].set_xlabel("change in |error| (B-A)"); ax[2].set_title("CI95 mean change [{:.3f}, {:.3f}]".format(*res["delta_MAE_ci95_bootstrap"])); ax[2].legend()
x = np.arange(3); w = .2
for j, (nm, key) in enumerate(((cfg.name_a, "MAE"), (cfg.name_b, "MAE"))):
    ax[3].bar(x + (j - .5) * w * 2, [t[nm][key] for t in res["by_density_tertile"]], w * 2, label=nm + " MAE")
ax[3].set_xticks(x); ax[3].set_xticklabels([t["tertile"] for t in res["by_density_tertile"]]); ax[3].legend(); ax[3].set_title("MAE by density tertile")
fig.tight_layout(); fig.savefig(os.path.join(out, "plots", "compare_{}_vs_{}_{}.png".format(cfg.name_a, cfg.name_b, cfg.split)), dpi=100); plt.close(fig)

# ---- side-by-side visualisations: image | GT (display) | A pred | B pred | counts
import cv2
sel = [ids[i] for i in np.argsort(d)[:cfg.n_vis_each]] + [ids[i] for i in np.argsort(-d)[:cfg.n_vis_each]]
sel += [ids[i] for i in np.argsort(np.abs(d))[:cfg.n_vis_each] if ids[i] not in sel]
ann = json.load(open(cfg.data_path + cfg.anno_file))
for im_id in sel:
    i = ids.index(im_id); n = im_id.split(".")[0]
    da = np.load(os.path.join(cfg.density_dir_a, n + ".npy")); db = np.load(os.path.join(cfg.density_dir_b, n + ".npy"))
    H, W = da.shape; g = np.zeros((H, W), np.float32)
    for x_, y_ in ann[im_id]["points"]:
        g[min(H - 1, max(0, int(round(y_ * H / 720)))), min(W - 1, max(0, int(round(x_ * W / 1280))))] += 1
    g = cv2.GaussianBlur(g, (0, 0), cfg.vis_sigma)
    img = np.asarray(Image.open("{}/{}".format(cfg.data_path + cfg.images_dir, im_id)).convert("RGB").resize((W, H)))
    vmax = max(g.max(), da.max(), db.max())
    fig, ax = plt.subplots(1, 5, figsize=(27, 4.4), gridspec_kw={"width_ratios": [1, 1, 1, 1, .5]})
    ax[0].imshow(img); ax[0].set_title(im_id)
    ax[1].imshow(g, cmap="jet", vmin=0, vmax=vmax); ax[1].set_title("GT density (display only) sum={:.0f}".format(gt[i]))
    ax[2].imshow(da, cmap="jet", vmin=0, vmax=vmax); ax[2].set_title("{} sum={:.1f} (err {:+.1f})".format(cfg.name_a, pa[i], ea[i]))
    ax[3].imshow(db, cmap="jet", vmin=0, vmax=vmax); ax[3].set_title("{} sum={:.1f} (err {:+.1f})".format(cfg.name_b, pb[i], eb[i]))
    ax[4].bar(["GT", "A", "B"], [gt[i], pa[i], pb[i]], color=["#4c78a8", "#e45756", "#54a24b"]); ax[4].set_title("d|err|={:+.2f}".format(d[i]))
    for a in ax[:4]: a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(out, "visualizations", "compare_{}_{}_{}.png".format(cfg.name_a, cfg.name_b, n)), dpi=75); plt.close(fig)

print(json.dumps({k: res[k] for k in res if k not in ("by_density_tertile",)}, indent=1))
print("MAE {}: {:.3f} -> {}: {:.3f} | RMSE {:.3f} -> {:.3f}".format(cfg.name_a, res[cfg.name_a]["MAE"], cfg.name_b, res[cfg.name_b]["MAE"],
                                                                 res[cfg.name_a]["RMSE"], res[cfg.name_b]["RMSE"]))
