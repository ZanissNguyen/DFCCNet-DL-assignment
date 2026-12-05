# -*- coding: utf-8 -*-
"""
Error analysis of one evaluated model (reads per_image_errors.csv + saved predicted density maps).

    python analyze_errors.py --config configs/baseline_eval.yaml

Config section `error_analysis` (see configs/baseline_eval.yaml). Produces, under <output_dir>:
    error_analysis_<model>_<split>.json   all numbers
    plots/error_overview_<model>_<split>.png
    plots/error_vs_factors_<model>_<split>.png
    plots/failure_gallery_<model>_<split>.png

Image/label-derived factors (no model needed): GT count, median nearest-neighbour spacing between
annotated chickens, brightness, contrast, Laplacian variance (sharpness/clutter).
Density-map factors (need saved predictions): block (localisation) error, mass concentration vs GT.
The GT density used here is the DISPLAY-ONLY Gaussian rendering of the points.
"""
import os
import csv
import json

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import load_config

cfg = load_config("error_analysis")
data_path = cfg.data_path
im_dir = data_path + cfg.images_dir
with open(data_path + cfg.anno_file) as f:
    ann = json.load(f)

tag = "{}_{}".format(cfg.model_name, cfg.split)
out = cfg.output_dir
plot_dir = os.path.join(out, "plots")
os.makedirs(plot_dir, exist_ok=True)

rows = list(csv.DictReader(open(cfg.csv)))
for r in rows:
    for k in ("gt_count", "pred_count", "error", "abs_error", "rel_error"):
        r[k] = float(r[k])
ids = [r["image_id"] for r in rows]
gt = np.array([r["gt_count"] for r in rows]); pr = np.array([r["pred_count"] for r in rows])
err = pr - gt; ae = np.abs(err); re_ = ae / gt

# ---------------------------------------------------------------- 1. which images
def top(order, k):
    return [{"image_id": ids[i], "gt": int(gt[i]), "pred": round(float(pr[i]), 1), "error": round(float(err[i]), 1),
             "abs_error": round(float(ae[i]), 1), "rel_error_pct": round(float(100 * re_[i]), 1)} for i in order[:k]]

res = {"model": cfg.model_name, "split": cfg.split, "n": len(rows),
       "top_abs_error": top(np.argsort(-ae), cfg.topk), "top_rel_error": top(np.argsort(-re_), cfg.topk)}

# ---------------------------------------------------------------- 2. over / under counting
def group(mask):
    if not mask.any():
        return {"n": 0}
    return {"n": int(mask.sum()), "mean_error": float(err[mask].mean()), "mean_abs_error": float(ae[mask].mean()),
            "mean_rel_error_pct": float(100 * re_[mask].mean()), "max_abs_error": float(ae[mask].max())}


res["over_counting(pred>gt)"] = group(err > 0)
res["under_counting(pred<gt)"] = group(err < 0)
res["bias_mean_signed_error"] = float(err.mean())
res["sum_of_abs_error_share_over_pct"] = float(100 * ae[err > 0].sum() / ae.sum())

# error vs density: tertiles of GT count
edges = np.quantile(gt, [0, 1 / 3, 2 / 3, 1])
terc = []
for i, name in enumerate(("low", "mid", "high")):
    m = (gt >= edges[i]) & ((gt <= edges[i + 1]) if i == 2 else (gt < edges[i + 1]))
    terc.append({"tertile": name, "gt_range": [int(edges[i]), int(edges[i + 1])], "n": int(m.sum()),
                 "MAE": float(ae[m].mean()), "RMSE": float(np.sqrt((err[m] ** 2).mean())),
                 "MAPE_pct": float(100 * re_[m].mean()), "bias": float(err[m].mean())})
res["by_density_tertile"] = terc
slope, icpt = np.polyfit(gt, pr, 1)
res["linear_fit_pred_vs_gt"] = {"slope": float(slope), "intercept": float(icpt),
                                "note": "slope<1 => under-counting grows with density; >1 => over-counting grows"}

# ---------------------------------------------------------------- 3. factors
def luminance_stats(im_id):
    img = Image.open("{}/{}".format(im_dir, im_id)).convert("L").resize((600, 336), Image.BILINEAR)
    a = np.asarray(img, np.float32)
    return a.mean(), a.std(), cv2.Laplacian(a, cv2.CV_32F).var()


def nn_spacing(pts):
    p = np.asarray(pts, float)
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1)))


def block_sum(a, b=24):
    H, W = a.shape; H2, W2 = H // b * b, W // b * b
    return a[:H2, :W2].reshape(H2 // b, b, W2 // b, b).sum((1, 3))


def render_gt(dots, H, W, sigma):
    dm = np.zeros((H, W), np.float32)
    for x, y in dots:
        dm[min(H - 1, max(0, int(round(y * H / 720)))), min(W - 1, max(0, int(round(x * W / 1280))))] += 1
    return cv2.GaussianBlur(dm, (0, 0), sigma)


def top_share(d, frac=0.02):
    v = np.sort(d.ravel())[::-1]; k = max(1, int(frac * v.size))
    return float(v[:k].sum() / max(v.sum(), 1e-9))


F = {k: [] for k in ("brightness", "contrast", "laplacian_var", "nn_spacing_px", "block_loc_error_pct",
                     "conc_ratio_pred_over_gt", "neg_mass_pct")}
reg = np.zeros(3); reg_gt = np.zeros(3)
dens_cache, gtd_cache, diff_cache = {}, {}, {}
for i, im_id in enumerate(ids):
    m, s, lv = luminance_stats(im_id)
    F["brightness"].append(m); F["contrast"].append(s); F["laplacian_var"].append(lv)
    F["nn_spacing_px"].append(nn_spacing(ann[im_id]["points"]))
    d = np.load(os.path.join(cfg.density_dir, im_id.split(".")[0] + ".npy")).astype(np.float32)
    g = render_gt(ann[im_id]["points"], d.shape[0], d.shape[1], cfg.vis_sigma)
    bp, bg = block_sum(d), block_sum(g)
    F["block_loc_error_pct"].append(100 * np.abs(bp - bg).sum() / bg.sum())
    F["conc_ratio_pred_over_gt"].append(top_share(d) / top_share(g))
    F["neg_mass_pct"].append(0.0)
    thirds = np.array_split(np.arange(bp.shape[0]), 3)
    for t, rr in enumerate(thirds):
        reg[t] += (bp[rr].sum() - bg[rr].sum()); reg_gt[t] += bg[rr].sum()
    dens_cache[im_id], gtd_cache[im_id], diff_cache[im_id] = d, g, bp - bg
for k in F:
    F[k] = np.array(F[k])
F.pop("neg_mass_pct")
res["signed_error_by_vertical_third(top=far,bottom=near)"] = {
    n: {"sum_signed_error": float(reg[i]), "gt_share_pct": float(100 * reg_gt[i] / reg_gt.sum()),
        "relative_bias_pct": float(100 * reg[i] / reg_gt[i])} for i, n in enumerate(("top", "middle", "bottom"))}

rng = np.random.default_rng(0)


def spearman(x, y, n_perm=5000):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    r = np.corrcoef(rx, ry)[0, 1]
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    return float(r), float((np.abs(perm) >= abs(r)).mean())


factors = {"gt_count": gt, **F}
corr = {}
for fname, x in factors.items():
    corr[fname] = {}
    for tname, y in (("abs_error", ae), ("rel_error", re_), ("signed_error", err)):
        r, p = spearman(x, y)
        corr[fname][tname] = {"spearman": round(r, 3), "perm_p": round(p, 4)}
res["spearman_with_error(n={}, low power)".format(len(rows))] = corr


def partial_spearman(x, y, z, n_perm=5000):
    """Spearman(x, y) after regressing the RANK of z (GT count) out of both ranks."""
    rk = lambda a: np.argsort(np.argsort(a)).astype(float)
    rx, ry, rz = rk(x), rk(y), rk(z)
    res_ = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    ex, ey = res_(rx), res_(ry)
    r = np.corrcoef(ex, ey)[0, 1]
    perm = np.array([np.corrcoef(ex, rng.permutation(ey))[0, 1] for _ in range(n_perm)])
    return float(r), float((np.abs(perm) >= abs(r)).mean())


res["partial_spearman_controlling_for_gt_count"] = {
    fname: {t: dict(zip(("rho", "perm_p"), np.round(partial_spearman(x, y, gt), 3)))
            for t, y in (("abs_error", ae), ("signed_error", err))}
    for fname, x in factors.items() if fname != "gt_count"}
res["spearman_between_factors_and_gt_count"] = {
    fname: round(float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(gt)))[0, 1]), 3)
    for fname, x in factors.items() if fname != "gt_count"}
res["factor_summary"] = {k: {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
                         for k, v in factors.items()}

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(2, 3, figsize=(18, 10))
over, under = err > 0, err < 0
ax[0, 0].scatter(gt[over], pr[over], c="#e45756", s=22, label="over (n={})".format(over.sum()))
ax[0, 0].scatter(gt[under], pr[under], c="#4c78a8", s=22, label="under (n={})".format(under.sum()))
lim = [0, max(gt.max(), pr.max()) * 1.05]; ax[0, 0].plot(lim, lim, "k--", lw=1)
xs = np.array(lim); ax[0, 0].plot(xs, slope * xs + icpt, color="gray", lw=1, label="fit y={:.3f}x{:+.1f}".format(slope, icpt))
ax[0, 0].set_xlabel("GT count"); ax[0, 0].set_ylabel("predicted count"); ax[0, 0].legend(); ax[0, 0].set_title("Pred vs GT ({} / {})".format(cfg.model_name, cfg.split))
bins = np.linspace(err.min() - 1, err.max() + 1, 21)
ax[0, 1].hist(err[over], bins=bins, color="#e45756", alpha=.85, label="over-counting")
ax[0, 1].hist(err[under], bins=bins, color="#4c78a8", alpha=.85, label="under-counting")
ax[0, 1].axvline(0, color="k", lw=1); ax[0, 1].axvline(err.mean(), color="gray", ls="--", label="mean {:+.2f}".format(err.mean()))
ax[0, 1].set_xlabel("pred - GT"); ax[0, 1].set_ylabel("images"); ax[0, 1].legend(); ax[0, 1].set_title("Signed error")
ax[0, 2].scatter(gt, ae, s=22, c=np.where(over, "#e45756", "#4c78a8")); ax[0, 2].set_xlabel("GT count"); ax[0, 2].set_ylabel("|error|")
ax[0, 2].set_title("Absolute error vs density (Spearman {:+.2f}, p={:.3f})".format(corr["gt_count"]["abs_error"]["spearman"], corr["gt_count"]["abs_error"]["perm_p"]))
ax[1, 0].scatter(gt, 100 * re_, s=22, c=np.where(over, "#e45756", "#4c78a8")); ax[1, 0].set_xlabel("GT count"); ax[1, 0].set_ylabel("relative error (%)")
ax[1, 0].set_title("Relative error vs density (Spearman {:+.2f}, p={:.3f})".format(corr["gt_count"]["rel_error"]["spearman"], corr["gt_count"]["rel_error"]["perm_p"]))
x = np.arange(3); w = .27
ax[1, 1].bar(x - w, [t["MAE"] for t in terc], w, label="MAE"); ax[1, 1].bar(x, [t["RMSE"] for t in terc], w, label="RMSE")
ax[1, 1].bar(x + w, [t["bias"] for t in terc], w, label="bias (signed)")
ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(["{}\nGT {}-{}\nn={}".format(t["tertile"], *t["gt_range"], t["n"]) for t in terc])
ax[1, 1].axhline(0, color="k", lw=.8); ax[1, 1].legend(); ax[1, 1].set_title("Error by density tertile")
rg = res["signed_error_by_vertical_third(top=far,bottom=near)"]
ax[1, 2].bar(["top (far)", "middle", "bottom (near)"], [rg[k]["relative_bias_pct"] for k in ("top", "middle", "bottom")], color="#72b7b2")
ax[1, 2].axhline(0, color="k", lw=.8); ax[1, 2].set_ylabel("sum(pred-GT)/sum(GT) in region (%)"); ax[1, 2].set_title("Where is the bias? (block counts)")
fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "error_overview_{}.png".format(tag)), dpi=110); plt.close(fig)

names = ["gt_count", "nn_spacing_px", "brightness", "contrast", "laplacian_var", "block_loc_error_pct", "conc_ratio_pred_over_gt"]
fig, ax = plt.subplots(2, 4, figsize=(20, 9))
for a, n in zip(ax.ravel(), names):
    a.scatter(factors[n], ae, s=20, c=np.where(over, "#e45756", "#4c78a8"))
    a.set_xlabel(n); a.set_ylabel("|error|")
    c = corr[n]["abs_error"]; a.set_title("Spearman {:+.2f} (p={:.3f})".format(c["spearman"], c["perm_p"]))
a = ax.ravel()[-1]; labels = list(corr)
a.barh(labels, [corr[k]["signed_error"]["spearman"] for k in labels], color="#f58518")
a.axvline(0, color="k", lw=.8); a.set_title("Spearman with SIGNED error"); a.set_xlim(-1, 1)
fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "error_vs_factors_{}.png".format(tag)), dpi=100); plt.close(fig)

sel = [ids[i] for i in np.argsort(-ae)[:cfg.n_gallery]]
sel += [ids[i] for i in np.argsort(-re_)[:cfg.n_gallery_rel] if ids[i] not in sel]
fig, ax = plt.subplots(len(sel), 4, figsize=(22, 3.6 * len(sel)))
for r_, im_id in enumerate(sel):
    img = np.asarray(Image.open("{}/{}".format(im_dir, im_id)).convert("RGB").resize((600, 336)))
    d, g, df = dens_cache[im_id], gtd_cache[im_id], diff_cache[im_id]; i = ids.index(im_id)
    vmax = max(d.max(), g.max())
    ax[r_, 0].imshow(img); ax[r_, 0].set_title("{}  GT {:.0f} / pred {:.1f}  (err {:+.1f}, {:.0f}%)".format(im_id, gt[i], pr[i], err[i], 100 * re_[i]))
    ax[r_, 1].imshow(g, cmap="jet", vmin=0, vmax=vmax); ax[r_, 1].set_title("GT density (display only)")
    ax[r_, 2].imshow(d, cmap="jet", vmin=0, vmax=vmax); ax[r_, 2].set_title("predicted density")
    lim_ = np.abs(df).max(); im = ax[r_, 3].imshow(df, cmap="bwr", vmin=-lim_, vmax=lim_); ax[r_, 3].set_title("24px-block count error (red = over)")
    fig.colorbar(im, ax=ax[r_, 3], fraction=.03)
    for a in ax[r_]: a.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "failure_gallery_{}.png".format(tag)), dpi=80); plt.close(fig)

res["failure_gallery_images"] = sel
with open(os.path.join(out, "error_analysis_{}.json".format(tag)), "w") as f:
    json.dump(res, f, indent=2)

print(json.dumps({k: res[k] for k in ("over_counting(pred>gt)", "under_counting(pred<gt)", "bias_mean_signed_error",
                                      "by_density_tertile", "linear_fit_pred_vs_gt",
                                      "signed_error_by_vertical_third(top=far,bottom=near)")}, indent=1))
print("TOP ABS:", res["top_abs_error"]); print("TOP REL:", res["top_rel_error"])
print("PARTIAL (controlling GT count):", json.dumps(res["partial_spearman_controlling_for_gt_count"]))
print("FACTOR vs GT count:", res["spearman_between_factors_and_gt_count"])
for fn, d in corr.items():
    print("{:26s} abs {:+.2f}(p={:.3f})  rel {:+.2f}(p={:.3f})  signed {:+.2f}(p={:.3f})".format(
        fn, *[v for t in ("abs_error", "rel_error", "signed_error") for v in (d[t]["spearman"], d[t]["perm_p"])]))
