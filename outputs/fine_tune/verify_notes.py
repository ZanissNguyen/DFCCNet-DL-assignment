# -*- coding: utf-8 -*-
"""Recompute every headline number of experiment_notes.md from the raw artefacts and check that the text contains it.
Run from the repo root:  python outputs/fine_tune/verify_notes.py   (no GPU needed; reads CSV/JSON/stats only)"""
import csv
import json
import numpy as np

E = "outputs/fine_tune/evaluation/"
notes = open("outputs/fine_tune/experiment_notes.md", encoding="utf-8").read()
rd = lambda p: {r["image_id"]: r for r in csv.DictReader(open(p))}
A, B, C = rd(E + "per_image_errors.csv"), rd(E + "per_image_errors_finetuned.csv"), rd(E + "per_image_errors_diag_sigma4_last.csv")
ids = list(A)
col = lambda D, k: np.array([float(D[i][k]) for i in ids])
gt, pa, pb, pc = col(A, "gt_count"), col(A, "pred_count"), col(B, "pred_count"), col(C, "pred_count")
mA, mB, mC = (json.load(open(E + f))["all_images"] for f in ("metrics_baseline.json", "metrics_finetuned.json", "metrics_diag_sigma4_last.json"))
tA, tB, tC = (json.load(open(E + f))["timing"] for f in ("metrics_baseline.json", "metrics_finetuned.json", "metrics_diag_sigma4_last.json"))
cmp_ = json.load(open(E + "compare_baseline_pretrained_vs_fine_tuned_val.json"))
cmp4 = json.load(open(E + "compare_baseline_pretrained_vs_sigma4_last_epoch6_val.json"))
conv = json.load(open(E + "plots/convergence.json"))
lv = json.load(open(E + "paper_density_levels_val.json"))
rows = list(csv.DictReader(open("outputs/fine_tune/stats.txt")))
rows4 = list(csv.DictReader(open("outputs/fine_tune/runs/sigma4_fixed/stats.txt")))
ri = json.load(open("outputs/fine_tune/run_info.json"))
checks = []
def chk(desc, text):
    checks.append((desc, text, text in notes))
f2 = lambda x: "%.2f" % x
chk("baseline MAE", f2(mA["MAE"])); chk("baseline RMSE", f2(mA["RMSE"])); chk("baseline bias", "+%.2f" % mA["mean_signed_error_bias"])
chk("fine MAE", f2(mB["MAE"])); chk("fine RMSE", f2(mB["RMSE"])); chk("fine bias", "%.2f" % mB["mean_signed_error_bias"].__neg__() if False else "−%.2f" % abs(mB["mean_signed_error_bias"]))
chk("ablation last MAE", f2(mC["MAE"])); chk("ablation last RMSE", f2(mC["RMSE"])); chk("ablation bias", "−%.2f" % abs(mC["mean_signed_error_bias"]))
for nm, t in (("base", tA), ("fine", tB), ("abl", tC)):
    e = t["end_to_end_incl_jpeg_decode_resize_kernel_disk_reads"]; m = t["model_only_gpu_synchronized_kernels_read_from_disk_per_image"]
    chk(nm + " e2e", "%.1f (%.2f)" % (e["ms_per_image_mean"], e["fps_from_mean"])); chk(nm + " model-only", "%.1f (%.2f)" % (m["ms_per_image_mean"], m["fps_from_mean"]))
chk("delta MAE", "−%.2f" % abs(cmp_["delta_MAE_b_minus_a"])); lo, hi = cmp_["delta_MAE_ci95_bootstrap"]
chk("CI", "[−%.2f, +%.2f]" % (abs(lo), hi)); chk("perm p", "p = %.2f" % cmp_["delta_MAE_perm_p"])
chk("improved/worse", "%d images better, %d worse" % (cmp_["images_improved(|err| down > 0.25)"], cmp_["images_worse(|err| up > 0.25)"]))
chk("abl delta", "ΔMAE +%.2f" % cmp4["delta_MAE_b_minus_a"]); lo4, hi4 = cmp4["delta_MAE_ci95_bootstrap"]
chk("abl CI", "[−%.2f, +%.2f]" % (abs(lo4), hi4)); chk("abl p", "p = %.3f" % cmp4["delta_MAE_perm_p"])
for k, r in enumerate(rows):
    chk("val MAE ep%d" % k, "%.2f" % float(r["val_mae"]))
for t_, nm in zip(cmp_["by_density_tertile"], ("low", "mid", "high")):
    chk("tertile %s baseline MAE" % nm, "%.2f" % t_["baseline_pretrained"]["MAE"]); chk("tertile %s fine MAE" % nm, "%.2f" % t_["fine_tuned"]["MAE"])
ratio = pb / pa; chk("ratio main", "%.3f ± %.3f" % (ratio.mean(), ratio.std()))
ratio4 = pc / pa; chk("ratio ablation", "%.3f ± %.3f" % (ratio4.mean(), ratio4.std()))
sc = np.linspace(0.9, 1.05, 301); mae = [np.abs(s * pa - gt).mean() for s in sc]; i = int(np.argmin(mae))
chk("best global scale", "%.3f" % sc[i]); chk("MAE at best scale", "%.2f" % mae[i])
def pixcorr(d):
    return np.mean([np.corrcoef(np.load(E + "pred_density_baseline_pretrained_val/%s.npy" % k[:-4]).ravel(), np.load(E + d + "/%s.npy" % k[:-4]).ravel())[0, 1] for k in ids])
chk("pixel corr main", "%.4f" % pixcorr("pred_density_fine_tuned_val")); chk("pixel corr ablation", "%.3f" % pixcorr("pred_density_sigma4_last_epoch6_val"))
chk("SE of MAE", "%.2f" % (np.std(col(A, "abs_error"), ddof=1) / np.sqrt(len(ids))))
chk("train time", "%d" % round(ri["train_seconds"] / 60))
for k in (1, 2, 3):
    chk("paper level %d baseline MAE" % k, "%.2f" % lv["baseline"]["level%d" % k]["MAE"])
chk("sha ckpt", ri["best_ckpt_sha256"][:16]); chk("sha backbone", ri["init_backbone_sha256"][:16]); chk("sha decoder", ri["init_regressor_sha256"][:16])
bad = [c for c in checks if not c[2]]
for d, t, ok in checks:
    print(("OK      " if ok else "MISSING ") + "%-30s %s" % (d, t))
print("\n%d checks, %d not found in the notes" % (len(checks), len(bad)))
