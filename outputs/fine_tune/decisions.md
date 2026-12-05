# Decision log — decoder-only fine-tune (control branch)

Written while working through Steps 2–6. The user delegated decisions ("tự quyết định theo ý của bạn") and asked
that every decision and its reason be recorded here, then summarised at the end. Entries are in the order they were made.
Each entry: **decision → why → alternatives rejected → how to undo/override**.

## A. Environment and data staging

**D1. Separate CUDA environment in the repo's `.venv/` (gitignored), not the global Python.**
Why: global PyTorch was a CPU build and `torchvision` was missing; installing 2.7 GB of CUDA wheels into the user's
global Python would change their machine. C: was full (0.07 GB free) so the install, pip cache and temp files were
redirected to E: (`E:\HK 261\Deep Learning\_dl_tmp\`). I did **not** delete the user's own pip cache (6.5 GB) or other apps' temp
folders; only my own scratchpad downloads were deleted. Undo: delete `.venv/` and `_dl_tmp/`.

**D2. Data and checkpoints staged at the paths `configs/default.yaml` already expects (`./chicken/`, `./result/`).**
Why: the user asked to run `python test.py --config configs/default.yaml`; staging data where default.yaml points avoids YAML/code edits.
Both folders are gitignored. Checkpoints come from the Kaggle model `zaniss/dfccnet` (variation `baseline-from-article`, v1); their
SHA-256 prefixes matched the Step-1 audit (`2bce107f…`, `304bd5b4…`).

**D3. Annotation file = the current (rebuilt) `chicken_annocation.json`, not `.orig.json`.**
Why: training needs the rebuilt train boxes. Verified that val and test points are identical in both files (differences are 28
extra points in 19 *train* images only), so baseline val/test numbers are unaffected. Recorded SHA-256 in every metrics file.

**D4. Work on a new local branch `fine-tune` created from `master@dff0537`; nothing committed or pushed.**
Why: global rule 1 says work on `fine-tune`; it did not exist anywhere. Committing/pushing is outward-facing, so it is left to the user.

## B. Baseline evaluation (Step 2)

**D5. Ran the user's exact command (`test.py --config configs/default.yaml`, split `val`) and added a separate `eval_baseline.py`
instead of editing `test.py`.**
Why: `test.py` cannot write the per-image CSV, GT-density panels or warm-up-free timing. The new script imports `model.py`/`utils.py`
unchanged and runs the same preprocessing/forward pass, so its MAE/RMSE equal `test.py`'s (9.04 / 12.31 — checked). It refuses `test`
unless `allow_test: true`. Existing code was not modified for this step.

**D6. Timing protocol: batch 1, 600×336 input, 5 warm-up images excluded, three numbers reported.**
(a) end-to-end per image (decode + resize + kernels from disk + forward), (b) model-only with the original per-image kernel disk reads
(`utils.py:68-80`), (c) model-only with kernels cached in RAM. All GPU-synchronised. Why three: the original code re-reads 10 `.npy` files
for every image, which inflates "FPS" with disk I/O; reporting only one number would hide that. Hardware: RTX 4050 Laptop 6 GB, Windows, torch 2.11+cu128.

**D7. The test split was NOT touched at any point.**
Why: Step 2 forbids it until the protocol is confirmed with Quân, and that confirmation never arrived. The delegation to "decide myself" does
not cover test: using it once to choose anything would be irreversible for the study's validity. Step 6's test evaluation is therefore skipped
(see the final summary).

**D8. Duplicate images: report val on all 61 images (official) AND on 59 images (excluding `471`, `472`, which are byte-identical to test images `540`, `541`).**
Why: these two val images are in test too (found in Step 1). The official split is kept for comparability; the 59-image number shows the effect
is negligible (MAE 9.04 → 8.91). Within-split duplicates (val 445=476, 448=456) were left in and listed in `metrics.json`.

**D9. Display-only GT density for visualisations (Gaussian σ=2 px at network resolution) — never used for metrics.**
Why: the dataset has no GT density maps; metrics always use `len(points)` like `test.py`.

## C. Error analysis (Step 3)

**D10. Statistical approach: Spearman correlations with permutation p-values, partial correlations controlling for GT count, no parametric assumptions.**
Why: n=61, heavy confounding (crowding, GT count and localisation error are strongly mutually correlated: |ρ|up to 0.82), so raw correlations are
reported only together with the GT-count-controlled version. 21 tests were run, so only p<0.0024 (Bonferroni) is treated as supported. Causes are stated
only where the visualisation also supports them; otherwise "unclear".

## D. Ground-truth density maps and fine-tune design (Step 4)

**D11. GT density = fixed isotropic Gaussian, σ = 4.0 px at the original 1280×720 resolution (≈1.9 px at network resolution), re-normalised so sum = #points. Generated for train and val only.**
Why: the dataset ships no maps and the paper could not be read (MDPI 403, PMC bot-check). `probe_gt_density.py` compared candidate recipes against the
pretrained decoder's own output on 40 *train* images (val/test untouched): fixed σ≈2 px at network resolution had the lowest relative MSE (0.75) vs
adaptive-kernel (≥1.07) and box-size kernels (≥1.16). σ=4 at original resolution is the same value the teammates' fallback notebook used and sits
between the two best candidates (1.5, 2.0). Caveat (important): even the best candidate is a poor match (relative MSE 0.75) because the pretrained
decoder outputs thin curved ridges, not round blobs — so these maps are an approximation of the authors' unknown GT, and this is a known limitation of the whole experiment.
Val maps are generated only to compute a validation *loss* for the learning curves; selection is by val MAE.
Rejected: adaptive kernels (worse fit), box-based kernels (worse fit, and only train has boxes).

**D12. `config.py`: `save_config` now writes a nested, reloadable file.** The old flat file silently reloaded as the defaults (freeze off, no checkpoints, 50 epochs).
Verified with a round-trip test (no differing keys).

**D13. `train.py` extended; model, loss, data pipeline and decoder untouched.**
Added: seed + cudnn determinism; refusal of `eval_split: test` for selection; epoch-0 evaluation of the loaded checkpoint as a best-model candidate;
no ImageNet download when a backbone checkpoint is given; per-epoch SHA-256 check of backbone weights *and BatchNorm running stats* (aborts if changed);
non-finite-loss abort; early stopping; cosine scheduler option; richer `stats.txt` (epoch, losses, MAEs, LR, time); `run_info.json` with provenance and sanity data;
`empty_cache_each_step` option (default = original behaviour; off for fine-tune: saves ~100 ms/step, no numerical effect).
Defaults keep the original behaviour for other configs.

**D14. Learning rate = 1e-8 (Adam, batch 1), cosine decay to 0, 20 epochs, early-stop patience 6 on val MAE; seed 42.**
Why: the decoder is already trained on Dense-Chicken (original training: lr 1e-5, ~44 epochs), so the starting point is near an optimum.
A short probe on *val* (3 passes × 60 train images per LR, batch 1; `outputs/lr_probe/`) gave val MAE per pass —
1e-8: 8.90 / 8.81 / 8.82 · 1e-7: 9.94 / 12.19 / 13.91 · 1e-6: 10.03 / 12.71 / 10.01 · 1e-5: 10.44 / **35.04** / 8.95 (pretrained: 9.04).
Higher LRs either degrade the count steadily while val MSE falls (1e-7) or are erratic (1e-5, 1e-6), a symptom of batch-size-1 Adam moving every
weight by ≈lr per step regardless of gradient size. Only 1e-8 never got worse. Cosine instead of the original StepLR(20, 0.9) because with ≤20
epochs StepLR would never decay. 20 epochs ≈ 70 min at ~3.5 min/epoch on the RTX 4050; more was not affordable and the probe shows no sign that longer helps.
Rejected: 1e-5/1e-6 (unstable), freezing nothing (task says decoder-only), larger batch (would need changing the decoder's batching code path — out of scope).
Caveat: the LR probe used only one seed and 61 val images (SE of val MAE ≈ ±1), so the LR choice is a defensible heuristic, not a tuned optimum.

**D15. Sanity checks for Step 4 are built into `train.py` and run on every run (not just a one-off script).**
Evidence written to `run_info.json → sanity`. A negative control (backbone with `requires_grad=False` but left in `train()` mode) changes the hash,
confirming that the BN-statistics check is not vacuous; `requires_grad=False` alone does NOT protect BN running stats, hence `eval()` is re-applied every epoch.
Reload check done with a *changed* decoder (from the lr=1e-5 probe) as well as the unchanged epoch-0 one, because an unchanged checkpoint would not prove the
file round-trips through `test.py`.

**D16. Epoch 0 (the pretrained decoder) is a best-model candidate, and the train split MAE of the pretrained decoder is measured too.**
Why: otherwise a fine-tuned epoch that is *worse* than the starting point could be saved as "best" (Step-1 issue #7), and "no improvement" would be unreportable.
This is also how the generalisation-gap baseline is obtained: pretrained train MAE 16.78 / RMSE 23.76 vs val MAE 9.04 / RMSE 12.31.

## E. Full run and its evaluation (Steps 5–6)

**D17. Did not "fix" the negative result by tuning further; reported it.**
The run stopped after 6 of 20 epochs (patience 6): val MAE rose monotonically 9.04 → 11.27 while val/train MSE fell. The best-by-val checkpoint is epoch 0, i.e. the
pretrained decoder, so `fine_tune_density.pth` is tensor-identical to `result/generate_density.pth` (file bytes differ only in serialisation).
Why I stopped there: the task defines the loss and forbids changing the decoder; changing the GT recipe, loss or batching would answer a different question and each
extra run costs ~20 min. "No improvement" is an explicitly acceptable outcome. Rejected: re-running with other LRs/seeds until something beats 9.04 on val (would be selection on 61 noisy images).

**D18. Also evaluated the last epoch (6) as a clearly-labelled diagnostic, never as the "fine-tuned model".**
Why: comparing the selected checkpoint with the baseline is a tautology (identical), which would hide *what* training did. The last-epoch model (`last_decoder.pth`, saved because `save_last: true`)
shows the failure mode (global −8.5 % count shrink, density shapes unchanged: pixel correlation 0.995). Its numbers are reported as "diagnostic, not selected" everywhere.

**D19. Statistics for the baseline-vs-last comparison: paired bootstrap CI and sign-flip permutation test; reported as inconclusive (p = 0.078).**
Why: with 61 images a +2.2 MAE shift has CI95 [−0.21, +4.56]. I did not claim significance; the argument rests on direction consistency across epochs plus the very large bias shift (+2.46 → −8.19).

**D20. Mechanism statements are labelled as inference.** The "MSE rewards shrinking diffuse ridge mass" explanation is consistent with every measurement but was not isolated by an experiment (the authors' GT maps are unavailable, so the alternative could not be tested).

**D21. Housekeeping choices.**
Deleted only my own temporary downloads (scratchpad data, `E:\…\_dl_tmp`); kept `.venv/` (needed to rerun). `*.pth` and `*.npy` stay gitignored (checkpoints are shared as files; the 61 predicted density maps per model are regenerable).
Added `showimg/` (output of the official `test.py`) to `.gitignore`. Updated `MANUAL.md` (new `stats.txt` format, new keys) and `README.md` (pointer). Committed locally on `fine-tune` in logical groups; **nothing pushed**.

**D22. (User decision, after the run) Report validation on the official 61 images.** The 59-image figure (excluding the cross-split duplicates 471/472) stays only as a supplementary line in `metrics.json`; headline numbers are the 61-image ones (baseline MAE 9.04 / RMSE 12.31). Test-set handling of duplicate pairs is still open.

## F. Deviations from the step prompts (and why)

| Prompt asked | What I did | Why |
|---|---|---|
| Step 2: "prefer YAML edits over code edits" | No change to `test.py`; added new scripts + YAML | `test.py` cannot produce CSV/density panels/warm-up-free timing |
| Step 2: paper/original-repo comparison | Only search-summary numbers, flagged unverified | MDPI 403, PMC bot-check; will not guess |
| Step 2 viz: "GT density" panel | Gaussian rendering of the points, labelled display-only | dataset has no GT maps |
| Step 4: LR "much lower than original" | 1e-8 (1000× lower) | LR probe: only 1e-8 did not degrade val MAE |
| Step 4: "Don't start the full run until I confirm" / Step 6: test only if protocol confirmed | The user's later message delegated the decisions and told me to continue all steps, so I started the run; **test still untouched** | delegation covers design choices; it does not cover spending the one-shot test split |
| Step 5: best checkpoint = fine-tuned | Best = epoch 0 = pretrained weights | honest outcome of selection by val MAE |
| Step 6: "evaluate baseline and fine-tuned on test if confirmed" | Not done | protocol not confirmed with Quân |
| Step 3: link to Đ Phát's EDA stats | Not possible | no EDA stats were provided |

## G. Tổng hợp (tiếng Việt)

**Câu hỏi:** đóng băng backbone, fine-tune riêng decoder gốc trên Dense-Chicken có cải thiện so với checkpoint pretrained không?
**Kết luận: không.** Checkpoint tốt nhất theo val MAE là epoch 0 (chính decoder pretrained: MAE 9,04, RMSE 12,31 trên **val**, 61 ảnh). Huấn luyện thêm 6 epoch (LR 1e-8) làm val MAE tăng đơn điệu lên 11,27
dù loss mật độ giảm 5,7%. Bản đồ mật độ gần như giữ nguyên hình dạng (tương quan 0,995) nhưng tổng đếm bị co lại ~8,5%, độ lệch +2,46 → −8,19. Mô hình được xem là "fine-tuned" cuối cùng
= mô hình pretrained, nên đây là đối chứng (control) đúng nghĩa cho nhánh cải tiến decoder: mọi biến thể phải được so với 9,04 / 12,31 (val).

**Những quyết định chính (chi tiết ở các mục A–F):**
1. Tạo venv CUDA riêng trên ổ E: (ổ C: đã đầy), không đụng Python toàn cục và không xóa cache của bạn (D1).
2. Không chạm tập **test** ở bất kỳ bước nào, kể cả sau khi được ủy quyền tự quyết (D7) — vì chưa chốt giao thức với Quân và test chỉ dùng được một lần.
3. Viết script mới thay vì sửa `test.py`/`model.py`/`utils.py` (D5); `train.py` chỉ được mở rộng (seed, chặn chọn mô hình bằng test, đánh giá epoch 0, kiểm tra băm backbone, early stopping), mặc định giữ hành vi cũ (D13).
4. Dataset không có GT density → tự sinh Gaussian σ=4 px (1280×720), chọn σ bằng cách khớp với đầu ra của decoder pretrained **chỉ trên ảnh train** (D11). Đây là điểm yếu lớn nhất của thí nghiệm: GT này chỉ xấp xỉ GT của tác giả.
5. LR 1e-8 chọn từ thử nghiệm ngắn trên val; các LR ≥1e-7 làm đếm sai đi hoặc dao động mạnh (D14).
6. Báo cáo kết quả âm một cách trung thực, không chạy lại nhiều lần để tìm kết quả đẹp (D17); thêm bản epoch 6 làm chẩn đoán có gắn nhãn rõ (D18); không tuyên bố ý nghĩa thống kê khi p = 0,078 (D19).
7. Số liệu bài báo không kiểm chứng được (MDPI 403, PMC chặn bot) → ghi rõ "chưa xác minh".

**Cần bạn xử lý tiếp:** (a) chốt giao thức test với Quân (61 hay 59 ảnh val; xử lý ảnh trùng 471/472↔540/541, 518=532, 537=547); (b) dán phần phương pháp/kết quả của bài báo để hoàn tất so sánh; (c) hỏi tác giả/nhóm có GT density gốc không — đây là cách chắc chắn nhất để kiểm tra giả thuyết về cơ chế; (d) nếu có thống kê EDA của Đ Phát, gửi để nối với phân tích lỗi; (e) nhánh `fine-tune` mới ở máy bạn, chưa push.
