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

**D11. [Superseded for the MAIN run by D24; kept as the ABLATION recipe] GT density = fixed isotropic Gaussian, σ = 4.0 px at the original 1280×720 resolution (≈1.9 px at network resolution), re-normalised so sum = #points. Generated for train and val only.**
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
Added: seed + cuDNN deterministic flag (later shown NOT to give bit-identical runs, see D28); refusal of `eval_split: test` for selection; epoch-0 evaluation of the loaded checkpoint as a best-model candidate;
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
Caveat: the LR probe used the fixed-σ GT recipe only (it was not repeated for the paper-style GT), only one seed and 61 val images (SE of val MAE ≈ ±1), so the LR choice is a defensible heuristic, not a tuned optimum.

**D15. Sanity checks for Step 4 are built into `train.py` and run on every run (not just a one-off script).**
Evidence written to `run_info.json → sanity`. A negative control (backbone with `requires_grad=False` but left in `train()` mode) changes the hash,
confirming that the BN-statistics check is not vacuous; `requires_grad=False` alone does NOT protect BN running stats, hence `eval()` is re-applied every epoch.
Reload check done with a *changed* decoder (from the lr=1e-5 probe) as well as the unchanged epoch-0 one, because an unchanged checkpoint would not prove the
file round-trips through `test.py`.

**D16. Epoch 0 (the pretrained decoder) is a best-model candidate, and the train split MAE of the pretrained decoder is measured too.**
Why: otherwise a fine-tuned epoch that is *worse* than the starting point could be saved as "best" (Step-1 issue #7), and "no improvement" would be unreportable.
This is also how the generalisation-gap baseline is obtained: pretrained train MAE 16.78 / RMSE 23.76 vs val MAE 9.04 / RMSE 12.31.

## E. Full run and its evaluation (Steps 5–6)

**D17. [Applies to the fixed-σ ablation run; see D24 for the main run] Did not "fix" the negative result by tuning further; reported it.**
The run stopped after 6 of 20 epochs (patience 6): val MAE rose monotonically 9.04 → 11.27 while val/train MSE fell. The best-by-val checkpoint is epoch 0, i.e. the
pretrained decoder, so `fine_tune_density.pth` is tensor-identical to `result/generate_density.pth` (file bytes differ only in serialisation).
Why I stopped there: the task defines the loss and forbids changing the decoder; changing the GT recipe, loss or batching would answer a different question and each
extra run costs ~20 min. "No improvement" is an explicitly acceptable outcome. Rejected: re-running with other LRs/seeds until something beats 9.04 on val (would be selection on 61 noisy images).

**D18. [Ablation run] Also evaluated the last epoch (6) as a clearly-labelled diagnostic, never as the "fine-tuned model".**
Why: comparing the selected checkpoint with the baseline is a tautology (identical), which would hide *what* training did. The last-epoch model (`last_decoder.pth`, saved because `save_last: true`)
shows the failure mode (global −8.5 % count shrink, density shapes unchanged: pixel correlation 0.995). Its numbers are reported as "diagnostic, not selected" everywhere.

**D19. Statistics for the baseline-vs-last comparison: paired bootstrap CI and sign-flip permutation test; reported as inconclusive (p = 0.078).**
Why: with 61 images a +2.2 MAE shift has CI95 [−0.21, +4.56]. I did not claim significance; the argument rests on direction consistency across epochs plus the very large bias shift (+2.46 → −8.19).

**D20. Mechanism statements are labelled as inference.** The "MSE rewards shrinking diffuse ridge mass" explanation is consistent with every measurement but was not isolated by an experiment (the authors' GT maps are unavailable, so the alternative could not be tested).

**D21. Housekeeping choices.**
Deleted only my own temporary downloads (scratchpad data, `E:\…\_dl_tmp`); kept `.venv/` (needed to rerun). `*.pth` and `*.npy` stay gitignored (checkpoints are shared as files; the 61 predicted density maps per model are regenerable).
Added `showimg/` (output of the official `test.py`) to `.gitignore`. Updated `MANUAL.md` (new `stats.txt` format, new keys) and `README.md` (pointer). Committed locally on `fine-tune` in logical groups; **nothing pushed**.

**D22. (User decision, after the run) Report validation on the official 61 images.** The 59-image figure (excluding the cross-split duplicates 471/472) stays only as a supplementary line in `metrics.json`; headline numbers are the 61-image ones (baseline MAE 9.04 / RMSE 12.31). Test-set handling of duplicate pairs is still open.


**D23. Read the paper (PDF supplied by the user) and used it to check, not to tune.**
Facts taken: Tables 7/9 give val MAE 9.03 / RMSE 12.09 (ours 9.04 / 12.31 → reproduction confirmed); λ = 1e-9 = our `extra_loss_weight`; GT maps are "Gaussian smoothing with an adaptive size window" from the average nearest-neighbour distance (constants not given);
Table 1 train count 70,777 (our file 70,805); LR/epochs/batch/optimizer, FPS protocol and the density-level definitions (Fig. 9) are **not** stated. Test numbers (12.07 / 18.20) are quoted from the paper only; we did not reproduce them.

**D24. Re-probed GT recipes following the paper and promoted the paper-style recipe to the MAIN run (fixed σ4 became the ablation).**
Why: my first recipe was chosen without the paper; the paper describes a per-image nearest-neighbour-based Gaussian. The re-probe (train images only) found no recipe that fits the pretrained output well (paper-style β=0.1: relative MSE 0.89; fixed σ≈2 px: 0.75), so I ran paper-style β=0.1 as a *robustness check* with otherwise identical settings (lr 1e-8, patience 3).
Honest note: I made it the main run after seeing that it behaved better (val MAE 8.76 vs the ablation's 11.27). The justification is fidelity to the paper (decided on method grounds), but the order of events must be known when reading the result. Both runs are reported side by side; the conclusion ("no reliable improvement") holds for both.
Rejected: tuning β on val (many tries on 61 images → selection bias); mixing GT recipes.

**D25. The deliverable checkpoint is the main run's best epoch (2) by validation MAE; its 0.28 gain is explicitly reported as not significant.**
Paired bootstrap CI95 [−1.39, +0.80], permutation p = 0.62; the same MAE (8.78) is obtained by multiplying the baseline's counts by 0.981 (fit on val). Selection used the same 61 images that report it and two recipes were tried, so 8.76 is optimistic. I therefore did **not** present it as an improvement; it is a calibration-level change.
For the hand-off to Quân both the pretrained and the epoch-2 decoder are candidates for the one-shot test evaluation.

**D26. Re-organised outputs after the second run and regenerated every evaluation artefact with the final naming.**
Main run files now live in `outputs/fine_tune/`; the fixed-σ ablation moved to `outputs/fine_tune/runs/sigma4_fixed/`. Configs: `finetune_decoder.yaml` = main (paper-style GT), `finetune_decoder_sigma4.yaml` = ablation; `finetuned_eval.yaml` (main) and `diag_sigma4_eval.yaml` (ablation last epoch).
Known wart: the saved `config.yaml` of each run still records the `output_dir` it was launched with (`./outputs/fine_tune_gt_imgnn`, and `./outputs/fine_tune` for the ablation), because I moved folders after the runs; I did not edit these "exact" files. The old, now-misleading comparison files were deleted and regenerated.
Also added `probe_gt_density` variants, `generate_density.py` recipes (`fixed`, `img_nn`), and installed `pypdf` into `.venv` to read the PDF (text was extracted to a temp folder that was deleted).

**D27. Wording discipline for claims.** "Improvement" is not claimed anywhere; "calibration", "not significant", "optimistic (selected on val)" are. The mechanism (MSE rewards lowering diffuse mass) stays labelled as inference.

**D28. Final verification pass (plan in `plan_and_reviews.md`, executed after the user confirmed D1–D27 unchanged).**
Results: (1) `check_configs.py` lints all 9 configs: 0 problems; a negative control (typo key, unknown section, missing keys) is caught. (2) **Determinism test: two identical sanity runs gave different weights** (val MAE after 24 steps 13.7442 vs 13.7433) → the claim "deterministic" was
softened everywhere to "seeded, not bit-reproducible"; I did not enable `torch.use_deterministic_algorithms` (could change speed/numerics of the reported run) and did not hunt for the cause. (3) Paper Fig. 9 read: levels <100 / 100–200 / >200 with 64/58/62 images = val+test pooled (thresholds verified from GT labels), so Table 8 cannot be compared with val-only numbers; our per-level val numbers are in the notes.
(4) Code review: removed junk lines/unused imports (no behaviour change); **regression gate PASS** — per-image CSVs byte-identical, metrics equal. (5) `verify_notes.py` recomputes 48 headline numbers from raw artefacts: it caught that timing varies ±5–9 % between repeats (notes now say differences between rows are noise) and that the density-level comparison was missing (added).
(6) Docs (`example.yaml`, `MANUAL.md` §9, README), `HANDOFF.md` + `SHA256SUMS.txt`, deliverables audit PASS. Not done on purpose: test evaluation (D7), push, editing the team's Kaggle notebook (issues listed in `HANDOFF.md` §6), re-tuning LR/β (D14, D24).

## F. Deviations from the step prompts (and why)

| Prompt asked | What I did | Why |
|---|---|---|
| Step 2: "prefer YAML edits over code edits" | No change to `test.py`; added new scripts + YAML | `test.py` cannot produce CSV/density panels/warm-up-free timing |
| Step 2: paper/original-repo comparison | Done on val from the supplied PDF (9.03/12.09 vs 9.04/12.31); test/FPS/density-level not comparable | paper gives no FPS protocol; Fig. 9 unreadable |
| Step 2 viz: "GT density" panel | Gaussian rendering of the points, labelled display-only | dataset has no GT maps |
| Step 4: LR "much lower than original" | 1e-8 (1000× lower) | LR probe: only 1e-8 did not degrade val MAE |
| Step 4: "Don't start the full run until I confirm" / Step 6: test only if protocol confirmed | The user's later message delegated the decisions and told me to continue all steps, so I started the run; **test still untouched** | delegation covers design choices; it does not cover spending the one-shot test split |
| Step 5: best checkpoint = fine-tuned | Main run best = epoch 2 (val MAE 8.76; ablation best = epoch 0 = pretrained) | selection by val MAE; reported as not significant |
| Step 6: "evaluate baseline and fine-tuned on test if confirmed" | Not done | protocol not confirmed with Quân |
| Step 3: link to Đ Phát's EDA stats | Not possible | no EDA stats were provided |

## G. Tổng hợp (tiếng Việt)

**Câu hỏi:** đóng băng backbone, fine-tune riêng decoder gốc trên Dense-Chicken có cải thiện so với checkpoint pretrained không?
**Kết luận: không có cải thiện đáng tin cậy.** Mọi số dưới đây là trên **val (61 ảnh)**; test chưa dùng.

| | MAE | RMSE | độ lệch |
|---|---|---|---|
| Baseline pretrained (bài báo: 9,03 / 12,09) | 9,04 | 12,31 | +2,46 |
| Fine-tune chính (GT kiểu bài báo), epoch 2 | 8,76 | 12,12 | −1,62 |
| Đối chứng GT σ=4 cố định, epoch 6 | 11,27 | 14,99 | −8,19 |

- Mức giảm 0,28 của run chính nằm trong sai số lấy mẫu (SE ≈ 1,08; CI95 [−1,39; +0,80], p = 0,62) và **bằng** việc nhân đếm của baseline với 0,981 (MAE 8,78): decoder chỉ học cách co đều số đếm ~2,8%, hình dạng bản đồ mật độ gần như không đổi (tương quan 0,999).
- Với GT σ=4 cố định, cùng quy trình làm số đếm co 8,5% và MAE xấu đi: độ lớn của sự trôi phụ thuộc cách sinh GT, còn việc "không có cải thiện thật" thì không.
- Quá khớp? Không theo nghĩa thông thường: chênh lệch val–train phẳng, lỗi đếm trên train cũng không giảm. Hội tụ? Loss vẫn giảm chậm nhưng val MAE hình chữ U (cực tiểu ở epoch 2 rồi quay về 9,03 ở epoch 5).
- Vai trò: đây là đối chứng cho nhánh cải tiến decoder. Biến thể nào chỉ tốt hơn ≲ 0,3 MAE cần so với phép nhân hệ số toàn cục trước khi gán công cho kiến trúc.

**Những quyết định chính (chi tiết ở mục A–F):**
1. Tạo venv CUDA riêng trên ổ E: (ổ C: đã đầy); không đụng Python toàn cục, không xóa cache của bạn (D1).
2. Không chạm tập **test** ở bất kỳ bước nào, kể cả sau khi được ủy quyền tự quyết (D7).
3. Viết script mới thay vì sửa `test.py`/`model.py`/`utils.py`; `train.py` chỉ mở rộng (seed, chặn chọn mô hình bằng test, đánh giá epoch 0, kiểm tra băm backbone, early stopping), mặc định giữ hành vi cũ (D5, D13).
4. Dataset không có GT density → tự sinh. Ban đầu dùng Gaussian σ=4 cố định; sau khi đọc bài báo, chuyển sang công thức kiểu bài báo (σ theo khoảng cách láng giềng gần nhất trung bình của từng ảnh, β=0,1) làm run chính và giữ σ=4 làm đối chứng (D11, D24). Tôi ghi rõ rằng quyết định này được đưa ra sau khi thấy run kia xấu hơn.
5. LR 1e-8 chọn từ thử nghiệm ngắn trên val với GT σ=4 (không chọn lại cho GT mới) (D14).
6. Báo cáo trung thực: không tuyên bố "cải thiện"; ghi rõ checkpoint được chọn trên chính val nên lạc quan (D25, D27).
7. Đọc bài báo (bạn cung cấp PDF): baseline khớp (9,04 vs 9,03). Không có LR/epoch/batch, giao thức FPS, hay định nghĩa mức mật độ (Hình 9) → không so được các mục đó (D23).

**Phát hiện cần nói với nhóm:** (a) ảnh trùng hệt giữa val và test (471=540, 472=541) dù bài nói các tập lấy từ video khác nhau; (b) file kernel của mã gốc chỉ có 3 kích thước khác nhau dù bài mô tả 5 tỉ lệ (_08=_09, _11=_12); (c) file annotation hiện dùng có 70.805 điểm train, bài ghi 70.777.

**Rà soát cuối (D28):** thử tái lập cho thấy hai lần chạy giống hệt nhau **không** cho trọng số giống bit-to-bit (lệch ~1e-3 MAE), nên lời khẳng định đã hạ xuống "có seed, không tái lập tuyệt đối"; thời gian chạy dao động ±5–9% giữa các lần đo; kiểm tra hồi quy sau khi dọn mã đạt (CSV từng ảnh giống từng byte); 48/48 con số trong ghi chú khớp dữ liệu gốc.

**Cần bạn xử lý tiếp:** chốt giao thức test với Quân (chạy một lần cho baseline và checkpoint epoch 2; xử lý cặp ảnh trùng); nếu có thống kê EDA của Đ Phát thì gửi để nối với phân tích lỗi; nhánh `fine-tune` chỉ ở máy bạn, chưa push.
