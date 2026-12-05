# Final-pass plan (v1 → review 1 → v2 → review 2 → v3 FINAL → execution log)

Scope: close the remaining gaps of *our* part (decoder-only fine-tune control branch) **without changing any decision D1–D27**.
Hard constraints: test split not evaluated (D7) · nothing pushed (D4/D21) · no numbers changed silently · every claim in the notes stays backed by a re-checkable artefact.
Explicitly NOT in scope: obtaining the authors' GT maps, EDA link with Đ Phát (no data), editing the team's Kaggle notebook, running test, re-tuning LR/β (D14, D24).

## v1 (first draft)
| # | Task |
|---|---|
| A | Verify unverified claims: (A1) "seed 42 + deterministic cuDNN" really gives reproducible training; (A2) paper's density levels (Fig. 9) → compare our val MAE per level with Table 8 |
| B | Review all new/changed code for bugs and junk lines |
| C | Docs consistency: README / MANUAL / `configs/example.yaml` (new keys), notes vs. numbers |
| D | Config sanity: every config loads for every section |
| E | Hand-off package for Quân: checksums, how-to-load, known issues |
| F | Deliverables audit against the global deliverables list |
| G | Commit locally, clean temp files |

## Review 1 — problems found in v1
1. **Regression risk:** task B may edit code that produced the reported numbers. Need a golden snapshot first and a re-run gate after any edit.
2. **A1 has no fallback:** if training is *not* bit-reproducible, what do we do? Must pre-decide (change wording, do not chase it).
3. **Ordering:** docs (C) must come after verification (A, B, D) or they will be rewritten twice.
4. **Known issues from Step 1** (Kaggle notebook cell order tests the pretrained decoder; wrong default paths; duplicated kernels) were never written into any deliverable → belongs in the hand-off (documented, not edited).
5. **No success criteria / scope exclusions** → add both.

## v2
Same tasks plus: **P0** golden snapshot (hash of per-image CSVs + key metrics) before any edit; **gate** = re-run `eval_baseline` for baseline and fine-tuned after code edits and require byte-identical per-image CSVs (predictions are deterministic at inference);
A1 fallback = if two identical runs differ, soften the wording ("seeded; not bitwise reproducible on this GPU") and record the max difference; known issues go into E; success criteria and exclusions listed above.

## Review 2 — problems found in v2
1. **A2 may be impossible** (Fig. 9 is an image; thresholds may be unreadable) → effort cap: one extraction attempt; if the level boundaries are not explicitly readable, report "not comparable" — no guessing.
2. **D lacks typo detection:** `load_config` silently ignores unknown keys (a Step-1 finding). The check must flag keys that are not in `default.yaml` nor in the known new-key list, not just "loads without error".
3. **Resources:** single GPU job at a time (6 GB, ~3.7 GB peak in training), RAM was previously low, C: nearly full → all temp output on E: or the scratchpad, delete test runs afterwards.
4. **Order inside E:** checksums must be computed last (after any file touched), and `config.yaml` of the runs must stay unedited.
5. **Rollback:** edits in small commits; if the gate fails, `git checkout` the file and keep the old behaviour.
6. **Stray artefacts:** determinism test directories must be deleted after use.

## v3 — FINAL
| Step | Action | Success criterion | If it fails |
|---|---|---|---|
| P0 | Snapshot: sha256 of `per_image_errors*.csv`, `metrics*.json` key values | snapshot file written | – |
| 1 | `check_configs.py`: load every YAML × every section; flag unknown keys; commit it | all configs load; unknown keys = ∅ (or each explained) | fix YAML typos (not behaviour) |
| 2 | **A1** run `sanity_finetune.yaml` twice into two temp dirs | identical decoder SHA-256 and val MAE | soften wording in notes/decisions; record max diff; do not chase |
| 3 | **A2** extract Fig. 9 (one attempt), compute our val MAE/NAE per level if thresholds are explicit | table in notes, labelled approximate | write "not comparable (thresholds not readable)" |
| 4 | **B** code review of `train.py` diff, `eval_baseline.py`, `analyze_errors.py`, `compare_models.py`, `plot_curves.py`, `generate_density.py`, `probe_gt_density.py`, `config.py`: fix junk/bugs | no known defects left; list of findings recorded | bug that changes numbers → fix + regenerate + update notes; cosmetic → fix only |
| 5 | **Gate**: re-run `eval_baseline` (baseline, fine-tuned) + `analyze_errors` + `compare_models` | per-image CSVs byte-identical to the snapshot; metrics equal | revert the offending edit |
| 6 | **C** docs: `configs/example.yaml` (new keys/sections), README tools list, MANUAL (new scripts), notes cross-check (every number re-derived from JSON/CSV by a script) | script reports 0 mismatches | correct the text |
| 7 | **E** `outputs/fine_tune/HANDOFF.md` (+ `SHA256SUMS.txt` computed last): load recipe, protocol, open questions, known team-code issues (documented, not edited) | checksums verify | recompute |
| 8 | **F** deliverables audit script | every required path exists and is non-empty | create/repair |
| 9 | **G** commits (small, descriptive), delete temp dirs/test outputs, `git status` clean except the user's PDF | clean | – |
| 10 | Execution log appended below; final report to user | – | – |

---
## Execution log
| Step | Outcome |
|---|---|
| P0 | golden snapshot of 3 per-image CSVs + key metrics taken |
| 1 | `check_configs.py` committed; 9 configs, 0 problems; negative control caught typo key / unknown section / missing keys |
| 2 | determinism test: **FAILED as a claim** (decoder SHA differs; val MAE after 24 steps 13.7442 vs 13.7433) → fallback applied: wording softened, no further hunting |
| 3 | Fig. 9 extracted from the PDF's raw JPEG stream (pypdf's decode limit not raised): levels <100/100–200/>200, 64/58/62 = val+test; thresholds verified from GT labels; per-level val numbers added to notes (not comparable: pooled with test) |
| 4 | review: removed `git and None`, `neg_mass_pct` placeholder, `or True` junk, unused imports; no behaviour change |
| 5 | gate: 3 per-image CSVs byte-identical, metrics equal → PASS; train.py smoke run OK |
| 6 | `verify_notes.py`: 48 numbers re-derived; found timing noise and a missing level table → notes fixed → 48/48 |
| 7 | `HANDOFF.md`, `SHA256SUMS.txt` (verified with `sha256sum -c`) |
| 8 | audit PASS (all required deliverables present; CSV columns exact; metrics.json has both models + timing) |
| 9 | local commits only; temp files deleted; the user's PDF left untracked |

Execution incident: the first attempt to write steps 8–9 into `decisions.md`/this log failed with a Python syntax error (nothing was written) while the commit commands still ran; the edits were re-applied and committed afterwards, so the earlier commit `1bf3487` does not contain them.
