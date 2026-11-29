# MGTA 461 Assignment 2: Owning ≠ Playing (Steam)

Predict what Steam users **actually play**: hours played (main), will-they-play (classification),
and recommending games they'll play (ranking). Full plan in `PLAN.md`; the spec PDF is in `docs/`.

**Deliverables (29 marks: 5 per rubric section × 5 + 4 for peer grading):**
`workbook.html` (notebook exported as HTML, must start with `<!DOCTYPE html>`) + `video_url.txt`
(one line: Drive "anyone with the link" or YouTube URL to a ~20 min mp4) · `responses.txt` peer-grading report about a week later.

## Quick start

```bash
uv sync                                   # Python env (pyproject.toml / uv.lock)
bash scripts/download_data.sh             # the 4 raw files into data/ (~84 MB; not stored in git)
uv run python scripts/run_all.py          # run any pipeline stage whose outputs are missing (~90 min from scratch on a laptop)
uv run python scripts/build_notebook.py   # build + execute notebooks/workbook.ipynb, export workbook.html (~10 min)
uv run python scripts/tune_lgb.py         # optional: rerun the LightGBM regularization search (valid folds only)
uv run python scripts/bpr_side_check.py   # optional: BPR with uniform negatives (side check, not part of the pipeline)
```

Raw data lives in `data/` (gitignored; 4 `.json.gz` files from the [McAuley lab page](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data)).
`artifacts/` and `figures/` are generated, so don't edit them by hand.

Rerun one stage after changing it: `uv run python scripts/run_all.py ranking` (stage names below).

## Final results (test set; tuned on valid only)

| Task | Best baseline | Course model | **Our best** |
|---|---|---|---|
| Hours played (MSE on log(1+min), ↓) | 5.40 item mean | 4.77 bias · 4.15 MF | **3.853 ensemble** (R² 0.58; −58% vs global mean) |
| Hours, never-seen games (MSE ↓) | 9.08 user mean | 9.95 bias | **7.44** metadata-only model (routed) |
| Played? (AUC ↑) | 0.823 item rate | 0.802 logistic | **0.903** LightGBM |
| Playing now? (AUC ↑) | 0.847 item rate | 0.815 logistic | **0.900** LightGBM |
| Recommend, standard (NDCG@10 ↑) | 0.699 Jaccard | 0.711 ALS | **0.782** LambdaRank reranker |
| Which owned game gets played (AUC ↑) | 0.697 popularity | 0.758 item2vec | **0.868** Task 4 classifier |

No overfitting: test ≈ valid for every model (ensemble 3.853 vs 3.848); train-vs-OOF gaps reported in the notebook;
every claimed gain has a bootstrap CI / p-value. Results are predictive associations, not causal effects (Section 4.8).

## Layout: one module per plan task

| Stage (`run_all.py` name) | File | Plan task | What it does | Output |
|---|---|---|---|---|
| `data` | `steam/data.py` | 1 | parse + clean the 4 raw files | `artifacts/*.parquet` |
| `splits` | `steam/splits.py` | 1 | **the one shared split** + ranking protocols + leakage checks | `train/valid/test/cold.parquet`, `rank_*.npz` |
| – | `steam/features.py` | 1/3 | leak-free features: train-only stats, genre/tag/developer affinity, sentiment, bundles, reviews, leave-game-out developer encoding, item-kNN (content + item2vec); `stack_features` | `feat_extra_*.parquet` (cache) |
| `regression_cf` | `steam/regression_cf.py` | 3 | **PyTorch**: means, bias model, MF, factorization machine | `reg_base_*.parquet` |
| `ranking` | `steam/ranking.py` | 5 | popularity, Jaccard, BPR, ALS (binary vs playtime), item2vec, content, z-score hybrid, cold start; dumps candidate scores | `results/ranking.json`, `rank_feats_*.npz` |
| `regression_nn` | `steam/regression_nn.py` | 3 | **PyTorch MLP** on the stacked features (same 5 folds) | `reg_nn_*.parquet` |
| `regression_stack` | `steam/regression_stack.py` | 3 | **LightGBM + CatBoost**: stacked models, metadata-only model, hurdle, non-negative ensemble, fit gaps | `results/regression.json` |
| `classify` | `steam/classify.py` | 4 | played / active classifiers (logistic, LightGBM) | `results/classification.json` |
| `ranking_ltr` | `steam/ranking_ltr.py` | 5 | **LightGBM LambdaRank** reranker over all recommenders; Task 4 classifier on the hard protocol; paired bootstrap | `results/ranking_ltr.json` |
| – | `steam/metrics.py` | 6 | every metric (MSE, AUC/BER, HR/NDCG, coverage/novelty) | – |
| – | `steam/eda.py` | 2 | EDA numbers + figures F3–F9 | `figures/` |
| – | `steam/report.py` | 6/9 | tables + figures F1–F2, F10–F26 (F26 = calibration); fit-gap, tuning, bootstrap, AUC/p-value, correlation and OLS tables | `figures/` |
| – | `scripts/tune_lgb.py` | 3 | LightGBM regularization search on valid OOF (chosen setting is in `regression_stack.LGB_REG`) | `results/lgb_tuning.json` |
| – | `steam/viz.py` | 9 | shared style; model colors (grey baseline / blue course / orange advanced) | – |
| – | `scripts/build_notebook.py` | 8 | **notebook narrative lives here**; builds + exports `workbook.html` | `workbook.html` |

### Rules that keep results comparable
1. **Never change the split** (`splits.py`, `SEED=42`) without telling everyone, because every number depends on it.
2. Base models fit on `train` only. Stacked models fit on `valid` with 5-fold cross-fitting. Tune on `valid`, report `test`.
3. Anything computed from playtime uses `train` only; ownership (library contents) is a legal input.
4. **Don't import torch and LightGBM in the same process** (macOS OpenMP crash). That's why stages are separate processes.
5. Edit notebook text in `scripts/build_notebook.py`, not in the `.ipynb`.

## V2 changes (done)

- **MF / FM regularization scale fixed**: λ ≤ 1e-3 was ~1/4000 of the loss. MF valid MSE 4.244 → 4.138; FM grid widened the same way.
- **Stacking uses implicit-feedback affinities** (ALS dot, item2vec similarity) → ensemble test MSE 4.066 → ~3.92.
- **Ranking**: ALS L2 tuned; BPR lr/L2/epochs tuned (still weak); hybrid blends per-user z-scores (now beats ALS; was worse).
- **New LambdaRank reranker** (`ranking_ltr.py`): best on the standard protocol (NDCG@10 ≈ 0.78 vs 0.71 for the best single model),
  early-stopped on a pessimistic-tie NDCG (LightGBM's built-in NDCG treats ties optimistically and stopped at round 1).
- **Task 4 classifier ranks the hard protocol**: AUC ≈ 0.86 vs 0.76 for the best recommender.
- **Significance**: paired bootstrap CIs for the regression ladder and the reranker's gains.
- Stage order changed: `ranking` now runs before `regression_stack` (its factors are features).

## V3 changes (done)

- **New variables**: store sentiment, bundles, developer/publisher (leave-game-out target encoding), reviews (train pairs only),
  library composition; **interactions**: price vs user's usual price, user × tag, user × developer, item-kNN regression (content + item2vec).
- **New nonlinear learners**: CatBoost and a PyTorch MLP; ensemble is now a **non-negative** blend.
- **Rookie-mistake fixes**: early stopping now uses a slice of the *training* fold (V1/V2 early-stopped on the scored fold);
  developer encoding excludes the game itself (train/serve skew for cold start).
- **Overfitting controls**: train vs OOF gap logged for every learner; LightGBM regularization chosen on valid (`scripts/tune_lgb.py`).
- **Validity**: calibration plot + within-user rank correlation (F26).
- Results: ensemble test MSE 3.914 → ~3.85; cold-start (routed metadata model) 8.63 → ~7.4; played AUC → ~0.90.
- If you change `features.py`, bump `EXTRA_VERSION` (feature cache) and rerun from `regression_nn`.

## Known issue: BPR sampling

`implicit`'s BPR draws negatives from the interaction list (popularity-weighted), which is why BPR trails popularity above.
A uniform-negative side check (`scripts/bpr_side_check.py`; one seed, 20 epochs) reached standard AUC 0.977 / NDCG@10 0.728 and
hard AUC 0.744. It is **not** in the pipeline: tables, ablations and the reranker use the original BPR. Replacing it means a new
ranking and reranker run on current `artifacts/`.

## Remaining ideas

- FM id-dropout for cold start; multi-seed error bars for the regression models
- Reranker catalog coverage (beyond-accuracy) and a hard-protocol-specific reranker
- Review sentiment task; user clustering; SASRec on review timestamps; bundle scoring
- Slides + ~20 min video: record with our own voices (the rubric gives 1/5 to a presentation that "seems automatically generated")
