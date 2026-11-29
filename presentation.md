# Presentation outline: Owning ≠ Playing (Steam)

Target: **20:00** recording (hard ceiling 22:00). Slides plus code walkthrough in `workbook.html`.
All numbers below come from the executed notebook ([workbook.html](workbook.html)), test set unless stated.
Talking points are prompts. Say them in your own words.

**The current slide order, timing and script are in the [slide deck](https://claude.ai/artifact/QnEvqNc55U96H5WsjKeJB4)** (27 slides,
20 of them content). The slide-by-slide tables and time budget below are the earlier plan; use them for the requirement
checklists, code links and likely questions. See [Status before recording](#status-before-recording).

## What the assignment asks for

| Item | Requirement |
|---|---|
| Upload 1 | `workbook.html`: clean, documented, readable without running |
| Upload 2 | `video_url.txt`: one line with a Drive or YouTube link to a ~20 min mp4 |
| Later | Peer grading `responses.txt` (4 marks) |
| Marks | 5 sections × 5 marks + 4 = 29 |
| Order | Any order, if the organization is **very obvious** |

Rubric per section:

| Score | Meaning | What it implies here |
|---|---|---|
| 1 | Errors, hard to follow, mismatch with code, or **seems automatically generated** | Own voice; say only what the notebook shows |
| 2 | Superficial, key comparisons missing | Never show a number without its baseline |
| 3 | Minimum essentials | Tick every checkbox below |
| 4 | Complete, results make sense, **negative results explained**, tradeoffs discussed | Cover [Negative results](#negative-results-to-explain) |
| 5 | Above and beyond | Say the "Above and beyond" line in each section out loud |

## Time budget

| Clock | Length | Part |
|---|---|---|
| 0:00–0:30 | 0:30 | Opening and roadmap |
| 0:30–3:00 | 2:30 | §1 Predictive task |
| 3:00–6:30 | 3:30 | §2 Data and EDA |
| 6:30–12:00 | 5:30 | §3 Modeling |
| 12:00–17:30 | 5:30 | §4 Evaluation |
| 17:30–19:30 | 2:00 | §5 Related work |
| 19:30–20:00 | 0:30 | Takeaways and limitations |

Put the section number and name on every slide, so graders can always tell which of the five they are scoring.

---

## Opening (0:00–0:30)

- Hook: 36.3% of games in these Steam libraries have never been played.
- Core line: owning a game is not the same as playing it.
- Roadmap: name the five sections in the order you will cover them.
- On screen: title slide, then [F01 pipeline](figures/F01_pipeline.png).

---

## §1. Predictive task (0:30–3:00)

**Required**
- [ ] Identify the task
- [ ] How the model is evaluated
- [ ] Relevant baselines
- [ ] How validity is assessed
- [ ] Task and models relate to course content, with course models as comparison points

| Slide | Time | On screen | Talking points |
|---|---|---|---|
| 1.1 Three tasks | 0:45 | F01 | Hours played (main, regression); will they play it (classification); which new games they would play (ranking). One data pipeline and one split serve all three |
| 1.2 Metrics and baselines | 0:50 | Notebook §1 task table | See table below. One sentence on why each metric; details wait for §4 |
| 1.3 Validity | 0:55 | Split diagram + `leakage_checks()` output (all True) | Split, leakage rules, cold-start set, calibration, overfitting checks, bootstrap intervals |

| Task | Target | Metrics | Baselines | Course models |
|---|---|---|---|---|
| Hours | `log(1 + minutes)` | MSE, MAE | global, user, item mean | bias model, latent factors |
| Played / active | `playtime > 0`, `playtime_2weeks > 0` | AUC, BER | item rate, user rate | logistic regression |
| Recommend | played game ranked above negatives | AUC, HR@K, NDCG@K, coverage, novelty | random, popularity, Jaccard | BPR, item2vec |

Split facts to state:
- 10% of games with metadata (919 games, 398,743 pairs) held out entirely as the **cold-start** set.
- Remaining pairs split 80/10/10: 3,756,124 train, 469,629 valid, 469,586 test.
- Base models fit on train. Stacked models fit on valid with 5-fold cross-fitting. Tuning decisions use valid.
- Ownership is an input; anything computed from playtime uses train only.

Code: [`splits.build`](steam/splits.py#L48), [`leakage_checks`](steam/splits.py#L140).

**Above and beyond:** three linked tasks on one leak-free split, with automated leakage checks.

**Likely questions**
- Why log playtime? Raw minutes are extremely skewed, so raw MSE would be driven by a few huge values.
- Why not a time split? The crawl is a snapshot with no purchase or play timestamps. Name this as a limitation.

---

## §2. Data, preprocessing and EDA (3:00–6:30)

**Required**
- [ ] Context: source, purpose, how it was collected
- [ ] Discussion: how it was processed
- [ ] Code: tables, plots, statistics

| Slide | Time | On screen | Talking points |
|---|---|---|---|
| 2.1 Source | 0:35 | File table | McAuley lab (UCSD) Steam data, public profiles of **Australian** users. Four files: libraries, reviews, store metadata, bundles. Used before for bundle and multi-signal recommendation |
| 2.2 Processing | 0:45 | `data.py` cells | Python literals parsed with `ast.literal_eval`; empty libraries dropped (88,310 → 70,912 users); duplicate pairs removed (5,153,209 → 5,094,082); "Free To Play" → price 0 + flag; year by regex; 16% of games lack metadata and are kept; reviews with no year assigned 2015 (an assumption) |
| 2.3 Scale | 0:20 | `eda.glance()` | 70,912 users, 10,978 games, density 0.654%, median library 40 (mean 72, max 7,762), played in last 2 weeks 2.7% |
| 2.4 Playtime | 0:30 | [F04](figures/F04_playtime_hist.png) | Skew → log transform. Spike at zero → motivates the hurdle model |
| 2.5 Long tail | 0:25 | [F05](figures/F05_long_tail.png) | Top 1% of games take 76.7% of playtime (Gini 0.97). Expect popularity to be a strong baseline |
| 2.6 Owning vs playing | 0:30 | [F06](figures/F06_pile_of_shame.png), [F08](figures/F08_own_vs_play.png) | Unplayed share differs by genre and price; most owned ≠ most played |
| 2.7 Signal and reviews | 0:25 | [F07](figures/F07_metadata_signal.png), [F09](figures/F09_reviews.png), [F09b](figures/F09b_genre_cooccurrence.png) | Metadata carries signal; reviews cover about 1.2% of pairs and 88.5% are positive, so they are a minor feature; genres overlap, so multi-hot encoding |

Rule for every plot: say what it shows, then **which modeling decision it caused**.

Code: [`load_interactions`](steam/data.py#L32), [`_parse_price`](steam/data.py#L49), [`steam/eda.py`](steam/eda.py).

**Above and beyond:** each EDA finding is tied to a later design choice.

**Likely questions**
- Does this generalize beyond Australia? Unknown; it is one country's public profiles.
- Are zero-playtime games really unplayed? It is what Steam recorded. Offline play may be missed (a caveat, not tested).

---

## §3. Modeling (6:30–12:00)

**Required**
- [ ] Context: inputs, outputs, what is optimized, which models suit the task
- [ ] Discussion: advantages and disadvantages (complexity, efficiency, implementation challenges)
- [ ] Code walkthrough with architectural choices

| Slide | Time | On screen | Talking points |
|---|---|---|---|
| 3.1 Formulation | 0:30 | Notebook §3 table | Regression: squared error + L2. Classification: log-loss. Ranking: weighted squared loss (ALS), pairwise loss (BPR), skip-gram (item2vec), NDCG-driven (LambdaRank) |
| 3.2 Ladder | 0:25 | [F10](figures/F10_ladder.png) | Each step adds one idea, so gains can be attributed |
| 3.3 Bias model | 0:30 | [`BiasModel`](steam/regression_cf.py#L37) | Closed-form alternating updates with `bincount`; λ chosen on valid (5) |
| 3.4 Latent factors | 1:00 | [`MF`](steam/regression_cf.py#L58), [`_train_torch`](steam/regression_cf.py#L161), [F17](figures/F17_tuning.png), [F12](figures/F12_training_curves.png) | L2 on rows in each batch; best epoch kept. Story: first λ grid was about 1/4000 of the loss and MF overfit; rescaled grid, best K=128, λ=0.15, valid MSE 4.138 |
| 3.5 Factorization machine | 0:40 | [`FM`](steam/regression_cf.py#L82), [`FMEncoder`](steam/regression_cf.py#L106) | O(kn) interaction identity (line 101); unseen game id masked (line 137); best of 6 settings K=128, λ=0.1, valid 4.209 |
| 3.6 Stack and hurdle | 1:00 | [`crossfit_lgb`](steam/regression_stack.py#L47), [hurdle lines](steam/regression_stack.py#L116), [F11](figures/F11_hurdle.png), [`features.py`](steam/features.py#L177) | Features: train-only stats, affinities, item-kNN, metadata, CF outputs. Early stopping on a slice of the training fold. E[y] = P(played) × E[y \| played]. Developer encoding leaves the game itself out |
| 3.7 CatBoost, MLP, ensemble | 0:20 | [`MLP`](steam/regression_nn.py#L58), [ensemble lines](steam/regression_stack.py#L141) | Different inductive biases; non-negative blend |
| 3.8 Recommenders | 0:40 | [`fit_als`](steam/ranking.py#L88), [`fit_item2vec`](steam/ranking.py#L102), [`mapped_factor_scorer`](steam/ranking.py#L142), [`candidate_features`](steam/ranking_ltr.py#L39) | ALS confidence from playtime; item2vec orders library by playtime; content → ALS factors for cold start; LambdaRank reranker combines all scores |
| 3.9 What was learned | 0:10 | [F13](figures/F13_tsne.png), [F14](figures/F14_importance.png) | Stack leans mostly on CF outputs (MF prediction ≈ 54% of gain) |
| 3.10 Tradeoffs | 0:15 | Notebook trade-off table | Pick two contrasts, e.g. MF vs FM, ALS vs LambdaRank (serving cost) |

This is the tightest section. Do not read code line by line; point at the lines that carry a decision.

Implementation challenges worth naming (from the [README](README.md)):
- Regularization scale.
- Early stopping on the scored fold (found and fixed).
- Developer target encoding leaking the game's own mean.
- LightGBM's NDCG counts ties optimistically, so a pessimistic-tie metric was used for early stopping.
- torch and LightGBM run in separate processes (OpenMP crash on macOS).

**Above and beyond:** FM, hurdle, five-learner-family comparison, LambdaRank reranker, and documented mistakes with fixes.

**Likely questions**
- Isn't stacking on valid leaky? Base models never saw valid rows, and stacked predictions on valid are out-of-fold. Valid was also used to tune base models, so only test numbers are quoted as final.
- Why is the ensemble barely better than the hurdle model? Likely because the learners share the same features and make similar errors (not tested).

---

## §4. Evaluation (12:00–17:30)

**Required**
- [ ] Context: how to evaluate, and **why these metrics over others**
- [ ] Discussion: baselines, and how the method is shown to be better
- [ ] Code: evaluation protocol, with tables, plots, statistics

| Slide | Time | On screen | Talking points |
|---|---|---|---|
| 4.1 Metrics and protocol | 0:50 | [`ranking_report`](steam/metrics.py#L43), [`ber`](steam/metrics.py#L22), [`beyond_accuracy`](steam/metrics.py#L65) | MSE matches the training loss, MAE as a robustness check. AUC is threshold-free; BER handles imbalance, threshold picked on valid. Accuracy misleads at 2.7% active. Ties rank against the positive. NDCG@1 equals HR@1 by construction |
| 4.2 Regression | 0:50 | Results table, [F16](figures/F16_mse_test.png) | Table A. Bootstrap intervals for each ladder step |
| 4.3 Trust the predictions? | 0:45 | [F26](figures/F26_calibration.png), fit-gap table, [F18](figures/F18_breakdown.png) | Calibrated on average, wide per pair: RMSE 1.96 on log scale. Within-user rank correlation 0.70. LightGBM train/OOF gap 3.45 / 3.86. Users with ≤10 train games are hardest |
| 4.4 Cold start | 0:30 | Cold table | Metadata-only LightGBM 7.44 and MLP 7.56 vs user mean 9.08; stacked ensemble 9.28. Route unseen games to the metadata model |
| 4.5 Classification | 0:35 | [F20](figures/F20_roc.png) | Table B |
| 4.6 Ranking | 1:00 | [F19](figures/F19_ranking.png), ranking tables | Table C. Explain standard vs hard vs cold. This is the most interesting result; slow down |
| 4.7 Ablations and bias | 0:35 | [F21](figures/F21_ablation.png), [F22](figures/F22_popularity_bias.png) | Dropping collaborative signal: MSE 3.85 → 5.08. Popularity: coverage 0.006, all from top 1% of games. Playtime ALS: 0.111 and 0.556. Content: 0.102 and 0.123 |
| 4.8 Errors, example, statistics | 0:25 | [F23](figures/F23_errors.png), user example, correlation table | Largest shown errors are very high playtime predicted near zero. Hours on similar games has the strongest correlation (ρ = 0.49). Linear model R² 0.28 vs ensemble 0.58. Association, not causation |

**Table A. Hours played, test**

| Model | MSE | MAE |
|---|---|---|
| Global mean | 9.124 | 2.710 |
| User mean | 8.058 | 2.430 |
| Item mean | 5.396 | 1.856 |
| Bias model | 4.774 | 1.741 |
| Factorization machine | 4.218 | 1.567 |
| Latent factors | 4.150 | 1.592 |
| LightGBM stack | 3.862 | 1.449 |
| Hurdle | 3.859 | 1.444 |
| **Ensemble** | **3.853** | 1.448 |

Ensemble: 58% below global mean, 19% below bias model, R² 0.578. The hurdle model has the lowest MAE.
Bootstrap ΔMSE: bias→MF 0.624, MF→LightGBM 0.289, hurdle vs LightGBM 0.003, ensemble vs LightGBM 0.009 (all intervals exclude 0; the last two are tiny in practice).

**Table B. Classification, test AUC / BER**

| Model | Played | Active |
|---|---|---|
| Item rate | 0.823 / 0.260 | 0.847 / 0.230 |
| User rate | 0.703 / 0.351 | 0.724 / 0.326 |
| Logistic (no game statistics) | 0.802 / 0.276 | 0.815 / 0.262 |
| Logistic + CF scores | 0.898 / 0.186 | 0.879 / 0.202 |
| **LightGBM** | **0.903 / 0.182** | **0.900 / 0.182** |

**Table C. Ranking**

| Model | Standard NDCG@10 | Hard AUC | Cold NDCG@10 |
|---|---|---|---|
| Popularity | 0.654 | 0.697 | 0.000 |
| Jaccard | 0.699 | 0.736 | – |
| ALS binary | 0.711 | 0.735 | – |
| ALS playtime | 0.704 | 0.743 | – |
| BPR | 0.553 | 0.666 | – |
| item2vec | 0.625 | 0.758 | – |
| Content | 0.407 | 0.655 | 0.546 |
| Content → ALS factors + content | – | – | **0.628** |
| LambdaRank reranker | **0.782** | 0.762 | – |
| Played classifier (§3 LightGBM) | – | **0.868** | – |

- Standard: 1 played test game vs 99 not-owned (53,457 users).
- Hard: 1 played vs 9 owned-but-unplayed (4,055 users, only those with enough unplayed held-out games).
- Cold: 1 played unseen game vs 99 unseen games. Popularity scores 0 because all scores tie.
- Reranker beats the best single model by 0.071 NDCG@10, 95% CI [0.069, 0.073].

**Above and beyond:** three ranking protocols, bootstrap intervals, calibration, ablations, popularity bias.

**Likely questions**
- Why sampled negatives? Cost and comparability with prior work; sampled metrics can disagree with full-catalog ones.
- Everything has p ≈ 0. So what? With about 470k pairs, effect size matters more than p-values, and pairs from one user are not independent.
- Error bars over seeds? Three seeds for ALS and BPR ranking only. Regression uses one split seed.

---

## §5. Related work (17:30–19:30)

**Required**
- [ ] How this or similar datasets were used
- [ ] How prior work approached the same or similar tasks
- [ ] How your results match or differ

| Slide | Time | On screen | Talking points |
|---|---|---|---|
| 5.1 The data in prior work | 0:35 | Related-work table | Pathak et al. 2017: bundle recommendation. Wan & McAuley 2018: purchase → play → review chains. Kang & McAuley 2018 (SASRec): sequential recommendation on a **different, review-based** Steam crawl |
| 5.2 Numbers side by side | 0:45 | Two small tables below | Match and differences, with caveats |
| 5.3 Methods | 0:40 | Related-work table | Koren et al. 2009: biases then factors, same pattern here. Hu et al. 2008: playtime as confidence helped the hard protocol (0.743 vs 0.735) and not the standard one. Rendle 2009/2010: BPR, FM. Barkan & Koenigstein 2016: item2vec. Burges 2010: learning to rank |

**Wan & McAuley 2018, Table 2 and Table 3** ([paper](https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18b.pdf))

| Quantity | Paper | Ours |
|---|---|---|
| Owned games never played | about 36% (64.0% played) | 36.3% |
| Users / games | 24,110 / 8,696 (filtered) | 70,912 / 10,978 |
| Popularity AUC | 0.955 | 0.965 |
| BPR AUC | 0.963 | 0.904 |
| Best model AUC | 0.968 (chainRec) | 0.983 (reranker) |

Say: the played share agrees, and popularity is strong in both. AUCs are **not directly comparable**: their target is the most explicit stage of the chain, with different filtering and sampling. Our pipeline BPR falls below popularity because of how its library samples negatives; a uniform-negative [side check](scripts/bpr_side_check.py) reaches AUC 0.977, above popularity like theirs.

**Kang & McAuley 2018, Table III, Steam** ([paper](https://arxiv.org/pdf/1808.09781))

| Model | HR@10 | NDCG@10 |
|---|---|---|
| PopRec (theirs) | 0.717 | 0.454 |
| BPR (theirs) | 0.706 | 0.444 |
| SASRec (theirs) | 0.873 | 0.631 |
| Popularity (ours) | 0.897 | 0.654 |
| BPR (ours) | 0.777 | 0.553 |
| LambdaRank reranker (ours) | 0.961 | 0.782 |

Say: BPR trails popularity in their table and in our pipeline (the side check does not). Do **not** claim we beat SASRec: theirs is next-item prediction on a different dataset (334,730 users, 13,047 items after filtering) with 100 negatives; ours holds out one library game against 99.

No numbers from the other papers were checked, so compare those qualitatively.

**Above and beyond:** a numeric comparison with an honest explanation of why the numbers differ.

---

## Takeaways and limitations (19:30–20:00)

Three takeaways:
1. Playtime is predictable: MSE 3.853 vs 9.124, mostly from collaborative signal.
2. Popularity looks great when ranking unowned games (AUC 0.965) and weak for owned ones (0.697); the play classifier reaches 0.868.
3. Cold games need a different model: metadata, not collaborative filtering.

Limitations: one country, snapshot with no time split, one regression split seed, sampled ranking metrics, wide per-pair error, reranker coverage not measured, no causal claims.

---

## Negative results to explain

A grade of 4 needs these explained. Where marked "likely", the reason was not tested.

| Result | Explanation | Where |
|---|---|---|
| FM (4.218) worse than MF (4.150) | Likely: many sparse metadata interactions share one penalty and dilute the id interaction | §3 / §4 |
| Feature-only logistic (0.802) loses to item rate (0.823) | It uses only [cold-safe columns](steam/features.py#L150), which exclude game statistics | §4.5 |
| MF no better than bias model for users with ≤10 games | Likely: too little data to learn a user vector | §4.3 |
| BPR below popularity and ALS | The library samples negatives by popularity; uniform side check: NDCG@10 0.728 vs popularity 0.654 | §4.6 |
| Playtime weighting lowers standard NDCG (0.704 vs 0.711) | It helps choose among owned games, not predict which unowned game is picked up | §4.7 |
| Collaborative and stacked models fail on cold games | No game history exists; FM (10.88) is no better than the global mean (10.85) | §4.4 |
| Hurdle gain is tiny (0.003) | Likely: the stacked model already captures the zero mass | §4.2 |

---

## Status before recording

**Done** (text corrected in [scripts/build_notebook.py](scripts/build_notebook.py), [steam/report.py](steam/report.py), the
notebook and `workbook.html`; no model was rerun): the two Steam datasets are separated; the SASRec popularity claim is gone;
the MLP is named on cold start; the FM cold-start claim is corrected; "test touched once" is replaced; "largest single gain" is
gone; error causes are worded as possibilities; the empty-library count is 16,806; section numbers match the code; the
Krichene & Rendle citation is reworded; the BPR explanation is corrected.

**BPR, what to say.** The pipeline BPR (NDCG@10 0.553) loses to popularity because `implicit` draws negatives from the
interaction list. [scripts/bpr_side_check.py](scripts/bpr_side_check.py) with uniform negatives reached AUC 0.977, NDCG@10 0.728,
hard AUC 0.744. It is one seed, three settings, 20 epochs, and **not** part of the pipeline: other tables and the reranker still
use the original BPR. Do not claim the reranker beats the uniform version; that was not measured.

**Still open**
- The user example in notebook §4.7 shows "(unknown)" rows (games without a store title). Explain it if you show it.
- One figure title ("Older games: more accumulated hours", F07) overstates a noisy trend.
- `bpr_side_check.py` is a tidied copy of the script that produced the numbers; it has not been rerun in this form (about 10 minutes).
- The notebook text was updated without execution. A full rebuild needs current `artifacts/`; the folder on one laptop is older
  than the committed results (for example ensemble test MSE 3.97 instead of 3.853).

---

## Recording and submission checklist

**Before**
- [ ] Confirm the deadline on Gradescope ([PLAN.md](PLAN.md) says about Tue Dec 1)
- [ ] Check the updated `workbook.html` in a browser, then freeze numbers
- [ ] Build 16:9 slides; one takeaway per slide title
- [ ] Open `workbook.html` at about 125% zoom with tabs pre-positioned at each section
- [ ] Rehearse once with a timer; §3 and §4 are the likely overruns
- [ ] If over time, cut slide 3.9, then the user example, then 2.7

**Record**
- [ ] 1080p screen capture with your own voice, mp4 (H.264)
- [ ] Blind the submission if you want to (names in slides, browser profile, file paths)

**Submit**
- [ ] Watch the exported video end to end
- [ ] Drive sharing set to "anyone with the link"; test in a private window
- [ ] `video_url.txt` has exactly one line
- [ ] `workbook.html` starts with `<!DOCTYPE html>`
- [ ] Autograder passes on Gradescope
- [ ] Reserve time for peer grading the following week
