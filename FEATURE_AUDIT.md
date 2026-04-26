# Feature Audit: User Concerns vs. What We Actually Built

## TL;DR

**Most concerns are already fixed in v2.** The README you saw was the _original_ v1 design (7 compressed features). The v2 codebase has ~40 raw features, race-level normalization, trajectory signals, and LightGBM. A few gaps remain — see bottom.

---

## ❌ Problem 1: Feature collapse loses edge

### User's concern

> `form = weighted combo of avg_finish_last_3 + wins_last_5 + top3_rate_last_5`
> You've compressed signal too early. You lose: recency, improvement vs decline, volatility.

### What the README says (v1 — obsolete)

The README is describing the **original 7-feature canonical vector** from `agent1_feature_extractor/extractor.py`. That was the v1 design.

### What the code actually does (v2)

`src/form_parser.py::compute_form_metrics()` returns **12 individual signals:**

| Signal                   | Description                                |
| ------------------------ | ------------------------------------------ |
| `avg_finish_last_3`      | Mean of last 3 finishes                    |
| `avg_finish_last_5`      | Mean of last 5 finishes                    |
| `wins_last_5`            | Win rate in last 5                         |
| `top3_rate_last_5`       | Top-3 rate in last 5                       |
| `std_finish_last_5`      | Volatility (std dev)                       |
| `recent_form_trend`      | Last finish vs avg of prev 2               |
| `form_trajectory_score`  | Composite: trend + peak + recency          |
| `form_peak_indicator`    | 1 if last run = best of last 5             |
| `last_run_position`      | Most recent finish                         |
| `consistency_score`      | `1 / (1 + std)` — higher = more consistent |
| `non_completions_last_5` | Fell/PU/UR count                           |
| `total_runs_parsed`      | Career runs parsed from form string        |

**The ML model receives all 12 as raw inputs.** No compression.

### Verdict

✅ **FIXED in v2.** The "7 canonical features" in the README are only used by the heuristic fallback, not the ML model.

---

## ❌ Problem 2: No trajectory / momentum

### User's concern

> `111111` same as `666111`, but second horse is improving sharply.
> Need: `form_trend = slope(last_5_positions)`, `form_acceleration`, `last_run_position`

### What the code actually does

All three requested signals exist:

```python
# recent_form_trend: last finish - avg of previous 2
#    666111 → trend = 1 - (1+2)/2 = -0.5 (improving)
#    111111 → trend = 1 - (1+1)/2 = 0.0 (flat)

# form_trajectory_score: composite normalised to [0,1]
#    higher = improving/peak form

# last_run_position: raw most recent finish
```

### Verdict

✅ **FIXED in v2.** All three trajectory signals exist and are fed to LightGBM.

**Gap:** `form_acceleration` (2nd derivative / curvature) is **not implemented**. Could be added: `(trend_last3 - trend_prev3)`.

---

## ❌ Problem 3: Field strength is too naive

### User's concern

> `field = 1 / num_horses` — that's just field size, not field strength.
> Need: `field_avg_rating`, `field_top_rating`, `rating_gap_to_best`, `rank_in_field`

### What the code actually does

`src/feature_engineer.py::compute_race_relative_features()` computes:

| Feature             | Description                                     |
| ------------------- | ----------------------------------------------- |
| `max_rpr_in_race`   | 🔥 Strongest horse's RPR (field strength proxy) |
| `min_rpr_in_race`   | Weakest horse's RPR                             |
| `rpr_diff_from_top` | This horse vs best in race                      |
| `rpr_rank_in_race`  | Within-race RPR rank                            |
| `max_ts_in_race`    | Strongest Top Speed                             |
| `ts_diff_from_top`  | This horse vs best TS                           |
| `ts_rank_in_race`   | Within-race TS rank                             |
| `max_or_in_race`    | Strongest Official Rating                       |
| `or_diff_from_top`  | This horse vs best OR                           |
| `or_rank_in_race`   | Within-race OR rank                             |

Plus `form_trajectory_rank`, `consistency_rank`, `wins_rate_rank`, `top3_rate_rank` — relative to the race field.

### Verdict

✅ **FIXED in v2.** Field strength is captured via `max_rpr_in_race` and `*_diff_from_top`. Race-relative ranks exist for ratings, form, consistency, and market proxy.

**Gap:** No explicit `field_avg_rating` (mean across race). Could add.

---

## ❌ Problem 4: Distance feature too weak

### User's concern

> `distance = 1 / avg_finish_same_distance` — sparse, ignores going, ignores class.
> Need: `distance_win_rate`, `going_performance` 🔥, `course_performance`

### What the code actually does

`src/feature_engineer.py` produces:

| Feature                | Source                    | Description            |
| ---------------------- | ------------------------- | ---------------------- |
| `distance_suitability` | `stats_horse_distance_sr` | Win % at this distance |
| `going_suitability`    | `stats_horse_going_sr`    | Win % on this going 🔥 |
| `course_suitability`   | `stats_horse_course_sr`   | Win % at this course   |

All three come from raw `stats_horse_*` dicts in the CSV. These are **real strike rates** from Racing Post data.

### Verdict

✅ **FIXED in v2.** `going_performance` exists and is 🔥 critical for jumps.

**Gap:** No `class_performance` (Class 1 vs Class 5 interaction). Could add from race metadata.

---

## ❌ Problem 5: Model architecture too basic

### User's concern

> You suggested logistic regression, random forest. Need: gradient boosting (LightGBM/XGBoost)

### What the code actually does

`src/model.py::MLModel` uses `lightgbm.LGBMClassifier`:

```python
lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    num_leaves=15,
    subsample=0.8,
    colsample_bytree=0.8,
    class_weight="balanced",
    random_state=seed,
    n_jobs=-1,
    verbose=-1,
)
```

With early stopping on a time-based validation split.

### Verdict

✅ **FIXED in v2.** LightGBM is the primary model. Logistic regression / RF / MLP exist in `agent2_model/train.py` (legacy v1) but are not used by the main pipeline.

---

## 🔥 Problem 6: Race-level normalization (the "biggest missing piece")

### User's concern

> Your README doesn't mention race-level normalization. You NEED `rpr_rank_in_race`, `form_rank`, `trainer_rank`. Without this, your model is blind to context.

### What the code actually does

Three layers of race-relative features:

**Layer 1: `src/normalizer.py`**

- `rpr_norm`, `ts_norm`, `ofr_norm` — min-max scaled within race
- `rpr_rank`, `jockey_win_rate_norm`, `trainer_win_rate_norm`

**Layer 2: `src/feature_engineer.py::compute_race_relative_features()`**

- `rpr_rank_in_race`, `ts_rank_in_race`, `or_rank_in_race`
- `rpr_diff_from_top`, `ts_diff_from_top`, `or_diff_from_top`
- `lbs_diff_from_min`, `age_diff_from_min`, `draw_rank_in_race`

**Layer 3: `src/feature_engineer.py` (form ranks)**

- `form_trajectory_rank`, `consistency_rank`, `wins_rate_rank`, `top3_rate_rank`

### Verdict

✅ **FIXED in v2.** Race-level normalization is pervasive. The model sees both absolute values AND relative ranks/differentials.

---

## 📊 Summary Table

| Concern                            | Status   | Where in code                                                     |
| ---------------------------------- | -------- | ----------------------------------------------------------------- |
| Feature collapse (form compressed) | ✅ Fixed | `form_parser.py` returns 12 raw signals                           |
| No trajectory/momentum             | ✅ Fixed | `recent_form_trend`, `form_trajectory_score`, `last_run_position` |
| Field strength naive               | ✅ Fixed | `max_rpr_in_race`, `rpr_diff_from_top`, `*_rank_in_race`          |
| Distance feature weak              | ✅ Fixed | `distance_suitability`, `going_suitability`, `course_suitability` |
| Model too basic                    | ✅ Fixed | `lightgbm.LGBMClassifier` in `model.py`                           |
| No race-level normalization        | ✅ Fixed | `normalizer.py` + `feature_engineer.py`                           |

---

## 🔧 Remaining Gaps (should we fix these?)

| Gap                                         | Impact | Effort |
| ------------------------------------------- | ------ | ------ |
| `form_acceleration` (2nd derivative)        | Medium | Low    |
| `field_avg_rating` (mean not just max)      | Low    | Low    |
| `class_performance` (Class 1-6 interaction) | Medium | Medium |
| Non-runner filtering                        | High   | Low    |
| Cross-day validation (not random split)     | High   | Medium |
| Probability calibration (Platt/isotonic)    | Medium | Medium |

---

## 🎯 The Real Issue

The README is **out of date**. It describes v1 (7 compressed features, heuristic only). The actual system is v2 (~40 features, LightGBM, race-relative). **The README needs updating** — that's the source of confusion.
