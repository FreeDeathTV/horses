# Data Leakage Fix Documentation

## What Was Wrong

The model had AUC ~0.985 — impossibly high for a real betting model. This indicated **data leakage**: the model was learning post-race information during training.

### Leakage Sources Found

| Feature           | Source                              | Severity |
| ----------------- | ----------------------------------- | -------- |
| `implied_prob`    | `1.0 / sp_decimal` (Starting Price) | CRITICAL |
| `sp_rank_in_race` | Rank of SP within race              | CRITICAL |
| `sp_decimal`      | Raw starting price odds             | CRITICAL |
| `max_sp_in_race`  | Max SP in race                      | CRITICAL |

**Why this is leakage:** SP (Starting Price) is the final market odds after all bets are placed. It encodes near-perfect crowd wisdom. Training on SP is like training on the answer key.

**Additional problem:** `train_from_historical.py` filtered to `df_valid = df[df["sp_decimal"].notna()]`, meaning it **only trained on races where the market already knew the answer**. This further inflated performance.

### RPR / TS Timing Ambiguity

`rpr_norm` and `ts_norm` (race-normalized ratings) may also leak if the RPR/TS values in the CSV are **post-race updated** rather than pre-race. For now we assume pre-race, but monitor feature importance. If these dominate, investigate the data source.

---

## The Fix: Two-Model Architecture

Every model is now trained in one of two explicit modes:

### 1. Pure Model (`*_pure.pkl`) — THE REAL BETTING MODEL

- **NO** `implied_prob`, `sp_rank_in_race`, `sp_decimal`, `max_sp_in_race`
- **NO** `market_proxy_score` / `market_proxy_rank` (strongly correlates with market)
- Uses **ALL** historical data (not just SP-valid rows)
- Expected AUC: **0.60–0.70**
- Expected Top-1 accuracy: **20–35%**
- Use this for **finding edge vs the market**

### 2. Market Model (`*_market.pkl`) — BASELINE ONLY

- Includes all SP-derived features
- Filters to SP-valid rows only
- Expected AUC: **0.95+**
- Use this to **understand market efficiency** and **calibrate expectations**
- **NEVER** bet with this model

---

## How to Use

### Training

```bash
# Pure model (default) — use this for betting
python train_from_historical.py --mode pure --model-type gbm

# Market model — baseline only
python train_from_historical.py --mode market --model-type gbm
```

### Prediction

```bash
# Predict with pure model
python predict_with_historical.py --input racecard.csv --model models/historical_gbm_pure.pkl

# Predict with market model
python predict_with_historical.py --input racecard.csv --model models/historical_gbm_market.pkl --mode market
```

### Pipeline Trainer

```bash
# Pure model (default)
python -m src.trainer --data data/processed/train.parquet --model models/racing_lgbm_pure.pkl --pure

# Market model
python -m src.trainer --data data/processed/train.parquet --model models/racing_lgbm_market.pkl --no-pure
```

---

## Edge Computation

When a pure model predicts on a racecard that has market odds (SP or forecasts), compute **edge**:

```
edge = model_probability - implied_probability
```

| Edge    | Interpretation                       | Action         |
| ------- | ------------------------------------ | -------------- |
| > +0.05 | Model sees value market misses       | **Value bet**  |
| ≈ 0     | Model agrees with market             | No edge — skip |
| < -0.05 | Market knows something model doesn't | **Avoid**      |

Use `src/evaluator.py` functions:

- `compute_edge_stats()` — summary statistics
- `flag_value_bets()` — flag specific horses
- `compute_roi_vs_sp()` — simulate betting returns

---

## Expected Performance

### Pure Model (Healthy)

| Metric             | Expected                                   |
| ------------------ | ------------------------------------------ |
| AUC                | 0.60 – 0.70                                |
| Top-1 accuracy     | 20–35%                                     |
| Log loss           | ~0.50 – 0.60                               |
| Brier score        | ~0.15 – 0.20                               |
| Feature importance | form, suitability, trainer/jockey dominate |

### Market Model (Leakage Confirmed)

| Metric             | Expected                               |
| ------------------ | -------------------------------------- |
| AUC                | 0.95 – 0.99                            |
| Top-1 accuracy     | 60–80%                                 |
| Feature importance | implied_prob, sp_rank_in_race dominate |

### Diagnostic

If your pure model AUC > 0.85, there's still leakage somewhere.
If your market model AUC < 0.90, the market signal is weaker than expected.

---

## Files Changed

| File                         | Change                                                                                        |
| ---------------------------- | --------------------------------------------------------------------------------------------- |
| `train_from_historical.py`   | `--mode` arg, `PURE_FEATURES`/`MARKET_FEATURES`, all-data training for pure, expanded metrics |
| `predict_with_historical.py` | `--mode` arg, matching feature extraction, edge computation                                   |
| `src/model.py`               | `ML_FEATURES_PURE`/`ML_FEATURES_MARKET`, `compute_edge()`, `flag_value_bets()`                |
| `src/trainer.py`             | `--pure` flag, `RICH_FEATURES_PURE`/`RICH_FEATURES_ALL`                                       |
| `src/evaluator.py`           | **NEW** — ROI, calibration, edge statistics                                                   |
| `DATA_LEAKAGE_FIX.md`        | **NEW** — this document                                                                       |

---

## Next Steps

1. **Train both models** and verify AUCs match expectations
2. **Compare feature importances** — pure should show form/suitability/jockey on top
3. **Compute edge** on historical predictions where SP is available
4. **Backtest value bets** — did horses with edge > 0.05 actually outperform?
5. **Scale data collection** — need 100+ races for robust pure model

---

## Key Insight

> **Your model was not broken. It was too good at the wrong task.**
>
> It learned to predict the market, not beat it.
>
> The pure model is humbler but honest. That's where the real edge lives.
