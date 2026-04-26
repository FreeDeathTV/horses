# Horse Racing Top-3 Predictor

A high-signal machine-learning system for predicting Top-3 finishes in horse races.

This project uses ~40 engineered features, race-level normalization, and LightGBM to produce a probability of finishing in the Top 3 for each horse. The system has a dual architecture: an improved heuristic fallback (zero training data) and a trainable LightGBM model (when results are available).

## Objective

Predict: `top3_finish = 1` if the horse finishes 1st/2nd/3rd, else 0

## Architecture Overview

### Agent 1 — Feature Factory

Transforms raw racecard data into ~40 individual signals (not compressed). Signals include form trajectory, race-relative ratings, jockey/trainer stats, going performance, and more.

### Agent 2 — Predictor

Dual architecture:

- **HeuristicModel**: Rule-based, inspectable, requires zero training
- **MLModel**: LightGBM trained on actual results, auto-fallback when untrained

## Key Features

### Form Signals (12 features)

- `avg_finish_last_3`, `avg_finish_last_5`, `wins_last_5`, `top3_rate_last_5`
- `std_finish_last_5`, `consistency_score`
- `recent_form_trend`, `form_trajectory_score`, `form_peak_indicator`
- `last_run_position`, `non_completions_last_5`, `total_runs_parsed`

### Race-Relative Context (14 features)

- `rpr_rank_in_race`, `ts_rank_in_race`, `or_rank_in_race`
- `rpr_diff_from_top`, `ts_diff_from_top`, `or_diff_from_top`
- `max_rpr_in_race`, `max_ts_in_race`, `max_or_in_race`
- `lbs_diff_from_min`, `age_diff_from_min`, `draw_rank_in_race`
- `form_trajectory_rank`, `consistency_rank`, `wins_rate_rank`, `top3_rate_rank`

### Jockey / Trainer (10 features)

- `jockey_win_rate`, `trainer_win_rate`
- `jockey_win_rate_last14`, `trainer_win_rate_last14`
- `jockey_win_rate_ovr_pct`, `trainer_win_rate_ovr_pct`
- `jockey_profit_last14`, `trainer_profit_last14`
- Normalized within race

### Suitability (3 features)

- `course_suitability`: win % at this course
- `going_suitability`: win % on this going
- `distance_suitability`: win % at this distance

### Market Proxy (2 features)

- `market_proxy_score`: composite of trainer/jockey/momentum signals
- `market_proxy_rank`: within-race market rank

### Other (4+ features)

- `text_sentiment`, `text_going_score`, `text_pace_flag`
- `layoff_sharp`, `layoff_ideal`, `layoff_okay`, `layoff_fitness_risk`
- `wind_surgery_flag`, `headgear_change_flag`
- `is_mare`, `is_filly`

## Model

**Primary: LightGBM** (LGBMClassifier)

- 500 estimators, learning_rate=0.05, max_depth=4
- Early stopping on time-based race-level validation split
- class_weight="balanced" for winner rarity

**Fallback: HeuristicModel**

- Weighted rule-based scoring when ML is untrained
- Temperature-scaled softmax for within-race probabilities

## Evaluation

- AUC (ranking quality)
- Log Loss (probability calibration)
- Brier Score (probability accuracy)
- Top-1 accuracy (winner picked)
- Top-3 accuracy (pick placed)
- Probability spread (discrimination power)

## Results

With 5 races (36 horses) of training data:

- Top-1 accuracy: 75%
- Top-3 accuracy: 42.9%
- Probability spread: 0.075

## Usage

```bash
# Rebuild training data after adding new results
python src/pipeline.py --mode train --results data/processed/manual_results.json --train-out data/processed/train.parquet

# Retrain model
python src/trainer.py --train data/processed/train.parquet --model models/racing_lgbm.pkl --target is_winner

# Score racecard with ML model
python src/pipeline.py --mode predict --raw-dir data/raw --pattern 2026-04-18.csv --model models/racing_lgbm.pkl --out data/processed/racecard_ml.parquet

# Evaluate accuracy
python src/pipeline.py --mode evaluate --results data/processed/manual_results.json --out data/processed/racecard_ml.parquet
```

## Folder Structure

```
/data
  raw/
  processed/
  manual_results.json

/src
  data_cleaner.py
  feature_engineer.py
  form_parser.py
  market_proxy.py
  model.py
  normalizer.py
  pipeline.py
  race_analyzer.py
  results_ingester.py
  text_processor.py
  trainer.py

/agent1_feature_extractor (legacy v1)
  extractor.py
  schema.json

/agent2_model (legacy v1)
  train.py
  predict.py

/models
  racing_lgbm.pkl
  racing_lgbm.metrics.json

/notebooks
  exploration.ipynb
  evaluation.ipynb
```
