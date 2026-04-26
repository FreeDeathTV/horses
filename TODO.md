# Horse Racing Top-3 Predictor — TODO

## ✅ Completed (Previous Phases)

- [x] Create project folder structure
- [x] Write requirements.txt, pyproject.toml, .gitignore, Makefile
- [x] Create agent1_feature_extractor, agent2_model
- [x] Create src/ modules: data_cleaner, form_parser, text_processor, feature_engineer, normalizer, race_analyzer, model, pipeline
- [x] Manual ingest of 5 races, train LightGBM, getresults

---

## 🔴 CRITICAL: Data Leakage Fix (In Progress)

### Problem Summary

AUC ~0.985 = model was learning the market (SP), not beating it.

### Files Updated

| File                         | Status  | Notes                                                                                    |
| ---------------------------- | ------- | ---------------------------------------------------------------------------------------- |
| `src/evaluator.py`           | ✅ NEW  | ROI, calibration, edge statistics                                                        |
| `train_from_historical.py`   | ✅ DONE | `--mode pure/market`, PURE_FEATURES/MARKET_FEATURES, all-data training, expanded metrics |
| `predict_with_historical.py` | ✅ DONE | `--mode pure/market`, matching feature extraction, edge computation                      |
| `src/model.py`               | ✅ DONE | ML_FEATURES_PURE/MARKET, compute_edge(), flag_value_bets()                               |
| `src/trainer.py`             | ✅ DONE | `--pure` flag, RICH_FEATURES_PURE/ALL                                                    |
| `DATA_LEAKAGE_FIX.md`        | ✅ DONE | Full documentation                                                                       |

### Next Validation Steps

- [ ] Run `python train_from_historical.py --mode pure` → verify AUC 0.55–0.85
- [ ] Run `python train_from_historical.py --mode market` → verify AUC > 0.90
- [ ] Check feature importance: pure should show form/suitability/jockey on top
- [ ] Run `python predict_with_historical.py --mode pure` on a racecard
- [ ] Test evaluator.py functions with sample data

---

## 📋 Future Work

- [ ] Scale to 100+ races for robust pure model
- [ ] Hyperparameter tuning (Optuna) on pure model only
- [ ] Real-time prediction pipeline with value bet alerts
- [ ] Backtest value bets with level stakes + Kelly criterion
- [ ] Add going/distance interaction features
- [ ] Investigate RPR/TS timing (are they pre-race or post-race?)
