# Predicting F1 Pit Stops

**Competition:** [Predicting F1 Pit Stops](https://www.kaggle.com/competitions/playground-series-s6e5)

A binary classification project predicting whether a Formula 1 driver will pit on the next lap. Submissions are evaluated on area under the ROC curve between the predicted probability and the observed target `PitNextLap`.

## Dataset

```bash
kaggle competitions download -c playground-series-s6e5
```

- Training samples: 439,140
- Target classes: 0/No pit (80%), 1/Pit next lap (20%)
- Features: 12 total
  - Numerical: 8 (`Cumulative_Degradation`, `LapNumber`, `LapTime (s)`, `LapTime_Delta`, `Position`, `Position_Change`, `RaceProgress`, `TyreLife`)
  - Nominal: 2 (`Compound`, `Race`)
  - Ordinal: 3 (`PitStop`, `Stint`, `Year`)
  - High-cardinality: 1 (`Driver`, 887 unique drivers)
- Missing values: none

## Results

The Kaggle submission achieved a private score of `0.94999`, compared to the [leaderboard](https://www.kaggle.com/competitions/playground-series-s6e5/leaderboard) top score of `0.95503`.

Models ranked by test ROC AUC (80/20 train-test split):

| Model | ROC AUC | Train time (s) |
|-------|---------|-----------------|
| LightGBM (Tuned) | 0.951 | 2058.8 |
| CatBoost | 0.949 | 105.8 |
| XGBoost | 0.948 | 8.9 |
| LightGBM | 0.944 | 8.1 |
| Random Forest | 0.944 | 229.3 |
| Gradient Boosting | 0.929 | 289.2 |
| AdaBoost | 0.907 | 63.4 |
| Logistic Regression | 0.856 | 60.7 |
| Decision Tree | 0.766 | 22.2 |

**Best model configuration (LightGBM):**
- `n_estimators`: 759
- `num_leaves`: 116
- `learning_rate`: 0.04236
- `subsample`: 0.7976
- `colsample_bytree`: 0.5233
- `min_child_samples`: 93
- `reg_alpha`: 1.08e-04
- `reg_lambda`: 3.7998
