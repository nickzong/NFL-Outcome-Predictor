[README.md](https://github.com/user-attachments/files/32080045/README.md)
# NFL-Outcome-Predictor

A machine learning pipeline that predicts NFL game outcomes from historical team offensive/defensive statistics.

## What it does

- Merges team offensive and defensive stats (regular season only) into a per-game matchup dataset, pairing each team against its opponent.
- Computes engineered features: efficiency metrics (3rd/4th-down conversion rate), defensive metrics (interception/sack/fumble rate), completion percentage, passing/rushing touchdowns, and rolling averages (default 8-game lookback) for both teams and opponents.
- Builds a `scikit-learn` `Pipeline` with a `ColumnTransformer`: median imputation + scaling for numeric features, one-hot encoding for team/categorical features.
- Trains and compares two models: a `RandomForestClassifier` baseline and an `MLPClassifier` (hidden layers `(128, 64)`).
- Evaluates on held-out 2024-season data, reporting accuracy, precision, ROC-AUC, and a full classification report.

## Files

- `stats.py` — data loading/merging, feature engineering, model pipeline, training and evaluation.
- `utilities.py` — helper functions: `safe_div`, `add_home_away_team`, `add_points_and_winner`, `rolling_averages`, `make_predictions`.

## Setup

```bash
pip install -r requirements.txt
python stats.py
```

## Results

<!-- Fill in with the actual metrics from a run, e.g.: -->
<!-- Accuracy: __%  |  Precision: __  |  ROC-AUC: __ -->

## Tools

Python, pandas, scikit-learn
