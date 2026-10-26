# NFL-Outcome-Predictor

Predicts the winner of NFL regular-season games from each team's recent offensive and defensive stats, using a scikit-learn neural network.

## Results

Trained on the 2012–2023 regular seasons and tested on the held-out **2024 season**:

| Model | 2024 accuracy | Notes |
|---|---|---|
| Always pick the home team (baseline) | 52.6% | Home teams won 52.6% of 2024 games |
| Random Forest | 52.6% | No better than the baseline |
| **MLP neural network** | **58.5%** | ROC-AUC 0.62, precision 0.58 |

To check that the result wasn't a one-season fluke, the MLP was also run with **walk-forward validation**: train on every season before year *N*, test on year *N*, for 2019–2024. Mean accuracy across those six seasons was **55.0%**, ranging from 52.0% to 58.5%.

(Each game appears once from each team's perspective, so a season's test set holds about twice as many rows as there were games.)

## How it works

- **Data:** weekly team offense and defense stats for 13 regular seasons (2012–2024, 3,391 games). Offense and defense tables are merged into one row per team per game, then paired with the opponent's row.
- **Features (33):** 8-game rolling averages of 14 stats for both the team and its opponent: total yards, completion %, interception rate, yards per attempt and per carry, passing/rushing TD rates, yards per touch, 3rd/4th-down conversion rates, takeaway, fumble and sack rates. Plus team, opponent, home/away codes and games played this season. Rolling averages use only *prior* games (shifted by one) so the model never sees the game it's predicting.
- **Model:** a `ColumnTransformer` (median imputation and scaling for numeric features, one-hot encoding for team codes) feeding an `MLPClassifier` with hidden layers (128, 64) and early stopping. Seeds are fixed (`random_state=42`), so results are reproducible.

## What I tried

- **Fixed data leakage.** An earlier version fed the model same-game box-score stats (that game's completion %, total yards, and so on), which aren't known before kickoff. That leaked each game's outcome into its own prediction and inflated accuracy. Those columns were removed, and the model now uses only rolling averages of *prior* games.
- **Recency-weighted (EWM) averages** instead of a flat 8-game window: worse (55.7% → 54.6% accuracy, AUC 0.606 → 0.594), so the flat window stayed.
- **Opponent-adjusted offensive stats:** roughly neutral, so left out by default (still available in `utilities.py`).
- **Elo ratings** (simple win/loss update): worse (54.4% accuracy, AUC 0.562), so left out. A margin-of-victory version may be worth trying later.

(Comparison numbers are from earlier test runs recorded in the code comments.)

## Files

- `stats.py` loads and merges the data, builds the features, and trains and evaluates the models.
- `utilities.py` holds the helpers: safe division, home/away and winner labels, rolling averages, and walk-forward evaluation.

## Running it

```bash
pip install -r requirements.txt
python stats.py
```

The stat CSVs (`weekly_team_stats_offense.csv`, `weekly_team_stats_defense.csv`) aren't committed because of their size. Put them in an `archive/` folder and update the two paths at the top of `stats.py`.

## Tools

Python, pandas, NumPy, scikit-learn
