import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score

def safe_div(a, b):
    return a / b.replace(0, np.nan)

def add_home_away_team(game_stats):
    home_flags = [c for c in ["home_win", "home_loss", "home_tie"] if c in game_stats.columns]
    away_flags = [c for c in ["away_win", "away_loss", "away_tie"] if c in game_stats.columns]

    game_stats["home_team"]      = np.where(game_stats[home_flags].sum(axis=1) > 0, game_stats["team"], game_stats["opponent"])
    game_stats["home_team_code"] = np.where(game_stats[home_flags].sum(axis=1) > 0, game_stats["team_code"], game_stats["opp_code"])
    game_stats["away_team"]      = np.where(game_stats[away_flags].sum(axis=1) > 0, game_stats["team"], game_stats["opponent"])
    game_stats["away_team_code"] = np.where(game_stats[away_flags].sum(axis=1) > 0, game_stats["team_code"], game_stats["opp_code"])

def add_points_and_winner(game_stats):
    game_stats["points"] = game_stats["total_off_points"] + game_stats["total_def_points_opp"]
    game_stats["points_opp"] = game_stats["total_def_points"] + game_stats["total_off_points_opp"]
    game_stats["point_diff"] = game_stats["points"] - game_stats["points_opp"] # Positive number means team wins, negative number means opponent wins

    game_stats["winning_team"] = np.where(game_stats["point_diff"] > 0, game_stats["team"], game_stats["opponent"])
    game_stats["winning_team_code"] = np.where(game_stats["point_diff"] > 0, game_stats["team_code"], game_stats["opp_code"])
    game_stats["home_winner"] = np.where(game_stats["home_team_code"] == game_stats["winning_team_code"], 1, 0) # If the home team wins: 1, if home team loses: 0

def rolling_averages(group, cols, new_cols, lookback=8): # Compute rolling averages for up to last 'lookback' games for better precision
    group = group.sort_values(["season", "week"])
    prior = group[cols].shift(1)
    rolling_stats = prior.rolling(lookback, min_periods=1).mean()
    group[new_cols] = rolling_stats
    
    mask = rolling_stats.notna().any(axis=1)
    out = pd.concat([group, rolling_stats], axis=1)[mask]

    return out

def make_predictions(rf, game_stats, predictors):
    train = game_stats[game_stats["season"] < 2024]
    test = game_stats[game_stats["season"] == 2024]
    rf.fit(train[predictors], train["home_winner"])
    preds = rf.predict(test[predictors])
    combined = pd.DataFrame(dict(actual=test["home_winner"], prediction=preds))
    precision = precision_score(test["home_winner"], preds)

    return combined, precision