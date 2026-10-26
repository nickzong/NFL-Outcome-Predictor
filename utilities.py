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
    game_stats["point_diff"] = game_stats["points"] - game_stats["points_opp"]  # Positive number means team wins, negative number means opponent wins

    game_stats["winning_team"] = np.where(game_stats["point_diff"] > 0, game_stats["team"], game_stats["opponent"])
    game_stats["winning_team_code"] = np.where(game_stats["point_diff"] > 0, game_stats["team_code"], game_stats["opp_code"])
    game_stats["home_winner"] = np.where(game_stats["home_team_code"] == game_stats["winning_team_code"], 1, 0)  # If the home team wins: 1, if home team loses: 0

def rolling_averages(group, cols, new_cols, lookback=8):  # Compute rolling averages for up to last 'lookback' games for better precision
    group = group.sort_values(["season", "week"])
    prior = group[cols].shift(1)
    rolling_stats = prior.rolling(lookback, min_periods=1).mean()
    group[new_cols] = rolling_stats
    mask = rolling_stats.notna().any(axis=1)
    out = pd.concat([group, rolling_stats], axis=1)[mask]

    return out

def ewm_averages(group, cols, new_cols, span=8):
    """Recency-weighted version of rolling_averages: an exponentially weighted
    mean of each stat, still using only STRICTLY PRIOR games (shift(1) first,
    same leakage guard as rolling_averages). Recent games count more than
    older ones, which tends to track a team's current form a bit better than
    a flat window average.
    """
    group = group.sort_values(["season", "week"])
    prior = group[cols].shift(1)
    ewm_stats = prior.ewm(span=span, min_periods=1).mean()
    group[new_cols] = ewm_stats
    mask = ewm_stats.notna().any(axis=1)
    out = pd.concat([group, ewm_stats], axis=1)[mask]

    return out

def add_opponent_adjusted_features(game_stats, off_cols, league_avg=None):
    """Builds matchup-adjusted features for each stat in off_cols, e.g. for
    'total_off_yards_rolling':

        adjusted = team_off_rolling + opp_allowed_rolling - league_avg

    where:
      - team_off_rolling      = the team's own rolling offensive stat
                                 (already in `<stat>_rolling`)
      - opp_allowed_rolling   = what THIS opponent's defense has allowed on
                                 average (already computed as
                                 `<stat>_opp_rolling`, since the opponent's
                                 raw per-game stat, rolled and grouped by
                                 the team that ALLOWED it, is exactly
                                 "average allowed")
      - league_avg            = the stat's overall average across the
                                 dataset, used as a common reference point

    This needs the OPPONENT's own '<stat>_opp_rolling' value (i.e. what this
    week's opponent typically allows), which isn't on the team's row yet —
    it's on the opponent's row for the same game_id. So we self-merge once
    to pull it across.
    """
    opp_allowed_cols = [f"{c}_opp_rolling" for c in off_cols]
    lookup = game_stats[["game_id", "team"] + opp_allowed_cols].rename(
        columns={"team": "opponent", **{c: f"opp_allows_{c}" for c in opp_allowed_cols}}
    )
    merged = game_stats.merge(lookup, on=["game_id", "opponent"], how="left")

    if league_avg is None:
        league_avg = {c: game_stats[f"{c}_rolling"].mean() for c in off_cols}

    adj_cols = []
    for c in off_cols:
        team_stat = f"{c}_rolling"
        opp_allows = f"opp_allows_{c}_opp_rolling"
        adj_col = f"{c}_adj"
        merged[adj_col] = merged[team_stat] + merged[opp_allows] - league_avg[c]
        adj_cols.append(adj_col)

    return merged, adj_cols, league_avg

def compute_elo(game_stats, k=20, home_adv=65, base=1500):
    """Standard incremental Elo rating, using margin-of-victory implicitly
    through win/loss only (kept simple on purpose). Returns one row per
    game_id with each side's PRE-game rating -- the rating BEFORE that
    game's result is applied -- so using it as a feature is not leakage:
    it only reflects information from strictly earlier games.
    """
    games = (
        game_stats[game_stats["team"] == game_stats["home_team"]]
        [["game_id", "season", "week", "home_team", "away_team", "point_diff"]]
        .drop_duplicates("game_id")
        .sort_values(["season", "week"])
    )

    elo = {}
    records = []
    for row in games.itertuples(index=False):
        home, away = row.home_team, row.away_team
        elo_home = elo.get(home, base)
        elo_away = elo.get(away, base)
        records.append((row.game_id, elo_home, elo_away))

        expected_home = 1 / (1 + 10 ** (-((elo_home + home_adv) - elo_away) / 400))
        if row.point_diff > 0:
            actual_home = 1.0
        elif row.point_diff < 0:
            actual_home = 0.0
        else:
            actual_home = 0.5

        elo[home] = elo_home + k * (actual_home - expected_home)
        elo[away] = elo_away + k * ((1 - actual_home) - (1 - expected_home))

    return pd.DataFrame(records, columns=["game_id", "elo_home_pre", "elo_away_pre"])

def add_elo_features(game_stats, k=20, home_adv=65, base=1500):
    elo_df = compute_elo(game_stats, k=k, home_adv=home_adv, base=base)
    merged = game_stats.merge(elo_df, on="game_id", how="left")
    is_home = merged["team"] == merged["home_team"]
    merged["team_elo_pre"] = np.where(is_home, merged["elo_home_pre"], merged["elo_away_pre"])
    merged["opp_elo_pre"] = np.where(is_home, merged["elo_away_pre"], merged["elo_home_pre"])
    return merged

def walk_forward_eval(pipe_factory, data, features, target, seasons):
    """Trains on every season before `test_year` and tests on `test_year`,
    for each year in `seasons`. Returns a DataFrame of per-year metrics so a
    single lucky/unlucky season doesn't get mistaken for a real improvement.
    """
    rows = []
    for test_year in seasons:
        train = data[data["season"] < test_year]
        test = data[data["season"] == test_year]
        if train.empty or test.empty:
            continue
        pipe = pipe_factory()
        pipe.fit(train[features], train[target])
        preds = pipe.predict(test[features])
        rows.append({
            "season": test_year,
            "accuracy": accuracy_score(test[target], preds),
            "precision": precision_score(test[target], preds),
            "n_test": len(test),
        })
    return pd.DataFrame(rows)

def make_predictions(rf, game_stats, predictors):
    train = game_stats[game_stats["season"] < 2024]
    test = game_stats[game_stats["season"] == 2024]
    rf.fit(train[predictors], train["home_winner"])
    preds = rf.predict(test[predictors])
    combined = pd.DataFrame(dict(actual=test["home_winner"], prediction=preds))
    precision = precision_score(test["home_winner"], preds)

    return combined, precision