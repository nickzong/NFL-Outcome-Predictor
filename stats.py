from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
import numpy as np
import pandas as pd
from utilities import *
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score, classification_report, f1_score

#compare defnese performance compared to position (wr depth, te, rb)

### Data Set Up ###
team_off_path = "/Users/nzong/nfl stats/archive/weekly_team_stats_offense.csv"
team_def_path = "/Users/nzong/nfl stats/archive/weekly_team_stats_defense.csv"

team_off = pd.read_csv(team_off_path)
team_def = pd.read_csv(team_def_path)

# Keep only regular season games
team_off = team_off[team_off["season_type"] == "REG"].copy()
team_def = team_def[team_def["season_type"] == "REG"].copy()

# Create data set with all off and def stats for teams
keys = ["game_id", "season", "week", "team"]
def_cols = ["interception", "sack", "defense_snaps"]

team_stats = team_off.merge(
    team_def[keys + def_cols],
    on=keys,
    how="left",
    validate="one_to_one",
    suffixes=("", "_def")
)

# Create game stats by matching up teams
game_stats = pd.merge(
    team_stats,
    team_stats,
    on=["season", "week", "game_id"],
    suffixes=("", "_opp")
)

# Remove duplicates & rename
game_stats = game_stats[game_stats["team"] != game_stats["team_opp"]].copy()
game_stats = game_stats.rename(columns={"team_opp": "opponent"})

prefixes = ("total_tds", "total_off_yards", "ypc", "ypa",
"home_win", "home_loss", "home_tie", "away_win", "away_loss", "away_tie",
"total_off_points", "total_def_points",
"comp_pct", "int_pct", "pass_td_pct", "rush_td_pct",
"third_down_converted", "third_down_failed", "fourth_down_converted", "fourth_down_failed",
"fumble", "yptouch", "interception", "sack", "defense_snaps")
always = ["game_id", "season", "week", "team", "opponent"]
keep = [c for c in always if c in game_stats.columns] + [c for c in game_stats.columns if c.startswith(prefixes)]
game_stats = game_stats[keep].copy()

# Creating predictors for team
game_stats["team_code"] = game_stats["team"].astype("category").cat.codes

total_thirds = game_stats["third_down_converted"] + game_stats["third_down_failed"]
game_stats["third_down_rate"] = safe_div(game_stats["third_down_converted"], total_thirds)
total_fourths = game_stats["fourth_down_converted"] + game_stats["fourth_down_failed"]
game_stats["fourth_down_rate"] = safe_div(game_stats["fourth_down_converted"], total_fourths)

game_stats["pick_rate"] = safe_div(game_stats["interception"], game_stats["defense_snaps"])
game_stats["def_int_rate"] = safe_div(game_stats["interception_def"], game_stats["defense_snaps"])
game_stats["fumble_rate"] = safe_div(game_stats["fumble"], game_stats["defense_snaps"])
game_stats["sack_rate"] = safe_div(game_stats["sack"], game_stats["defense_snaps"])

# Creating predictors for opponent
game_stats["opp_code"] = game_stats["opponent"].astype("category").cat.codes

total_thirds = game_stats["third_down_converted_opp"] + game_stats["third_down_failed_opp"]
game_stats["third_down_rate_opp"] = safe_div(game_stats["third_down_converted_opp"], total_thirds)
total_fourths = game_stats["fourth_down_converted_opp"] + game_stats["fourth_down_failed_opp"]
game_stats["fourth_down_rate_opp"] = safe_div(game_stats["fourth_down_converted_opp"], total_fourths)

game_stats["pick_rate_opp"] = safe_div(game_stats["interception_opp"], game_stats["defense_snaps_opp"])
game_stats["def_int_rate_opp"] = safe_div(game_stats["interception_def_opp"], game_stats["defense_snaps_opp"])
game_stats["fumble_rate_opp"] = safe_div(game_stats["fumble_opp"], game_stats["defense_snaps_opp"])
game_stats["sack_rate_opp"] = safe_div(game_stats["sack_opp"], game_stats["defense_snaps_opp"])

# Creating game stats
add_home_away_team(game_stats)
add_points_and_winner(game_stats)

### games played so far this season -- CONFIRMED WIN in testing (acc 0.557 -> 0.585,
### AUC 0.606 -> 0.625 over the leak-fixed baseline). Lets the model discount
### rolling stats built on only 1-2 games of history early in a season.
game_stats = game_stats.sort_values(["team", "season", "week"])
game_stats["games_played_this_season"] = game_stats.groupby(["team", "season"]).cumcount()

### ML Training ###
predictors = [
    "team_code", "third_down_rate", "fourth_down_rate", "pick_rate", "def_int_rate", "fumble_rate", "sack_rate",
    "total_off_yards", "comp_pct", "int_pct", "ypa", "ypc", "pass_td_pct", "rush_td_pct", "yptouch",
    "opp_code", "third_down_rate_opp", "fourth_down_rate_opp", "pick_rate_opp", "def_int_rate_opp", "fumble_rate_opp", "sack_rate_opp",
    "total_off_yards_opp", "comp_pct_opp", "int_pct_opp", "ypa_opp", "ypc_opp", "pass_td_pct_opp", "rush_td_pct_opp", "yptouch_opp",
    "home_team_code", "away_team_code"
]
# NOTE: `predictors` is kept only as a reference list of raw, same-game columns.
# It is intentionally NOT included in `features` below -- those columns leaked
# the game's own outcome into its own prediction (see: comp_pct/total_off_yards/etc.
# are that game's actual box score, not something known before kickoff).

cols = ["total_off_yards", "comp_pct", "int_pct", "ypa", "ypc", "pass_td_pct", "rush_td_pct", "yptouch",
"total_off_yards_opp", "comp_pct_opp", "int_pct_opp", "ypa_opp", "ypc_opp", "pass_td_pct_opp", "rush_td_pct_opp", "yptouch_opp",
"third_down_rate", "fourth_down_rate", "pick_rate", "def_int_rate", "fumble_rate", "sack_rate",
"third_down_rate_opp", "fourth_down_rate_opp", "pick_rate_opp", "def_int_rate_opp", "fumble_rate_opp", "sack_rate_opp"]
new_cols = [f"{c}_rolling" for c in cols]

# Tried EWM (recency-weighted) here instead of a flat rolling window -- it tested
# WORSE (acc 0.546 vs 0.557, AUC 0.594 vs 0.606) than the flat rolling(8) mean, so
# keeping rolling_averages as the default. Swap to ewm_averages if you want to
# re-test it against a different feature set later.
games_rolling = game_stats.groupby("team").apply(lambda x: rolling_averages(x, cols, new_cols), include_groups=False)
games_rolling = games_rolling.reset_index(level="team")  # NOTE: droplevel() here silently discarded the "team" column entirely
games_rolling.index = range(games_rolling.shape[0])
games_rolling = games_rolling.loc[:, ~games_rolling.columns.duplicated(keep="first")]

# Opponent-adjusted offensive features (adjusts a team's rolling stats by how
# good/bad the defenses they faced have been). Tested roughly NEUTRAL on its
# own (same accuracy, AUC slightly down) and didn't stack well with
# games_played either -- left available (see utilities.add_opponent_adjusted_features)
# but not wired into `features` by default. Worth revisiting with more seasons
# of data or a league_avg computed per-season instead of over the whole dataset.
# games_rolling, adj_cols, _ = add_opponent_adjusted_features(games_rolling, ["total_off_yards", "ypa", "ypc", "comp_pct", "third_down_rate"])
adj_cols = []

# Elo ratings -- tested WORSE on their own (acc 0.544, AUC 0.562 vs 0.606 baseline)
# with the simple win/loss-only update in utilities.compute_elo. Left in
# utilities.py (add_elo_features) in case a margin-of-victory-aware version
# is worth trying later, but not used here since it hurt as implemented.
# game_stats = add_elo_features(game_stats)

# NN
features = ["team_code", "opp_code", "home_team_code", "away_team_code", "games_played_this_season"] + new_cols + adj_cols
features = [c for c in features if c in games_rolling.columns]
target = "home_winner"  # Pick target

data = games_rolling.dropna(subset=target).copy()
train = data[data["season"] < 2024].copy()
test = data[data["season"] == 2024].copy()

# Separate numeric and categorical code features
cat_cols = [c for c in features if c in ("team_code", "opp_code", "home_team_code", "away_team_code")]
num_cols = [c for c in features if c not in cat_cols]

preprocess = ColumnTransformer(  # Fill in missing numeric values and scale
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),  # One-hot encode so cat # doesn't affect model
    ],
    remainder="drop"
)

def make_mlp_pipeline():
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",  # ReLU for nonlinearity
        alpha=1e-4,  # L2 to reduce overfitting
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42
    )
    return Pipeline([
        ("prep", preprocess),
        ("clf", mlp)
    ])

pipe = make_mlp_pipeline()

x_train, y_train = train[features], train[target].astype(int)
x_test, y_test = test[features], test[target].astype(int)

pipe.fit(x_train, y_train)

pred = pipe.predict(x_test)
proba = pipe.predict_proba(x_test)[:, 1]

print("=== MLP (single 2024 holdout) ===")
print(f"Accuracy: {accuracy_score(y_test, pred)}")
print(f"Precision: {precision_score(y_test, pred)}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba)}")
print(classification_report(y_test, pred))

# NOTE on threshold tuning / class_weight="balanced": both are implemented in
# utilities.py / available as sample_weight on .fit(), but be careful with
# naive F1-threshold sweeps on a near-balanced target -- in testing here, the
# "best F1" threshold degenerated into a classifier that just predicts the
# majority class almost every time (99% recall on one class, 2% on the
# other), which LOOKS like an improvement on F1 but is not a usable model.
# If you revisit this, sanity-check the resulting confusion matrix, not just
# the single metric you optimized.

### Walk-forward validation across multiple seasons, not just 2024 ###
print("\n=== MLP walk-forward validation (2019-2024) ===")
wf_results = walk_forward_eval(make_mlp_pipeline, data, features, target, seasons=range(2019, 2025))
print(wf_results.to_string(index=False))
print(f"Mean accuracy across seasons: {wf_results['accuracy'].mean():.4f}")

### RandomForest comparison, on the same leak-free feature set ###
print("\n=== RandomForest comparison (single 2024 holdout) ===")
rf = RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
rf_combined, rf_precision = make_predictions(rf, data.rename(columns={target: "home_winner"}), features)
rf_acc = accuracy_score(rf_combined["actual"], rf_combined["prediction"])
print(f"RandomForest Accuracy: {rf_acc}")
print(f"RandomForest Precision: {rf_precision}")