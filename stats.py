from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import pandas as pd
from utilities import *
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score, classification_report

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
    suffixes = ("", "_opp")
)

cols = pd.DataFrame({ # List of cols for filtering
    "Column": game_stats.columns,
    "Type": game_stats.dtypes.astype(str).values
})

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

# Creating predictors for opponont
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

game_stats_12 = game_stats[game_stats["season"] == 2012].copy()
game_stats_12.reset_index(drop=True)

cols = pd.DataFrame({ # List of cols for filtering
    "Column": game_stats.columns,
    "Type": game_stats.dtypes.astype(str).values
})


### ML Training ###
predictors = [
    "team_code", "third_down_rate", "fourth_down_rate", "pick_rate", "def_int_rate", "fumble_rate", "sack_rate",
    "total_off_yards", "comp_pct", "int_pct", "ypa", "ypc", "pass_td_pct", "rush_td_pct", "yptouch", 
    "opp_code", "third_down_rate_opp", "fourth_down_rate_opp", "pick_rate_opp", "def_int_rate_opp", "fumble_rate_opp", "sack_rate_opp",
    "total_off_yards_opp", "comp_pct_opp", "int_pct_opp", "ypa_opp", "ypc_opp", "pass_td_pct_opp", "rush_td_pct_opp", "yptouch_opp",
    "home_team_code", "away_team_code"
]

grouped_games = game_stats.groupby("team")
group = grouped_games.get_group("ARI")

cols = ["total_off_yards", "comp_pct", "int_pct", "ypa", "ypc", "pass_td_pct", "rush_td_pct", "yptouch", 
    "total_off_yards_opp", "comp_pct_opp", "int_pct_opp", "ypa_opp", "ypc_opp", "pass_td_pct_opp", "rush_td_pct_opp", "yptouch_opp",
    "third_down_rate", "fourth_down_rate", "pick_rate", "def_int_rate", "fumble_rate", "sack_rate",
    "third_down_rate_opp", "fourth_down_rate_opp", "pick_rate_opp", "def_int_rate_opp", "fumble_rate_opp", "sack_rate_opp"]
new_cols = [f"{c}_rolling" for c in cols]

games_rolling = game_stats.groupby("team").apply(lambda x: rolling_averages(x, cols, new_cols), include_groups=False)
games_rolling = games_rolling.droplevel("team")
games_rolling.index = range(games_rolling.shape[0])
games_rolling = games_rolling.loc[:, ~games_rolling.columns.duplicated(keep="first")]

# NN
features = predictors + new_cols # Pick features for NN
features = [c for c in features if c in games_rolling.columns]
target = "home_winner" # Pick target

data = games_rolling.dropna(subset=target).copy()
train = data[data["season"] < 2024].copy()
test = data[data["season"] == 2024].copy()

# Seperate numeric and catagorical code features
cat_cols = [c for c in features if c.endswith("_code")] # To be one-hot encoded
num_cols = [c for c in features if c not in cat_cols]

preprocess = ColumnTransformer( # Fill in missing numeric values and scale
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols), # One-hot encode so cat # doesn't affect model
    ],
    remainder="drop"
)

mlp = MLPClassifier(
    hidden_layer_sizes=(128,64),
    activation="relu", # ReLU for nonlinearity
    alpha=1e-4, # L2 to reduce overfitting
    learning_rate_init=1e-3,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=15,
    random_state=42
)

pipe = Pipeline([ # Create end-to-end pipeline to avoid leakage
    ("prep", preprocess),
    ("clf", mlp)
])

x_train, y_train = train[features], train[target].astype(int)
x_test, y_test = test[features], test[target].astype(int)

pipe.fit(x_train, y_train)

pred = pipe.predict(x_test)
proba = pipe.predict_proba(x_test)[:, 1]

print(f"Accuracy: {accuracy_score(y_test, pred)}")
print(f"Precision: {precision_score(y_test, pred)}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba)}")
print(classification_report(y_test, pred))

