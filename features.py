"""Step 1: turn the raw NFL schedule into a leak-free feature table (pandas).

The one rule of this file: a game's features may only use games played
BEFORE it. If a game's own result leaks into its own features, the model
looks brilliant in testing and is useless in real life (data leakage).
"""
import nflreadpy as nfl
import pandas as pd

# Per-team stats we compute "going into" each game.
STAT_COLS = ["win_pct", "avg_diff", "last4_diff"]

# The columns the model is allowed to look at.
FEATURES = [
    "home_win_pct", "away_win_pct",          # season-to-date win rate before the game
    "home_avg_diff", "away_avg_diff",        # season-to-date average point margin
    "home_last4_diff", "away_last4_diff",    # average margin over the last 4 games (recent form)
    "rest_diff",                             # home rest days minus away rest days
    "div_game",                              # 1 if both teams are in the same division
]


def load_games(first_season: int, last_season: int) -> pd.DataFrame:
    """One row per completed regular-season game; target column is home_won (1/0)."""
    raw = nfl.load_schedules(list(range(first_season, last_season + 1))).to_pandas()
    games = raw[raw["game_type"] == "REG"]
    games = games.dropna(subset=["home_score", "away_score"])      # drop unplayed games
    games = games[games["home_score"] != games["away_score"]].copy()  # drop the rare tie
    games["home_won"] = (games["home_score"] > games["away_score"]).astype(int)
    return games.sort_values(["season", "week"]).reset_index(drop=True)


def make_team_games(games: pd.DataFrame) -> pd.DataFrame:
    """Reshape to one row per TEAM per game, then compute pre-game stats.

    "Before this game" is done with cumulative sums minus the current game,
    or with shift(1), so the current game never feeds its own features.
    """
    cols = ["game_id", "season", "week", "team", "pts_for", "pts_against"]
    home = games[["game_id", "season", "week", "home_team", "home_score", "away_score"]].copy()
    home.columns = cols
    away = games[["game_id", "season", "week", "away_team", "away_score", "home_score"]].copy()
    away.columns = cols

    long = pd.concat([home, away]).sort_values(["team", "season", "week"]).reset_index(drop=True)
    long["won"] = (long["pts_for"] > long["pts_against"]).astype(int)
    long["diff"] = long["pts_for"] - long["pts_against"]

    g = long.groupby(["team", "season"])
    games_before = g.cumcount()  # how many games this team already played this season

    # Win rate before the game (0.5 = neutral guess in Week 1, when nothing has happened yet)
    long["win_pct"] = ((g["won"].cumsum() - long["won"]) / games_before).where(games_before > 0, 0.5)

    # Average point margin before the game (0 in Week 1)
    long["avg_diff"] = ((g["diff"].cumsum() - long["diff"]) / games_before).where(games_before > 0, 0.0)

    # Recent form: average margin over the previous 4 games. shift(1) pushes everything
    # down one row, so row N only sees games up to N-1.
    long["last4_diff"] = (
        g["diff"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean()).fillna(0.0)
    )
    return long


def build_features(games: pd.DataFrame) -> pd.DataFrame:
    """Attach each side's pre-game stats back onto the one-row-per-game table."""
    long = make_team_games(games)
    out = games
    for side in ("home", "away"):
        stats = long[["game_id", "team", *STAT_COLS]].rename(
            columns={c: f"{side}_{c}" for c in STAT_COLS}
        )
        out = out.merge(
            stats, left_on=["game_id", f"{side}_team"], right_on=["game_id", "team"], how="left"
        ).drop(columns="team")

    out["rest_diff"] = out["home_rest"] - out["away_rest"]
    out["div_game"] = out["div_game"].astype(int)
    return out.dropna(subset=FEATURES).reset_index(drop=True)