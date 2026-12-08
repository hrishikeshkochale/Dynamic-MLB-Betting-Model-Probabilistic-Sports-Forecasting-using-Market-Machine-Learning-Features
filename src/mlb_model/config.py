"""Central configuration: paths, seasons and modeling constants.

Every tunable number in the project lives here so it can be explained and
changed in one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RETRO_DIR = RAW_DIR / "retrosheet"
ODDS_DIR = RAW_DIR / "odds"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Data sources (public GitHub mirrors, fetched by `download.py`)
# ---------------------------------------------------------------------------
RETRO_RAW_BASE = "https://raw.githubusercontent.com/chadwickbureau/retrosheet/master/seasons"
ODDS_URL = (
    "https://raw.githubusercontent.com/FinnedAI/sportsbookreview-scraper/"
    "main/data/mlb_archive_10Y.json"
)

# ---------------------------------------------------------------------------
# Seasons
# ---------------------------------------------------------------------------
FIRST_SEASON = 2010          # first season parsed (used only to warm up rolling stats)
LAST_SEASON = 2025           # last completed season in the Retrosheet mirror
FIRST_MODEL_SEASON = 2011    # first season with a full year of prior data
FIRST_TEST_SEASON = 2015     # walk-forward evaluation starts here (4 training seasons)
ODDS_SEASONS = range(2011, 2022)  # seasons covered by the closing-odds archive

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
ROLLING_DAYS = 365           # look-back window for player rate stats (calendar days)
BULLPEN_DAYS = 60            # look-back window for bullpen quality
FATIGUE_DAYS = 3             # look-back window for bullpen workload

# Empirical-Bayes shrinkage: "pseudo" batters faced / plate appearances of
# league-average performance added to every player's sample.
SP_SHRINK_BF = 250
BATTER_SHRINK_PA = 250
BULLPEN_SHRINK_BF = 300

# wOBA linear weights (FanGraphs Guts, mid-2010s average). Held fixed across
# seasons; every feature is a home-minus-away difference, so league-wide
# scale drift cancels out.
WOBA_WEIGHTS = {"BB": 0.69, "HBP": 0.72, "1B": 0.88, "2B": 1.25, "3B": 1.58, "HR": 2.03}

# Elo
ELO_K = 4.0
ELO_HFA = 24.0               # home-field advantage in Elo points
ELO_SEASON_REVERT = 1 / 3    # share of the gap to 1500 removed between seasons
ELO_MEAN = 1500.0

# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------
FEATURES = [
    "elo_diff",
    "lineup_woba_diff",
    "platoon_adv_diff",
    "sp_fip_diff",
    "sp_kbb_diff",
    "sp_depth_diff",
    "sp_rest_diff",
    "bullpen_fip_diff",
    "bullpen_fatigue_diff",
]
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Betting simulation
# ---------------------------------------------------------------------------
KELLY_FRACTION = 0.5         # half Kelly
MAX_STAKE = 0.025            # never risk more than 2.5% of bankroll on one game
EV_THRESHOLDS = [0.0, 0.01, 0.02, 0.03, 0.05]
DEFAULT_EV_THRESHOLD = 0.02
