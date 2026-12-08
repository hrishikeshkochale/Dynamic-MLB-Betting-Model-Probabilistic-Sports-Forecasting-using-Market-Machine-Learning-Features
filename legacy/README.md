# Legacy: v3.1 prototype

These files are the original October 2025 prototype, kept for history.

* `mlb_betting_model_HrishikeshK.py` demonstrates the model stages (logistic
  base model, isotonic calibration, market blend, EV and Kelly) on randomly
  generated data.
* `mlb_betting_model_v3_results.py` simulates a results table, also on random
  data.
* `dodgers_phillies_game2_actualvspredicted_results.txt` is a hand-written
  review of one 2025 NLDS game.

They are superseded by the v4 pipeline in `src/mlb_model/`, which uses real
Retrosheet and closing-odds data and evaluates every prediction out of
sample. The main corrections:

1. Metrics in v3.1 were computed on the same rows the model and calibrator
   were fit on, so the improvement from calibration was an in-sample effect.
2. `kelly_fraction` used `b = 1.30` for -130 odds. The correct net odds are
   `100 / 130 = 0.769`. See `tests/test_odds_math.py`.
3. The market probability kept the bookmaker's margin and used one side only.
   v4 removes the margin using both prices.
