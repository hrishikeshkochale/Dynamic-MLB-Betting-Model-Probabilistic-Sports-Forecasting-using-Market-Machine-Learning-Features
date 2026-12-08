# Dynamic MLB Betting Model (v4.1)

[![tests](https://github.com/hrishikeshkochale/Dynamic-MLB-Betting-Model-Probabilistic-Sports-Forecasting-using-Market-Machine-Learning-Features/actions/workflows/tests.yml/badge.svg)](https://github.com/hrishikeshkochale/Dynamic-MLB-Betting-Model-Probabilistic-Sports-Forecasting-using-Market-Machine-Learning-Features/actions/workflows/tests.yml)

**Can a leakage-free machine learning model beat the MLB moneyline market?**
This project answers that question with real data: 3.3 million plate
appearances parsed from Retrosheet play-by-play files (2008 to 2025), 32,870
games with historical sportsbook closing lines (2011 to 2025), strict
walk-forward validation, a pre-registered settings experiment, probability
calibration, a learned market blend and a betting backtest with confidence
intervals.

**Short answer:** the model clearly beats public baselines (Elo, home field) in
every season, is well calibrated, and comes within 0.003 log loss of the
closing line, but it does not beat it. It edged the market in one season of
eleven (2018). Every blend weight learned from past seasons put 0% on the
model, and betting the model's disagreements lost about the bookmaker's
margin. The value of the project is a pipeline that measures this honestly.

![Out-of-sample log loss by season](reports/figures/log_loss_by_season.png)

## Headline results

Out-of-sample predictions only. Every season is predicted by a model trained
on earlier seasons.

| Model | Games | Log loss | Brier | Accuracy |
|---|---:|---:|---:|---:|
| **2015 to 2025, all regular-season games** | | | | |
| Home field only (base rate) | 25,193 | 0.6909 | 0.2489 | 53.4% |
| Elo only | 25,193 | 0.6788 | 0.2429 | 56.8% |
| Gradient boosting, same features | 25,193 | 0.6763 | 0.2417 | 57.4% |
| **This model** (logistic regression) | 25,193 | **0.6747** | **0.2410** | **57.9%** |
| **2015 to 2025, games with closing odds** | | | | |
| This model | 23,794 | 0.6746 | 0.2409 | 57.8% |
| Market closing line, margin removed | 23,794 | **0.6718** | **0.2395** | **58.2%** |

Lower log loss and Brier are better. For scale: the gap from home field to Elo
is 0.012, from Elo to this model 0.004, and from this model to the market 0.003.
The gap is the same in both odds sources: 0.6738 vs 0.6711 in 2015 to 2021 and
0.6756 vs 0.6728 in 2022 to 2025.

### What the evidence says

1. **The features carry real signal.** Lineup quality, starting pitcher K-BB%
   and bullpen quality improve on Elo in all 11 test seasons.
2. **The market already knows it.** The blend weight on the model, learned
   each season from earlier seasons only, was **0.00 in every season from 2015
   to 2025**. The model beat the closing line in a single season (2018: 0.6699
   vs 0.6709).
3. **Betting the disagreements loses the margin.** Every bet where the model
   saw at least 2% expected value at the closing price: 12,066 bets, ROI
   **-3.3%** (95% bootstrap interval -5.3% to -1.2%).
4. **Half Kelly does not rescue a miscalibrated edge.** The same bets sized at
   half Kelly lost the whole bankroll. Kelly assumes your probabilities are
   right; when they are not, it accelerates losses.
5. **The opening line is softer, but the edge there is information timing.**
   Against opening lines the full model breaks even (ROI 0.0%, interval -2.4%
   to +2.4%) and its bets with EV above 5% beat the closing price by 1.1% on
   average. A version restricted to information available at the open (no
   confirmed lineups) gets worse prices than the close at every threshold
   (closing-line value -0.6% to -1.7%). The apparent skill is lineup news that
   the market had not priced yet.

## How it works

```mermaid
flowchart LR
    A[Retrosheet event files<br/>2008-2025] --> B[Parser<br/>games, plate appearances,<br/>starters, lineups]
    B --> C[Pre-game features<br/>Elo, lineup wOBA, SP K-BB%,<br/>bullpen, three-year weights]
    O1[SBR odds 2011-2021] --> D[Match to games<br/>validate margins<br/>remove margin, Shin]
    O2[ESPN odds 2022-2025] --> D
    C --> X[Settings experiment<br/>choose on 2015-2019<br/>confirm on 2020-2025]
    X --> E[Walk-forward<br/>logistic regression]
    E --> F[Season-by-season<br/>market blend + calibration]
    D --> F
    F --> G[EV and Kelly backtest<br/>bootstrap CIs, CLV]
    E --> H[Explain any game<br/>or a new matchup]
```

### 1. Data

| Source | What it provides | Notes |
|---|---|---|
| [Retrosheet](https://www.retrosheet.org) event files, via the [Chadwick Bureau mirror](https://github.com/chadwickbureau/retrosheet) | Every plate appearance, starting lineups, starting pitchers, final scores, 2008 to 2025 | Parser written from scratch in `retrosheet.py` |
| SportsBookReview archive, via [FinnedAI/sportsbookreview-scraper](https://github.com/FinnedAI/sportsbookreview-scraper) | Opening and closing moneylines, 2011 to 2021 | Needed repair, see below |
| ESPN odds API lines, as published in [JMerchen/mlb_metrics](https://github.com/JMerchen/mlb_metrics) | Pre-game lines from up to 14 sportsbooks, 2022 to 2025 | Median price across books per game |

**Parser validation.** Final scores rebuilt from the play-by-play runner
advances match Retrosheet's official game logs in **99.92%** of 42,201
regular-season games. Edge cases handled include steals of home, runners
ruled out but safe on an error, and errors followed by a later putout.

**Odds repair (2011 to 2021).** Taken at face value, the scraped odds pair
teams that never played each other (implied probabilities summing anywhere
from 0.54 to 1.54). The pairing in the source spreadsheets drifts by one row.
Instead of trusting it, every record is split into two team-rows and each one
is matched to the Retrosheet game with the same date, team and runs scored.
Ambiguous doubleheaders are dropped. Result: 23,179 games with a realistic
bookmaker margin (median 2.6%).

**Recent odds (2022 to 2025).** One row per game and sportsbook. Games are
matched to Retrosheet by date and teams (doubleheaders by start time), and the
market price is the median across books: 9,691 games, median margin 4.1%.
2024 and 2025 are mostly a single book (ESPN BET), which carries a wider margin.

### 2. Features (all known before first pitch)

Every feature is a **home minus away** difference, so the intercept is the
home-field advantage and anything that affects both teams equally (park,
weather, league scoring level) cancels out of a win probability.

| Feature | Definition |
|---|---|
| Elo | Team rating updated after every game (K = 4, home field = 24 points, one third reversion to 1500 between seasons) |
| Lineup wOBA | Each starter's wOBA over the last three years, weighted 5/4/3 by year, shrunk toward league average with 250 pseudo plate appearances, weighted by expected plate appearances for his batting-order slot |
| Starter K-BB% | (strikeouts minus walks) per batter faced, same three-year weighting, shrunk with 250 pseudo batters faced |
| Starter FIP-type rate | (13 HR + 3 (BB + HBP) - 2 K) per batter faced, same weighting and shrinkage |
| Starter depth | Batters faced per start, shrunk toward 22 |
| Bullpen quality | FIP-type rate of the team's relievers over its previous 40 games |

Three more features (platoon advantage, starter rest, bullpen workload over
three days) are still computed but were dropped by the settings experiment
below.

**Why per batter faced instead of per inning?** Rates per batter stabilize
faster and do not require reconstructing outs from the play strings.

**Why shrinkage and three-year weights?** A pitcher with 40 batters faced and
a 35% K-BB% is not really that good. Adding league-average pseudo-observations
pulls small samples toward the mean in proportion to how little we know, and
the 5/4/3 weights (the Marcel projection system's) keep a star who missed time
from being judged on a few starts.

**Leakage test.** `test_no_future_information_leaks_into_features` in
`tests/test_features.py` rebuilds every feature after scrambling all results
after a cutoff date and asserts that no feature on or before the cutoff
changes.

### 3. Validation protocol

* **Walk-forward by season.** To predict season S, train on 2011 to S-1. No
  game is ever predicted by a model that saw it, and no random splits mix
  future games into training.
* **Calibration and blend learned out of sample.** For season S, the blend
  weight and Platt calibration are fit only on the out-of-sample predictions
  of seasons before S.
* **Settings chosen without peeking.** Every candidate change is scored on
  2015 to 2019 only; 2020 to 2025 is reported afterwards as confirmation.
* **Metrics.** Log loss (the main metric, it punishes confident mistakes),
  Brier score, accuracy, AUC and expected calibration error.

### 4. Settings experiment (v4.0 to v4.1)

| Candidate change | Log loss 2015-2019 (selection) | Change vs v4.0 | Adopted | Log loss 2020-2025 (confirmation) |
|---|---:|---:|:---:|---:|
| v4.0 baseline (one-year windows, 9 features) | 0.67513 | | | 0.67494 |
| Three-year player weights (5/4/3) | 0.67463 | -0.00050 | yes | 0.67491 |
| Drop platoon, starter rest, bullpen workload | 0.67505 | -0.00008 | yes | 0.67483 |
| Recency-weighted training, 0.85 per season | 0.67519 | +0.00007 | no | 0.67488 |
| Recency-weighted training, 0.70 per season | 0.67531 | +0.00018 | no | 0.67490 |
| **v4.1, both adopted changes** | **0.67464** | **-0.00049** | | **0.67481** |

For removing the bookmaker's margin, the multiplicative, power and Shin methods
were compared the same way (0.67175, 0.67173 and 0.67173 on 2015 to 2019).
Shin was adopted; the differences are negligible. Full tables:
`reports/experiments.csv` and `reports/devig_comparison.csv`.

The confirmation gain is small (0.00013), which is itself informative: most of
the signal in public data was already captured by v4.0.

![Calibration](reports/figures/calibration.png)

### 5. Market blend and calibration

```
p_blend = alpha * p_model + (1 - alpha) * p_market
p_final = sigmoid(a + b * logit(p_blend))
```

`p_market` is the closing line with the margin removed (Shin's method).
`alpha` is chosen by grid search to minimise log loss on earlier seasons. It
came out at 0.00 every season. A logistic stack on both logits and a "residual
learner" (market logit plus features) were also tested; neither beat the
market.

### 6. Betting backtest

For each game, compute expected value for both sides at the offered price and
take the better side if it clears a threshold.

```
b      = decimal odds - 1        (-130 -> 0.769, +110 -> 1.10)
EV     = p * b - (1 - p)
Kelly  = (b * p - (1 - p)) / b   (half Kelly, capped at 2.5% of bankroll)
```

**At the closing line, 2015 to 2025**

| Strategy | EV threshold | Bets | Win rate | ROI | 95% interval | Half-Kelly bankroll (start 1.00) |
|---|---:|---:|---:|---:|---:|---:|
| Model only | 0% | 16,203 | 44.7% | -3.6% | -5.2% to -1.8% | 0.000 |
| Model only | 2% | 12,066 | 43.5% | -3.3% | -5.3% to -1.2% | 0.000 |
| Model only | 5% | 7,447 | 41.7% | -2.9% | -5.7% to -0.2% | 0.000 |
| Market blend (production rule) | 0% | 1,314 | 57.1% | -2.5% | -7.1% to +2.3% | 0.860 |
| Market blend (production rule) | 1% | 301 | 59.1% | -0.5% | -10.0% to +9.0% | 0.979 |

**At the opening line, with closing-line value (CLV)**

CLV is how much better your price was than the no-vig closing probability.
Consistently positive CLV is the standard evidence of a real edge. Opening
lines exist for 2015 to 2021 and 2024 to 2025.

| Strategy | EV threshold | Bets | ROI | 95% interval | Avg CLV | Bets beating the close |
|---|---:|---:|---:|---:|---:|---:|
| Full model (uses confirmed lineups) | 2% | 8,211 | 0.0% | -2.4% to +2.4% | +0.1% | 47% |
| Full model (uses confirmed lineups) | 5% | 4,849 | 0.0% | -3.3% to +3.2% | +1.1% | 52% |
| Open-time model (no lineups) | 2% | 8,902 | -0.5% | -2.8% to +1.9% | -1.3% | 39% |
| Open-time model (no lineups) | 5% | 5,596 | 0.0% | -3.0% to +3.1% | -0.6% | 43% |

![Flat-stake backtest](reports/figures/backtest_units.png)

Full tables for every threshold are in `reports/backtest_closing_line.csv`
and `reports/backtest_opening_line.csv`.

### 7. What drives the model

![Feature coefficients](reports/figures/feature_coefficients.png)

Drop-one-feature ablation (walk-forward log loss, 2015 to 2025; positive means
the model is worse without it):

| Removed | Log loss change |
|---|---:|
| Elo | +0.0015 |
| Lineup wOBA | +0.0008 |
| Starter K-BB% | +0.0006 |
| Bullpen quality | +0.0004 |
| Starter FIP-type rate | +0.0001 |
| Starter depth | +0.0001 |

## Worked example: 2025 NLDS Game 2, Dodgers at Phillies

Blake Snell vs Jesus Luzardo, October 6, 2025. Pre-game DraftKings line:
Dodgers -132, Phillies +109. Generated with
`python -m mlb_model.predict PHI202510060 --home-odds 109 --away-odds -132`:

```
Contribution to home log-odds (positive favours the home team):
  Baseline: average matchup at home             +0.136
  Bullpen quality, last 40 games                -0.062
  Starting pitcher FIP-type rate                -0.024
  Starting lineup quality (wOBA)                +0.021
  Team strength (Elo, incl. home field)         -0.020
  Starter depth (batters faced per start)       +0.016
  Starting pitcher K-BB%                        -0.004

Model: home 51.6%  away 48.4%
Market (no-vig): home 45.5%  away 54.5%
Model-only decision: Bet home (2.5% of bankroll)

Production rule (blend weight alpha = 0.00, then calibrated):
Final: home 45.0%  away 55.0%
Decision: No bet
Actual result: LAN 4, PHI 3
```

In v4.0 the model rated Luzardo's K-BB% above Snell's (+0.058 for the Phillies)
because Snell had faced only 280 batters in the previous year after an
injury. With three-year weights his track record counts again and that
contribution is now -0.004. The model still leans Phillies (home field, their
lineup), while the market rated the Dodgers clearly stronger. The production
rule, which leans on the market, passed. Full output:
`reports/case_study_2025_nlds_game2.txt`.

## Predict a new matchup

```bash
python -m mlb_model.predict --find snell        # look up Retrosheet player ids
python -m mlb_model.predict --matchup --date 2026-04-02 --home PHI --away LAN \
    --home-sp luzaj001 --away-sp snelb001 --home-odds 105 --away-odds -125
```

Lineups default to each team's most recent starting lineup (pass
`--home-lineup` / `--away-lineup` with nine ids to override). Stats are taken
as of the game date, or as of the last day in the data for later games, and
Elo is regressed for a new season. The odds above are illustrative.

## Run it yourself

```bash
git clone https://github.com/hrishikeshkochale/Dynamic-MLB-Betting-Model-Probabilistic-Sports-Forecasting-using-Market-Machine-Learning-Features.git
cd Dynamic-MLB-Betting-Model-Probabilistic-Sports-Forecasting-using-Market-Machine-Learning-Features
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m mlb_model.pipeline --download   # about 270 MB download, then about 1 minute
pytest                                     # 58 tests, including the leakage test
python -m mlb_model.predict PHI202510060 --home-odds 109 --away-odds -132
```

Or `make all`. Every number in this README is regenerated into `reports/`.
When Retrosheet publishes a new season, raise `LAST_SEASON` in
`src/mlb_model/config.py` and rerun.

## Project structure

```
src/mlb_model/
  config.py       every constant and chosen setting in one place
  download.py     fetches Retrosheet and odds data from GitHub mirrors
  retrosheet.py   event-file parser: plate appearances, lineups, starters, scores
  odds.py         odds loading, team-row re-pairing, ESPN consensus, margin checks
  odds_math.py    American/decimal odds, no-vig methods (multiplicative, power, Shin), EV, Kelly
  features.py     leakage-free rolling features, three-year weights, shrinkage, Elo
  experiments.py  settings chosen on 2015-2019 and confirmed on 2020-2025
  model.py        walk-forward training, Platt calibration, alpha blend, metrics
  backtest.py     bet selection, flat and Kelly staking, bootstrap CIs, CLV
  predict.py      explain a past game or a new matchup
  report.py       charts
  pipeline.py     runs everything and writes reports/
tests/            odds math, parser edge cases, windows, leakage, odds coverage, predictions
reports/          generated tables, figures, 2025 predictions, case study
docs/METHODOLOGY.md   formulas and design decisions in more depth
legacy/           the v3.1 prototype (synthetic data), kept for history
```

## Limitations

* **Data ends with 2025.** Retrosheet publishes each season after it ends; the
  2026 season will be added by raising `LAST_SEASON` once it is released.
* **Odds sources differ by era.** 2011 to 2021 is one archive's consensus line;
  2022 to 2025 is a median across books, mostly a single book in 2024 and 2025.
  The model-to-market gap is the same in both eras, but ROI after 2022 reflects
  wider margins. Real betting would also face line shopping, limits and timing.
* **Moneyline only.** Park and weather matter for totals, not for who wins,
  which is why they are not in this model.
* **No live data feed.** New matchups use Retrosheet player ids and stats up
  to the last day in the data.

## What changed

* **v4.1:** 2022 to 2025 closing odds; three-year Marcel-style player weights;
  settings chosen by a pre-registered experiment; Shin margin removal; data
  from 2008 for warm-up; new-matchup predictions; CI workflow; 58 tests.
* **v4.0:** replaced the v3.1 prototype (now in `legacy/`), which trained on
  randomly generated data, scored models on the same rows they were fit on,
  and used net odds of 1.30 instead of 0.769 for a -130 favourite. Its reported
  61 to 63% accuracy and +1 to 3% EV could not be reproduced on real games.

## Disclaimer

This project is for education and research. It is not betting or financial
advice, and its own backtest shows the strategy does not beat the market.

## Data attribution

The information used here was obtained free of charge from and is copyrighted
by Retrosheet. Interested parties may contact Retrosheet at
"www.retrosheet.org". Historical odds for 2011 to 2021 originate from
SportsBookReview's public archive as packaged by the
FinnedAI/sportsbookreview-scraper project (MIT license). Lines for 2022 to
2025 were collected from ESPN's public odds API by the JMerchen/mlb_metrics
project. Raw data is downloaded at run time and not stored in this repository.

*Author: Hrishikesh Kochale*

## License

Code: MIT (see `LICENSE`). The data sources above keep their own terms.
