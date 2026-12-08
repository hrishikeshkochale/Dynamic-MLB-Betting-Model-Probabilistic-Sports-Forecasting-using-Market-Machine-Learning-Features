# Dynamic MLB Betting Model (v4)

**Can a leakage-free machine learning model beat the MLB moneyline market?**
This project answers that question with real data: 2.9 million plate appearances
parsed from Retrosheet play-by-play files (2010 to 2025), 23,179 games with
historical sportsbook closing lines (2011 to 2021), strict walk-forward
validation, probability calibration, a learned market blend and a betting
backtest with confidence intervals.

**Short answer:** the model clearly beats public baselines (Elo, home field),
is well calibrated, and gets close to the closing line, but it does not beat
it. Every blend weight learned from past seasons put 0% on the model, and
betting the model's disagreements with the market lost about the bookmaker's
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
| Gradient boosting, all features | 25,193 | 0.6767 | 0.2419 | 57.5% |
| **This model** (logistic regression, all features) | 25,193 | **0.6750** | **0.2411** | **57.7%** |
| **2015 to 2021, games with closing odds** | | | | |
| This model | 14,107 | 0.6738 | 0.2405 | 57.9% |
| Market closing line, margin removed | 14,107 | **0.6711** | **0.2392** | **58.6%** |

Lower log loss and Brier are better. For scale: the gap from home field to Elo
is 0.012, from Elo to this model 0.004, and from this model to the market 0.003.

### What the evidence says

1. **The features carry real signal.** Starting pitcher K-BB%, lineup quality
   and bullpen quality improve on a strong Elo baseline in all 11 test seasons,
   and in 2021 the model matched the closing line (log loss 0.6704 for both).
2. **The market already knows it.** The blend weight on the model, learned
   each season from earlier seasons only, was **0.00 in every season from 2015
   to 2021**. Blending and calibrating gave log loss 0.6712 versus 0.6711 for
   the market alone.
3. **Betting the disagreements loses the margin.** Taking every bet where the
   model saw at least 2% expected value at the closing price: 8,423 bets,
   ROI **-1.9%** (95% bootstrap interval -4.3% to +0.5%).
4. **Half Kelly does not rescue a miscalibrated edge.** The same bets sized at
   half Kelly turned a bankroll of 1.00 into 0.005. Kelly assumes your
   probabilities are right; when they are not, it accelerates losses.
5. **The opening line is softer, but the edge there is an information-timing
   effect.** Against opening lines the full model shows ROI +0.8% (interval
   -1.8% to +3.3%). A version restricted to information available at the open
   (no confirmed lineups) returns -0.7% and gets worse prices than the close
   (closing-line value -1.1%). The apparent edge comes from lineup news that
   the market had not priced yet.

## How it works

```mermaid
flowchart LR
    A[Retrosheet event files<br/>2010-2025] --> B[Parser<br/>games, plate appearances,<br/>starters, lineups]
    B --> C[Pre-game features<br/>Elo, lineup wOBA, SP K-BB%,<br/>bullpen, rest]
    O[SBR closing odds<br/>2011-2021] --> D[Re-pair and validate<br/>remove margin]
    C --> E[Walk-forward<br/>logistic regression]
    E --> F[Season-by-season<br/>market blend + Platt calibration]
    D --> F
    F --> G[EV and Kelly backtest<br/>bootstrap CIs, CLV]
    E --> H[Explain any game<br/>feature contributions]
```

### 1. Data

| Source | What it provides | Notes |
|---|---|---|
| [Retrosheet](https://www.retrosheet.org) event files, via the [Chadwick Bureau mirror](https://github.com/chadwickbureau/retrosheet) | Every plate appearance, starting lineups, starting pitchers, final scores, 2010 to 2025 | Parser written from scratch in `retrosheet.py` |
| SportsBookReview archive, via [FinnedAI/sportsbookreview-scraper](https://github.com/FinnedAI/sportsbookreview-scraper) | Opening and closing moneylines, 2011 to 2021 | Needed repair, see below |

**Parser validation.** Final scores rebuilt from the play-by-play runner
advances match Retrosheet's official game logs in **99.93%** of 37,343
regular-season games. Edge cases handled include steals of home, runners
ruled out but safe on an error, and errors followed by a later putout.

**Odds repair.** Taken at face value, the scraped odds pair teams that never
played each other (implied probabilities summing anywhere from 0.54 to 1.54).
The pairing in the source spreadsheets drifts by one row. Instead of trusting
it, every record is split into two team-rows and each one is matched to the
Retrosheet game with the same date, team and runs scored. Ambiguous
doubleheaders are dropped. Result: 23,179 games whose two closing prices
imply a realistic bookmaker margin (median 2.6%).

### 2. Features (all known before first pitch)

Every feature is a **home minus away** difference, so the intercept is the
home-field advantage and anything that affects both teams equally (park,
weather, league scoring level) cancels out of a win probability.

| Feature | Definition |
|---|---|
| Elo | Team rating updated after every game (K = 4, home field = 24 points, one third reversion to 1500 between seasons) |
| Lineup wOBA | Each starter's wOBA over the previous 365 days, shrunk toward league average with 250 pseudo plate appearances, weighted by expected plate appearances for his batting-order slot |
| Platoon advantage | Share of the lineup with the platoon edge against the opposing starter's throwing hand |
| Starter K-BB% | (strikeouts minus walks) per batter faced, previous 365 days, shrunk with 250 pseudo batters faced |
| Starter FIP-type rate | (13 HR + 3 (BB + HBP) - 2 K) per batter faced, same window and shrinkage |
| Starter depth | Batters faced per start, shrunk toward 22 |
| Starter rest | Days since last appearance, capped at 10 |
| Bullpen quality | FIP-type rate of the team's relievers over its previous 40 games |
| Bullpen workload | Batters faced by the team's relievers in the previous 3 days |

**Why per batter faced instead of per inning?** Rates per batter stabilize
faster and do not require reconstructing outs from the play strings.

**Why shrinkage?** A pitcher with 40 batters faced and a 35% K-BB% is not
really that good. Adding league-average pseudo-observations pulls small
samples toward the mean in proportion to how little we know.

**Leakage test.** `test_no_future_information_leaks_into_features` in `tests/test_features.py`
rebuilds every feature after scrambling all results after a cutoff date and
asserts that no feature on or before the cutoff changes.

### 3. Validation protocol

* **Walk-forward by season.** To predict season S, train on 2011 to S-1. No
  game is ever predicted by a model that saw it, and no random splits mix
  future games into training.
* **Calibration and blend learned out of sample.** For season S, the blend
  weight and Platt calibration are fit only on the out-of-sample predictions
  of seasons before S.
* **Metrics.** Log loss (the main metric, it punishes confident mistakes),
  Brier score, accuracy, AUC and expected calibration error.

![Calibration](reports/figures/calibration.png)

### 4. Market blend and calibration

```
p_blend = alpha * p_model + (1 - alpha) * p_market
p_final = sigmoid(a + b * logit(p_blend))
```

`p_market` is the closing line with the margin removed
(`p_home = implied_home / (implied_home + implied_away)`). `alpha` is chosen by
grid search to minimise log loss on earlier seasons. It came out at 0.00 every
season. A logistic stack on both logits and a "residual learner" (market logit
plus features) were also tested; neither beat the market.

### 5. Betting backtest

For each game, compute expected value for both sides at the offered price and
take the better side if it clears a threshold.

```
b      = decimal odds - 1        (-130 -> 0.769, +110 -> 1.10)
EV     = p * b - (1 - p)
Kelly  = (b * p - (1 - p)) / b   (half Kelly, capped at 2.5% of bankroll)
```

**At the closing line, 2015 to 2021**

| Strategy | EV threshold | Bets | Win rate | ROI | 95% interval | Half-Kelly bankroll (start 1.00) |
|---|---:|---:|---:|---:|---:|---:|
| Model only | 0% | 10,858 | 45.4% | -2.4% | -4.6% to -0.3% | 0.003 |
| Model only | 2% | 8,423 | 44.3% | -1.9% | -4.3% to +0.5% | 0.005 |
| Model only | 5% | 5,595 | 43.4% | -0.4% | -3.4% to +2.6% | 0.084 |
| Market blend (production rule) | 0% | 1,652 | 57.8% | -1.9% | -6.2% to +2.2% | 0.827 |
| Market blend (production rule) | 2% | 7 | 71.4% | n/a (7 bets) | | 1.011 |

**At the opening line, with closing-line value (CLV)**

CLV is how much better your price was than the no-vig closing probability.
Consistently positive CLV is the standard evidence of a real edge.

| Strategy | EV threshold | Bets | ROI | 95% interval | Avg CLV | Bets beating the close |
|---|---:|---:|---:|---:|---:|---:|
| Full model (uses confirmed lineups) | 2% | 6,631 | +0.8% | -1.8% to +3.3% | -0.2% | 45% |
| Full model (uses confirmed lineups) | 5% | 4,090 | +1.5% | -1.9% to +5.0% | +0.6% | 49% |
| Open-time model (no lineups) | 2% | 6,835 | -0.7% | -3.3% to +2.0% | -1.1% | 40% |
| Open-time model (no lineups) | 5% | 4,277 | -0.9% | -4.4% to +2.6% | -0.5% | 43% |

![Flat-stake backtest](reports/figures/backtest_units.png)

Full tables for every threshold are in `reports/backtest_closing_line.csv`
and `reports/backtest_opening_line.csv`.

### 6. What drives the model

![Feature coefficients](reports/figures/feature_coefficients.png)

Drop-one-feature ablation (walk-forward log loss, 2015 to 2025; positive means
the model is worse without it):

| Removed | Log loss change |
|---|---:|
| Elo | +0.0022 |
| Starter K-BB% | +0.0008 |
| Lineup wOBA | +0.0006 |
| Bullpen quality | +0.0003 |
| Starter FIP-type rate, starter depth | +0.0001 each |
| Bullpen workload, platoon advantage, starter rest | 0.0000 |

The last three add nothing. They stay in v4 because the feature set was fixed
before testing; dropping them because of test-period results would be a mild
form of overfitting to the test set.

## Worked example: 2025 NLDS Game 2, Dodgers at Phillies

Blake Snell vs Jesus Luzardo, October 6, 2025. Pre-game DraftKings line:
Dodgers -132, Phillies +109. Generated with
`python -m mlb_model.predict PHI202510060 --home-odds 109 --away-odds -132`:

```
Contribution to home log-odds (positive favours the home team):
  Baseline: average matchup at home             +0.136
  Starting pitcher K-BB%                        +0.058
  Bullpen quality, last 40 games                -0.057
  Starting lineup quality (wOBA)                +0.030
  Starter days of rest                          -0.028
  Team strength (Elo, incl. home field)         -0.024
  ...
Model: home 53.2%  away 46.8%
Market (no-vig): home 45.7%  away 54.3%
Model-only decision: Bet home (2.5% of bankroll)

Production rule (blend weight alpha = 0.00, then calibrated):
Final: home 45.0%  away 55.0%
Decision: No bet
Actual result: LAN 4, PHI 3
```

Why the model liked Philadelphia: Snell faced only 280 batters in the
previous 365 days because of injury, so shrinkage pulled his elite K-BB%
toward league average, while Luzardo's 758 batters faced kept his close to
his true level. The market knew Snell was healthy and dominant. This is the
model's clearest known weakness, and it is exactly the kind of disagreement
the backtest says to ignore. The production rule, which leans on the market,
correctly passed. The full output is in `reports/case_study_2025_nlds_game2.txt`.

## Run it yourself

```bash
git clone https://github.com/hrishikeshkochale/Dynamic-MLB-Betting-Model-Probabilistic-Sports-Forecasting-using-Market-Machine-Learning-Features.git
cd Dynamic-MLB-Betting-Model-Probabilistic-Sports-Forecasting-using-Market-Machine-Learning-Features
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m mlb_model.pipeline --download   # about 240 MB download, then about 1 minute
pytest                                     # 48 tests, including the leakage test
python -m mlb_model.predict PHI202510060 --home-odds 109 --away-odds -132
```

Or `make all`. Every number in this README is regenerated into `reports/`.

## Project structure

```
src/mlb_model/
  config.py       every constant in one place (seasons, windows, shrinkage, Kelly cap)
  download.py     fetches Retrosheet and odds archives from GitHub mirrors
  retrosheet.py   event-file parser: plate appearances, lineups, starters, scores
  odds.py         odds loading, team-row re-pairing, margin checks
  odds_math.py    American/decimal odds, no-vig probability, EV, Kelly
  features.py     leakage-free rolling features, shrinkage, Elo
  model.py        walk-forward training, Platt calibration, alpha blend, metrics
  backtest.py     bet selection, flat and Kelly staking, bootstrap CIs, CLV
  predict.py      explain one game with per-feature contributions
  report.py       charts
  pipeline.py     runs everything and writes reports/
tests/            odds math, parser edge cases, window logic, leakage test
reports/          generated tables, figures, 2025 predictions, case study
docs/METHODOLOGY.md   formulas and design decisions in more depth
legacy/           the v3.1 prototype (synthetic data), kept for history
```

## Limitations and next steps

* **Odds end in 2021.** The 2022 to 2025 seasons are evaluated against
  baselines only. Adding recent closing lines is the most valuable next step.
* **The model's edge over Elo shrank in 2024 and 2025** (0.0006 in 2025 versus
  0.004 on average), after the 2023 rule changes (pitch clock, shift ban).
  Era-weighted training or season-level priors could help.
* **Injured stars are under-rated** by a fixed 365-day window (see the Snell
  example). A multi-season, recency-weighted prior would fix most of this.
* **Moneyline only.** Park and weather matter for totals, not for who wins,
  which is why they are not in this model.
* Closing lines here are a consensus from one archive; real betting would
  face line shopping, limits and timing that are not simulated.

## What changed from v3.1

The earlier prototype (now in `legacy/`) trained on randomly generated data,
scored models on the same rows they were fit on, and used net odds of 1.30
instead of 0.769 for a -130 favourite, which overstated every favourite's
expected value. Its reported 61 to 63% accuracy and +1 to 3% EV could not be
reproduced on real games. v4 replaces it with real data and the validation
described above.

## Disclaimer

This project is for education and research. It is not betting or financial
advice, and its own backtest shows the strategy does not beat the market.

## Data attribution

The information used here was obtained free of charge from and is copyrighted
by Retrosheet. Interested parties may contact Retrosheet at
"www.retrosheet.org". Historical odds originate from SportsBookReview's
public archive as packaged by the FinnedAI/sportsbookreview-scraper project
(MIT license). Raw data is downloaded at run time and not stored in this
repository.

*Author: Hrishikesh Kochale*
