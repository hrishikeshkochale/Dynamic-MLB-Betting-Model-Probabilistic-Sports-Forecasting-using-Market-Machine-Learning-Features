# Methodology

This document explains every modeling decision, the formulas behind it and
the alternatives that were tried. Numbers refer to the outputs in `reports/`.

## 1. Problem statement

Predict the probability that the home team wins an MLB regular-season game,
using only information available before first pitch, and test whether that
probability can be turned into profitable moneyline bets against historical
closing prices.

Target: `home_win` (1 if the home team scored more runs). Baseline rate in
2015 to 2025: 53.4%.

## 2. Parsing Retrosheet

Event files are read line by line (`retrosheet.py`):

* `start` and `sub` records with fielding position 1 set the current pitcher
  for each team. The first one is the starting pitcher.
* `start` records with batting order 1 to 9 give the starting lineup.
* Each `play` record is classified into a plate-appearance outcome by the
  first characters of its event string (`K`, `W`, `IW`, `HP`, `HR`, `S`, `D`,
  `T`, `E`, `FC`, `C`, digits for outs). Events that do not end a plate
  appearance (`SB`, `CS`, `PO`, `WP`, `PB`, `BK`, `DI`, `OA`, `FLE`, `NP`) are
  skipped for batting stats but still scanned for runs.
* Runs are counted from the advance section (`3-H`, `B-H`), plus the batter
  on a home run, plus steals of home. `X` advances (runner out) count only if
  the last fielding parenthetical contains an error, for example `3XH(E2)`.

Validation: rebuilt scores equal the official game-log scores in 99.93% of
regular-season games. Official scores are used for the regular season; the
rebuilt scores are only needed for postseason games.

## 3. Odds cleaning

**2011 to 2021.** The scraped SportsBookReview archive pairs the wrong teams in many records.
`odds.py` splits each record into team-rows `(date, team, runs, open, close)`
and joins each to the Retrosheet team-game with the same date, team and runs.
Rows matching more than once are dropped. A game is kept only if the two
closing prices imply an overround between 1.00 and 1.10.

**2022 to 2025.** ESPN odds API rows (one per game and sportsbook, published in
the JMerchen/mlb_metrics repository) are matched by date and teams;
doubleheaders are ordered by start time. Each book's close snapshot is used
when present, otherwise its last pre-game price. Books with an overround
outside 1.00 to 1.10 are dropped and the game's price is the median decimal
price across the remaining books.

Removing the margin. Three methods were compared on 2015 to 2019:

```
implied(odds) = 1 / decimal(odds)
multiplicative: p_home = implied(home) / (implied(home) + implied(away))
power:          p_i = implied_i ** k, with k chosen so the two sum to 1
Shin:           p_i = (sqrt(z^2 + 4 (1 - z) q_i^2 / B) - z) / (2 (1 - z)), z solved so they sum to 1
```

Power and Shin push favourites up, correcting for the favourite-longshot
bias. Shin was adopted (log loss 0.67173 vs 0.67175 for multiplicative); the
difference is negligible.

## 4. Features

All rolling windows end the day before the game. Shrinkage priors are the
previous season's league rate.

**Three-year weighting (v4.1).** Player stats are summed over three 365-day
years counting back from the game, weighted 1.0, 0.8 and 0.6 (the 5/4/3
weights of Tom Tango's Marcel projections). Shrinkage then works on the
weighted totals. v4.0 used only the most recent 365 days, which under-rated
stars returning from injury.

**wOBA** (weighted on-base average) with fixed linear weights:

```
wOBA = (0.69 BB + 0.72 HBP + 0.88 1B + 1.25 2B + 1.58 3B + 2.03 HR) / (PA - IBB - SH - CI)
```

**Empirical-Bayes shrinkage** with k pseudo-observations at the prior rate:

```
shrunk = (sum_of_stat + k * prior_rate) / (sample_size + k)
```

k = 250 for batters and starters, 300 for bullpens. A player with exactly k
observations ends up halfway between his own rate and the league rate.

**Lineup quality**: the nine starters' shrunk wOBA weighted by expected plate
appearances per batting slot (leadoff about 4.65, ninth about 3.81).

**Dropped in v4.1** (still computed, not used): platoon advantage, starter
days of rest, bullpen batters faced in the last three days.

**FIP-type rate** per batter faced: `(13 HR + 3 (BB + HBP) - 2 K) / BF`. This is
the numerator of FIP divided by batters instead of innings, without FIP's
league constant (it cancels in a home-minus-away difference).

**Elo**: `expected = 1 / (1 + 10^(-(R_home + 24 - R_away) / 400))`, update
`R += 4 * (result - expected)`, one third reversion toward 1500 each new season.

## 5. Model

Logistic regression on six standardized home-minus-away features with L2
regularization (C = 1). Chosen over gradient boosting because:

* it had lower out-of-sample log loss (0.6747 vs 0.6763),
* signal-to-noise in single baseball games is very low, which favours simple
  models,
* coefficients and per-game contributions are directly interpretable.

## 6. Walk-forward evaluation

```
for S in 2013..2025:
    train on regular seasons 2011..S-1
    predict season S
```

2013 and 2014 predictions exist only to give the calibration and blend steps
some out-of-sample history; reported metrics start in 2015.

### Settings experiment

`experiments.py` scores each candidate change with the same walk-forward
loop. Rule, fixed in advance: adopt a change only if it lowers log loss on
2015 to 2019; report 2020 to 2025 afterwards as confirmation.

| Candidate | 2015-2019 | 2020-2025 | Adopted |
|---|---:|---:|:---:|
| v4.0 baseline | 0.67513 | 0.67494 | |
| Three-year player weights | 0.67463 | 0.67491 | yes |
| Drop three low-value features | 0.67505 | 0.67483 | yes |
| Season-decay training weights 0.85 | 0.67519 | 0.67488 | no |
| Season-decay training weights 0.70 | 0.67531 | 0.67490 | no |
| v4.1 (adopted changes together) | 0.67464 | 0.67481 | |

The pipeline re-runs this experiment and warns if its choice ever differs
from the settings in `config.py`.

## 7. Calibration and blending

For each season S with odds, using only out-of-sample predictions from
seasons before S:

1. `alpha* = argmin_alpha logloss(alpha * p_model + (1 - alpha) * p_market)`,
   grid 0.00 to 1.00 in steps of 0.01.
2. Platt scaling on the blend: `logit(p_final) = a + b * logit(p_blend)`.

Result: alpha* = 0 every season from 2015 to 2025. Also tested (not in the pipeline, same
protocol): a logistic stack on `[logit(p_market), logit(p_model)]` (model
weight between -0.26 and +0.03) and a logistic model with the market logit
plus all features. Neither improved on the market's log loss.

## 8. Betting simulation

```
decimal(-130) = 1 + 100/130 = 1.769     decimal(+110) = 2.10
b  = decimal - 1
EV = p * b - (1 - p)
f* = (b * p - (1 - p)) / b      (full Kelly; we stake 0.5 f*, capped at 2.5%)
```

The side with the higher EV is bet when EV exceeds the threshold. Flat ROI is
profit per unit staked; its 95% interval comes from 2,000 bootstrap
resamples of the bets. Closing-line value for a bet placed at the opening
price: `CLV = p_close_novig(side) * decimal_open - 1`.

## 9. Known limitations

* Lineups are only known a few hours before the game; using them is fine
  against the closing line but not against the opening line (section 6 of the
  README shows what happens when they are removed).
* Weather and park are excluded because they shift both teams' scoring
  equally; they matter for totals, which this project does not model.
* The first parsed season (2008) uses its own league rates as a shrinkage
  prior. It is burn-in only and never modeled or evaluated.
* 2022 to 2025 prices are a median across books (mostly ESPN BET in 2024 and
  2025), so their margins are wider than the 2011 to 2021 archive's.
* No transaction costs beyond the quoted price, no bet limits, no line
  shopping.
