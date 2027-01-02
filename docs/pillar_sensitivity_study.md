# Where a better prediction adds the most positive-EV bets: a sensitivity study

This report answers one question: among every market and every pillar (model, sportsbook
consensus, simulation), where would an improvement add the most sides that are truly worth
more than their price, once the blend is refitted on the improved pillar?

It is a point-in-time study, run on 2027-01-01. No code, config or model changed. Every
number comes from read-only scripts saved under
`~/backups/sportstradamus/2027-01-01-pillar-sensitivity/` (§8), run on 437,137 settled,
published player offers on the sides the apps sold, game dates 2026-10-09 to 2026-12-30. Game
lines are left out.

## 1. The short answer

1. **Refit the blend's prior first.** The fit holds every pillar's weight toward zero with a
   prior set by hand at 4,000 legs (`live_fit.PRIOR_LEGS`). Once a pillar improves, that prior
   keeps 20 to 85 percent of the gain (§5). It has to be estimated at each fit.
2. **Then NHL models: shots, assists, points.** The only target that is large under both
   rules for what a pillar can plausibly reach (§6).
3. **Then NBA PRA**, the largest single market, and its family (REB, PR, RA). The payoff
   depends on reaching NHL-like information over the app's price.
4. **Concentrate.** The count of positive-EV sides is steeply convex in how much a pillar
   learns (§4). One large gain in one large market is worth many small gains spread wide.
5. **Only two pick kinds can pay.** Underdog even picks and Underdog modified two-sided picks
   hold 467 of today's 489 positive-EV sides. Lone sides and Sleeper cannot be reached (§3).

## 2. Method

An improvement is simulated as information about the outcome that no pillar holds today. The
pillar's log-odds of the Over move by the log-likelihood ratio of a Gaussian signal whose mean
differs by `d` between an Over and an Under. A calibrated pillar stays calibrated and gains
discriminability `d`. In log-loss on the rows it touches, `d` of 0.05 is about 3 × 10⁻⁴ a
leg, 0.10 about 12.5 × 10⁻⁴ and 0.15 about 28 × 10⁻⁴.

After each simulated improvement the blend is refitted on other weeks (three interleaved
folds), every offer is priced held-out, each offer takes the posted side worth more, and the
sides priced at an EV of 1 or more are counted. Two refits are reported:

- **Ideal.** The new information is priced at a weight of its own, shrunk only as the fit's
  prior would shrink a weight fitted on the touched rows. Used for single markets.
- **Production.** `live_fit.fit` itself, league-wide, with every pillar first put on its
  calibrated scale. It shows how much of the ideal the current fit keeps.

What a pillar knows today is measured the same way: the `d` of an independent signal worth
the log-loss the pillar gains over the app's own price on the rows it prices, less the gain
one fitted weight shows by chance.

## 3. Today

489 sides are priced at an EV of 1 or more, about six a day, out of 437,137 offers.

| Pick kind | Offers | Median shortfall to break-even (log-odds) | Sides at 1 or more | Within 0.10 of break-even |
|---|---|---|---|---|
| Underdog even | 32,805 | 0.17 | 328 | 3,172 |
| Sleeper two-sided | 105,900 | 0.24 | 17 | 133 |
| Underdog modified | 148,816 | 0.49 | 139 | 869 |
| Underdog lone, long | 32,801 | 0.48 | 5 | 130 |
| Underdog lone | 2,859 | 0.44 | 0 | 0 |
| Sleeper lone | 35,361 | 0.51 | 0 | 0 |
| Sleeper lone, long | 78,595 | 0.82 | 0 | 0 |

The pillars know little beyond the app's price, and far more in the NHL than in the NBA:

| League | Model | Fallback | Book (where quoted) | Simulation |
|---|---|---|---|---|
| NBA | 0.04 | 0.05 | 0.03 | 0.07 |
| NFL | 0.06 | 0.04 | 0.07 | 0.06 |
| NHL | 0.09 | 0.14 | 0.07 | 0.15 |

Across markets the upper quartile of `d` is 0.11 for a model, 0.09 for the simulation and 0.07
for the book; inside the NBA alone it is 0.06, 0.07 and 0.04.

## 4. The response is convex

Sides added league-wide, ideal refit, by the size of the improvement:

| League, pillar | +0.05 | +0.10 | +0.15 | +0.20 |
|---|---|---|---|---|
| NBA models | 74 | 1,396 | 6,317 | 13,085 |
| NBA simulation | 123 | 1,800 | 7,505 | 15,258 |
| NBA book, where quoted | 121 | 1,303 | 5,152 | 10,410 |
| NBA fallback cells | 68 | 1,069 | 4,800 | 10,062 |
| NHL models | 203 | 1,556 | 5,808 | 12,073 |
| NHL book, where quoted | 43 | 565 | 2,706 | 6,206 |
| NFL models | 45 | 616 | 2,623 | 5,349 |
| NFL simulation | 30 | 361 | 1,509 | 3,152 |

A gain under 0.05 adds almost nothing. Doubling it to 0.10 adds ten to twenty times as much.

## 5. The blend keeps part of a gain

With a pillar improved by 0.10 league-wide, the production fit prices this share of the sides
the ideal refit does: NBA book 71 percent, NHL book 56, NHL models 42, NBA simulation 36, NBA
models 29, NFL models 22, NBA fallback 18.

The prior on the weights is the cause. Sides at an EV of 1 or more, and what they paid for 1
staked, at three prior strengths:

| League | Pillars | 4,000 legs | 1,000 legs | 250 legs |
|---|---|---|---|---|
| NBA | today's | 209, paid 1.025 | 358, paid 0.958 | 447, paid 0.982 |
| NBA | models +0.10 | 599, paid 1.044 | 1,608, paid 1.022 | 2,224, paid 1.011 |
| NHL | today's | 239, paid 0.998 | 754, paid 0.970 | 1,232, paid 0.979 |
| NHL | models +0.10 | 897, paid 1.027 | 2,234, paid 1.029 | 3,064, paid 1.017 |
| NFL | today's | 42, paid 1.329 | 316, paid 0.961 | 643, paid 0.884 |
| NFL | models +0.10 | 134, paid 1.022 | 873, paid 1.045 | 1,683, paid 1.006 |

On today's pillars a looser prior adds sides that do not pay, so loosening it by hand is
wrong. On improved pillars the prior of 4,000 discards most of the honest sides. Held-out
log-loss on today's pillars is flat in the NBA and 1.2 to 1.8 × 10⁻⁴ better at 1,000 legs in
the NHL and NFL. The prior should be estimated at each fit, as the slope's already is.

## 6. Ranked targets

Sides added over the window, ideal refit. The range lifts the pillar to the upper quartile of
what that pillar already knows, inside its own league at one end and across leagues at the
other (at least +0.03 and +0.05).

| # | Where | `d` today | +0.10 adds | Reasonable range |
|---|---|---|---|---|
| 1 | NHL models | 0.06 to 0.10 | 1,556 | 838 to 2,068 |
| 2 | NBA models | 0.02 to 0.06 | 1,396 | 57 to 1,794 |
| 3 | NBA simulation | 0.01 to 0.09 | 1,800 | 61 to 288 |
| 4 | NBA book, where quoted | 0 to 0.05 | 1,303 on 59,504 rows | 37 to 274 |
| 5 | NFL models | 0.04 to 0.06 | 616 | 30 to 557 |
| 6 | NBA fallback cells (PTS, P+A) | 0.03 to 0.04 | 1,069 | 15 to 68 |

By market:

| Market, pillar | Rows | `d` today | +0.10 adds | Per 1,000 rows | Reasonable range |
|---|---|---|---|---|---|
| NBA PRA, model | 34,190 | 0.03 | 379 | 11.1 | 29 to 534 |
| NBA PTS, fallback (no served model) | 33,246 | 0.04 | 272 | 8.2 | 5 to 21 |
| NHL points, model | 43,104 | 0.09 | 249 | 5.8 | 30 to 170 |
| NBA PRA, simulation | 22,431 | 0.08 | 211 | 9.4 | 4 to 18 |
| NHL shots, model | 32,883 | 0.06 | 180 | 5.5 | 124 to 350 |
| NBA PTS, simulation | 21,723 | 0.09 | 150 | 6.9 | 2 to 10 |
| NHL assists, model | 33,205 | 0.07 | 125 | 3.8 | 71 to 225 |
| NBA REB, simulation | 23,635 | 0.04 | 120 | 5.1 | 16 to 39 |
| NBA REB, model | 23,567 | 0.06 | 117 | 5.0 | 2 to 96 |
| NBA PTS, book | 12,115 | 0.00 | 107 | 8.8 | 6 to 31 |
| NHL skater fantasy points, model | 3,649 | 0.12 | 97 | 26.7 | 17 to 22 |
| NBA PR, simulation | 10,926 | 0.05 | 76 | 7.0 | 12 to 28 |
| NBA PRA, book | 6,856 | 0.00 | 69 | 10.1 | 6 to 25 |
| NBA PR, model | 9,809 | 0.02 | 53 | 5.4 | 7 to 81 |
| NFL receptions, model | 12,589 | 0.06 | 44 | 3.5 | 2 to 35 |
| NFL receiving yards, model | 11,184 | 0.04 | 41 | 3.7 | 5 to 50 |

Not worth effort for this goal: lone sides on either app, Sleeper, book coverage in the NBA at
the book's present information (+1 side), NHL and NFL fallback cells, and MLB and WNBA until
they are in season (no side at 1 or more in the window; MLB models need +0.15 to add 149).

The simulation already prices nearly every NBA and NFL offer since mid-November and NHL offer
since 2026-12-21, so extending its coverage is done; the window's older rows predate it.

## 7. Next steps and what to measure

In order:

1. Estimate the prior on the pillar weights at each fit (pooled across a league's strata).
2. NHL shots, assists and points models.
3. The NBA PRA model, then REB, PR and RA.
4. The NBA book pillar's sharpness on the lines books quote.
5. The NBA simulation on REB, PR, PA, AST and RA; served models for NBA PTS and P+A.
6. NFL receptions and receiving yards models.

A candidate improvement is measured by, in order of weight:

1. The held-out log-loss gain of the refitted blend with the candidate against the control,
   on posted props at the posted line, by league and pick kind, with intervals that resample
   whole game dates. The target is 12 × 10⁻⁴ or more on the rows it touches.
2. That gain conditional on the other pillars, the book above all: information the book
   already holds adds nothing.
3. The pillar's fitted weight and its date-clustered error, which must rise.
4. Sides at an EV of 1 or more on later dates, what they claim against what they paid, and
   the top ten a slate, split by pick kind. Underdog even picks decide it.
5. The count of sides within 0.10 log-odds of break-even: an early signal, far less noisy
   than counting winners.

Raw Brier or mean error against outcomes, a calibration slope (the refit absorbs it) and
agreement with the line are poor guides on their own. The gate itself is
[ship_gate.md](ship_gate.md) and AGENTS.md "Judging model changes".

## 8. Limits and scripts

- The simulated information is new to every pillar. A real gain that repeats what the
  simulation or the book already knows is worth less.
- A market's number assumes the refit prices that market at a weight of its own. The
  production fit shares one weight across a league's stratum; that loss is not measured apart
  from the prior's.
- Markets with no model cell (41 percent of Underdog's posted offers on one counted board)
  are not in history and are not measured.
- The ranges are wide because the convex response makes the result hinge on the assumed size.
- Sides are counted at each offer's own fitted price, without the curve read, and every
  alternate rung and both apps count.

Scripts, in `~/backups/sportstradamus/2027-01-01-pillar-sensitivity/`: `sens_base.py` (the
base set), `sens_lib.py` (the simulated signal, the cross-fitted refit, the count),
`sens_describe.py` (what each pillar knows), `sens_fast.py` and `sens_fast_levels.py` (the
ideal refit by market), `sens_league.py` (the production refit), `prior_test.py` (§5) and
`ranked.csv` (every market, pillar and level).
