# Where a better prediction adds the most positive-EV bets: a sensitivity study

This report answers one question: among every market and every pillar (model, sportsbook
consensus, simulation), where would an improvement add the most sides that are truly worth
more than their price, once the blend is refitted on the improved pillar?

It is a point-in-time study, run on 2027-01-02 on the code of that day, and replaces the run
of 2027-01-01. Every number comes from read-only scripts saved under
`~/backups/sportstradamus/2027-01-01-pillar-sensitivity/` (§8), run on 448,214 settled,
published player offers on the sides the apps sold, game dates 2026-10-09 to 2027-01-01. Game
lines are left out.

## 1. The short answer

1. **NHL models first: shots, points, assists.** They are large under both rules for what a
   pillar can plausibly reach (§6), and the NHL blend keeps more of a model's gain than the
   other leagues' do (§5).
2. **Then NBA PRA**, the largest single market, and its family (REB, PR). The payoff depends
   on reaching NHL-like information over the app's price.
3. **Then a sharper NBA book pillar.** It adds the most per offer touched, and the blend keeps
   69 percent of its gain.
4. **Concentrate.** The count of positive-EV sides is steeply convex in how much a pillar
   learns (§4). One large gain in one large market is worth many small gains spread wide.
5. **Only two pick kinds can pay.** Underdog even picks and Underdog modified two-sided picks
   hold 358 of today's 399 positive-EV sides (§3).
6. **Do not judge a change by how many sides reach an EV of 1.** Two more days of games cut
   the NBA count from 209 to 92 with no change in code or prices (§3).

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
the log-loss the pillar gains over the app's own price on the rows it prices. The quartiles
below and the market table in §6 take off the gain one fitted weight shows by chance.

## 3. Today

399 sides are priced at an EV of 1 or more, about five a day, out of 448,214 offers.

| Pick kind | Offers | Median shortfall to break-even (log-odds) | Sides at 1 or more | Within 0.10 of break-even |
|---|---|---|---|---|
| Underdog even | 33,643 | 0.17 | 256 | 2,672 |
| Sleeper two-sided | 108,428 | 0.24 | 37 | 245 |
| Underdog modified | 152,661 | 0.49 | 102 | 707 |
| Underdog lone, long | 33,698 | 0.49 | 4 | 120 |
| Underdog lone | 3,002 | 0.44 | 0 | 0 |
| Sleeper lone | 36,397 | 0.51 | 0 | 1 |
| Sleeper lone, long | 80,385 | 0.82 | 0 | 0 |

**The count is fragile.** On the offers of the earlier run, today's code gives that run's
league counts exactly, so none of the code changes since then moved it. Adding the games of 12-31
and 01-01 did: NBA 209 to 92, NHL 239 to 269, NFL 41 to 38. The NBA's pillar weights are small
(0.05 to 0.30) and their standard errors are nearly as large, so a small shift in a weight
moves many offers across the bar. Redrawing the fit's training dates 24 times gives:

| League | As is | 10th to 90th percentile | With models +0.10, 10th to 90th |
|---|---|---|---|
| NBA | 92 | 50 to 279 | 520 to 1,548 |
| NHL | 269 | 231 to 593 | 1,050 to 1,729 |
| NFL | 39 | 41 to 213 | 142 to 502 |

The pillars know little beyond the app's price, and far more in the NHL than in the NBA (`d`):

| League | Model | Fallback | Book (where quoted) | Simulation |
|---|---|---|---|---|
| NBA | 0.04 | 0.05 | 0.03 | 0.06 |
| NFL | 0.06 | 0.03 | 0.07 | 0.06 |
| NHL | 0.09 | 0.14 | 0.07 | 0.16 |

Across markets the upper quartile of `d` is 0.10 for a model, 0.08 for the simulation and 0.07
for the book; inside the NBA alone it is 0.06, 0.07 and 0.04.

## 4. The response is convex

Sides added league-wide, ideal refit, by the size of the improvement:

| League, pillar | +0.05 | +0.10 | +0.15 | +0.20 |
|---|---|---|---|---|
| NBA simulation | 63 | 1,689 | 7,743 | 16,008 |
| NHL models | 225 | 1,679 | 6,057 | 12,448 |
| NBA models | 37 | 1,369 | 6,577 | 13,692 |
| NBA book, where quoted | 65 | 1,154 | 5,151 | 10,675 |
| NBA fallback cells | 40 | 998 | 4,817 | 10,213 |
| NHL book, where quoted | 63 | 647 | 2,879 | 6,490 |
| NFL models | 37 | 618 | 2,635 | 5,374 |
| NFL simulation | 27 | 362 | 1,518 | 3,177 |

A gain under 0.05 adds almost nothing. Doubling it to 0.10 adds 7 to 37 times as much.

## 5. The blend keeps part of a gain

With a pillar improved by 0.10 league-wide, the production fit prices this share of the sides
the ideal refit does: NBA book 69 percent, NBA simulation 42, NHL models 41, NHL book 40, NBA
fallback 27, NBA models 24, NFL models 12, NFL simulation 3.

The prior that holds each weight toward zero (`live_fit.PRIOR_LEGS`, 4,000 legs) is the cause.
Sides at an EV of 1 or more, and what they paid for 1 staked, at three prior strengths:

| League | Pillars | 4,000 legs | 1,000 legs | 250 legs |
|---|---|---|---|---|
| NBA | today's | 92, paid 1.167 | 164, paid 1.031 | 211, paid 1.119 |
| NBA | models +0.10 | 298, paid 1.086 | 887, paid 1.064 | 1,249, paid 1.032 |
| NHL | today's | 269, paid 0.993 | 942, paid 0.968 | 1,526, paid 0.983 |
| NHL | models +0.10 | 1,099, paid 1.045 | 2,792, paid 1.028 | 3,811, paid 1.031 |
| NFL | today's | 39, paid 1.431 | 297, paid 0.985 | 595, paid 0.886 |
| NFL | models +0.10 | 121, paid 1.105 | 764, paid 1.042 | 1,501, paid 1.008 |

On today's pillars a looser prior adds NHL and NFL sides that do not pay. Estimating the prior
at each fit was the earlier run's first recommendation; it was then tried four ways on
held-out offers and failed: the error did not move and the three to five times as many sides
paid 6 to 11 points under what they claimed. On improved pillars the same looser prior keeps
far more sides, and they pay about what they say. So the prior is not the first step. It is
tried again in the same trial as a pillar improvement that passes.

## 6. Ranked targets

Sides added over the window, ideal refit. The range lifts the pillar to the upper quartile of
what that pillar already knows, inside its own league at one end and across leagues at the
other (at least +0.03 and +0.05).

| # | Where | `d` today | +0.10 adds | Reasonable range | Was |
|---|---|---|---|---|---|
| 1 | NHL models (shots, points, assists) | 0.07 to 0.10 | 1,679 | 432 to 2,066 | 838 to 2,068 |
| 2 | NBA models | 0.01 to 0.05 | 1,369 | 35 to 963 | 57 to 1,794 |
| 3 | NBA book, where quoted | 0 to 0.02 | 1,154 on 61,640 rows | 20 to 201 | 37 to 274 |
| 4 | NBA simulation | 0.03 to 0.08 | 1,689 | 25 to 140 | 61 to 288 |
| 5 | NFL models | 0.04 to 0.06 | 618 | 19 to 272 | 30 to 557 |
| 6 | NBA fallback cells (PTS, PA) | 0.02 to 0.03 | 998 | 9 to 40 | 15 to 68 |

The order of the targets barely moved; the sizes did. The plausible end fell by about half
because the across-league upper quartile of a model's `d` moved from 0.11 to 0.10, and the
response is convex. The NBA book moves above the simulation: it adds more per offer and the
blend keeps more of it.

By market:

| Market, pillar | Rows | `d` today | +0.10 adds | Per 1,000 rows | Reasonable range |
|---|---|---|---|---|---|
| NBA PRA, model | 35,195 | 0.03 | 346 | 9.8 | 17 to 279 |
| NHL points, model | 44,036 | 0.10 | 275 | 6.2 | 26 to 169 |
| NBA PTS, fallback (no served model) | 34,255 | 0.03 | 254 | 7.4 | 3 to 14 |
| NHL shots, model | 33,883 | 0.07 | 213 | 6.3 | 55 to 337 |
| NBA PRA, simulation | 23,427 | 0.08 | 186 | 7.9 | 4 to 10 |
| NHL assists, model | 33,937 | 0.07 | 149 | 4.4 | 45 to 248 |
| NBA PTS, simulation | 22,721 | 0.08 | 135 | 5.9 | 1 to 6 |
| NBA REB, simulation | 24,686 | 0.04 | 102 | 4.1 | 8 to 21 |
| NHL points, book | 13,994 | 0.02 | 99 | 7.1 | 27 |
| NHL skater fantasy points, model | 3,649 | 0.12 | 95 | 25.9 | 15 |
| NBA REB, model | 24,629 | 0.05 | 94 | 3.8 | 1 to 38 |
| NBA PTS, book | 12,498 | 0.02 | 85 | 6.8 | 1 to 19 |
| NBA PR, simulation | 11,627 | 0.03 | 60 | 5.2 | 4 to 16 |
| NBA PR, model | 10,518 | 0.01 | 50 | 4.7 | 3 to 45 |
| NBA PRA, book | 7,088 | 0.00 | 47 | 6.6 | 4 to 14 |
| NFL receptions, model | 12,668 | 0.06 | 46 | 3.7 | 3 to 19 |
| NFL receiving yards, model | 11,258 | 0.04 | 41 | 3.7 | 4 to 26 |

Not worth effort for this goal: lone sides on either app, more NBA book coverage at the book's
present information (no side), NHL and NFL fallback cells, and MLB and WNBA until they are in
season (no side at 1 or more in the window; MLB models need +0.15 to add 149).

The simulation already prices nearly every NBA and NFL offer since mid-November and NHL offer
since 2026-12-21, so extending its coverage is done; the window's older rows predate it.

## 7. Next steps and what to measure

In order:

1. NHL shots, points and assists models.
2. The NBA PRA model, then REB and PR.
3. The NBA book pillar's sharpness on the lines books quote.
4. The NBA simulation on REB, PR and PRA; served models for NBA PTS and PA.
5. NFL receptions and receiving yards models.
6. With the first of these that passes: the estimated prior on the pillar weights, again.

A candidate improvement is measured by, in order of weight:

1. The held-out log-loss gain of the refitted blend with the candidate against the control,
   on posted props at the posted line, by league and pick kind, with intervals that resample
   whole game dates. The target is 12 × 10⁻⁴ or more on the rows it touches.
2. That gain conditional on the other pillars, the book above all: information the book
   already holds adds nothing.
3. The pillar's fitted weight and its date-clustered error, which must rise.
4. What the top ten sides a slate claim against what they paid, on later dates, split by pick
   kind. Underdog even picks decide it.
5. The count of sides at an EV of 1 or more, only with its spread over redrawn training dates
   (`sens_stability.py`). The count within 0.10 of break-even, which the earlier run called a
   steadier signal, is not one: a near count (an EV of 0.97 to 1) in the NBA fell from 595 to
   279 on the same two days.

Raw Brier or mean error against outcomes, a calibration slope (the refit absorbs it) and
agreement with the line are poor guides on their own. The gate itself is
[ship_gate.md](ship_gate.md) and AGENTS.md "Judging model changes".

## 8. Limits and scripts

- History keeps the prices each offer had on its day. The models sent on 2027-01-02 (the NFL
  retrain) and that day's NFL carries fix have no settled offers yet, so the pillars here are
  those of the window. The blend, the sides and the counting are the current code's.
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
ideal refit by market), `sens_league.py` (the production refit), `sens_stability.py` (§3, the
redrawn dates), `prior_test.py` (§5) and `ranked.csv` (every market, pillar and level).
