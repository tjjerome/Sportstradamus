# Lane brief — three pillars: consensus, model and simulation, blended; game lines

> Status: ACTIVE. Game totals, spreads, and moneylines have a pregame pricing, settlement,
> and mixed-entry path. The full-game model can price all five leagues. NFL and NBA have the
> simulation for full games and first halves. Standalone edges graduate after the posted
> validation in §7, priced at what the app posts.

## 1. Mission

Every offer is priced from three pillars, the sportsbooks' consensus, the LightGBMLSS models
and a game simulation, blended by one fit that weighs each pillar by its record on settled
posted picks: the technique behind the board's Win % ([profit-engine.md](profit-engine.md)
§5.1). Game lines (spread, total, moneyline, team totals, first-half and period lines) join
the player props on the board, in the entry search and on the slip.

## 2. Read first (in order)

1. [profit-engine.md](profit-engine.md) §5.1: the EV fit this lane extends (its form, prior,
   strata and the no-evidence price). Not restated here.
2. §3 to §6 of this brief.
3. [docs/simulation.md](../simulation.md) and `src/sportstradamus/simulation/__init__.py`
   (the simulation's contract, in its docstring),
   `blend/ev_stamp.py`, `blend/live_fit.py`, `prediction/scoring.py` (`score_team_offers`)
   and `prediction/team_legs.py`.
4. [docs/underdog_api.md](../underdog_api.md): the team and match lines' payloads (which side
   the Over slot is, and the handicap's sign).

## 3. Locked decisions (owner, 2026-12-01)

1. Predictions are a blend of three pillars: the consensus line, the LightGBMLSS models and a
   game simulation, weighted by past performance as Win % already is.
2. Each pillar lives in its own package (`consensus/`, `model/`, `simulation/`); they meet only
   in `blend/`. `training/` and the distribution modules (`skew_normal.py`,
   `skew_normal_centered.py`, `double_poisson.py`, `hurdle.py`) stay where they are: every
   served pickle references those module paths.
3. Game lines, first-half picks included, join the offerings.
4. A game line mixes with player legs in one entry. In the owner's words: "Underdog refuses a
   game line unless a player of both teams is selected. You can pick two players on opposing
   teams and a game line for their game and have it be valid. There will be no correlation
   across games. Build the search with empty correlations and that constraint. It should
   work fine once the correlation engine is extended to include game lines."
5. `src/deprecated/` is gone: code with no caller is deleted, and git is the archive.

## 4. The pillars and the blend

| Pillar | Package | Stamps (the chance of the `Bet` side at the offer's line) | Today |
|---|---|---|---|
| Consensus | `consensus/` (`book_consensus`, `book_stamp`) | `Book Prob`, with `Book Mean`, `Book Count`, `Book Class`, `Book Observed At` | player props and exact game selections |
| Model | `model/` (`serve`, `model_prob`, `book_quotes`, `offer_records`, `feature_log`) | `Win Prob`, with the model's fields (`Projection`, `Model EV`, …) and the books' distribution its book leg read (`Book Base Mean`, `Book Param`, `Book Skew`, `Book Gate`) | player props and full-game total and margin |
| Simulation | `simulation/` | `Sim Prob`, with `Sim Mean` | player props and game scores in NFL and NBA |

`blend/ev_stamp.stamp_records` stamps one app's records with the pillars in turn (books,
then `simulation.stamp`), then `blend/live_fit.score` prices each record (`Fit Prob`,
`Fit Prob Low`, `EV`; the offer's own price is kept as `Offer Fit Prob`) and `live_fit.picks`
flags the board's picks. Once both apps are stamped, `ev_stamp.price_curves` draws each
player-market's one fit distribution over both apps' lines, reads every offer's price off it
and flags the picks again (§4.1). Every column rides to `current_offers` and history.

The fit gives each pillar one term: `w_book`, `w_model` (`w_fb` on a withheld cell's book
stand-in) and `w_sim`, beside the app's own price (`a1`). A pillar that did not price an offer
adds zero to it, and a term no row feeds is never fitted (NaN in the table), so the simulation
earns weight only from settled live picks it priced, against the prior toward zero. The fit
runs per league, app, book class and market level (§5): team lines never share weights with
player props, and a stratum without `MIN_FIT_LEGS` settled legs prices at the app's fair price.
A game stratum also fits on the live replay's settled selections
([ARCHITECTURE.md](../ARCHITECTURE.md) §Onboarding a New Kind of Line), and a game line at the
books' own number (class A) fits with its market's alternates (B): the two differ only by the
book term, zero where no book prices the line. A market no book quotes (C) stays apart.

Adding a pillar: its package, a `stamp` that returns its column, one entry in
`live_fit.PILLAR_PROBS`, its term last in `live_fit.TERMS` (a stored table's covariance
follows that order), its column in `history_schema.DECISION_COLS`, its call in
`stamp_records`, its leg and share in `fit_curve` (a distribution the pool weighs by its term's
weight), and its row in `pillar_scores.PILLARS`.

### 4.1 The fit's distribution

The board's Win %, its Projection and the curve the detail dialog's Model tab draws come out
of one distribution per player-market (a player's stat on a game date), the same on every line
either app posts of it (`blend/fit_curve.py`, `blend/tilt.py`). The owner, 2026-12-04: "The
projection and win % shown on the board should be able to be pulled directly out of the
distribution shown in the details." And 2026-12-05: "Each player-market should have the exact
same distribution regardless of which app line we're looking at", from one tilt fitted across
its offers, not piecewise, with no negative values on a curve.

- **Legs.** Each pillar's own distribution of the stat, binned in whole units on one lattice
  for the player-market: every whole line at the centre of its push bin, every other line on a
  bin edge. For fractional cuts that cannot share a unit lattice, such as NBA fantasy points
  at 32.15 and 32.5, the same distribution acquires extra edges at the exact thresholds.
  A cut inside a whole line's bin has a matching cut across its centre so the whole score
  remains the push atom. The bins start at the
  one holding 0, which takes every leg's chance below it: the served SkewNormal's smear below 0
  and the simulation's real negative yards. No line is negative, so no line's split moves.
  - the served model's predictive distribution (`helpers/distributions.predictive_cdf`, through
    the cell's recal map); on a book-fallback row, the books' distribution it served;
  - the books' distribution at the mean and fitted shape the model pillar read their price
    (`Market EV`) at; none where that read stopped at `get_ev`'s ceiling (`ev_ceiling`), a
    bound on their price and not their mean. A SkewNormal at the skew clamp, a half-normal
    whose wall gives its far side no chance (878 of a board's 2,150 books' SkewNormals on
    2026-12-06), is read as the Normal of its mean and spread: the pool keeps no chance any
    leg denies;
  - the simulation's simulated values at their games' weights (`simulation.legs`), with one
    simulated game's share of the model's curve mixed in, so a value no game reached keeps a
    chance.
- **Pool.** Each offer's logarithmic pool, the way `fused_loc` blends the model with the
  books, weighted by its `Model Share`, `Book Share` and `Sim Share`: each pillar's part of the
  positive weight its term earned in the offer's stratum of the fit (`w_model`, or `w_fb` on a
  fallback row; `w_book`; `w_sim`), counted only where the pillar priced the offer. Where no
  weight is earned, the model has it all. The player-market's pool is the mean of its offers'
  log pools, one an app and line.
- **Tilt.** The pool is multiplied by `exp(θ₁z + θ₂z²)`, z a value's standard score under the
  pool, chosen so the curve's push-voided chance of each offer's Over comes nearest that
  offer's own fitted chance (`Offer Fit Prob`), in log loss with each app's line weighing
  alike. A lone side priced under even, an alternate rung's long shot, is no target
  (`fit_curve.steers`): the EV fit reads those about 3 points high, and on settled history
  (292,766 offers, 69 game dates, intervals resampling dates) a curve drawn to them too priced
  the other lines of their player-markets worse, Brier +2.16 [+1.31, +2.99] ×10⁻⁴. One line
  says nothing about spread: there θ₂ is 0 and the curve meets the offers' mean
  chance exactly (one offer: its own Win %), a straight line added to the log-density, so a
  Poisson stays a Poisson. Over two lines or more θ₂ lets the curve narrow to the apps'
  ladders, and a stretch lets it widen: before the factor, the pool's values spread from its
  median on a log scale by s in `tilt.STRETCH_SPAN` (a value k times the median moves to as far
  as k² times it; 0 stays at 0), at `tilt.STRETCH_PRICE` of log loss per unit of log s, fitted
  with θ₁ and θ₂. The factor is one smooth factor with no step at any line: entropic tilting to
  a mean and a variance (Robertson, Tallman & Whiteman 2005; Krüger, Clark & Ravazzolo 2017). θ₁
  stays within `tilt.TILT_SPAN` of the pool's standard deviations and θ₂ within
  `tilt.SPREAD_SPAN`, at most 0;
  a player-market the tilt cannot fit there, or a pool on one value (a served mean of 0), draws
  no curve. Each of its offers shows its own price, `Offer Fit Prob`, as its Win % and EV,
  with no projection, and is never a pick or an entry leg (`live_fit.playable`): priced
  apart, the two apps can disagree at one line.
- **Prices.** Every offer's `Fit Prob` is the curve's chance of its side at its line, a push
  voided. The same curve supplies `Push Prob` for the entry pricer.
  `Fit Prob Low` keeps its distance below it in log odds and `EV` its payout, and the
  picks are drawn again. `Offer Fit Prob` keeps the offer's own price: the control the
  scoreboard reads ([profit-engine.md](profit-engine.md) §7). A posted side that is no target
  keeps its own offer's price as its `Fit Prob`: read off the curve instead, 3,897 of them
  showed an EV of 1 or more and paid 0.674 on the unit; at their own price one did, and the
  other lines price as before (Brier +0.00 [−0.06, +0.06] ×10⁻⁴).
- **Why the spread term narrows and the stretch widens.** On settled history priced by
  walk-forward fits, NHL count markets rebuild exactly (44,844 offers): against the per-offer
  Win % the narrowing curve's Brier moves −0.94 [−1.51, −0.42] ×10⁻⁴ and its log loss −2.02
  [−3.24, −0.85] ×10⁻⁴ (intervals resample game dates), the alt lines −0.47 [−1.88, +1.13]. A
  tilt of the mean alone priced the alt lines worse under every weighting tried (+4.5 to +9.0
  ×10⁻⁴). A spread term that may also widen priced worse (NHL −0.25) and broke the curve's
  shape: `exp(θ₂z²)` with θ₂ above 0 outgrows any tail heavier than a Normal's, so a back's
  receiving yards drew a median of 12 and a mean of 99. NBA rebuilds only approximately (the
  books' per-player shapes are not stored), −0.46 [−1.44, +0.55]; NFL approximately too (no
  simulation draws or recal maps), MLB and WNBA not at all.
  - Narrowing alone missed the NFL's alternate ladders: a log pool follows its thinnest-tailed
    leg (Genest & Zidek 1986), the books' clamped SkewNormal or a model's Normal against the
    simulation's heavier tail, and no factor puts chance where the pool has none. On the
    2026-12-05/06 boards 5 to 10 NFL player-markets missed an offer's own fitted chance by over
    10 points (a quarterback's rushing yards by 33), holding up to 9 of the 36 NFL picks, and
    on the replay NFL's curve priced worse than the per-offer Win %, +2.50 [+1.03, +4.08].
  - The stretch, against narrowing alone on the replay: NFL −1.66 [−2.61, −0.64] ×10⁻⁴ (11 % of
    its ladders stretched; on them the realized log score gains 0.28 [0.11, 0.50] nats), NHL
    +0.03 [−0.06, +0.13] (1.3 %), NBA −0.08 [−0.20, +0.06] (1.1 %). NFL against the per-offer
    Win % becomes +0.85 [−0.48, +2.48]. On six saved boards no offer is missed by 10 points, 3 to
    6 % of NFL and NBA ladders stretch and almost none of the NHL's, and none puts mass at the
    grid's top.
  - Its price is fixed per unit of log s, so a ladder that says little of spread is not
    stretched at all. A price growing with log s stretched every ladder a little and pulled the
    NHL's main lines toward their alternate rungs (+1.02 [+0.13, +2.00] ×10⁻⁴); fixed prices of
    0.05 and 0.075 did the same (+0.78, +0.49, intervals above 0). Research: the lane's
    `research/fit_curve/widening/`.

  The picks' return moved by nothing the intervals tell from zero.
- **Columns.** `Fit Median`, the curve's median (read inside the bin where its chance crosses
  ½, as if spread evenly across the values it holds, none below 0), is the board's Projection: it sits on the side the curve
  favours at every line, where the mean need not (a right-skewed curve's mean sat over a line
  its Under was favoured at). `Fit Mean` is the curve's mean, which the pillars' scorecard
  grades (§4.2). `Projection` keeps the model pillar's served mean. Every row of a
  player-market shares one `Fit Mean` and `Fit Median`. History keeps the shares,
  `Offer Fit Prob`, `Fit Mean` and `Fit Median`. The board snapshot keeps every column
  `fit_curve.curve` reads, and `current_sim_legs.parquet` the simulation's legs of the board's
  offers, so the dashboard redraws the same curve from a player-market's rows
  (`tests/golden/test_fit_curve.py`): exactly at one line, and over a ladder to the
  optimizer's tolerance (on prod's first curve board, 0.007 in a quarterback's median yards),
  so the Model tab prints the board's own Win % and Projection. An app whose entry search
  fails after the curves are drawn leaves its offers in the other app's curves for that run.
- **Game distributions.** Full-game prices across both apps read one distribution of final scores.
  The EV fit supplies targets for the full-game draws. An early window reads the corresponding
  scores from those same weighted game paths. A league still waiting for its simulation reads
  its full-game distribution from the total and home-margin models. Standalone EV integrates
  push or half-payment mass and the price the app posts.

### 4.2 The pillars' scorecard

Each night `reflect` grades every pillar, the fit included, on the fit's own settled window
(`blend/pillar_scores.py`; written last, after `simulation.prewarm`, to
`data/runtime/pillar_scores.parquet` and `pillar_calibration.parquet`):

- its Brier score and log loss less the app's price (the fit's no-evidence price), on the rows
  it priced and on the rows every pillar priced;
- its bias and its reliability bins;
- its mean's error against the result, by market, beside the line's.

Intervals resample whole game dates. The model pillar is graded on its served rows only: a
fallback row's number is the books'. Lab Diagnostics' Pillars section draws the scores
(`dashboard/components/pillar_diagnostics.py`).

## 5. Game lines through the pipeline

An explicit game selection carries its official game identity when available, platform option ID,
market, score window, selected outcome, threshold, and equality rule. Totals compare the two
scores' sum with the threshold. Spreads store the home handicap. Three-way moneylines store the
draw as its own selection. Legacy team offers still have their `Market Level`.

- `confer` and `vigil` retain pregame sportsbook quotes on the exact game and line. Underdog's
  lobby supplies posted selections and their displayed payouts; Sleeper's Team Picks their
  asks. [Prices](../OPERATIONS.md)
- `meditate` fits the full-game models. NBA uses validated threshold trees with a
  separate team model for spreads and calibrated moneyline odds. NFL uses historical
  point frequencies for totals, calibrated percentiles for spreads and team strength
  for moneylines. The other leagues use LightGBMLSS on pregame team form and rest.
  `prophecize` writes the same fit's projected game lines and platform offers to the dashboard
  snapshots. The score window code enables the first half for NFL and NBA, with league
  windows registered for WNBA first half, NHL first period, and MLB first and first-five innings.
- `reflect` grades a full game from the official game ID and final score, and an early window
  from NFL period totals, the NBA, WNBA and NHL play-by-play score at the window's last period,
  or MLB's box runs through the first or fifth inning (`stats/game_scores.window_scores`). A
  missing outcome stays pending.
- The blend fits each app selection once at its latest eligible pre-slate forecast. The general
  pillar diagnostics use the same pre-slate selection rule. The release gate grades the
  [verified all-in order prices](../data_collectors.md#forward-capture-collectors).
- Mixed entries use the fitted game/player pair correlations and in-app eligibility and payout
  rules. Before the quote, Games shows the joint all-hit probability and all-hit break-even
  payout. The locked slip carries the quoted payout schedule for grading.

## 6. Remaining rollout

- The [simulation lane](game-simulation.md) owns NHL, MLB, and WNBA engines and their
  segment-score stores. The Games page shows those leagues' full-game forecasts while the
  simulation is unavailable.
- Automated Sleeper coverage requires a verified source of the mobile product's selections
  and all-in prices. Standalone recommendations are gated on settled, actually posted quotes.
- Historical NHL shootouts need an official final score where old team logs omitted the
  deciding goal. The NHL update now retains the official final scoreboard for new games.

## 7. Acceptance

A pillar or a pricer is judged as AGENTS.md's "Judging model changes" says: by its error on
the priced population (posted lines at their posted price), with intervals that resample whole
game dates, then by the scoreboard ([profit-engine.md](profit-engine.md) §5.2, §7). The [model and simulation replay](../data_collectors.md) grades pooled weekly edges.
The separate blend release check requires Brier below 0.25 and a positive return for the model, simulation, and blend
wherever the pillar serves. Measure both in the last 14 calendar days of completed games
and in the last three calendar months, using the verifiable history in each window. On each
slate, select up to three positive edges in descending order of distance from the app price,
using verified all-in prices available together before the first game starts. Selections compete
across market types and sportsbook coverage classes within each app, league, and score window.
Each pillar ranks the priced selections it forecast using its own probabilities of refunds and
half-payments. Grade returns only after the selected bets on a slate settle. The full-game
blend compares its error and return with both the app and sportsbook controls. An early
simulation uses the app control and requires the sportsbook comparison when enough paired
observations exist. Before a simulated league's first push, replay it on settled game dates
(`live_fit.walk_forward` over history rows that carry its `Sim Prob`). Compare `w_sim` and
the replay's return against the control. [simulation.md](../simulation.md) §8 holds the
checks and each league's read.

## 8. Where things live

| Path | What |
|---|---|
| `src/sportstradamus/consensus/` | `book_consensus` (the weights behind `Book Prob`, refit nightly), `book_stamp` |
| `src/sportstradamus/model/` | `serve.score_league` and `archive_markets`, `model_prob`, `book_quotes`, `offer_records` (`SCORED_RECORD_COLS`), `feature_log` |
| `src/sportstradamus/simulation/` | the simulation: `stamp`, the nightly jobs and `LEAGUES` in `__init__.py`; its module map is [simulation.md](../simulation.md) §1 |
| `src/sportstradamus/blend/` | `live_fit` (`TERMS`, `PILLAR_PROBS`, `fit`, `score`, `strata`, `picks`, `walk_forward`), `ev_stamp` (`stamp_records`, `price_curves`, `EV_STAMP_COLS`), `fit_curve` (`curve`, `shares`, `stamp`; §4.1), `tilt` (`fit`; §4.1), `pillar_scores` (`scores`, `calibration`; §4.2) |
| `src/sportstradamus/prediction/scoring.py` | `process_offers`, `score_team_offers` |
| `src/sportstradamus/prediction/team_legs.py` | how a non-player leg differs in the entry search |
| `src/sportstradamus/leg_schema.py` | the stored leg (`level`) and `leg_label` |
| `src/sportstradamus/dashboard/components/game_lines.py` | the Games page's game lines, or their scar |
| `src/sportstradamus/dashboard/components/scars.py` | `coming_scar`, the panel every §6.9 scar renders |
| `src/sportstradamus/dashboard/components/deep_dive_ladder.py` | the detail dialog's Model tab: the player-market's one fit distribution, an alt-line explorer |
| `src/sportstradamus/dashboard/components/pillar_diagnostics.py` | Lab Diagnostics' Pillars section |
| `tests/golden/fixtures/team_leg_records.json` | one team, one matchup and one game record the engine and dashboard tests share |

## 9. Working rules and traps

- Player output stays byte-identical until a team row exists: rehearse prod's board before an
  engine or dashboard push ([pair-correlation.md](pair-correlation.md) §7 names the scripts).
- Imports run `prediction` → `blend` → {`consensus`, `model`, `simulation`}; `model` never
  imports `prediction`, and `prediction/__init__.py` stays a docstring (its re-exports closed
  an import cycle through `training`).
- A pickle names its module path: never move `training/` or a distribution module.
- The correlation key is `Player|Market|Bet`, with no line: two lines of one market share it.
- Line stars compete with players for the map's default places on `EV`
  (`constellation_spacing.default_stars`, outside the per-player and per-team floors). A line
  at the app's fair price can outrank most player legs, so only the highest-EV side of each
  question (a window's winner, spread or total) competes.
