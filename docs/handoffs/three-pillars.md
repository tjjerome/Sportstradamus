# Lane brief — three pillars: consensus, model and simulation, blended; game lines

> Status: ACTIVE (opened 2026-12-01). Built: each pillar in its own package, the blend's
> simulation term, the team-market seams through the scrape, scoring, entry search, ledger
> and dashboard (dormant until rows arrive and scarred in the UI), the simulation's shared
> core with its NFL engine ([simulation.md](../simulation.md)), the fit's distribution behind
> the board's Projection and the detail's Model tab (§4.1), and the pillars' nightly scorecard
> on Lab Diagnostics (§4.2).
> Next (owner): the simulation's Games-page lines and its NBA, NHL, MLB and WNBA engines (their
> own lane, [game-simulation.md](game-simulation.md)), the team-market pricer, then §6 in order.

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
| Consensus | `consensus/` (`book_consensus`, `book_stamp`) | `Book Prob`, with `Book Mean`, `Book Count`, `Book Class`, `Book Observed At` | live; no game line yet (§6.4) |
| Model | `model/` (`serve`, `model_prob`, `book_quotes`, `offer_records`, `feature_log`) | `Win Prob`, with the model's fields (`Projection`, `Model EV`, …) and the books' distribution its book leg read (`Book Base Mean`, `Book Param`, `Book Skew`, `Book Gate`) | live on player markets; NaN on a line no model prices |
| Simulation | `simulation/` | `Sim Prob`, with `Sim Mean` | live on NFL player markets; NaN for a league with no engine, a player the game does not list and a market its box cannot form |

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
  bin edge. Lines no unit lattice holds draw no curve (6 of 2,182 player-markets on 2026-12-05:
  NBA fantasy points posted at 32.15 on one app and 32.5 on the other). The bins start at the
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
  alike. One line says nothing about spread: there θ₂ is 0 and the curve meets the offers' mean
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
  no curve, and its offers keep their own prices.
- **Prices.** Every offer's `Fit Prob` is the curve's chance of its side at its line, a push
  voided; `Fit Prob Low` keeps its distance below it in log odds and `EV` its payout, and the
  picks are drawn again. `Offer Fit Prob` keeps the offer's own price: the control the
  scoreboard reads ([profit-engine.md](profit-engine.md) §7).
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
  (`tests/golden/test_fit_curve_roundtrip.py`): exactly at one line, and over a ladder to the
  optimizer's tolerance (on prod's first curve board, 0.007 in a quarterback's median yards),
  so the Model tab prints the board's own Win % and Projection. An app whose entry search
  fails after the curves are drawn leaves its offers in the other app's curves for that run.
- **Not yet.** A team, matchup or game line draws no curve: no model or simulation leg prices
  one yet. The books' leg is the model pillar's read of their price while its share is the
  weight the consensus (`Book Prob`) earned, and the two reads can disagree.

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

`Market Level` says what a line is about. Underdog's scraper stamps it from the appearance
type and the line's options (`books/underdog.py:_ud_offer`); Sleeper posts player lines only.

| `Market Level` | What the line is about | `Player` | Over / Under slot |
|---|---|---|---|
| `player` | a player's stat | the player | higher / lower, yes / no |
| `team` | one team's stat (team total, team TDs) | the team | higher / lower, yes / no |
| `matchup` | a pick between the teams (moneyline, spread, 1H / F5 / period versions) | home team | home / away |
| `game` | a game-wide stat (game total, period total) | home team | higher / lower, yes / no |

A history file or snapshot written before the column existed reads its rows as `player`
(`helpers/io.read_history`, the dashboard's `_OFFER_DEFAULTS`): exact, since no team line was
ever recorded.

The path of a non-player line:

1. `prediction/scoring.py:process_offers` archives every line, then hands the non-player
   offers to `score_team_offers(league, markets, platform)`. It returns no record today.
2. Its records are stamped and blended with the players' (§4).
3. The entry search (`prediction/correlation.py` with `prediction/team_legs.py`) gives each
   non-player leg a slot (`TEAM` for team and matchup lines, `GAME` for game lines; no
   position), keeps a game's lines out of one entry, caps a game's lines in the pool, and
   admits a line only beside a player of each team in its game. Every pair with a team leg
   prices at ρ = 0 until a pair table names the `TEAM` / `GAME` roles. No model scores a
   line, so an entry's model chance (`parlay.GameArrays.p_model`) takes the line's
   `Fit Prob`: the `Model EV` of an entry holding a line is part model, part blend.
4. Stories read player legs only; the paper ledger skips an entry with a non-player leg until
   `reflect` grades team lines (§6.6).
5. The dashboard shows it through `leg_schema.leg_label`, the Board's Markets control
   (All / Players / Teams) and the scars of §6.9; a field no pillar wrote reads "—". The
   label carries the side and its line, so a line's card shows the label alone and a
   matchup's Line cell stays blank: its stored line is the home team's handicap.

**The record a pricer returns** has `offer_records.SCORED_RECORD_COLS`, as a player's: `Player`,
`Team`, `Opponent`, `Market` (the raw label, e.g. `match spread`), `Market Level` and `Line` as
the scraper keyed them; boosts scaled as `finalize_records` leaves them; `Bet` chosen by the
pricer; `Win Prob` the model's chance of that side or NaN (then `Model Version` NaN); the
model-only fields (`Projection`, `Model EV`, `Standalone Prob`, `Kelly`, distribution
parameters) NaN; `Push Prob` for an integer line.

## 6. Friday plug-in list (owner)

Each item names where it plugs in. The scars of item 9 flip by themselves when rows arrive.

1. **The simulation's next leagues and its panels**: the NFL is simulated
   ([simulation.md](../simulation.md)); the NBA, NHL, MLB and WNBA engines and the dashboard's
   panels are the [game-simulation](game-simulation.md) lane's.
2. **The team-market pricer**: the body of `prediction/scoring.py:score_team_offers`,
   returning records as §5 says.
3. **Names**: team markets in `stat_map.json` and `market_display.json`. Until then a label
   reads as its slug (`match spread` → "Spread"), so a game total reads "Points".
4. **Book game lines**: the archive keeps no game-line ladder (`set_team_books` stores `ev`
   only), so `book_stamp` cannot price a game line; no spread market is stored and no `_h1`
   market is requested from the Odds API.
5. **Team codes**: Underdog's lobby codes for some teams (NBA `NY`, `SA`, `LA`) differ from
   the stats' and the books' (`NYK`, `SAS`, `LAC`); `helpers/text.py:ABBR_MAP` holds none of
   these, and the archive title-cases Underdog's team entities. Normalize before joining a team
   line to book quotes or `teamlog` results.
6. **Grading**: `analysis._resolved_actual` reads the player gamelog, so a team line stays
   pending. `teamlog` holds final scores; period scores are stored for the NFL alone
   (`data/leagues/nfl/period_scores.parquet`, simulation.md §9), so another league's
   first-half lines need a source. With grading in place: let a non-player row with no `Win Prob` through
   `realized.settled_offers`, make `live_fit.fit` skip a stratum whose design has no column
   (an even-payout line with no book, model or simulation price; the complexity gate counts
   that branch), and lift the ledger's two skips (`strategies/ledger.py:_platform_candidates`
   for same-game entries, `strategies/_ledger_cross_game._fitted_legs` for the cross-game pools).
7. **Correlation**: pair-table cells for the `TEAM` / `GAME` roles; a side-free `game` scope
   in `correlation._model_corr_map` and `training/pair_fit.settled_pairs`; a team branch in
   `pair_fit` reading archive lines and `teamlog` results; the role-free pair fallback
   (`pair_correlation.correlation`) limited to player legs; team keys in `banned_combos.json`
   where Underdog reprices a team × player pair.
8. **Stories** that tell a game line's side of the night (they read player legs only today).
9. **Scars** flip when their rows exist: the Board's "◈ Game lines — coming" (Markets on
   Teams with no line on the board), the Games page's game-lines panel (the book's total,
   spread and favourite until the game has a simulation row or lines of its own,
   `dashboard/components/game_lines.py`), "◈ Team stars — coming" under the constellation
   (`slip_builder`), and the deep dive's "◈ Game simulation — coming" where a line's
   distribution goes until `current_sim_games` holds its game
   ([game-simulation.md](game-simulation.md), stage 2).

## 7. Acceptance

A pillar or a pricer is judged as CLAUDE.md's "Judging model changes" says: by its error on
the priced population (posted lines at their posted price), with intervals that resample whole
game dates, then by the scoreboard ([profit-engine.md](profit-engine.md) §5.2, §7). The blend
needs no separate gate: a pillar's weight is what its settled picks earned. Before a
simulated league's first push, replay it on settled game dates (`live_fit.walk_forward` over
history rows that carry its `Sim Prob`) and read `w_sim` and the replay's return against the
control; [simulation.md](../simulation.md) §8 holds the checks and each league's read.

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
| `src/sportstradamus/dashboard/components/deep_dive_model.py` | the detail dialog's Model tab: the player-market's one fit distribution |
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
  at the app's fair price can outrank most player legs; if lines crowd the map, cap them there.
