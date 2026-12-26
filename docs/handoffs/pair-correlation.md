# Lane brief — pair correlation: a pair table for every league

> Status: DONE (closed 2026-11-30). Built: every league's table on the one fit of §4, served
> and refit weekly (the NFL moved onto it on its review, §5); the NBA's and NHL's play-by-play
> links, collected nightly; both leagues' slopes on their links (the NBA's read neutral and the
> owner kept it); and one build for the five leagues, the per-team tables and the NFL's first
> form retired. Since 2026-12-26 an entry reads the table mixed with the game's simulation, by
> weights refit nightly (§5, "The mix").

## 1. Mission

A same-game entry is priced on how its legs go together. The NFL prices every pair of a game's
legs from one table fitted at posted lines and keyed by each leg's role
([profit-engine.md](profit-engine.md) §5.3, "The pair model"). The other four leagues read
per-team tables that lost to no correlation at all on this season's boards (§5.3, "The other
leagues"). This lane gives each of them a pair table of the same build, carries what is specific
to two players through a link measured from play-by-play, and retires the per-team tables once
all five leagues have one.

## 2. Read first (in order)

1. [profit-engine.md](profit-engine.md) §5.3, from "Per-team correlation tables" through "The
   other leagues": the NFL's form, fit and acceptance, then every read behind this lane (what
   pools, which role each league keys on, the NBA's pass, the NHL's shared goal). The numbers
   live there and are not repeated here. §5.2 holds the keep rule.
2. `src/sportstradamus/prediction/pair_correlation.py`, `src/sportstradamus/training/pair_table.py`
   and `src/sportstradamus/training/pair_fit.py`: the lookup, the fit and the weekly refit, 814
   lines together.
3. [OPERATIONS.md](../OPERATIONS.md), where meditate's outputs and the prod sync are listed: a
   league's first table ships by commit, every refit after it by the sync.
4. The profit-engine lane's `STATE.md` entries of 2026-11-28 and 2026-11-29
   (`~/backups/sportstradamus/2026-11-25-profit-engine/`): each read's run, files and numbers.

## 3. Locked decisions (owner)

1. Correlation carries what is specific to a player's role on his team: "There is good
   information there and we need to pull it out, not paper over it for the sake of a larger
   sample" (2026-11-28). The questions it must answer: "when a QB is going over in passing
   yards, which receiver is benefiting?", "when a WR is going over their receiving yards, how
   does it affect the other receivers on the team?", "if a basketball player like Steph Curry
   is going over on assists, who is scoring those points? are his favorite passing targets
   different than other point guards in the league?"
2. Every market combination the board posts is covered: "make sure we're looking across every
   market combination. My tests were just examples and aren't nearly exhaustive" (2026-11-28).
3. Dependence enters through the joint distribution, never as a factor on a probability: "I
   would rather transform the projection distribution based on the other legs selected in the
   slip than apply a correction factor directly to the probability"; "copula also works, I
   just don't want to be doing direct affine transformations of probabilities" (2026-11-28).
4. Recurring work has two homes: "Pool all nightly jobs into reflect and all weekly jobs into
   meditate"; "Anything consumed or changed in meditate needs to be copied via the prod sync
   scripts"; "Be cognizant of compute time for these repeated runs" (2026-11-29). No manual
   admin step refits a table.
5. Order: "Start the NHL and NBA builds while collecting play by play data. Watch the compute
   time for that nightly run. We can move it to weekly meditate if it takes too long to run
   nightly"; "Start on MLB and wnba after the two active leagues are done and NFL is updated
   and pushed" (2026-11-29). The NFL's update was read and added nothing (§5.3, "Other role
   keys"); its review later moved its table onto the one fit (§5).
6. `devel` is the lab: no league's entries are switched off there. A league whose table fails
   its acceptance keeps its per-team tables.

## 4. The build

One build serves every league.

1. **The fit.** `pair_table.fit` takes two levels and one pooling rule in place of the
   hand-made market kinds and the fixed strength the NFL's first form used: a market pair's
   constant with roles pooled, then the role cell around it. A constant is the value that fits
   its pairs best less η² / 2τ², τ the spread of that level's real constants in its scope: where
   the likelihood is quadratic that keeps information · τ² / (information · τ² + 1) of its best
   value, and near the bound, where tanh flattens and the information there is small, it keeps
   what the pairs show (one quarterback's passing yards and qb yards agree in 92 % of 266 games
   and read .90, where that share of the best value kept .23). A level with no spread adds
   nothing. Each constant is found by forty halvings of the bound's range, every key at once,
   which is most of a fit's time (252 seconds of MLB's 7-minute refit). Pairs are collapsed
   to counts first: a prop's chance takes one of ten values a market, so a pair is its cell,
   its two tenths and its four outcomes, and the NHL's 14.6 M pairs become about 500,000 rows
   with nothing lost. A league's table then holds its market pairs, its cells and its slopes.
2. **The role.** A league's role is one function of the listed position and the player's
   trailing shares going into the game (what `ROLE_SHARES` reads today), called by the fit and
   by serving in place of serving's digit-stripped slot. NHL: forward or defenseman with the
   power-play unit, from the share of his team's power-play time over his last eight games
   (.45 or more the first unit, .15 or more the second), goalies apart. NBA and WNBA: none.
   MLB: the lineup slot between teammates. In every league a team, matchup or game line takes
   the role `TEAM` or `GAME` (`prediction/team_legs.SLOTS`) ahead of these rules, so a table
   cell for lines keys on those two ([three-pillars.md](three-pillars.md) §6.7).
3. **The link.** A slope stays a per-group option, on a link read from play-by-play. The NBA's
   is the pass (a passer's assists prop with the scoring props of the teammate he feeds) and
   needs one `PlayByPlayV3` call a finished game. The NHL's is the goal two teammates shared
   off the power play and needs one request a finished game to the league's public game feed.
   `stats/pair_links.py` makes both pulls in `reflect`: a night's games take about
   20 seconds for the two leagues (0.75 s an NBA game, 0.5 s an NHL game, measured on the dev
   box), so they run nightly (decision 4; [OPERATIONS.md](../OPERATIONS.md) has the backfill).
   The tables came first, the NHL's with its unit role and the NBA's on its market pairs. Both
   links slope their markets (`LINK_MARKETS`): the NHL's passed its keep test, and the NBA's
   read neutral and the owner kept it (§5).
4. **Serving** keeps its lookup: the cell, else its market pair's constant, else zero. Every
   league reads its table. The per-team tables and their 0.75 / 0.25 team weights (§5.3, "How
   the entry search weighs the two teams") are gone; `correlate` writes only
   `corr_market_summary.parquet`, which feeds the Lab's heat map and the combined markets.

The NFL moved onto this fit on its review (§5), its slope on the catcher's target share now on
a role cell of the two families its first form sloped by group. That form, its fit and its
lookup are gone.

## 5. Acceptance

Every read is log loss ×10⁻⁴ a pair-game against the outcomes, negative better, intervals
resampling whole dates. A line is registered here before its read runs.

**NHL and NBA**, each league on its own, registered before any read. The table is fitted by
the production code on props dated before October 2026 and read through the serving lookup on
every posted pair of the replay board's 33 dates (23 October to 25 November 2026). A league
passes on all three:

1. Less the per-team tables as served, the interval sits wholly below zero.
2. Less no correlation: the NHL's interval sits wholly below zero; the NBA's point estimate is
   under +1, since there is little to find between two players there.
3. By band of the served correlation, the two bets agree with the sign claimed in every band
   holding 1,000 pair-games or more.

How the lines are read, fixed before the first run: the per-team tables as served are the
weekly tables each board date would have read, built from earlier weeks' games. Line 3's bands
are the six outside −.05 to .05 (the middle one claims no sign); a band agrees when its point
estimate of agreement less independence has the band's sign. The NHL's unit role is kept only
if the unit-role table less a listed-position table (the same fit with each leg keyed by its
listed position) has an interval wholly below zero on the same pair-games; otherwise the NHL's
table ships on the listed position. Each read reports its coverage: how many lookups name a
market pair the table lacks.

**Results.** Both leagues pass, on tables fitted before October 2026 by the build of
`cbf9e8e3` (the lane folder's `out/read_nhl_b1001.txt` and `out/read_nba_b1001.txt`):

| | NHL | NBA |
|---|---|---|
| Posted pair-games | 985,827 | 2,211,113 |
| 1. Less the per-team tables as served | −36.1 [−40.0, −32.2] | −37.7 [−40.5, −34.4] |
| 2. Less no correlation | −19.9 [−24.8, −15.1] | −0.5 [−0.9, −0.2] |
| … teammates | −35.8 [−44.8, −26.7] | −1.2 [−1.8, −0.5] |
| … opponents | −5.1 [−6.9, −3.1] | −0.0 [−0.2, +0.1] |
| 3. Bands of 1,000 pair-games or more | all six agree in sign | none: every pair is served inside ±.05 |
| Lookups naming a market pair the table lacks | 3 of 1,118,586 (two goalies of one team) | 0 of 2,683,503 |

In the NHL the three positive bands and the one under −.30 come true at their claimed size
or above, the band from −.30 to −.15 at nine tenths of it and the one from −.15 to −.05 at
a third. The NHL's unit role
is kept: the unit-role table less the listed-position table reads −3.4 [−5.1, −1.9]
(teammates −7.2 [−10.9, −3.8], opponents +0.1 [−0.5, +0.7]). Each league's first table,
refit on every priced prop, is in `data/config/pair_correlation.json`: the NHL's 157 market
pairs and 2,191 role cells from 14.6 M pairs (March 2024 to November 2026), the NBA's 345
market pairs from 7.5 M pairs (December 2025 to November 2026).

The three-search money replay is reported, raw and at no leg luck, and decides nothing. A
league that fails keeps its per-team tables and the failure is reported.

The money replay on the same dates and tables (`out/money_nhl_b1001.txt`,
`out/money_nba_b1001.txt`; return a unit staked, intervals resampling games):

| Return | NHL claimed | paid | no leg luck | NBA claimed | paid | no leg luck |
|---|---|---|---|---|---|---|
| The table | 1.034 | 1.009 | 1.017 [0.955, 1.082] | 0.924 | 0.969 | 0.969 [0.882, 1.060] |
| Per-team tables | 1.130 | 1.000 | 1.003 [0.929, 1.076] | 1.252 | 0.900 | 0.850 [0.772, 0.924] |
| No correlation | 0.966 | 1.004 | 0.963 [0.896, 1.026] | 0.918 | 0.941 | 0.926 [0.844, 1.009] |

At no leg luck the table less the per-team tables reads +0.014 [−0.054, +0.084] in the NHL and
+0.119 [+0.014, +0.226] in the NBA, and less no correlation +0.054 [−0.015, +0.123] and
+0.043 [−0.030, +0.112]. The per-team tables claim the most and pay the least.

**A role or a link** is kept only if its interval against the table without it clears zero on
held-out dates.

**The links**, each league on its own, registered before any read. A pair of teammates' link
is read over the last 15 games the two played together before the date, at least 5 of them:
in the NBA the passes from one to the other a game, in the NHL the goals both earned a point
on off the power play a game (`stats/pair_links.py`). It enters a market pair of two
teammates' legs as a slope on the eta scale around the link's mean, one slope a market pair,
fitted with the NFL's ridge on top of the table: in the NBA one player's assists with the
other's points, field goals made or threes made, the link read from the assists leg's player
to the other (no field-goals-made prop is posted, so two slopes can fit); in the NHL every two
of points, assists, goals, power-play points and skater fantasy points, a market with itself
among them, 15 market pairs. A pair with no link reads the table alone. The table and its slopes are
fitted on props dated before October 2026 and read through the serving lookup on every posted
pair of the 33 board dates, against the same table with no slope. A league's link is kept
only if that interval sits wholly below zero; its table ships without slopes otherwise. Each
read reports its slopes and the share of their pair-games that found a link.

**Results.** The NHL's link clears its line and the NBA's reads neutral, on slopes fitted
before October 2026 over the accepted tables' constants (the lane folder's
`out/read_link_nhl_b1001.txt` and `out/read_link_nba_b1001.txt`):

| | NHL | NBA |
|---|---|---|
| Slopes, eta a link unit | 14, from +0.04 (goals with power-play points) to +0.78 (points with points); link SD about 0.1 | +0.068 (assists with points), +0.052 (assists with threes); link SD 0.42 |
| Linked teammate lookups that found a link | 98.2 % of 288,780 | 85.9 % of 49,682 |
| Less the table without slopes | −1.3 [−2.0, −0.6] | −0.02 [−0.06, +0.03] |
| … teammates | −2.7 [−4.3, −1.3] | −0.03 [−0.13, +0.06] |

The NHL's slopes, refit on every priced prop, are in `data/config/pair_correlation.json`: 15
market pairs (skater fantasy points with itself joins), from 2.7 M linked pairs of 4.1 M; the
refit takes about 100 s at a 3.9 GB peak on the dev box, against 65 s and 1.5 GB without. The NHL's
money replay on the same dates (`out/money_nhl_link_b1001.txt`), reported and deciding nothing:
with its slopes the table claims 1.039, pays 1.003 and returns 1.023 [0.951, 1.100] at no leg
luck; less the table without slopes, +0.007 [−0.018, +0.035] at no leg luck and −0.006
[−0.038, +0.031] paid.

The owner kept the NBA's slopes on 2026-11-30, a neutral read counting as a keep. Refit the
same way, they read +0.065 (assists with points) and +0.046 (assists with threes), from 131,402
linked pairs of 138,919; the link adds 3 s to a 30 s refit at a 1.0 GB peak, and 0.9 s to a
prophecize run, which reads each league's links once (the NHL's take 3.3 s).

**MLB and the WNBA**, each league on its own, registered before either read. Neither has a board
to replay, so each is read on a later season of its own settled props at posted lines: every
pair of two players' props of one game, teammates and opponents, each prop's chance the over
rate of its market's props in the same tenth of the stored price on the read's own props, read
through the serving lookup against no correlation (log loss ×10⁻⁴ a pair, intervals resampling
whole dates). The bands are line 3's above, counted in pairs; each read reports its coverage.

- **MLB** is fitted by the production code on its props dated before March 2026 (the 2025
  season, 378,502 props) and read on its 2026 season (25 March to 11 October, 480,869 props).
  A prop's role is its player's place in that game's lineup as the gamelog records it: `B1` to
  `B9` for a starting batter in a batter market, `P` for the starting pitcher in a pitcher
  market; any other prop leaves, and so does a player's every prop on a date he played twice (a
  doubleheader: a prop does not say which game it was). MLB passes if (1) its interval sits
  wholly below zero, with teammates and opponents each below zero at the point estimate, and
  (2) every band holding 1,000 pairs or more agrees in sign. The slot is kept only if the table
  less the same table without its role cells (its market pairs alone) has an interval wholly
  below zero; otherwise MLB ships on market pairs.
- **The WNBA**, on the NBA's form (one role), is fitted on its props dated before 2026 (7,796,
  nearly all of 2025) and read on its 2026 season (15 May to 9 October, 22,651 props). It
  passes if its point estimate is under +1 and every band holding 1,000 pairs or more agrees
  in sign.

A league that fails keeps its per-team tables.

**Results.** Both leagues pass, on tables fitted by the build of `e0626a1e` (the lane folder's
`out/read_reg_mlb.txt` and `out/read_reg_wnba.txt`, scored by `scripts/season_pairs.py`):

| | MLB | WNBA |
|---|---|---|
| Fitted on | 359,583 props, 16 April to 1 November 2025 | 7,796 props, June 2023 to October 2025 |
| Read on | 457,256 props on 194 dates: 41,667,947 pairs | 22,567 props on 114 dates: 761,411 pairs |
| Less no correlation | −9.0 [−9.9, −8.2] | −0.7 [−1.3, −0.1] |
| … teammates | −11.4 [−12.8, −10.1] | −1.5 [−2.7, −0.2] |
| … opponents | −6.9 [−7.5, −6.4] | −0.0 [−0.0, +0.0] |
| Bands of 1,000 pairs or more | all six agree in sign | both agree (−.15 to −.05 and .05 to .15; the other four hold none) |
| Pairs naming a market pair the table lacks | 6,889,916: batter strikeouts and both fantasy-points markets, under 200 props before March 2026 | 210,520: field goals attempted and blocks + steals, under 200 props before 2026 |

MLB's bands come true at nine tenths of their claimed size or more, all but the one from .05
to .15, at three fifths. MLB's slot is kept: the table less its market pairs alone reads
−0.8 [−0.9, −0.7] (teammates −1.6 [−1.8, −1.5]; opponents +0.0 [−0.0, +0.0], so the
opponents' role cells add nothing). Each league's first table, refit on every priced prop, is
in `data/config/pair_correlation.json`: MLB's 474 market pairs and 12,960 role cells from
73.8 M pairs (April 2025 to October 2026), a 7-minute refit at a 6.4 GB peak on the dev box;
the WNBA's 187 market pairs from 961,728 pairs (June 2023 to October 2026), an 11-second refit.
Neither league posts a board before its 2027 season, so no rehearsal has read either table;
the golden tests run a slate of each through it.

**The NFL**, registered before any read, on its own acceptance's population and scoring
([profit-engine.md](profit-engine.md) §5.3, "Acceptance"): every settled pair of two players'
posted props in one game on one app's board, 5 October to 27 November 2026 (316,379
pair-games on 24 dates, from production's history as copied at 01:40Z on 29 November, kept in
the lane folder's `data/`), each leg at its last-scored two-sided line with the app's fair
chance as its own, read through the serving lookup. Every table is fitted by the production
code on pairs before 1 August 2026. Each read reports its coverage and the bands of line 3.

1. **The move.** The fit of §4 with the catcher's target-share slope fitted on top of it in
   the two families the committed form slopes, a quarterback with his own receiver and with
   his own tight end: one slope a role cell, on side b's trailing share, with today's ridge,
   pair floor and spread floor. Against the committed form fitted the same way, the NFL moves
   if the point estimate is under +1 and the interval is not wholly above zero (§4).
2. **The NHL's method.** The share as a role tier in place of the slope: a receiver's or tight
   end's role carries tier 1 at a trailing target share of .20 or more, tier 2 from .10, tier 3
   below .10 or with no share on record, and no slope is fitted. It replaces the slope only if,
   less the form read 1 leaves the NFL on, its interval sits wholly below zero.

Not read: a quarterback-to-catcher link from play-by-play, the NBA's and NHL's method. For a
starting quarterback the catcher's share of his team's targets is that link, and no further
role key of fifteen added to it (§5.3, "Other role keys").

**Results.** The NFL moves onto the one fit, and the tiers are not kept (the lane folder's
`out/read_nflrev.txt`; tables fitted by `scripts/fit_nfl_before.py` on the build of `ff6d0e8d`,
read by `scripts/nfl_move_read.py`):

| | Every pair-game | Teammates | Opponents |
|---|---|---|---|
| 1. The one fit with share slopes, less the kind-group form | +0.2 [−1.1, +1.5] | −0.1 [−1.3, +1.5] | +0.4 [−1.3, +2.0] |
| 2. The tiers, less the one fit with share slopes | +0.4 [−0.0, +1.0] | +0.9 [−0.0, +2.0] | +0.0 [−0.2, +0.2] |
| The kind-group form, less no correlation | −11.7 [−19.6, −6.2] | −21.4 [−33.2, −12.7] | −3.5 [−8.9, +1.7] |
| The one fit with share slopes, less no correlation | −11.5 [−18.4, −6.9] | −21.4 [−32.5, −13.8] | −3.1 [−7.0, +0.5] |

In all three tables every band holding 1,000 pair-games or more agrees in sign (five of the
six; none falls under −.30). The one fit named nothing for 68,505 pair-games against the
kind-group form's 47,315: `yards`, `qb yards` and `targets` had under 200 priced props before
August 2026, so it read their pairs at zero, and still tied. Of the families, only teammates'
running back with receiver reads wholly against the move, +1.2 [+0.4, +1.9]. Refit on every
priced prop (8 September 2022 to 15 November 2026, the kind-group table's 2,150,005 pairs), the
NFL's table holds all fifteen markets: 301 market pairs, 1,037 role cells and 115 share slopes,
a 34-second refit at a 2.7 GB peak, in `data/config/pair_correlation.json`. Read in sample on
the same dates (both tables fitted through 15 November, so a diagnostic only), it names every
pair-game and reads +1.4 [−0.3, +3.3] against the kind-group table, opponents
+2.7 [+0.3, +5.0].

**The mix.** The owner, 2026-12-26: "Make sure correlation coefficients are pulled from the game
sim mixed with historical measured correlations. The mix should be fit based on historical
performance of each estimate, seeded with a live replay, just like the honest EV", on "plenty of
dates in the archive" and with the fit "updated regularly". This replaces the slope registered on
2026-12-19, which was to wait for 20 dates of nightly files (January 2027).

- *The form.* `eta = w_table * eta_table + w_simulation * eta_simulation`, one pair of weights a
  league and scope (`pair_correlation.mixed`). The simulation's eta is the copula's correlation
  inverted from how often two legs win alone and together in the game's simulated games. A pair
  keeps the table's read where the simulation has none: one player's two markets, a leg's chance
  outside .03 to .97, under 2,000 effective games, a game not simulated, a league with no
  evidence. A game line beside a player's leg, which no table names, reads the simulation alone.
- *The fit.* Both weights at once, on the copula likelihood of settled posted pairs, held toward
  equal parts as if that had been seen on 20 more dates, and never under zero (`mix_of`).
- *The evidence.* Near equal parts the likelihood is quadratic, so a game's scores and squared
  scores are all the fit needs: one row a game and scope in `data/runtime/pair_mix.parquet`.
  `reflect` adds each night's replayed games (`pair_mix.keep_evidence`), leaving out a game the
  pair table was fitted on, and the next scoring run solves the weights from the file.
- *The seed.* 10,900 games of past seasons, replayed on simulation tables fitted on earlier
  seasons, each fifth of the dates read by a pair table fitted on the other four
  (`~/backups/sportstradamus/2026-12-26-sim-mix/`: `replay_reads.py`, `seed_evidence.py`). The
  replayed rosters are who appeared, which the nightly files are not (theirs are listed). On the
  181 NBA and NHL games read both ways the weights differ by .09 at most.

**Results.** Each tenth of a league's dates read by weights fitted on the rest (`heldout.py`
there), log loss x 10⁻⁴ a pair, 95 % intervals resampling whole dates; under zero favours the mix:

| | Dates | Pairs | Mix less table | Mix less simulation | Teammates: table / simulation | Opponents: table / simulation |
|---|---|---|---|---|---|---|
| NFL | 237 | 2.1 M | −3.11 [−3.91, −2.33] | −0.41 [−0.67, −0.15] | .26 / .88 | .49 / .68 |
| NBA | 190 | 7.4 M | −0.44 [−0.67, −0.22] | −0.33 [−0.53, −0.13] | .21 / .60 | .53 / .46 |
| NHL | 550 | 14.4 M | −0.58 [−0.73, −0.43] | −0.67 [−0.82, −0.51] | .55 / .46 | .46 / .56 |
| MLB | 382 | 68.7 M | −0.24 [−0.30, −0.18] | −0.65 [−0.80, −0.50] | .51 / .57 | .83 / .19 |
| WNBA | 274 | 0.8 M | −1.74 [−2.99, −0.41] | −1.29 [−2.61, −0.01] | .14 / .37 | .03 / .39 |

Weights by market pair were read on the same evidence, pulled toward the scope's by their own
spread. In four leagues they do not differ beyond noise and add nothing (within 0.01 of the
scope's); the WNBA's do, for −0.20 [−0.57, +0.14], not confirmed. So one pair of weights a scope.

## 6. Where things live

**Code.**

| Path | What |
|---|---|
| `src/sportstradamus/prediction/pair_correlation.py` | `tables`, `trailing_shares`, `roles`, `correlation` (the serving lookup); `mixes`, `mixed` (the simulation beside it) |
| `src/sportstradamus/training/pair_table.py` | `fit`, `fit_share_slopes`, `fit_link_slopes`: a league's table from its settled pairs |
| `src/sportstradamus/training/pair_fit.py` | `settled_props`, `settled_pairs`, `pair_counts`, `refit`; meditate calls `refit` for each league the committed config names, once after every league has trained, on a whole-league pass only |
| `src/sportstradamus/prediction/correlation.py` | `find_correlation`, `_model_corr_map`: where a game's legs meet the table. 763 lines: new logic goes elsewhere |
| `src/sportstradamus/prediction/game_correlation.py` | `with_simulation`: a game's correlations with each simulated pair's mixed in (`pair_correlation.mixed`, by the weights `mixes` solves) |
| `src/sportstradamus/training/pair_mix.py` | `keep_evidence`, nightly in `reflect`: what each estimate said of the finished games' pairs, summed into `data/runtime/pair_mix.parquet` |
| `src/sportstradamus/prediction/joint.py` | `pair_joint`: the Gaussian copula an entry is priced with |
| `src/sportstradamus/training/correlate.py` | `corr_market_summary.parquet`, the market-pair correlations the Lab and the combined markets read |
| `src/sportstradamus/data/config/pair_correlation.json` | Committed: each league's first table |
| `src/sportstradamus/data/leagues/{league}/corr_pairs.json` | The weekly refit, gitignored, sent by `scripts/sync_to_prod.sh` |
| `src/sportstradamus/stats/pair_links.py` | The play-by-play links: `update`, run in `reflect`, and the store `data/leagues/{nba,nhl}/pair_links.parquet` |
| `tests/golden/test_pair_correlation.py`, `test_correlation_helpers.py`, `test_parlay_search.py`, `test_job_modules_import_cold.py` | The contracts to extend |

**Research**, in the profit-engine lane's folder
`~/backups/sportstradamus/2026-11-25-profit-engine/research/pairs/`. Treat it as read-only
evidence: copy a script into this lane's folder before changing it.

| Files | What |
|---|---|
| `league_pairs_prep.py` | Shared preparation: a league's settled props at a posted line, paired inside a game, under each role definition (`ppos` is the NHL's unit role) |
| `league_pairs_read.py`, `league_pairs_pooling.py`, `league_pairs_eb.py` | What a cell carries, how much pooling it needs, and the spread rule of §4 |
| `league_pairs_roles.py`, `league_pairs_players.py`, `league_pairs_named.py` | Role against listed position; two players' own record; named pairs plainly |
| `league_pairs_table.py` | A research table in the production table's format |
| `nba_assist_pairs.py`, `nba_assist_links.py`, `nba_link_read.py` | Who assisted whom, parsed from the stored play-by-play of `~/backups/sportstradamus/2026-11-16-gbdt-feature-study/pbp/nba/data/games/pbp_v3/` (games 2025-10-21 to 2026-11-15), and the pass's read |
| `nhl_goal_links.py`, `nhl_link_read.py` | Each goal's scorer and assisters from `api-web.nhle.com/v1/gamecenter/{game}/play-by-play` (1,805 games cached in `cache/nhl_goals/`), and the shared goal's read |
| `engine_pairs_posted.py`, `engine_pairs_read.py`, `run_engine_pairs.sh` | The acceptance reader: every posted pair through `find_correlation` with the beam off, four workers. Its board is `../entries/out/board_1126.parquet` |
| `nfl_all_pairs_*.py`, `nfl_pairs_posted*.py`, `nfl_keys_*.py`, `compare_build_table.py` | The NFL's reads and the check of the built table against the research model |
| `out/` | Every read's output |

The money replay of same-game entries is `../entries/` there (`replay_prepare.py`,
`replay_entries.py`, `run_replay.sh`).

**This lane's folder** is `~/backups/sportstradamus/2026-11-29-pair-correlation/`: `STATE.md`,
stamped with `scripts/state.sh "text"`, and whatever the lane writes.

## 7. Working rules and traps

- Build in a fresh worktree cut from `origin/devel`; gates with
  `~/wt-sportstradamus/gates_partc.sh <worktree>`, then the root tests and the clean-tree check
  (`~/wt-sportstradamus/ci_worktree_check_ref.sh <sha>`). `/tidy` on the
  Python diff before a review or a push. The fit, the refit and serving share one
  contract (the table's format, the role labels, the pair columns); the play-by-play pull is a
  separate module.
- A push to `devel` deploys to production at the next job's start. Ask the owner whether this
  lane may push before its first push, and push only between a prophecize `OK` and the next
  `:20` start. Production is read-only; `scripts/sync_to_prod.sh` is the owner's to run.
- The board rehearsal is the check before an engine push: memory note
  `prod_board_rehearsal_scratch_tree`.
- `run_engine_pairs.sh` names the scratch rehearsal tree of the session that wrote it, which a
  reboot clears. Build your own with the profit-engine lane's
  `scripts/build_rehearsal_tree.sh` and point a copy of the script at it. The rehearsal's stub
  archive reads every game as even.
- A money replay of same-game entries is dominated by which legs each search reuses. Read it
  at no leg luck, and read dependence by how often a pair's two bets agree (§5.3, "Money").
- A read that opens the dev archive runs from the main checkout with
  `SPORTSTRADAMUS_ARCHIVE_READ_ONLY=1`. One heavy job at a time on the dev box.
- Player names differ across feeds in the NBA, WNBA and NHL: memory notes
  `serve_feature_log_contract` and `nhl_moneypuck_stripped_names`.
- Open finding: the NBA's level of correlation moves with the phase of the season (the
  profit-engine lane's `research/entries/corr_level_by_month.py`).
