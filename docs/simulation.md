# The game simulation

The third pillar of the price ([handoffs/three-pillars.md](handoffs/three-pillars.md) §4).
An event-level Monte Carlo engine plays each game 10,000 times and keeps every simulated
game's box score. An offer's `Sim Prob` is the share of those games in which its `Bet` side
wins at the offer's own line, a push counted as half; its `Sim Mean` is the market's mean over
them. The EV fit (`blend/live_fit.py`) weighs `Sim Prob` beside the books and the model; the
fit's distribution (`blend/fit_curve.py`) pools the simulated values themselves (`legs`), which
the board snapshot carries to the dashboard in `current_sim_legs.parquet`, beside each game's
simulated scores and game lines (`games`) in `current_sim_games.parquet`; and the nightly
pillar scorecard (`blend/pillar_scores.py`) grades both
([handoffs/three-pillars.md](handoffs/three-pillars.md) §4.1, §4.2). The NFL, the NBA, the
NHL, MLB and the WNBA are simulated.

This page is the pillar's one home; the package's contract is the docstring of
`simulation/__init__.py`.

## 1. The shared core

Everything outside `football/`, `basketball/`, `hockey/` and `baseball/` is league-free, and
the next engine reuses it.

| Module | Holds |
|---|---|
| `__init__.py` | The serving face: `stamp` (a scoring run's `Sim Prob` and `Sim Mean`), `legs` (the simulated values each player-market of the run was priced off), `games` (each game the run read, as `snapshot.py` rows), `board_draws` (each game's simulated games as a run read them), `board_scripts` (each game's script reads by the board's key, for the stories), the recurring jobs `update`, `refit_due` and `prewarm` (§6), and `LEAGUES`, each simulated league's module (§10) |
| `run.py` | One game from its inputs to priced offers: `simulate_game`, `anchored`, `read_game`, `chances_and_legs`; `N_SIMS`, `SEED`, `EFFECTIVE_FLOOR`, `LEG_DECIMALS` |
| `anchor.py` | Meeting the book's game line (§4): `solve_strength`, `weigh`, `shift_to`, `meet_book`, `even_line`, `effective_number`, and the weekly fits `fit_edge`, `fit_book_weight` and `fit_load` |
| `draws.py` | `GameDraws`, a game's simulated box scores, and how a market is read off them |
| `snapshot.py` | A run's games as the board's snapshot holds them (`game_rows`, `COLUMNS`): one row a game with its mean scores, win and tie chances, even-money total and each game line's values and their weights, full game and first segment |
| `scripts.py` | The ways a game goes, cut from its own simulated distribution (either side wins, the total high or low, the margin lopsided or tight), and a bet's read against them: how often its legs all land (`GameScripts.read`) and the script that lifts that chance most; `offer_reads`, the board's per-offer columns (`SCRIPT_COLS`). `pair_chances`, how often two legs win alone and together, which the entries' correlations read ([pair-correlation.md](handoffs/pair-correlation.md) §5, "The mix") and `pair_reads` keeps nightly (§6.1). The stories voice the reads (`docs/story_voice.md`) |
| `store.py` | A game's simulated games on disk, the `fingerprint` of the inputs behind them, `prune` |
| `inputs.py` | `Game`; the books' team totals (`book_totals`), how a league's margin is read off a moneyline (`Margin`) and the injury report (`listed_statuses`) as a run saw them |
| `roster.py` | Who is listed for a game and how likely each is to play: `listed` (what a run can know) and `past` (who appeared); `play_shares`, the weekly fit of those chances; `active`, the draw of who plays in each simulated game |
| `rates.py` | Rates from counts: sums that decay by game, the pull toward a wider rate, priors read off the games themselves, a sitting player's share handed to those who play |
| `roles.py` | A player's role (his position at a tier of playing time) and his rates beside his role's, for the leagues whose store holds a box per player |
| `past.py` | What a run before each stored game could have read: the books' closing totals, the captured injury reports, and the play shares by report lead fitted off them |
| `play_store.py` | The files of a league's play-by-play store: what it holds, what it still asks for, what it refused |
| `sampling.py` | The vectorized draws the engines share |
| `validate.py`, `gates.py`, `report.py`, `walks.py` | The validation (§8): a game replayed against what happened, in the scorecard's test-set columns; what every league's walk shares |
| `weekly.py` | What every league's weekly table shares: when one is due, the stamp a fit leaves, the refusals, and the record of the settings each refit chose |
| `failures.py` | The bulkhead every league's step runs behind (`guarded`), and its record of what failed |
| `monitor.py`, `health.py`, `drift.py`, `plumbing.py` | The nightly health check (§6.1): each finished game replayed, then drift and plumbing judged |
| `render.py`, `cli.py` | The terminal report and the `simulate` commands (§7) |
| `football/` | The NFL engine (§9) |
| `basketball/` | The NBA engine and its play-by-play store (§11) |
| `hockey/` | The NHL engine and its play-by-play store (§12) |
| `baseball/` | The MLB engine and its play-by-play store (§13) |

The serving path imports no other pillar, nor `blend` or `prediction`.

## 2. One game, simulated once

- An engine is one function, `simulate(inputs, n_sims, rng) -> GameDraws`. The state of every
  simulated game is one entry in a set of numpy arrays, and each pass of the loop resolves
  one event in all the games still being played.
- The engine copies its running box score at the end of the league's first segment (the
  first half in the NFL and the NBA), so a first-segment number comes off the same simulated games as
  the full-game number and can never disagree with it.
- `run.N_SIMS` is 10,000: a chance read off them is good to about half a point. The count is
  never the lever for speed (§5).
- The seed comes from the league, the date and the teams (`helpers.key_rng`), not from the
  clock. Both platforms and every run read the same simulated games, and a game's price
  moves only when its inputs do. An engine hands each simulated game the same block of
  uniform numbers at each event whatever happened before (`sampling`), so two runs of one
  seed that differ only in a team's strength stay in step.
- `GameDraws` holds, per simulated game, each listed player's base stats and both teams'
  scores, for the full game and the first segment, whether each player took the field, and
  what a shift of either team's strength weighs the game by (`tilt`, §4). A market is one
  column, or a weighted sum of columns: the plain sums of `helpers.combo_props` and the
  league's fantasy scoring. A player is read over the simulated games he takes the field
  in, since a prop on a player who sits is void.
- `Sim Prob` is NaN for a player the game does not list, one who sits in every simulated
  game, and a market the box cannot form. The NFL's box forms all 20 of its markets and the
  NBA's all 21.

## 3. Inputs as of a moment

A league module's `inputs(league, game, at)` builds a game as a run at `at` could know it.
Live runs and reports of past dates go through it.

| Input | Read |
|---|---|
| Player and team rates | The league's own store of games before the game's date (§9 for the NFL, §11 for the NBA) |
| Roster | `roster.listed`: the players in the team's last few games. One the injury report names plays at the share players of his status went on to play, and not at all under a status that leaves no game open. One it does not name plays at the share of unlisted players of his tier as long gone: a regular who sat one game out unnamed mostly plays the next, a reserve mostly has left the roster. In the simulated games where a teammate the report names, who stands ahead of him, sits, he plays at the share of players so promoted (`roster.active`). The report is the newest ESPN capture at or before the run (`data/runtime/injuries/<league>/`); the NBA also sits whoever the league's lineup sheet lists inactive (§11) |
| Weather | The newest forecast capture at or before the run (`stats/weather_features.forecast_weather`) |
| The book's game line | `inputs.book_totals`: each sportsbook's newest implied team total at or before the run and the game's start, then the median over the books, inside the league's band |

- Player prop lines are never an input.
- A player who may sit plays in that share of the simulated games. His own props are read
  from the games he plays, his teammates' from all of them, so a doubtful starter widens his
  backup's distribution without a rule saying so.
- A teammate stands ahead of a player where the report names him, he was in the team's last
  game, and his part in it was the larger (`roster.named_ahead`): within a position group in
  the NFL, anywhere on the team in the NBA. One draw a player decides both cases, so a
  backup is active at the promoted share in exactly the simulated games his starter sits.
  A teammate who sits unnamed has mostly left the roster, and promotes nobody.
- The books go on quoting a game while it is played and those quotes follow its score, so a
  game's line is read no later than its start. The median and the band keep out the quotes
  no game could reach (the archive's 2026 rows hold team totals from −74 to 582).
- A game no book quotes runs on the engine's own expectation, so every game is simulated.

## 4. Meeting the book's game line

The book's implied team totals set the level of a simulated game. The simulation sets
everything else: the shape of the score distribution, the win chance that follows from it,
the first-segment split, and how a team's scoring divides among its players.

1. **The target.** `anchor.target_scores` blends the engine's own mean score with the book's
   team total on the log scale, with one weight a league (`rates["book_weight"]`). The
   weekly refit sets it by least squares on past scores (`anchor.fit_book_weight`); the
   NFL's is 1.00, so the book's total stands alone there.
2. **The strength.** Each team has one strength, the only handle on the level of its
   scoring: the book's line never touches a simulated game any other way. An engine draws
   a team's form for the day around its strength, and hands back with every simulated game
   how that draw counts at another strength (`GameDraws.tilt`): a game drawn at one
   strength is `exp(shift · tilt)` times as likely at a strength `shift` higher. Games
   weighed so (`anchor.weigh`) are the games a simulation at the shifted strength draws,
   each as often as it would draw it. Every count read off them moves as a fresh
   simulation's would, the players' with the score.
   An engine whose events come at a rate the strength speeds hands back that rate too
   (`GameDraws.exposure`, §12): its weight at a shift is
   `exp(shift · tilt − Σ exposure · (exp(load · shift) − 1))`, the likelihood of the same
   events at the faster rate, where the exposure is how many of them the rate led to expect.
3. **The solve.** `anchor.solve_strength` runs a pilot of 2,000 simulated games on the
   game's own seed and reads off it the shift at which its games meet the line. Where that
   shift leaves the pilot worth under half its games (`PILOT_TRUST`) the reading is a rough
   one, and the next pilot runs there; at most four follow the first. The two teams' shifts
   are solved together, because a team's score answers the other team's strength too. The
   10,000 games are then simulated at the solved strength. Where they, weighed to the line,
   are worth under `run.EFFECTIVE_FLOOR`, they read the strength better than any pilot, and
   the game is simulated once more where they point.
4. **The weights.** `anchor.meet_book` reads those games at the shift where they meet the
   line exactly. That takes out what a pilot's noise left (a few tenths of a point), and it
   is how a stored simulation follows a move of the line (§5). `anchor.effective_number`
   says how many evenly weighed games the weighed ones are worth. A shift is held within
   one spread of a team's form (`TILT_LIMIT`), where the games are worth too few to read; a
   target further off is left unmet and the game is simulated afresh.

**A book's total is the line it prices evenly, not a mean score.** The archive derives a
total as the point both sides are priced alike at, and a game's total is right-skewed (NFL
results less the book's total, 750 games of 2024 to 2026: skewness +0.29 ± 0.09), so its
mean lies above its even line, by 0.4 to 0.7 points in the NFL. `meet_book` therefore lifts
each team's book total by half the gap between the weighed games' mean total and their even
line (`anchor.even_line`). If four rounds leave the lift moving by a hundredth of a point
or more, the solve continues and halves steps that reverse direction.
At full book weight, the weighed games end as likely over the book's total as under it.
Games that met the total at their mean would go over it 48.1 % of
the time. The margin stays at its mean: played margins lie as far to one side of the spread
as to the other (skewness +0.005 ± 0.089). The book weight is fitted on totals lifted the
same way.

**A hockey margin is read off the moneyline.** The archive's NHL team totals split a game's total
by the 1.5-goal puck line, and in the rows stored before 2027 that margin is a poor one: over
four seasons it ran at 0.56 of a goal played for each goal quoted, where the moneyline tracks
margins better (correlation 0.29 against 0.23). Rows stored since read the puck line at the
league's own spread (`consensus/game_line_spread.py`), as good a margin as the moneyline's (0.28
against 0.27 over 5,644 games); the quote reader keeps one rule for both. So for a league in
`inputs.WIN_PRICED`, `book_totals` keeps the sum of the two totals and parts it by the margin at
which the home team wins as often as the moneyline says, `sqrt(total) · Φ⁻¹(chance)`: goals come
one by one at steady rates, so a margin spreads by the square root of the goals expected, and the
engine's own games hold to that within 0.02 of a goal. Everything past the quote reader still
meets two team totals.

**A baseball margin is read the same way, with two numbers of its own.** The archive's MLB
team totals split a game's total by the 1.5-run line as the NHL's do. But runs come in bunches
(a home run with men on scores several), so a margin spreads wider than the square root of
the runs expected; and a home side ahead does not bat in the ninth, so it wins 53 % of its
games and outscores the visitors by 0.03 of a run. A league's weekly table may therefore
carry `margin_spread`, how many square roots of the total its margin spreads by, and
`margin_home`, the home side's margin in a game either side is as likely to win
(`inputs.Margin`; 1 and 0 where it carries none). MLB's are the slope and the height of the
line of played margins on those its moneylines imply at a spread of 1: 1.34 and -0.24 of a
run over three seasons (1.25 to 1.42 and -0.17 to -0.31 season by season).

**The home edge is a strength.** A home team plays `rates["home_edge"]` above its own
strength and the away team as far below. A team's score answers the other team's strength
as well as its own, so the edge is not the gap it opens between the two scores. The weekly
refit therefore runs pilots of the latest lined games at no edge and takes the edge at
which, read there, they part home and away points as the league's games did
(`anchor.fit_edge`). The same pilots, read at that edge, give the book weight. The fit reads
an edge as what parts the sides from where no edge leaves them, which is level in every league
but baseball: its home side bats in fewer ninths, so an even simulated game has it behind,
and the gap asked of the fit is the played one less the pilots' own (§13).

## 5. When a game is simulated

Speed never comes from simulating fewer games. It comes from not repeating work whose inputs
have not changed, and from doing the heavy work overnight.

- **Stored simulated games.** A game's simulated games are kept on disk, one deflated file a game
  under `data/runtime/sim_draws/<league>/<date>/`, with the strength they were simulated at,
  the engine's own mean scores and the `store.fingerprint` of the inputs behind them. The
  fingerprint digests the inputs (who is listed and at what chance to play, shares, rates,
  tables, weather) and the simulation's own source. The book's line is no part of it.
- **News means a full simulation, the same hour.** Every scoring run rebuilds each game's
  inputs after its injury, lineup and weather captures. A game whose fingerprint changed is
  simulated afresh: a player ruled out, back or moved between statuses, new games in the
  store, a new weekly table, weather that crosses a band, or a change to the simulation's
  code (the first run after a deploy that touches `simulation/` simulates every game).
- **A line move means reading the stored games at the new line, every run.** With the
  inputs unchanged, a move of the line is a move of the two strengths. Each run reads the
  stored games at the strength that meets the books' totals as they now stand
  (`anchor.meet_book`), so every game is priced at the newest line.
- **A floor under quality.** The further the line has moved, the fewer games the stored
  ones are worth there. Under `run.EFFECTIVE_FLOOR` (8,000) the game is simulated afresh at
  the new line. §8.3 gives how far that lets a line move and how often it happens.
- **Overnight pre-warm.** `reflect` ends by simulating every game whose stored games fell
  behind (`prewarm`), as far ahead as the league's boards post its players (the module's
  `PREWARM_AHEAD`: seven days for the NFL, one for the NBA), so the morning's first run
  simulates only what the night's news changed. A stored game whose day has passed is
  deleted.
- **A budget inside the run.** Full simulations in one run stop after `RUN_BUDGET_S`
  (120 seconds, both platforms' calls together). Games never simulated go first, then the
  earliest. A game left over is read off its stored games at the newest line, logged, and
  simulated by a later run; only a game never simulated reads NaN.
- **A failure costs nothing else.** One bulkhead a league (`failures.guarded`) logs the
  traceback, records the failure in `data/runtime/sim_failures.parquet` (90 days) and leaves
  that league's `Sim Prob` NaN. A box the weekly table or the store has not reached logs a
  warning on each platform's stamp and reads NaN.

## 6. Recurring jobs

Nothing the simulation fits or stores is a manual step. Timings and disk use:
[OPERATIONS.md](OPERATIONS.md) (the recurring fits).

| Job | Step | What it does |
|---|---|---|
| `reflect`, nightly | `simulation.update` | Stores the games each league played since its store was last brought up to date (§9); the NBA's, the WNBA's and the NHL's stores are filled by the next row's fetch |
| `reflect`, and `meditate` after a gamelog update | `stats/pair_links.update` | Stores the play-by-play of the NBA, WNBA and NHL games its one fetch a game brings in (§11, §12) |
| `reflect` | `monitor.replay_finished` | Replays each finished game once its posted lines are graded, ahead of any refit, so a game is judged on the table that served it (§6.1) |
| `reflect` | `simulation.refit_due` | Refits a league's table where one is due: there is none, its layout is not the code's, or it was fitted before the league's latest refit day, 00:00 UTC (Wednesday for the NFL, Monday for the NBA, the WNBA and the NHL), and the store holds a game past those it read. Not under `--skip-update` |
| `reflect` | `simulation.prewarm` | §5, after the night's games are stored and any refit |
| `reflect`, last | `health.check` | Judges drift and plumbing and logs one line (§6.1) |
| `meditate`, weekly | `simulation.LEAGUES[league].refit` | Refits the dev box's table once every league has trained. Both modes of `sync_to_prod.sh` send `sim_tables.json` |

A table's layout belongs to the code that reads it. A push that changes what `refit` writes
bumps the league's `TABLE_LAYOUT`, which makes the table due that night; until then the new
code must read the old layout. That reader is deleted once every box holds the new one: the
code reads football's layout 4 and basketball's 6 and none older, and a table with no layout
stamp is an error, not an old table.

### 6.1 The nightly health check

`monitor.replay_finished` replays each finished game of the last 63 days, none before
`FIRST_CAPTURE`, that it has not yet replayed under the table's layout, newest first, for at
most 10 minutes a night. A game waits until one of its posted lines is graded: the gamelog
grades them a day or so after the period store holds the box, so a Sunday game is replayed
early on Tuesday. One replayed before any was graded is replayed again once one is, and a game
no run posted a line of is replayed all the same. A replay (`validate.replay`) reads the
inputs a run at kickoff could know, the books' totals as of kickoff, the posted main lines as
the last run before kickoff scored them, and what happened. The frames go to
`data/runtime/sim_replay/`, each row stamped with the layout and fit of the table that
replayed it, and whether that fit had read the game (`in_sample`). A game the fit had not read
also keeps, once and never rewritten, how its simulated games read each two posted lines on two
players together (`scripts.pair_reads`: each over's chance, the chance of both and the
effective number of games, one file a game under `sim_replay/pairs/{league}/{date}/`). They are
what `reflect` weighs the simulation against the pair table on
(`docs/handoffs/pair-correlation.md` §5, "The mix"). A replay changes no price.

`health.check` then judges each league and appends one row a check a night to
`data/runtime/sim_health.parquet`, which Lab Diagnostics draws
(`dashboard/components/sim_health.py`) above the pillars. A row reads `ok`, `watch`,
`developer` (needs a developer), `waiting` (too little yet to judge) or `info` (shown, never
judged). Beside the file, only the line in `reflect`'s log says it.

**Drift** (`drift.py`) reads the replays of the six weeks of game dates up to yesterday.
Standard errors resample whole game dates. A window past its limit is `watch`; where the window
ending a week earlier is past it the same way too, `developer`.

| Check | Limit | At least |
|---|---|---|
| Posted P(over) less the hit rate, a push half, per market | .04 and 3 standard errors | 150 lines |
| Posted lines inside the simulation's middle 80 %, less 80 %, per market | .05 and 3 | 150 lines |
| Game total and spread inside the middle 80 % of the run on the books' totals, less 80 % | .08 and 2.5 | 60 games |
| The same at the middle half | .08 and 2.5, `watch` at most | 60 games |
| Team yards a carry, completion rate, yards an attempt, sack rate, pass share and plays: simulated over real, less 1 | .05 and 3 | 60 games |

A window also needs rows of two game dates, or it reads `waiting`. The posted Brier score
against the books', the posted mean error, and the engine's own team totals against the
books' are shown as information. Judged each week over a walk of the §8.2 games that holds
their team boxes, these limits asked for a developer on the over-forecast of rushing yards
in 2025 and 2026 (late in 2026 on the team's yards a carry too), on the narrow ranges of
carries and the yardage markets built on them (§8.6), and once on receptions in the 2025
playoffs. The game checks never passed `watch`, and no other team rate left `ok`.

**Plumbing** (`plumbing.py`) judges the machinery. A season whose schedule cannot be read
counts as a failed step.

| Check | `watch` | `developer` |
|---|---|---|
| Failures on record | any in 36 hours | a step failed in each of the last two nights, or a refit refused its table |
| Table age while stored games are unread | 9 days | 16 days, or no table with a game within a week |
| A finished game missing from the period store, unless the store gave up on it (refused three times) | 3 days | 7 days |
| Games of the last two weeks, at least 20, that the store gave up on | | over a fifth |
| Current player offers carrying `Sim Prob`, over at least 20 | under half | under a tenth |
| An injury report status the roster has not been seen to read | named | |
| A game a week old not replayed, or over a fifth of the window's posted lines unpriced | yes | |
| Weather history behind the period store | 21 days | |
| A fitted setting come to rest at an end of its range (`sim_fits.parquet`), unless there since its first refit | one or two refits running | three or more |

### 6.2 What is refitted, and what stands

A number that moves a simulated price is read off the league's own games by the weekly
refit, so the game cannot drift ahead of the simulation. What stays in the code is one of
four kinds, and none is a reading of how the sport is played this year:

| Kind | Such as | Why it stands |
|---|---|---|
| A rule of the sport | Period lengths, the shot clock, fouls to the bonus, overtime | It moves when the league moves it |
| A table's shape | Tiers of court time, bands of margin, the leads and seconds of the late table, the cells of down and distance | It says where a rate is counted, not what the rate is; every cell is refitted |
| How a fit reads | The seasons a fit reads, the half-lives it tries, the range a prior is searched in, the tries a thin cell is pulled toward its wider one by | Below |
| Arithmetic | Simulations a game, pilots, seeds, tolerances | It moves precision, not level |

A weekly fit must not chase a week either. Each fit reads seasons (§9, §11, §12, §13); a half-life
or prior is the one under which that whole window's games were best foretold by the games
before them; a thin cell is pulled toward its wider one; a table whose own check misses is
refused; and each setting is written to `sim_fits.parquet`, where the health check names
one come to rest at an end of its range (§6.1). The windows and pooling strengths are
fixed for the same reason: fitted weekly, they are what would chase. Refitted on the store
as it stood a week, a month and a quarter earlier, the NBA's settings moved by a median
0.6 %, 3.1 % and 3.6 %, and no half-life moved at all. The WNBA plays under a quarter of
the NBA's games a year, and its windows are twice the NBA's: on the NBA's its settings
swung from one cut to the next (§8.9).

Still set by hand: the loads of form on the NFL's offense (§9). Their ratios, read off
the box, swung from 0.01 to 1.2 and from 0.06 to 15 season by season.

## 7. The `simulate` commands

`sportstradamus simulate` only reads: no command writes a gamelog, the archive (opened
read-only) or the stored simulations, so a report can run beside any cron job.

- `simulate game LEAGUE AWAY@HOME`: one game's report. The scoreboard gives the mean scores,
  the win chances, the spread and the over/under beside the book's, and the first segment;
  under it come histograms of the spread and the total, and each team's leaders. The spread's
  histogram is read for the team the spread line names (the home team on a pick): below zero,
  that team wins by that much. `--date` and `--at` (to the minute, UTC) read a game as of a
  moment, and a played game prints its result beside the projection. `--no-book` shows the
  engine's own rating. `--stored` reports the simulation the board last read, its age and what
  it is still worth, and simulates nothing. `--player` lists one player's markets;
  `--player --market --line` prices a line, and given twice the chance of both legs, straight
  from the simulated games. `--segment first` prices the first segment, `--seed` shows the
  simulation's own noise.
- `simulate slate LEAGUE`: one line a game (scores, win chance, over/under against the
  book's, whether it was read off the store) and the leaders of each headline market. A
  leader's `expected` counts the games he sits as nothing; a game report's `mean` is over
  the games he plays.
- `simulate validate LEAGUE`: the validation of §8. `--out` writes the walk's frames as
  parquet and each market's posted lines as a test-set CSV, which
  `sportstradamus ship scorecard --test-sets-dir <dir> --league LEAGUE` scores. The
  scorecard's `--baseline` / `--candidate` comparison takes two model test sets and refuses
  a simulation's.

## 8. Validation

### 8.1 What a league must show before it serves

`simulate validate LEAGUE --start --end --out` walks game dates forward
(`football/walk.py` for the NFL). Each game is built as of its date on tables fitted on the
seasons before its own, simulated at the serving count and weighed to the book's closing
line, and set beside what happened. `--listed` replays a game on the roster its week's
injury report implied (`roster.listed`, what a run before it could know); without it, on the
players who appeared. The walk writes four frames: `games` (one row a team), `lines` (game
lines, full game and first segment, at the book's line and at the engine's own rating),
`players` (every player-game with a year of games behind it) and `posted` (the priced
population: rows of the cached training matrices whose `QuoteAuthenticity` is `authentic` or
`pickem`, at the posted line). A star is a row in the top tenth of season-to-date mean for
its market (`training/gate_mean.segment_masks`). Every interval resamples whole game dates.

A league serves when:

1. its unit checks hold: every engine's books balance in every simulated game, its first
   segment never exceeds its full game, a seed repeats its games, and weighing games
   simulated at one strength to another matches a simulation there;
2. its stars' mean error passes Gate 2's bar (|z| < 0.5) on the headline markets, and its
   game totals and spreads pass Gate 4's evenness bound, `max(0.05, 1.358/√n)`, or the
   cause is fixed in the engine. No level or slope is fitted on a probability to pass a
   check;
3. its timing meets the targets of §8.5, and its stored games read at a moved line agree
   with a fresh simulation there within the simulation's own noise (§8.3);
4. the EV fit's replay (`live_fit.walk_forward` over a copy of history with `Sim Prob`
   filled, against the same copy blank) does not lower the play's return. Neutral is a
   keep.

A market that misses is fixed or put to the owner with its numbers; none is switched off
silently. Each league's read is kept below, in the form the NFL's takes.

### 8.2 The NFL's read

The walk of record: the 750 games of the 2024 and 2025 seasons and of 2026 through 2026-12-03,
on the roster as listed, each season on tables fitted before it.

**Game lines.** At the book's line the simulation is a fair price of the game: every shape
test passes and it matches the book's error. The book's weight on the team totals fits at
1.00 (§4). Weighed games end as likely over the book's total as under it (largest gap
0.15 points); their mean spread sits on the book's.

| Line | Error | Mean abs. error | Book's | Evenness (KS) | 50 % / 80 % ranges hold |
|---|---|---|---|---|---|
| Total | −0.67 | 10.17 | 10.19 | 0.037 | 53.7 % / 82.9 % |
| Spread (home less away) | −0.18 | 9.60 | 9.60 | 0.033 | 56.7 % / 82.0 % |
| Away points | −0.25 | 7.18 | 7.18 | 0.025 | 56.1 % / 83.1 % |
| Home points | −0.42 | 7.21 | 7.23 | 0.045 | 54.8 % / 83.3 % |
| First-half total | +0.27 | 7.02 | | 0.039 | 55.2 % / 83.3 % |
| First-half spread | −0.55 | 7.59 | | 0.035 | 54.3 % / 84.9 % |

The home win chance scores a Brier of 0.2076 against the book's no-vig moneyline's 0.2066
(log loss 0.6038 against 0.6014; the gap's interval spans zero). Margins of exactly 3 are
under-produced: 11.9 % of simulated games against 15.5 % played (7: 8.4 % against 8.0 %).

On the engine's own rating, with no book (a game no book quotes), the total runs 1.1 points
low and the spread 0.7 points toward home, and the spread fails the evenness bound
(KS 0.061); its moneyline Brier is 0.2318. A served NFL game almost always has a book.

**Players.** Stars' mean error passes Gate 2 on every market, full game and first half: the
largest |z| is 0.28 (first-half sacks taken), 0.20 on a full-game market (rushing TDs) and
0.19 on the posted lines (passing TDs). Over every player-game, means run 5 to 9 % high
(passing yards +13 on 167, receiving yards +1.9 on 22): the rows no book prices, a backup
or a player who leaves a game early, whom the engine plays at his usual share whenever he
takes the field. On the posted lines the same markets miss by under 1 %.

**Posted lines.** 46,684 of 46,691 rows priced. The simulation alone scores a Brier 0.0041
above the book's (2024 +0.0036 [+0.0016, +0.0056], 2025 +0.0037 [+0.0019, +0.0056], 2026
+0.0050 [+0.0022, +0.0087]). By market, Brier less the book's:

| Market | Rows | Brier less book's |
|---|---|---|
| TDs | 12,299 | +0.001 [−0.000, +0.002] |
| Receiving yards | 8,383 | +0.004 [+0.002, +0.007] |
| Receptions | 8,168 | +0.008 [+0.005, +0.011] |
| Rushing yards | 3,746 | +0.006 [+0.001, +0.010] |
| Carries | 3,377 | +0.009 [+0.004, +0.014] |
| Passing TDs | 1,368 | −0.007 [−0.011, −0.004] |
| Passing yards | 1,350 | +0.001 [−0.005, +0.006] |
| Attempts | 1,347 | +0.005 [−0.001, +0.011] |
| Completions | 1,346 | +0.006 [−0.001, +0.011] |
| Interceptions | 941 | −0.004 [−0.009, +0.000] |
| Yards | 528 | +0.016 [−0.005, +0.036] |
| QB yards | 263 | −0.001 [−0.015, +0.013] |

**Beside the model.** On the 14,767 posted rows the served models' test sets share with the
walk (106 game dates): Brier 0.2236 for the simulation, 0.2200 for the
model, 0.2206 for the book. The simulation's mean with the book beats the book by 0.0016
[0.0001, 0.0029]; its mean with the model ties the model (−0.0011 [−0.0025, +0.0004]); its
correlation with the model is 0.81. It beats both on interceptions and the book on passing
TDs, and trails on receptions and carries.

**The EV fit's replay.** History filled on 98 % of the NFL rows since `FIRST_CAPTURE` (25,971
of 26,485) gave the fit eight settled dates of `Sim Prob` (6,446 offers). `w_sim` sits within
about one standard error of zero in every stratum. Walked forward, the filled copy's price
moved 0.0012 a leg on average (0.0225 at most) and its log loss is a hair worse than the
blank copy's (−0.00006 [−0.00019, −0.00000] nats a leg, 6,843 legs, 9 dates). Return a leg
did not fall: `ev_rank` +0.012 [−0.018, +0.073], `ev_pick` +0.003 [−0.073, +0.061], the
model's and the flat plays unchanged. Neutral: a keep. The fit earns the simulation its
weight as settled dates accumulate.

**Roster.** A past game replayed on the players who appeared knows one thing a run cannot:
who was inactive. On the walk's posted lines, the roster as listed scores a Brier 0.0006
[0.0000, 0.0012] above the roster as played (last measured before §4's strength tilt).

### 8.3 How far a line may move before a game is simulated afresh

The stored games of one Sunday slate (10 games, 2026-11-29) were read at moved lines and
set beside a fresh simulation there, 5,132 posted offers a move. The simulation's own noise is a fresh
simulation against one on another seed: 0.0068 to 0.0076 rms.

| Move of the team totals | Worth (least) | Read off the store | Stored less fresh: rms / largest / mean |
|---|---|---|---|
| Away +0.5 | 9,492 (8,777) | all | 0.0041 / 0.043 / −0.0002 |
| Home −1.0 | 7,982 (6,172) | half | 0.0056 / 0.055 / +0.0001 |
| Both +0.25 | 9,612 (8,818) | all | 0.0037 / 0.032 / 0.0000 |
| Both +0.5 | 9,085 (8,002) | all | 0.0048 / 0.046 / +0.0002 |
| Spread by 1 | 9,279 (8,571) | all | 0.0056 / 0.055 / 0.0000 |
| Both to the floor (+0.5 to +1.1) | 8,000 | all | 0.0057 / 0.050 / +0.0001 |
| Both +1.5 | 4,283 (2,454) | none | 0.0135 / 0.126 / −0.0004 |
| Spread by 5 | 2,887 (1,715) | none | 0.0105 / 0.098 / +0.0002 |

Every move the floor lets through is read inside the simulation's noise and without bias: a
move of about a point on both team totals, or a little more on one. Larger moves fall under
the floor and are simulated afresh.

Over the 124 hourly runs of that slate's last five days (10 games, 6,582 offers): after the first run simulated every game, 92 runs of 123 simulated none. Fresh
simulations came 61 times from news (a report status, a forecast band) and 5 times from a
line moving past the floor. A price moved 0.0008 an hour on average; 1.8 % of offer-hours
moved more than 0.01.

### 8.4 First segment

The NFL's first half is read off the same simulated games at the end of the second quarter
and validated against the period store (`period_scores.parquet`): its total and spread pass
the evenness bound (§8.2) and every first-half player market passes Gate 2.

### 8.5 Timing and disk

On the dev box, alone:

| Measure | Target | NFL | NBA | NHL | WNBA | MLB |
|---|---|---|---|---|---|---|
| One game's full simulation, 10,000 games with its pilots | 2 s | 1.94 s (1.43 to 2.64), two pilots | 0.32 s (0.23 to 0.46), two pilots; 0.18 s without them | 0.23 s (0.20 to 0.28), one pilot | 0.46 s (0.32 to 0.67), three pilots; 0.20 s without them | 0.13 s (0.12 to 0.16), one pilot |
| Reading one stored game at a moved line | 0.1 s | 0.11 s | 0.10 s | 0.12 s | 0.09 s | 0.10 s |
| A run with no news, both platforms | 15 s on the heaviest slate | 4.9 s for 13 games and 8,357 offers | 5.9 s for 12 games and 8,320 offers | 6.8 s for 13 games and 3,699 offers | 1.6 s for 5 games and 1,229 offers; 1.3 s for 4 games and 1,708 offers | 9.0 s for 13 games and 8,799 offers |
| A run that simulates everything, both platforms | 2 min, overnight | 30 s for 13 games | 46 s for 12 games | 12 s for 13 games | 5 s for 5 games | 13 s for 13 games |
| The overnight pre-warm | | 44 s for the 24 games of an eight-day window; 5 s when nothing changed | the next day's games, as the run above | the next day's games, as the run above | the next day's games, as the run above | the next day's games, as the run above |
| The weekly table | | 168 s, 107 s of it the strength fits' 256 pilots; 2.2 GB | 101 s, 54 s of it the 400 pilots; 1.6 GB | 625 s on four cores, most of it the 2,600 pilots; 2.1 GB | 143 s, most of it the 800 pilots; 1.0 GB | 500 s, most of it the 4,860 pilots; 2.3 GB |

The NBA's play loop is compiled (§11): a game's 330 plays ran as passes of array
arithmetic over the 10,000 games in 1.5 s, and run a game at a time across the box's
threads in a tenth of that. The NFL's are still array passes. Every target holds, and
worker processes are not built.

A run with no news reads each game once, whichever platform names it first: per game,
0.12 s on its inputs and 0.04 s on its stored games in the NFL (0.16 s and 0.08 s in the
NBA), then 0.3 ms an offer on its players' chances and legs (a market's players are read
once, however many lines each has). A 16-game NFL Sunday therefore runs in about 6 s, and
a 45-game day at the NFL's 650 offers a game in about 16 s. A run holds every game it read
until it ends: its memory peaked at 1.8 GB on the 13 NFL games, 1.7 GB on the 12 NBA
games and 0.7 GB on 5 WNBA games. A stored game is one deflated file, about 2.8 MB in the
NFL (36 MB for the 13 games), 5.3 MB in the NBA (64 MB for the 12) and 4.8 MB in the WNBA.
The WNBA's figures are of 2026-09-17 and 2026-09-27, its fullest slates in history; on four
cores (`taskset -c 0,2,4,6`, four threads) a game's full simulation took 0.43 s, a stored
game's reading 0.07 s, the quiet run 1.2 s and the weekly table 119 s.
MLB's are of 2026-09-26: a run's memory peaked at 2.8 GB on its 13 games, and a stored game
is 3.2 MB (41 MB for the 13). On four cores a game's full simulation took 0.25 s, a stored
game's reading 0.07 s, the quiet run 8.5 s and the weekly table 591 s. That quiet run priced
no pitcher: a run reads a game's starters off a lineup capture, and none holds a game of
2026.

On prod (four cores, 7.7 GB) the `reflect` of 2026-12-19 fitted three tables in one night: the
NHL's in 974 s on its 2,600 pilots, the WNBA's first in 175 s and MLB's first in 745 s. That
run took 79 minutes of its three hours, and its process peaked at 6.3 GB during the WNBA's
fit, 82 MB of it in swap. A basketball or football fit then kept every pilot's box until its
last was run, and the NFL's left six seasons of plays in nflreadpy's cache for the fits after
it. Since 2026-12-19 each league reads a pilot as it is run and keeps none of its box, and the
NFL's fit clears that cache: on the dev box the WNBA's fit peaks at 1.0 GB where it took
3.9, the NBA's at 1.6 GB for 3.1 and the NFL's at 2.2 GB for 3.7, on tables that came out the
same to the last digit.

### 8.6 Limits

- A walked game is replayed on the injury report its week implied, from the NFL's official
  weekly reports; a live run reads ESPN's capture as of the run.
- The share of listed players who go on to play is fitted on the official reports; ESPN's
  live statuses read differently (a Questionable player played 80 % of the time on the live
  feed, 68 % on the official reports).
- Means over every player-game run 5 to 9 % high on rows no book prices (§8.2).
- A promoted player's share is one number a group and tier, whoever he is: a backup
  quarterback plays 79 % of the simulated games his named starter sits and 28 % of the
  rest, and the team's `other` slot, a league-average passer, takes the snaps he does not.
  His own props are read off the games he plays; his teammates' off all of them. On the
  walk's posted lines the promoted shares moved nothing (Brier +0.00001
  [−0.00008, +0.00010] against the walk without them): few posted players are backups.
- Margins of exactly 3 are under-produced (§8.2).
- On its own rating, with no book, the NFL's spread fails the evenness bound (§8.2).
- Simulated usage counts run a little wide: on the walk of record, read by each result's
  exact PIT interval as the health check reads it (§6.1), posted carries fell inside the
  simulation's middle 80 % in 84 % of cases, rushing yards 84 %, receptions, targets and
  receiving yards 82 %; pass attempts and completions still read narrow, at 78 %. Before
  the usage focus was fitted (§9) the same counts fell inside in 76 % to 78 %. Read off the
  pilots instead, which counts once the spread the engine gives a count on its own, the
  focus rose (carries 11 to 13) and cost posted Brier +0.0004 [+0.0003, +0.0005] on the
  walk, carries +0.0012: the box's read is the one the lines price best.

### 8.7 The NBA's read

The walk of record: the 2,941 games of 2024-25, 2025-26 and 2026-27 through 2026-12-08,
each season on a table fitted on the games before it, on the players who appeared: the
injury captures a listed roster needs start 2026-11-13 (**Roster**, below). The table
behind 2024-25 knows the spring of 2024 alone.

**Game lines.** At the book's line, over the three seasons, every shape test passes. The
book's weight on the team totals fits at 0.98 and 1.00 for the last two seasons, and at
0.68 on the spring of 2024.

| Line | Error | Mean abs. error | Book's | Evenness (KS) | 50 % / 80 % ranges hold |
|---|---|---|---|---|---|
| Total | −0.33 | 14.49 | 14.28 | 0.019 | 49.3 % / 78.8 % |
| Spread (home less away) | +0.77 | 11.07 | 10.83 | 0.045 | 56.5 % / 83.4 % |
| Away points | −0.55 | 9.17 | 8.98 | 0.025 | 53.5 % / 81.4 % |
| Home points | +0.22 | 9.24 | 9.13 | 0.016 | 52.1 % / 80.6 % |
| First-half total | −1.26 | 9.50 | | 0.053 | 51.6 % / 80.7 % |
| First-half spread | +0.49 | 8.85 | | 0.025 | 53.9 % / 82.1 % |

By season: 2025-26 is clean (1,315 games; total +0.02, KS 0.023; spread KS 0.018), and so
is 2026-27 so far (331 games; total +1.46 where the book itself ran as far over, KS 0.058
under its bound of 0.075). 2024-25 misses the bound at the book (total −1.46, KS 0.053;
spread KS 0.063): its table had one spring to learn from, and its archived quotes are
undated legacy rows. Games within three points come out 0.4 points of share under the
14.3 % played, and games won by 15 or more 2.7 over. The archive holds no
NBA moneyline to score the home win chance against.

On the engine's own rating, with no book, the level drifts by season: the total ran 2.7
points low in 2024-25, 2.1 high in 2025-26 and 5.1 high in 2026-27, where it fails the
evenness bound (KS 0.135). The spread holds over the three seasons (KS 0.049; 0.029 and
0.048 in the last two, 0.091 in 2024-25). A served NBA game almost always has a book.

**Players.** Over every player-game (63,000 a market) the means sit on the results: points
−0.01 on 10.65, minutes +0.01 on 22.4, rebounds +0.14 on 4.09, assists −0.10 on 2.48.
Stars pass Gate 2 on every market it scores (largest |z| 0.15 on a full-game market, 0.23
on a first-half one, 0.38 on the posted lines, turnovers), and still read low: the top
tenth's points run 1.34 under 23.8 (5.7 % [4.8 %, 6.5 %]) and their minutes 0.64 under
34.6, with free throws made 12 % and steals 14 % under. A player's rates are pulled toward
his role's, and the pull costs the best players most.

**Posted lines.** 125,938 of 126,080 rows priced (2025-12-07 to 2026-11-20; the cached
matrices hold no posted row of 2024-25). The simulation alone scores a Brier 0.0049 above
the book's (2025-26 +0.0050 [+0.0036, +0.0063], 2026-27 +0.0046 [+0.0019, +0.0075]). By
market, Brier less the book's, and the mean error at the posted players:

| Market | Rows | Brier less book's | Error |
|---|---|---|---|
| PTS | 14,659 | +0.004 [+0.003, +0.006] | −0.37 on 13.8 |
| PRA | 14,489 | +0.008 [+0.006, +0.011] | −0.34 on 21.7 |
| FG3M | 13,970 | +0.004 [+0.003, +0.005] | −0.06 on 1.7 |
| REB | 13,789 | +0.007 [+0.005, +0.009] | +0.12 on 5.0 |
| AST | 12,793 | +0.009 [+0.007, +0.011] | −0.21 on 3.4 |
| PR | 12,284 | +0.006 [+0.004, +0.008] | −0.31 on 19.6 |
| PA | 10,825 | +0.007 [+0.005, +0.009] | −0.70 on 18.7 |
| RA | 10,796 | +0.006 [+0.004, +0.008] | −0.17 on 8.9 |
| BLK | 8,507 | +0.001 [−0.000, +0.003] | +0.02 on 0.7 |
| STL | 6,978 | −0.001 [−0.002, +0.001] | +0.00 on 1.1 |
| BLST | 2,389 | +0.001 [−0.003, +0.005] | −0.00 on 2.0 |

Fantasy points, shots, free throws and turnovers (4,457 rows) carry no book price. The
posted players' points read 0.4 low where the book's line reads 0.1 low: a posted line
is itself news of a larger role (a posted player under 26 simulated minutes plays 0.7 to
5 minutes over them), and the stars' pull above.

**Beside the model.** On the 12,498 posted rows the served models' test sets share with the
walk (87 game dates, 2026-04-03 to 2026-11-20): Brier 0.2454 for the simulation, 0.2445
for the model, 0.2414 for the book. The simulation ties the model (+0.0009
[−0.0016, +0.0034]); its mean with the model beats the model by 0.0026 [0.0014, 0.0038];
its mean with the book against the book spans zero (−0.0019 [−0.0045, +0.0002]). Its
correlation with the model is 0.53. It beats the model on blocks (−0.0156
[−0.0227, −0.0086]) and trails it on PRA and RA.

**The EV fit's replay.** History filled on 95 % of the NBA rows since `FIRST_CAPTURE`
(108,591 of 114,118) gave the fit 25 settled dates of `Sim Prob` (56,144 offers), priced
as a run prices them: on the listed roster. There the simulation alone scores a Brier
0.0052 [0.0029, 0.0074] above the book's, as on the walk, and its mean chance sits on the
outcomes (+0.0005). `w_sim` is above zero in ten of eleven strata, by up to three and a
half standard errors (0.180 ± 0.051). Walked forward, the filled copy's price moved 0.0046
a leg on average (0.092 at most) and its log loss is a hair better than the blank copy's
(+0.00007 [−0.00009, +0.00023] nats a leg, 78,679 legs, 34 dates). Return a leg did not
fall: `ev_rank` −0.010 [−0.031, +0.009], `ev_pick` +0.008 [−0.040, +0.051], the model's
and the flat plays unchanged. Neutral: a keep.

**Roster.** The 60 games of 2026-11-28 to 2026-12-08 were replayed on the roster as listed
at the tip, their play shares fitted on the captured games before them. No cached posted
row is that late, so the two rosters are set side by side on the 26,187 player rows both
hold. As listed, minutes read 0.46 high on 22.9 (as played −0.02) and points 0.25 high on
10.6 (+0.01); the points' CRPS is 0.023 [0.002, 0.052] worse. The miss is the bench's: a
player of 5 to 20 minutes reads 1.1 over, one of 28 or more 0.2. Before an absent player's
share went by tier (§3) the same replay read minutes 0.76 high.

**Stored games at a moved line.** The 12 games of 2026-11-18, 6,099 posted offers a move,
against a noise of 0.0067 rms between two seeds:

| Move of the team totals | Worth (least) | Read off the store | Stored less fresh: rms / largest / mean |
|---|---|---|---|
| Away +0.5 | 9,399 (8,708) | all | 0.0024 / 0.014 / 0.0000 |
| Home −1.0 | 8,694 (7,588) | 10 of 12 | 0.0035 / 0.016 / −0.0001 |
| Both +0.25 | 9,617 (8,949) | all | 0.0020 / 0.016 / 0.0000 |
| Both +0.5 | 9,234 (8,303) | all | 0.0029 / 0.013 / 0.0000 |
| Spread by 1 | 9,341 (8,521) | all | 0.0031 / 0.016 / +0.0001 |
| Both to the floor (+0.6 to +1.2) | 8,000 | all | 0.0041 / 0.020 / −0.0001 |
| Both +1.5 | 6,209 (4,708) | none | 0.0057 / 0.026 / 0.0000 |
| Spread by 5 | 2,317 (1,348) | none | 0.0098 / 0.041 / +0.0001 |

**Limits.**

- Posted stars read low and reserves high (**Players**, **Posted lines**): the shrinkage
  of a player's rates and court time toward his role's.
- Nothing tells a run who starts tonight: the lineup capture's starting five is unread,
  and a promoted reserve plays at his usual share until his own games show the new one.
- On the listed roster the bench's minutes read about a minute over (**Roster**), and the
  listed read covers eleven days.
- A player the lineup sheet lists inactive sits in a live run only; no fit or walk reads
  the sheet.
- A player back after more than eight of his team's games away, or posted for a team he
  has not yet played for, is not listed, so his lines get no price: three players and 82
  of the 4,969 NBA offers on the board of 2026-12-09.
- On its own rating the league's level drifts by season, and this season's total fails the
  evenness bound (**Game lines**). `own_miss` records it at each refit and corrects nothing.
- Overtime is under-produced: 3.6 % of simulated games against 4.6 % played (§11, the last
  seconds).
- Rebounds lean to the defensive end: over every player-game defensive rebounds read 0.14
  over 3.04 and offensive ones sit level, and the role baselines cost the posted rebounds
  0.0008 of Brier where they gained 0.0012 over every market.
- 2024-25 is replayed on a table one spring deep and on legacy quotes.

### 8.8 The NHL's read

The walk of record: the 3,327 games of 2024-25, 2025-26 and 2026-27 through 2026-12-15, each
season on a table fitted on the games before it, on the players who appeared and the goalies
who started. The store starts on 2022-12-16, so the table behind 2024-25 knows two seasons less
the first ten weeks.

**Game lines.** At the book's line the full game's total and spread pass the evenness bound in
each season, and every line below passes it over the three. The book's weight fits at 0.51, 0.43 and 0.39 for the three seasons
(0.51 today, off the longer window of **The pilot window**), far under the other leagues': a game of six goals says little about either
team, and the archive's totals carry the juice (**Limits**).

| Line | Error | Mean abs. error | Book's | Evenness (KS) | 50 % / 80 % ranges hold |
|---|---|---|---|---|---|
| Total | −0.10 | 1.85 | 1.86 | 0.026 | 58.8 % / 89.9 % |
| Spread (home less away) | +0.04 | 2.12 | 2.11 | 0.016 | 60.7 % / 86.3 % |
| Away goals | −0.07 | 1.35 | 1.35 | 0.028 | 66.6 % / 87.9 % |
| Home goals | −0.03 | 1.41 | 1.41 | 0.014 | 64.6 % / 88.6 % |
| First-period total | −0.04 | 1.05 | | 0.025 | 65.5 % / 93.4 % |
| First-period spread | −0.01 | 0.99 | | 0.010 | 75.6 % / 90.0 % |

A range over counts this small always holds more than its name; the KS test allows for it. The
home win chance scores a Brier of 0.2377 against the no-vig moneyline's 0.2369 (the gap's
interval spans zero). One-goal games come out 2.2 points of share over the 40.8 % played and
shutouts 1.1 over the 9.9 %. On the engine's own rating, with no book, the total runs 0.24 goals
low and still passes (KS 0.048), and the home win Brier is 0.2402.

**Players.** Over every player-game (126,000 a skater market) the means sit on the results:
ice time −0.02 minutes on 18.8, points −0.007 on 0.45, hits −0.005 on 1.22, blocks −0.002 on
0.82, shots +0.04 on 1.54. Goalies' saves read 0.77 high on 23.6, most of it in 2024-25. The
largest star |z| is 0.13 on a full-game market, and 0.19 on the posted lines (goals against).

**Posted lines.** 294,518 of 294,657 rows priced. Brier less the book's, by season: 2024-25
−0.0001 [−0.0004, +0.0002], 2025-26 −0.0013 [−0.0020, −0.0007], 2026-27 +0.0001
[−0.0005, +0.0008]. By market, and the mean error at the posted players:

| Market | Rows | Brier less book's | Error |
|---|---|---|---|
| Goals | 116,682 | −0.000 [−0.000, −0.000] | −0.003 on 0.17 |
| Shots | 49,997 | +0.001 [+0.000, +0.001] | +0.056 on 2.19 |
| Points | 38,291 | +0.001 [+0.001, +0.002] | −0.006 on 0.67 |
| Assists | 37,808 | +0.000 [−0.000, +0.001] | −0.001 on 0.42 |
| Power-play points | 28,650 | −0.000 [−0.001, +0.001] | −0.003 on 0.21 |
| Blocks | 8,400 | −0.001 [−0.002, +0.001] | −0.02 on 1.77 |
| Hits | 5,224 | | +0.01 on 2.36 |
| Skater fantasy points | 4,256 | | +0.08 on 8.35 |
| Saves | 2,821 | −0.003 [−0.006, +0.001] | −0.07 on 24.4 |
| Goals against | 1,369 | | −0.00 on 2.80 |
| Goalie fantasy points | 1,020 | | −0.53 on 9.49 |

The goalie fantasy error is the test set's: the training matrices floor a result at zero, and
a goalie who lets in five goals scores below it. Against the scores as they were, the same
goalies read 9.02 on 9.01. `faceOffWins`, `shotsAgainst`, `sogBS` and `timeOnIce` have no posted
row and are judged on every player-game alone; first-period ice time is judged on nothing, as
the feed times a player's games whole.

**Beside the model.** On the 50,610 posted rows the served models' test sets share with the
walk (190 game dates): Brier 0.1936 for the simulation, 0.1937 for the model, 0.1950 for the
book. The simulation beats the book by 0.0014 [0.0006, 0.0022]; its mean with the model beats
the model by 0.0006 [0.0004, 0.0009], and its mean with the book the book by 0.0016
[0.0012, 0.0022]. Its correlation with the model is 0.96 over every market and 0.26 to 0.93
within one. It beats the model on goals and goalie fantasy points and trails it on none past
its interval.

**The EV fit's replay.** A copy of history priced on 97 % of the NHL rows since
`FIRST_CAPTURE` (66,580 of 68,377), each as its own run could have priced it, on rates fitted
through 2026-11-12, gave the fit 31 settled dates of `Sim Prob` (44,222 offers). `w_sim` is
above zero in all ten strata, by up to three and a half standard errors (0.274 ± 0.074). Walked
forward, the filled copy's price moved 0.0037 a leg on average (0.063 at most) and its log loss
is better than the blank copy's (+0.00015 [+0.00001, +0.00029] nats a leg, 67,774 legs, 52
dates). Return a leg rose: `ev_rank` +0.031 [+0.012, +0.050], `ev_pick` +0.025
[−0.000, +0.051], the model's and the flat plays unchanged. A keep.

**Roster.** The 83 games of 2026-12-05 to 2026-12-15 replayed on the roster as listed, with the
goalie the lineup sheet named: 1.7 % of those who played had no listed price, ice time read 0.11
minutes low on 18.9 (as played +0.01), and the 10,250 posted rows both hold score the same
Brier, 0.1985, against the book's 0.1984.

**Stored games at a moved line.** The 11 games of 2026-12-15, 2,134 posted offers a move,
against a noise of 0.0062 rms between two seeds:

| Move of the team totals | Worth (least) | Read off the store | Stored less fresh: rms / largest / mean |
|---|---|---|---|
| Away +0.25 | 9,643 (8,910) | all | 0.0045 / 0.023 / −0.0002 |
| Home −0.5 | 9,133 (8,324) | all | 0.0049 / 0.024 / −0.0002 |
| Both +0.125 | 9,796 (9,221) | all | 0.0033 / 0.013 / −0.0001 |
| Both +0.25 | 9,431 (8,333) | all | 0.0044 / 0.022 / −0.0001 |
| Spread by 0.5 | 9,470 (9,118) | all | 0.0048 / 0.020 / −0.0001 |
| Both to the floor (+0.3 to +0.7) | 8,000 | all | 0.0056 / 0.026 / −0.0002 |
| Both +0.75 | 5,751 (3,805) | none | 0.0064 / 0.034 / 0.0000 |
| Spread by 2 | 4,182 (3,285) | none | 0.0072 / 0.039 / −0.0003 |

**The pilot window.** The walk above read its tables' book weight, save load and leans off the
latest 800 lined games, and prod's first table (2026-12-18) off 800 of which its archive then
gave a line to 556 of 2026-27 and 244 of early 2025: a book weight of 0.82 and a save load of
0.21 where dev's had 0.59 and 0.56. The two score the 65,850 posted lines of 2026-27 alike
(Brier gap 0.0000 [−0.0001, +0.0001], a price 0.005 apart on average and a saves price 0.024),
so 800 games cannot tell such tables apart. The table now reads 2,600 (§12). On them the same
walk prices the posted lines as before (Brier gap 0.0000 in each season, every interval inside
±0.0001; goals against in 2026-27 −0.0004 [−0.0008, −0.0001]), with book weights of 0.64, 0.48
and 0.40, and the full game's total at the book's line reads 0.07 low for 0.10 (KS 0.023 for
0.026). What it buys is a table that holds still. Fitted on games through 2026-09-29, 11-14,
12-07 and 12-15:

| Read off | Book weight | Save load | Shot spread |
|---|---|---|---|
| 800 games | 0.34, 0.58, 0.46, 0.59 | 0.59, 0.62, 0.69, 0.56 | 0.170, 0.154, 0.162, 0.156 |
| 2,600 games | 0.39, 0.47, 0.46, 0.51 | 0.55, 0.56, 0.59, 0.52 | 0.186, 0.181, 0.175, 0.170 |

**Limits.**

- Posted players' shots read 2.6 % high (2024-25 4.2 %, the last two seasons 1.4 %), and
  one-goal games are over-produced (**Game lines**).
- The first-period total of 2026-27 reads 0.09 low and misses the evenness bound on its 536
  games (KS 0.070 against 0.059); the two seasons before it pass.
- The gamelog counts a power-play point at five on four alone, and misses one to three shots
  in three games of ten that the league's feed holds. A market is settled, and scored here, on
  the gamelog; the apps settle on the league's count.
- The archive reads a book's NHL total off its price with a spread that is too wide, so juice
  moves the stored total too far, and the raw line is not kept. The fitted book weight answers
  for it on average, not game by game.
- The goalie's start shares rest on captures since 2026-11-12.
- The lined games are the ones a box's archive gives a closing line, and a quote counts only
  when seen by the game's start (§3). The boxes' NHL lines agree from 2025-04 on. Before it
  prod holds the one poll the old store kept where dev holds a later backfill, 0.48 of a goal
  apart on the total (rms) in 2024-25; on prod's lines the book weight fits 0.57 for dev's
  0.51 and the save load 0.43 for 0.52.
- The book weight stays loose: over three seasons of back data it runs from 0.46 to 0.63 from
  one stretch of 2,600 games to another.

### 8.9 The WNBA's read

The walk of record: the 637 stored games of 2025 and 2026, each season on a table fitted on
the games before it, on the players who appeared. The injury captures a listed roster needs
start 2026-11-13, after the 2026 season's last game (**Roster**, below), and the cached
matrices post 13 of the league's 18 markets.

**Rules.** `plays.RULES["WNBA"]` against the 1,560 stored games: every game has four
regulation periods whose clock starts at 600 s; every one of 74 overtimes, up to four in a
game, starts at 300 s; nobody has more than six personal fouls (268 players at six); the team
with the first play of the first quarter has the fourth's in 99.7 % of games and the other
team the second's and third's, as in the NBA's store; a shot is worth two or three; the kinds
of free throw, foul and clock turnover are the NBA's, the 24-second shot clock among them,
which the late table's last 24 seconds and a play's 48-second cap rest on. A team's plays take
13.6 s (the NBA's 13.0), 88.7 of them a regulation game for 82.8 points.

**Game lines.** At the book's line every shape test passes over the two seasons (bound
0.054) and in each alone. The book's weight on the team totals fits at 0.87 and 0.85.

| Line | Error | Mean abs. error | Book's | Evenness (KS) | 50 % / 80 % ranges hold |
|---|---|---|---|---|---|
| Total | −0.10 | 13.64 | 13.31 | 0.035 | 46.6 % / 76.8 % |
| Spread (home less away) | −0.78 | 10.08 | 9.88 | 0.038 | 52.6 % / 80.2 % |
| Away points | +0.34 | 8.56 | 8.44 | 0.036 | 51.3 % / 78.5 % |
| Home points | −0.44 | 8.42 | 8.18 | 0.033 | 52.1 % / 79.7 % |
| First-half total | −0.70 | 8.59 | | 0.040 | 51.3 % / 78.2 % |
| First-half spread | −0.75 | 7.83 | | 0.038 | 52.3 % / 79.9 % |

By season: 2025 (305 games; total +0.76, KS 0.052; spread KS 0.051; bound 0.078) and 2026
(332 games; total −0.90, KS 0.066; spread KS 0.062; bound 0.075). The total's ranges run
narrow in 2026, the 80 % one holding 72.9 %: that season's totals spread wider (a standard
deviation of 20.8 points against 17 the years before, the book's own miss 14.0 against
12.6), and its table, cut before it, drew form at 0.056 where the table since fits 0.073
(**Windows**). Games within
three points come out 0.9 points of share over the 14.4 % played, and games won by 15 or
more 0.6 under the 31.2 %. The archive holds no WNBA moneyline to score the home win chance
against.

On the engine's own rating, with no book, the total ran 3.8 points high in 2025, where it
fails the evenness bound (KS 0.113), and 0.2 high in 2026 (KS 0.054); the spread holds (KS
0.045 over both). A served WNBA game almost always has a book.

**Players.** Over every player-game (12,190 a market) the means sit on the results: points
−0.06 on 8.79, minutes −0.10 on 20.8, rebounds +0.16 on 3.52, assists −0.06 on 2.14. Stars
pass Gate 2 on every market it scores (largest |z| 0.21 on a full-game market, 0.44 on a
first-half one, both minutes; 0.34 on the posted lines, the 82 rows of steals), and read low
as the NBA's do: the top tenth's points run 0.97 under 19.0 (5.1 % [2.9 %, 7.2 %]), their
minutes 1.03 under 32.4 and their assists 6.8 % under.

**Posted lines.** 29,420 of 29,458 rows priced (228 game dates, 2025-05-16 to 2026-10-09).
On the 24,796 with a book's own quote the simulation alone scores a Brier 0.0040 above the
book's ([+0.0020, +0.0058]; 2025 +0.0043 [+0.0007, +0.0078], 2026 +0.0039
[+0.0017, +0.0062]); on the 4,624 pick'em rows, most of them priced at an even chance, it
scores 0.0047 [0.0005, 0.0089] under that price. By market, over both kinds of row, Brier less the book's and the mean error
at the posted players:

| Market | Rows | Brier less book's | Error |
|---|---|---|---|
| PTS | 4,670 | +0.004 [+0.002, +0.007] | −0.40 on 13.1 |
| REB | 3,662 | +0.003 [+0.000, +0.007] | +0.07 on 5.2 |
| FG3M | 3,418 | −0.002 [−0.005, +0.001] | +0.02 on 1.6 |
| PR | 3,370 | +0.005 [+0.001, +0.009] | −0.38 on 19.1 |
| AST | 3,291 | +0.003 [−0.001, +0.007] | −0.26 on 3.9 |
| PRA | 2,791 | +0.008 [+0.004, +0.012] | −0.73 on 23.4 |
| PA | 2,622 | +0.009 [+0.005, +0.013] | −0.84 on 18.6 |
| RA | 2,122 | +0.002 [−0.003, +0.006] | −0.18 on 9.4 |

Fantasy points, shots, blocks and steals together, steals and turnovers (3,474 rows) are
pick'em rows only. The simulated chance of an over sits 0.025 under the overs that came in,
where the book's sits 0.014 over them: posted players read low (points 0.40 under 13.1), by
the stars' pull above and because a posted line is itself news of a larger role.

**Beside the model.** On the 3,993 posted rows the served models' test sets share with the
walk (140 game dates, 2025-08-30 to 2026-10-09; PR, AST, FG3M and BLST): Brier 0.2466 for
the simulation, 0.2440 for the model, 0.2470 for the book. The simulation trails the model by
0.0026 [0.0000, 0.0052] and ties the book (−0.0004 [−0.0036, +0.0027]); its mean with the
model ties the model (−0.0005 [−0.0018, +0.0007]); its mean with the book beats the book by
0.0034 [0.0018, 0.0051]. Its correlation with the model is 0.69. It trails the model on PR
(+0.0066 [+0.0024, +0.0109]) and sits ahead of it on threes inside the noise (−0.0034
[−0.0080, +0.0013]).

**The EV fit's replay.** Not run, and criterion 4 of §8.1 stands open: history holds no WNBA
row since `FIRST_CAPTURE` (2026-11-13), so the fit has no `Sim Prob` to weigh. The first
weeks of the 2027 season fill it nightly, and the replay is read then.

**Roster.** No game can be replayed on a listed roster: no injury capture precedes any
stored WNBA game. Two things follow for a live run until the 2027 season has been captured.
The share of listed players who go on to play is the NBA's table's (§11), read by status,
games since a player's last and tier of court time, a tier being the same part of a 40-minute
game. And the league's own lineup sheet is not captured, so nobody sits by one.

**Stored games at a moved line.** The five games of 2026-09-17, 894 posted offers a move,
against a noise of 0.0063 rms between two seeds:

| Move of the team totals | Worth (least) | Read off the store | Stored less fresh: rms / largest / mean |
|---|---|---|---|
| Away +0.5 | 9,044 (8,324) | all | 0.0022 / 0.009 / 0.0000 |
| Home −1.0 | 7,805 (4,891) | 3 of 5 | 0.0034 / 0.018 / −0.0001 |
| Both +0.25 | 9,404 (8,877) | all | 0.0017 / 0.007 / 0.0000 |
| Both +0.5 | 9,030 (8,640) | all | 0.0025 / 0.009 / 0.0000 |
| Spread by 1 | 8,853 (7,882) | 4 of 5 | 0.0025 / 0.009 / +0.0001 |
| Both to the floor (+0.7 to +1.7) | 8,000 | all | 0.0037 / 0.016 / +0.0001 |
| Both +1.5 | 5,731 (4,289) | 1 of 5 | 0.0054 / 0.020 / +0.0004 |
| Spread by 5 | 1,560 (1,406) | none | 0.0119 / 0.038 / +0.0012 |

**Windows.** The table was fitted on the store as it stood on five back dates, at three
windows. On the NBA's two years and 400 pilots the WNBA's settings swing: two years of it are
590 lined games, under a quarter of the NBA's.

| Cut | 2025-05-01 | 2025-08-01 | 2026-05-01 | 2026-08-01 | 2026-11-01 |
|---|---|---|---|---|---|
| Book weight: 2 years, 400 pilots | 0.92 | 0.87 | 0.87 | 0.70 | 0.87 |
| 4 years, 800 pilots | 0.87 | 0.85 | 0.85 | 0.82 | 0.88 |
| 6 years, 1,200 pilots | 0.87 | 0.85 | 0.85 | 0.82 | 0.87 |
| Home edge: 2 years | 0.033 | 0.040 | 0.039 | 0.039 | 0.047 |
| 4 years | 0.027 | 0.032 | 0.035 | 0.038 | 0.040 |
| Form's spread: 2 years | 0.040 | 0.040 | 0.040 | 0.108 | 0.107 |
| 4 years | 0.040 | 0.047 | 0.056 | 0.079 | 0.073 |
| Half-lives of skill, team, court time: 2 years | 25, 12, 1.5 | 12, 12, 1.5 | 25, 6, 1.5 | 12, 3, 3 | 12, 3, 3 |
| 4 years | 12, 6, 1.5 | 12, 6, 1.5 | 12, 6, 1.5 | 12, 6, 1.5 | 12, 6, 1.5 |

On four years and 800 pilots no half-life or staleness setting moves across the five cuts,
the book weight keeps within 0.06 and usage's spread within 0.227 to 0.245; `own_miss` runs
+3.0 to +3.6 points against its bound of 6. Six years moves the court-time half-life and the
new-team staleness at the last two cuts and nears 5 GB. Form's spread still climbs, from its
floor of 0.040 to 0.073, as the wider totals of 2026 come into the window.

The archive's WNBA lines of 2022 are left out of every fit (`league.LINED_SINCE`). Their
team totals sit on the wrong side about as often as not: the spread they imply misses the
margin played by 11.4 points on average where no spread at all misses by 11.3 (8.7 against
11.6 in 2023), and its correlation with the margin is 0.13 against 0.47 to 0.57 in the four
seasons since. With them among the pilots the book weight fitted 0.64 to 0.73.

**Limits.**

- Criterion 4 of §8.1 is open until the 2027 season fills history (**The EV fit's replay**).
- No listed roster has been replayed, and the play shares are the NBA's (**Roster**).
- Posted players read low, their overs priced 2.5 points of chance under what came in
  (**Posted lines**); stars' points read 5 % low (**Players**).
- On its own rating the total fails the evenness bound in 2025 (**Game lines**).
- The total's ranges ran narrow in 2026, and form's spread is still moving (**Windows**).
- A player's court-time half-life sits at the lowest the fit tries, 1.5 games, at every cut.
- The store lacks 55 of the 1,615 games the gamelog held at the walk, and the gamelog itself
  lacks Phoenix's rows of 110 games of 2021 to 2024 (§11).
- A player facing her last team in her first game for a new one is listed on both sides:
  seven player-games of the walk's 12,329 (two of 8,120 in the NBA's walk of this season).
- Rebounds lean to the defensive end, as the NBA's do: over every player-game defensive
  rebounds read 0.15 over 2.65 and offensive ones 0.02 over 0.89.
- Overtime is a little under-produced: 3.9 % of the simulated games of the store's last 300
  against 4.3 % played.
- The limits the NBA's read lists for the engine hold here too (§8.7): nothing tells a run
  who starts, and a player back from a long absence or newly traded is not listed.

### 8.10 MLB's read

The walk of record: the 4,944 games of 2025 and 2026, postseasons with them, each season on a
table fitted on the games before it, on the batters who batted and the pitchers who started.
The store starts with 2024, so the table behind 2025 knows one season.

**Game lines.** At the book's line the full game's total and spread pass the evenness bound in
2026 (KS 0.018 and 0.023 against 0.027) and miss it in 2025 (0.035 and 0.033), where the
total reads 0.15 runs high: a third of what the engine's own rating was over by that season
(**Limits**), at a book weight of 0.67 (0.75 for 2026, 0.80 today). The first inning's total
passes in both.

| Line | Error | Mean abs. error | Book's | Evenness (KS) | 50 % / 80 % ranges hold |
|---|---|---|---|---|---|
| Total | +0.08 | 3.54 | 3.51 | 0.024 | 55.4 % / 82.9 % |
| Spread (home less away) | −0.06 | 3.48 | 3.47 | 0.024 | 54.3 % / 80.3 % |
| Away runs | +0.07 | 2.55 | 2.51 | 0.036 | 57.2 % / 84.0 % |
| Home runs | +0.01 | 2.41 | 2.40 | 0.026 | 58.8 % / 84.6 % |
| First-inning total | −0.02 | 1.08 | | 0.015 | 83.1 % / 93.3 % |
| First-inning spread | −0.08 | 0.87 | | 0.026 | 60.4 % / 87.1 % |

Over the two seasons together the bound is 0.019. The home win chance scores a Brier of 0.2427
against the no-vig moneyline's 0.2425 on the 4,800 games with one (the gap's interval spans
zero). One-run games come out 1.3 points of share over the 28.4 % played, games won by five or
more 3.5 under the 28.5 % and shutouts 1.7 under the 12.9 %. A first inning with a run comes
1.2 points under the 50.4 % played. On the engine's own rating, with no book, the total runs
0.29 high and fails (KS 0.044), and the home win Brier is 0.2450.

**Players.** Over every player-game (88,000 a batter's market, 9,800 starts) the means sit on
the results: hits +0.008 on 0.880, total bases +0.008 on 1.448, runs +0.011 on 0.471, walks
+0.008 on 0.392, home runs −0.001 on 0.127, a batter's strikeouts +0.014 on 0.885; a starter's
pitches +0.16 on 82.9, outs +0.01 on 15.15, strikeouts +0.03 on 4.69, hits allowed +0.04 on
4.76, walks allowed +0.03 on 1.93, runs allowed +0.05 on 2.54. The largest star |z| is 0.13 on
a full-game market (pitcher fantasy points) and 0.06 on the posted lines (pitching outs).

**Posted lines.** All 825,135 rows priced. Brier less the book's, by season: 2025 +0.0002
[−0.0000, +0.0005], 2026 −0.0053 [−0.0064, −0.0041]. The lead of 2026 is no win: it is home
runs' (−0.028), stolen bases' (−0.020) and doubles' (−0.006), whose archived prices that
season lean 0.04 to 0.09 of chance to the over. By market, and the mean error at the posted
players:

| Market | Rows | Brier less book's | Error |
|---|---|---|---|
| Hits | 78,199 | +0.000 [+0.000, +0.001] | +0.006 on 0.89 |
| Total bases | 77,913 | +0.000 [+0.000, +0.001] | +0.003 on 1.46 |
| RBI | 77,570 | −0.000 [−0.000, +0.000] | +0.009 on 0.46 |
| Singles | 77,460 | +0.000 [+0.000, +0.001] | +0.006 on 0.58 |
| Hits + runs + RBI | 76,900 | +0.001 [+0.000, +0.001] | +0.026 on 1.82 |
| Home runs | 76,327 | −0.002 [−0.002, −0.001] | −0.001 on 0.13 |
| Runs | 76,241 | −0.000 [−0.000, +0.000] | +0.012 on 0.48 |
| Walks | 69,964 | +0.000 [−0.000, +0.001] | +0.005 on 0.41 |
| Doubles | 69,566 | −0.001 [−0.001, −0.000] | −0.001 on 0.17 |
| Stolen bases | 65,180 | −0.001 [−0.002, −0.001] | +0.007 on 0.08 |
| Hitter fantasy points | 22,757 | | −0.07 on 8.02 |
| Batter strikeouts | 14,160 | +0.001 [−0.000, +0.002] | +0.022 on 0.91 |
| Pitcher strikeouts | 8,730 | +0.007 [+0.005, +0.010] | +0.02 on 4.84 |
| Hits allowed | 8,557 | +0.004 [+0.002, +0.005] | +0.02 on 4.94 |
| Runs allowed | 8,550 | +0.002 [+0.000, +0.003] | +0.04 on 2.62 |
| Pitching outs | 7,673 | +0.011 [+0.008, +0.013] | −0.07 on 15.85 |
| Walks allowed | 7,293 | −0.004 [−0.007, −0.001] | +0.02 on 2.01 |
| Pitcher fantasy points | 2,095 | | −0.40 on 29.0 |

`pitches thrown` has no posted row and is judged on every start alone. A starter's markets
trail the book where the book knows his leash for the day: a posted outs line less the
simulation's mean has a spread of 1.14 outs, and the result follows it (slope 0.85).

**Beside the model.** On the 107,127 posted rows the served models' test sets share with the
walk (157 game dates of 2026): Brier 0.1920 for the simulation, 0.1921 for the model, 0.1996
for the book, that last with 2026's leaning prices. The simulation's mean with the model beats
the model by 0.0005 [0.0003, 0.0007]. Its correlation with the model is 0.97 over every market
and 0.62 to 0.90 within one. It beats the model on home runs (0.0009 [0.0003, 0.0014]) and
trails it past its interval on hits + runs + RBI alone (0.0010 [0.0001, 0.0019]).

**The EV fit's replay** cannot be run before the 2027 season. The fit counts a leg from
2026-10-09 on, which leaves MLB 14 postseason dates, too few to walk forward. On a copy of
history priced on 98 % of its MLB rows (455,714 of 463,075), `w_sim` came out both sides of
zero by stratum on those dates (−0.16 ± 0.11 to +0.16 ± 0.08): no read.

**Batting orders.** No lineup capture holds an MLB game yet, the captures having begun after
the season. With each side's order projected as a run before its lineup posts would project
it, and no injury report, 98.9 % of the posted rows are priced (842,962 of 852,448) and the
rows both walks price score 0.00017 [0.00012, 0.00021] worse than on the orders as batted;
game lines read the same. The posted batters' means then run high (hits +0.03 on 0.86): a
projected order bats a regular who sat.

**Stored games at a moved line.** The 13 games of 2026-09-26, 5,635 posted offers a move,
against a noise of 0.0071 rms between two seeds:

| Move of the team totals | Worth (least) | Read off the store | Stored less fresh: rms / largest / mean |
|---|---|---|---|
| Away +0.25 | 9,917 (9,839) | all | 0.0028 / 0.021 / +0.0002 |
| Home −0.5 | 9,537 (9,098) | all | 0.0040 / 0.044 / +0.0001 |
| Both +0.125 | 9,954 (9,889) | all | 0.0027 / 0.024 / +0.0002 |
| Both +0.25 | 9,848 (9,710) | all | 0.0038 / 0.030 / +0.0002 |
| Spread by 0.5 | 9,790 (9,582) | all | 0.0037 / 0.039 / 0.0000 |
| Both +0.75 | 8,660 (8,258) | all | 0.0059 / 0.056 / +0.0001 |
| Both to the floor (+0.8 to +1.1) | 8,000 | all | 0.0066 / 0.046 / 0.0000 |
| Spread by 2 | 7,420 (6,855) | 1 game of 13 | 0.0063 / 0.043 / +0.0001 |

Before a batter in under 5 % of the drawn orders went unpriced (§13) the same check's noise
was 0.011 and its largest gap 0.28.

**Limits.**

- The engine's own rating scores 0.29 runs a game high (0.36 in 2025, 0.22 in 2026), from
  0.15 low to 0.58 high by the month of the regular season and 0.7 and 1.7 high in the two
  Octobers. The cause is not found: batters' hits read 1 % high and their runs 2 %. The
  engine reads no weather and no level of the league by month. A game weighed to the book
  carries what its book weight leaves of it, the 0.15 of 2025.
- The home side scores 23 % more than the away side in the first inning (0.586 runs against
  0.476) and under 2 % more over the game. The engine gives it one edge all game, so the
  first inning's home runs read 0.05 low and the away side's 0.03 high.
- A starter's outs and strikeouts trail the book's price (**Posted lines**). His leash is his
  starts' of late and the postseason's share: the starts of September 2026 read 1.1 outs
  long (5.4 pitches; 0.4 outs in 2025) and March's 0.3 to 0.6.
- Games won by five or more are under-produced, and shutouts (**Game lines**).
- A batter has the league's platoon split and not his own; a bullpen is one pitcher, its
  share of left-handed work the same whoever bats; a pinch hitter is the bench's average and
  a pinch runner nobody. The pitches of a plate appearance are the league's by how it ends,
  not the pitcher's: his own pace moves his outs by 0.10 for each 1 %.
- A park's multiples go by the home team's name, so a club that changes parks carries the old
  one's until its games there fade. A doubleheader's two games share the day's quotes.
- A batter new to the majors is the bench's average, and a starter out of the bullpen is a
  pitcher nobody has seen until he has starts.
- A day-to-day player stays in the orders projected for his side. The in-season injured-list
  statuses have not been seen: the first will raise the health check's new-status line.
- The fits of four half-lives end at the longest tried, 800 games: a park's triples, a
  runner's steals, a starter's doubles and home runs allowed.
- The margin's home term moves from −0.17 to −0.31 by the season it is fitted on.

## 9. The NFL engine (`football/`)

| Module | Holds |
|---|---|
| `usage.py` | The period store (below), summed once from nflverse play-by-play and snap counts |
| `history.py` | The store as games (`History`), the league rates a player's or a team's own are measured against, and the rosters (`past_roster`, `listed_roster`) |
| `situation.py` | The grid the play tables are cut on: down, yards to go, field zone, score margin and clock. The fit and the engine look a snap up in the same cells |
| `fit.py`, `fit_plays.py`, `fit_clock.py` | The play tables: counts of real plays per cell, a sparse cell pulled toward a coarser one |
| `priors.py` | The half-lives and priors under which each game was best foretold by the ones before it |
| `weather.py` | Rough weather's pull on pass calls |
| `league.py` | `load`, `update`, `due`, `refit` and its refusals, the weekly table's fits (`fit_tables`), and what the health check reads of both |
| `tables.py` | The fitted tables in the form the engine draws from |
| `inputs.py` | `FootballInputs` and `build_inputs`: a game's rosters, shares and efficiencies |
| `pregame.py` | What a simulated game draws before its first snap |
| `engine.py`, `plays.py` | The snap loop, and how each kind of snap resolves |
| `live.py` | The module `simulation.LEAGUES` holds (§10) |
| `walk.py` | The walk-forward validation (§8), `played` (what happened in a stored game) and the team rates the health check holds the engine to |

The clock is resolved before the engine awards tries and kickoff returns. A postseason
overtime possession continues across the period break, with a kickoff at the start of the
next overtime half.

**The period store.** `data/leagues/nfl/periodlog.parquet` holds one row a player, game and
quarter under the gamelog's stat names, with how he was used (where his targets came and
how deep, his scrambles apart from his designed runs); `period_scores.parquet` one row a
team, game and quarter; `fielded.parquet` who took the field, from nflverse snap counts. It
starts at 2020. Each update reads the newest season anew, because nflverse republishes a
season as its games are played and corrected. The weekly pull includes the period store and its drive summaries.

**The weekly table** (`sim_tables.json`). Every entry is fitted, none hand-set:

- the play tables, from six seasons of play-by-play;
- the league's rates by position and rank;
- the half-lives of a player's skill, a team's tendencies and a player's usage, and the
  prior behind each share and multiplier, each the one under which three years of games
  were best foretold by the games before them;
- the home edge, and the weight on the book's team totals, both off pilots of the latest
  256 lined games (§4), and the spread of a team's form off the same pilots, as the NBA's is
  (§11; 0.11);
- the spread of a team's lean on its pass calls, off the same pilots: how far played teams'
  odds of passing missed the pilots' mean beyond the pilots' own noise, read back through
  the part of a drawn lean a game's pass odds carry (`anchor.fit_lean`). Its calls answer
  the game as it goes, so they carry about half the lean's variance; the spread is 0.31,
  and the same read held 0.26 to 0.37 season by season;
- how tightly a game's targets and carries hold to the shares dealt: the focus of the
  Dirichlet a game's shares are drawn as around them, read off how far each player's count
  spread around his dealt share beyond its own noise (`rates.shared_variance`; targets 57,
  designed carries 11, the red zone's 28 and 8). It held from 52 to 63 and from 10 to 12
  season by season;
- the share of listed players who went on to play: by report status (from the NFL's
  official weekly reports), and by how many of the team's games it is since a player's last
  and the tier of his part in it;
- rough weather's pull on the odds of a pass call (wind, rain or snow, frost). Its pull on
  completions and on field goals did not hold up on seasons the fit had not seen, so a
  game's inputs carry no other weather.

The refit prints each fitted value, and the table's `league` block holds them; `fitted` says
when and by what code it was fitted, in what layout, and `own_miss`, the points by which the
engine's own game totals of the pilots run over the books' closing totals on average. A refit
first tops up the NFL's weather history (at most 200 Open-Meteo calls), and fits on the
stored weather where Open-Meteo fails. It writes no table, raising `RefitRefused` and keeping
the old one, where a season it reads returns no plays, its games end before the held table's,
or `own_miss` is more than 3 points either way; the table then stays due, and the next night
tries again. Every refit adds the settings it chose to `data/runtime/sim_fits.parquet`, with
whether each ran to an end of its search.

**A game's inputs.** Each listed quarterback, back, receiver and tight end, and one `other`
slot a team for the touches of everyone else. A player's shares (targets, red-zone targets,
designed carries, red-zone carries) are sums that decay by game, pulled toward the league's
rate for his position and rank; a sitting player's share is handed to those who play, more
readily within his position group. His efficiencies (depth of target, catch odds, yards
after the catch, yards a carry; a passer's completion odds and his sack, scramble and
interception rates) and his team's (pass rate beside what its situations foretell, pace,
and what its defense allows) are multiples of the league's, pulled toward 1 in proportion
to how little was seen.

**A simulated game.** Before the first snap each simulated game draws who is active, who is
under center, how the day's targets and carries lean, and each team's lean on its pass calls
and its form. Held for the whole game, they are what makes one team's players rise and
fall together. A team's form is a normal draw around its strength, and it is all of the game that the strength reaches: it
lifts completions and yards gained and cuts sacks and interceptions. The draw's distance
from the strength, in spreads, is therefore the game's `tilt` (§4). A player's lean on his
share is a gamma of mean 1 whose shape is his share times the focus, so a game's shares
are a Dirichlet around the usual ones: a back of a tenth of the carries moves far more,
for his size, than the lead back. Form's spread, the pass lean's and the focus are the
weekly table's; the loads of form on the offense (`pregame.py`) are set by hand (§6.2).
Each snap
then draws a flag or the play call (pass, run, punt, field goal, kneel) from its situation,
shifted by the team's pass rate and the weather. A dropback is a sack, a scramble or a
throw: the target, its depth, the catch, the run after it, or the interception. Touchdowns
come from field position, so scores land on 3 and 7 without a rule saying so; a trailing
team passes more and faster, and a leading one runs and kneels. Overtime follows the current
rules, ties included.

## 10. Adding a league

An engine joins through its module in `simulation.LEAGUES`. The module gives:

| Name | What |
|---|---|
| `load(stat_data)` | The league as its store and weekly table hold it, with `rates["book_weight"]` |
| `games(stat_data)` | The season's `Game`s, played or not |
| `inputs(league, game, at)` | A game's inputs as a run at `at` can know them: a dataclass with a (2,) `strength` |
| `as_of(league, day)` | The league with the games before `day` alone (`inputs.as_of`) |
| `simulate(inputs, n_sims, rng)` | The engine. Its `GameDraws.tilt` must be the exact weight of §4: every way `strength` reaches a simulated game is counted in it |
| `TEAM_TOTAL_BAND` | The lowest and the highest team total a book quotes before a game |
| `PREWARM_AHEAD` | How far ahead of a game the boards post its players: the pre-warm's reach (§5) |
| `update(stat_data)`, `due(stat_data, now)`, `refit(stat_data)` | The nightly store, why the weekly table wants a refit (or None), and the refit (§6) |
| `held_fit()`, `stored_games()`, `KNOWN_STATUSES` | What the health check reads (§6.1): the held table's `fitted`, the games the store holds and whether the weather history holds each, and the injury report statuses the roster reads |
| `stats()` | The league's `Stats` as a scoring run holds it, nothing written: the commands' reader |

Beside it go the league's walk in `report.WALKS` (with `played` and `TEAM_RATES`), its
headline markets in `cli.HEADLINES` and the art its reports open on in `render.ART` (the
NFL's is a field goal). `reflect` and `meditate` refit every league in `LEAGUES`.

An engine's test weighs games simulated at one strength to another and sets them beside a
simulation there (`tests/golden/test_simulation_football.py`,
`test_simulation_basketball.py`, `test_simulation_hockey_engine.py`,
`test_simulation_baseball_engine.py`); a `tilt` that leaves a route out fails it.

What a second league needs of the first is shared, not copied: the weekly table's upkeep
(`weekly.py`), the walk's layout of a played game (`walks.py`), the strength fits
(`run.strength_fits`, or its two halves `run.piloted` and `run.pilot_fits` where a league
reads its pilots between them, as MLB does for its loads), the play shares (`roster.play_shares`) and the search of a setting
over several fits (`rates.best_setting`, `rates.best_half_lives`), and for a league whose
store holds a box per player its roles and its rates beside the league's (`roles.py`) and what
a run before each game could read (`past.py`).

`training/simulation_lines.py` fits corrections to the simulated scores of the leagues its
`PRIOR` names, the NFL and the NBA. It was never tried on hockey, baseball or the WNBA, so
the NHL's, MLB's and the WNBA's scores serve as the engine and the book's line leave them.

## 11. The basketball engine (`basketball/`): the NBA and the WNBA

| Module | Holds |
|---|---|
| `pbp.py` | A game's `PlayByPlayV3` payload as events and stints (`parse`), their sum by player and period (`box`), and that sum checked against the gamelog (`reconcile`) |
| `usage.py` | The play-by-play store (below): `update`, `read_store`, `read_box`, and `lacking`, the games it still asks for |
| `history.py` | The store's box as games (`History`), the league rates a player's or a team's own are measured against, and the rosters (`past_roster`, `listed_roster`) |
| `fit.py` | The league tables, counted off the stored events and stints |
| `priors.py` | The half-lives and priors under which each game was best foretold by the ones before it, and how a night's court time moves around a player's usual share |
| `league.py` | `load`, `update`, `due`, `refit` and its refusals, the weekly table's fits (`fit_tables`), the closing lines and the play shares by report lead |
| `tables.py` | The fitted tables in the form the engine draws from |
| `inputs.py` | `BasketballInputs` and `build_inputs`: a game's rosters, court time and rates |
| `pregame.py` | What a simulated game draws before the tip |
| `engine.py`, `plays.py` | `simulate`: a game's pregame draws, then its games played out; the box score, a league's rules and the compiled play loop |
| `live.py` | What `simulation.LEAGUES` holds of each league (§10): `live.LEAGUES`, one namespace a league |
| `walk.py` | The walk-forward validation (§8), `played` and the team rates the health check holds the engine to; `walk.WALKS`, one namespace a league |

One engine serves the NBA and the WNBA. A league is a code: whatever is handed a `Stats`, a
`History` or a `Game` reads the league off it, and each thing that differs between the two is
a mapping keyed by that code.

| What differs | Where | NBA | WNBA |
|---|---|---|---|
| Rules, which ride in a game's inputs | `plays.RULES` | four periods of 720 s, overtimes of 300 s, out on the sixth foul | four of 600 s, overtimes of 300 s, the sixth foul |
| Tiers of court time | `Rules.tier_seconds` | 5, 12, 20, 28 and 34 minutes | the same parts of a 40-minute game: 4:10, 10, 16:40, 23:20 and 28:20 |
| The feed's host | `pair_links._FETCHES` | stats.nba.com | stats.wnba.com, the same `PlayByPlayV3` |
| Other feeds' team codes | `pbp.TEAM_CODES` | `stats.nba.TEAM_ABBR_FIXUPS` | `stats.wnba.TEAM_ABBR_FIXUPS` |
| Schedule ids counted | `live._COUNTED` | regular season, playoffs, play-in, Cup final | regular season, playoffs, Commissioner's Cup final |
| Team-total band | `league.TEAM_TOTAL_BAND` | 85 to 137 | 58 to 112 |
| The refit's own-miss bound | `league.MAX_OWN_MISS` | 8 points | 6 |
| Years a fit reads | `league.FIT_YEARS` | 2 | 4 |
| Lined games piloted | `league.BOOK_FIT_GAMES` | the latest 400 | the latest 800 |
| Archived game lines read | `league.LINED_SINCE` | all | from 2023 |
| Play shares of the listed | `league.BORROWED_SHARES` | its own captures | the NBA's table's, until its own captures reach 100 games a lead |
| Store, table, gamelog | `data/leagues/<code>/` | `nba/` | `wnba/` |

Everything else is one code path, and every fitted number but the borrowed play shares is
each league's own: the WNBA's table is fitted off the WNBA's store. The rules were checked
against the WNBA's stored play-by-play, and its windows chosen on back-dated cuts of its
store (§8.9).

**The weekly table** (`sim_tables.json`). Every entry is fitted off the store:

- the league tables (`fit.py`): how long a play takes by how it began (`plays.BEGAN`: after
  a make, a miss, a steal, a dead-ball turnover or free throws, off an offensive rebound, at
  a period's start), and how much more or less often a two or a three falls from each start
  than at large; the log odds a shot loses per point its team leads by (`fit.lead_pull`,
  below); how often a made two or three is fouled, a trip is for three throws and a play
  brings a technical free throw; how much more a three is assisted, and a two blocked, than shots at large; the
  share of unstolen turnovers that are charges, and of plays that carry a foul and no free
  throw; the offense's part of a missed free throw's rebound beside a missed shot's; the
  rebounds no player is credited, by end; the late table, how a game's last seconds are
  played by what the offense leads by (below); and the bench table, how the last period's court
  time leans to each tier of player as the margin grows (bands at 10, 15, 20 and 25 points);
- the league's rate of everything a player does by role, a position at a tier of court time
  (each cell pulled toward its position's rate by `ROLE_PRIOR` tries), the league's rate of
  what a team's defense allows, and a player's mean seconds of a game. A night counts at
  the tier of its player's other games of the season, not its own: a night's court time
  follows how it went (a cold shooter sits early), and a rate by it reads every short
  night's player a poor shooter;
- the half-lives of a player's skill, a team's tendencies, a player's usage and his court
  time, the prior behind each multiplier and behind a player's usual court time, and the
  games a new season and a new team each age a player's usage and court time by: each the
  one under which the league's `FIT_YEARS` of games were best foretold by the games before them. Usage
  and court time keep separate half-lives on one clock, and every clock is tried with every
  half-life: a role's minutes turn over in days and its share of the plays over weeks, and
  on one half-life for both a long-run high-usage player's share came out 4 % under what
  he then took;
- by tier of court time, how widely a night's share spreads around the usual one, how far
  a short-handed team's lift carries it, and how much further it carries a player whose
  position one of the team's top five by usual court time, now sitting, plays
  (`priors.court_time`, `priors.covering`);
- the home edge and the weight on the book's team totals, off pilots of the league's latest
  `BOOK_FIT_GAMES` lined games (§4);
- the spreads a simulated game draws by before the tip. Usage's is read off the same
  pilots, drawn at `pregame.USAGE_START` (0.18): the spread at which each player's
  simulated points, over the games he played, spread around their mean as his played
  points did, read back through the slopes of his points on every lean his team drew
  (`anchor.fit_lean`, which the NFL's pass lean shares: 0.21). Read off the box instead,
  how far a night's share of the plays spreads beyond a count's own noise, it ran 0.10:
  plays spread as played ones do at that, but points miss by more, and walked at it the
  posted points, PRA and PR lines priced worse. Pace's and form's are read over the
  years fitted on. Pace's is how far a game's plays spread around what its
  two teams' paces foretold, less the count's own noise, which is read off how far a game's
  two halves differ: they share the game's pace and nothing else (`priors.pace_spread`:
  0.023). Form's is the spread at which pilots of the lined games spread each team's score
  around the book's total as the played games did, the pilots' own spread split into the
  part form brings and the rest (`anchor.fit_form`: 0.053); it is kept between half and
  twice the spread the pilots are drawn at, and the lead's pull is counted again at it;
- the share of listed players who went on to play, fitted on ESPN's captured reports as a
  run 0, 3 and 8 hours before a tip read them: by status (Day-To-Day), by how many of the
  team's games it is since a player's last and the tier of his part in it, and the same
  where a named teammate ahead of him sat. An unnamed player who missed the last game
  after 28 minutes or more in his own played 25 times of 25 over eleven days of this
  season, and one after under five minutes one time in six. A run reads the shares of the lead
  nearest its own.

A refit writes no table, raising `RefitRefused`, where the store holds under 90 % of the
gamelog's games of the years fitted on, a report lead has captures for fewer than 100
stored games, its games end before the held table's, or `own_miss` is more than the league's
bound either way. The WNBA's injury captures began on 2026-11-13, after its season: until
they reach 100 of its games a lead, its refit reads the play shares of the NBA's table on the
same box (`BORROWED_SHARES`) and logs a warning, and is refused where that table is missing. `update` fetches nothing: the nightly fetch the store shares with
`stats/pair_links` fills it (below).

**A game's inputs.** Each listed player, and one `other` slot a team for a minute of
everyone else. A player's usual court time is his decayed mean seconds of a regulation
game, pulled toward the league's; his tier is its band (under 5 minutes, then from 5, 12,
20, 28 and 34). His rates are the league's for his role, his position at the tier of the
court time his own summed games show, times his own multiple, pulled toward 1 in proportion
to how little was seen. A rate goes with court time as much as with position: a player
under twelve minutes a game ends 0.80 of the plays a league-average one would and assists
0.70 as often, a 34-minute one 1.33 and 1.55. The rates: the share of his team's plays he ends while
on the court, and of those the turnovers and the trips to the line; his threes among his
shots, his odds of making each kind, how often his made twos are fouled and his free
throws; and, of what happens while he is on the court, the share of teammates' makes he
assists, of rebounds at each end he takes, of the other team's turnovers he steals and
misses he blocks, of his team's technical free throws he takes, and his weight among the
five when one of them fouls. Usage and court time decay, each at its own half-life, on a clock a new
season and a new team age; skill decays by games alone. A team brings its pace and what its defense allows:
turnovers forced, trips, threes among shots, and makes of each kind.

**A simulated game.** Before the tip each simulated game draws who is active
(`roster.active`), each player's share of the game on the court, how the night's plays lean
among the players, the game's pace and each team's form. A share is drawn in log odds
around the level that leaves a player's nights averaging his usual share, by his tier's
spread; a team whose shares then come short of five on the court, as one missing a starter's
do, is lifted until they do not, each player by his tier's stretch, so a sitting starter's
minutes go mostly to the bench, and first to the reserves of his position, who are moved up
by their tier's cover before the lift (about a minute for a reserve of 9 to 17 minutes). A
team's form is a normal draw around its strength, on the
log odds of every shot it takes, and it is all of the game that the strength reaches: the
draw's distance from the strength, in spreads, is the game's `tilt` (§4). The spreads of
form, pace and usage are the weekly table's (above).

The opening tip winner starts the first and fourth quarters. Its opponent starts the second
and third, and each overtime has a fresh tip. Every 150 seconds of play,
and whenever a player fouls out, each team sends out the five its shares are owed most; in
the last period a game out of reach eases the shares toward the bench by the bench table.
A play's seconds are drawn by how it began: about 16 after a make, 12 after a miss, 7 after
a steal or off an offensive rebound. One of the five ends the play, by his play weight
(`pregame.play_weights`): a usage is the share of plays a player ended beside whoever shared
the court with him, so dealt by the usages themselves a star beside four usual teammates
would end fewer plays than his share and five reserves each more; a weight is his usage's
odds times the mean weight of the four he meets, a team's solved together. The play is a
turnover, a trip to the line, or a shot, a three or a two, made at his odds times the team's
form, what the defense allows, the scale of how the play began (a shot off a steal falls
more often, one after a made basket less) and the lead's pull. A made shot may draw a foul
and one free throw, at the league's rate for its value times the shooter's own odds of
being fouled. A play may open with a technical free throw, taken by one of the offense's
five by his share of them, and goes on. One helper a play: a teammate's assist on a make, a
defender's block of a miss or his steal of a turnover, each by the rates of those on the
court. A miss, or a missed last free throw, is rebounded by one of the ten or by nobody.
A play the period's end would cut short is
made as often as its seconds fit what is left. Fouls are counted, and a player leaves the
game on his sixth. A game tied after four periods plays overtimes until it is not.

The loop is compiled (`plays.play_games`, numba). Each simulated game is played from its
tip to its end on a generator of its own, seeded off the game's seed, and the games run
side by side on the machine's cores: one seed gives the same games on any number of them.
numba keeps the compiled loop on disk beside `plays.py` and reads it for as long as that
file is unchanged, which is why the loop sits in the file with every constant it reads; the
first run after a change compiles it again, about 15 s once.

**The lead's pull.** A real second half answers the first: over three seasons a team a
point ahead of the book's spread at the half gave 0.20 of it back, where a team's form,
held all game, says it would add to it. So every shot's log odds fall by `lead_pull` times
the points its team leads by, and rise as much for the team behind. The pull is solved, not
searched: `fit.lead_pull` reads the slope of the lined games' second-half margin on the
first's (each less half the book's spread), takes off what form's carry would add, and turns
the rate a half wears a lead away at into log odds a play. Without it simulated margins
spread 17.8 points against the real 14.0, and blowouts ran a third too common.

**The last seconds.** A play that begins inside the last 24 seconds of the fourth period, or
of an overtime, is played by its row of the late table (`fit.late_table`): the offense's lead
in ten bands (down seven or more, four to six, three, two, one, level, up one to three, four
to six, seven or more), each read beside all plays as a scale on the play's seconds and on
the odds of a trip to the line, of a three among shots and of a make by value. Two fit years
read a team ahead by one to six sent to the line at about forty times the usual odds on a
play of five seconds, a team down three shooting threes at six times them and fouled at
four, and a level game's last shot falling at under half its usual odds. A band's seconds
are those of the plays that began in the window's earlier half, which the buzzer cut short
the least; a band's counts are pulled toward all plays' by `LATE_PRIOR` plays. With it
3.6 % of simulated games of November 2026 ended regulation level, against 2.7 % without and
4.6 % played, and margins of one to three fell from 5.3 % each to 3.8 %, 4.3 % and 5.0 %
(played 3.7 %, 4.5 %, 4.5 %).

**The play-by-play store.** Files live under `data/leagues/<code>/` with the gamelog’s team codes.

- `pbp_events.parquet`: one row an action (shot, heave, free throw, rebound, turnover, foul,
  steal, block, substitution, jump ball, violation, timeout, a period's start and end) with
  its period and clock, its team and player, a second player (a made shot's passer, the
  player a substitution brings on) and the score after it.
- `pbp_stints.parquet`: one row a spell a player spent on court.
- `pbp_box.parquet`: both summed by player and period under the gamelog's stat names, with
  his seconds on court, `trips` (the free throws that open a trip of two or three), `fouled
  twos` (his made twos he was fouled on) and `technical throws`. A scoring run reads this
  file alone.
- `pbp_refused.parquet`: one row each time a game was refused, with the reason.
- `pbp_refused_scores.parquet` retains the NBA scoreboard at each period end when
  player reconciliation fails. A retry replaces that period’s scores. Verify the final
  against the official team log before using these rows for replay. The simulation
  continues to exclude the refused player events.

A game is stored only when every name the feed gives in text alone (a passer, a player
brought on) fits one player and no stat of any of its gamelog rows misses the events' sum by
more than one. A name that fits nobody among the game's players is looked for twice more:
under the feed's spelling with an initial ("A. Smith"), which names a teammate the gamelog
lacks beside her namesake, and under the first part of a hyphenated last name, since the feed
now spells a renamed player's old games "Laney-Hamilton" where their text still says "Laney". A refused game is logged and asked for again on later runs, `MAX_TRIES` (3)
times in all, because the league corrects a box score for days after its game; deleting
`pbp_refused.parquet` makes the store ask for every one again. Of the gamelog's 3,073 games
from April 2024 to December 2026 the dev box's store holds 3,028 (98.5 %); most of the
other 45 give a name that fits no single player. On the 1,507 of them from October 2025 to
mid-November 2026 that were checked against the league's own rotation data, 99.76 % of
player-games match the gamelog on every stat and the rest miss by one, and a player's
seconds on court are within a second of the rotation data for 99.5 %.

Of the WNBA gamelog's 1,615 games of 2021 to 2026 the dev box's store holds 1,560 (96.6 %;
by season 200 of 209, 230 of 239, 242 of 260, 251 of 262, 305 of 311 and 332 of 334). Of the
other 55, 49 name a substitute who never acts in her period, so the feed gives her no id, and
whom the gamelog lacks; 6 miss the gamelog's box, two of them games the gamelog holds as they
stood mid-game. That gamelog has holes the store works around: 110 games of 2021 to 2024
carry one team's rows only (Phoenix's are missing every time), and some players have no row
for a team they played for. The store keeps such a game whole off the feed where the listed
team reconciles (98 of the 110), and `load_history` gives the missing team its row of the
game from the other's. The gamelog also lacked the 20 games of 8 to 14 May 2026, because `StatsWNBA`
started that season on 15 May, a week late. Both boxes' gamelogs were refetched on 2026-12-19
to 1,635 games: those 20, 44 player rows that 25 other games of 2026 lacked, and the whole of
the 2026 game held mid-game. The nightly fetch stores what the store then lacks of them.

**Filling it.** `stats/pair_links.update` fetches each finished game since its `FIRST_DATE`
that either its own store or this one lacks, once, and hands the payload to both; a WNBA
game is fetched off stats.wnba.com for this store alone. This
store's side runs behind `failures.guarded` (§5): a failure in it costs the links nothing
and is recorded in `sim_failures.parquet`, which the health check reads. The past comes from `sportstradamus admin backfill-play-by-play`: every game
of the gamelog the store still asks for, newest first, through the same fetch (0.75 s a
game), or with `--from-files DIR` from saved payloads (`<GAME_ID>.json.gz`) and no request;
`--limit N` reads the newest N. It writes every 100 games, and nothing but this store. The
weekly pull includes this store ([Operations](OPERATIONS.md)).

## 12. The NHL engine (`hockey/`)

| Module | Holds |
|---|---|
| `pbp.py` | A game's api-web play-by-play as events, its final score and each side's power-play seconds (`parse`), their sum by player and period (`box`), and that sum checked against the gamelog (`reconcile`) |
| `usage.py` | The play-by-play store: `update` and `read` |
| `history.py` | The store's box as games (`History`), the league rates a player's, a team's or a goalie's own are measured against, and the rosters (`past_roster`, `listed_roster`, `listed_goalies`) |
| `levels.py` | How far the league's shot, finish, block, hit and penalty rates stand from their mean on a day |
| `fit.py` | The league tables, counted off the stored events |
| `priors.py` | The half-lives and priors under which each game was best foretold by the ones before it |
| `pilots.py` | What is read off pilots of the lined games: the spreads of a night's leans, and how far saved shots follow a team's strength |
| `league.py` | `load`, `update`, `due`, `refit` and its refusals, `fit_tables`, the goalies a lineup capture names and how often they start |
| `tables.py`, `inputs.py`, `pregame.py`, `engine.py`, `plays.py`, `live.py`, `walk.py` | As the NBA's (§11) |

**A simulated game** runs in continuous time. At any moment each side plays a situation (five
on five, a man up or down, four on four, three on three, its goalie pulled or the other's), and
its goals, saved shots, blocked shots, hits, penalties and faceoffs each come at a steady rate,
so the time to the next event of any is one exponential draw. A rate is the league's for the
situation, scaled by the five-minute stretch of regulation and by the side's lead, then by the
two rosters. Whoever is on the ice shares the events out: an even-strength shot goes to a
skater by his ice time and his shots a minute, a power play's by his share of his team's; a
goal also by his finishing, against the goalie in net; up to two assists by his mates' rates of
assisting; a block to one of the other side.

Penalties run on the clock: a goal against ends a minor and half a double one, a major is
served whole, and matched ones leave four on four. A trailing side pulls its goalie in the last
ten minutes at the rate sides down by as much did. A goalie is changed after a goal as often as
one that had let in as many by then was. A level regular-season game goes to five minutes of
three on three, then to a shootout, which adds a goal to the final score and to nobody's box; a
playoff one is played on until somebody scores.

**Strength** speeds a side's goals by itself (a load of 1) and its saved shots by `save_load`,
and reaches the game no other way, so the weight of §4 is exact. There is no draw of form:
NHL team goals spread no wider than a Poisson count (variance over mean 0.96).

**Before the first faceoff** each simulated game draws who is active, who starts in net, each
skater's ice time around his usual (forwards and defense each summing to their part of the
five), and a lean on each skater's shots, blocks and hits and on each side's saved shots. A
side short of twelve forwards and six defensemen dresses newcomers (its `other` slots).

**The league's level moves.** Over four seasons the shots a side took fell by an eighth and the
share of them that scored rose by as much. So every count is set against what the league gave
on its day: a fitted half-life in league games for each kind gives its level by day
(`levels.py`), a playoff game's scale is folded in, a player's and a team's tries count at
their day's level, and the level of the game simulated is put back in `build_inputs`.

**The goalie.** The lineup capture names each side's expected starter. He starts at the share
goalies so named did, by how long before the game the run is (0.94 at the start, 0.89 three
hours before and 0.73 at eight). The rest of the chance, all of it where nobody is named, goes
to the team's other goalies by their starts of its last 20 games, none of it to one the injury
report lists. A side nobody has been in net for in those games, as a new team's, plays its
`other goalie` slot the whole game.

**The weekly table** (`data/leagues/nhl/sim_tables.json`) reads two years of games: the league
tables, the levels' half-lives, the half-life and prior of each rate of a skater, a team and a
goalie, the spread of a night's ice by tier, the play and start shares by report lead, and, off
pilots of the latest 2,600 lined games, the home edge, the book weight, `save_load` and the
spreads of the four leans. A skater's role is read off his ice time alone, whatever half-life a
rate is tried at: read at each rate's own, the errors compared were not of one thing, and
finishing chose three games where it wants a hundred or more. The refusals are the NBA's, with
`own_miss` bound at 0.6 of a goal.

**The store** takes a game whose box is within three of the gamelog's everywhere. The gamelog is
MoneyPuck's, which leaves out a shot or two the league counts in three games of ten; the feed
matched the league's own shot totals in 440 of 450 games. Each play carries the strength it was
found at, so the gap in which a penalty ran out is given half to each strength. The gamelog's
power-play points are those scored five on four, and the box counts the same.

## 13. The MLB engine (`baseball/`)

| Module | Holds |
|---|---|
| `pbp.py` | A game's stats API `playByPlay` as plays with the bases before and after each (`parse`), their sum by player, inning and the two hands (`box`), and that sum checked against the gamelog (`reconcile`) |
| `usage.py` | The play-by-play store: `update` and `read` |
| `history.py` | The store's box as games (`History`: batters, pitchers, bullpens, teams, batting orders, parks), what the league gave the same plate appearances, and the league rates a player's own are measured against |
| `fit.py` | The league tables, counted off the stored plays: where everybody goes on each way a plate appearance ends, its pitches, the running plays between pitches, a starter's exit and a lineup starter's replacement |
| `priors.py` | The half-lives and priors under which each game was best foretold by the ones before it, and each park's multiples |
| `pilots.py` | What is read off pilots of the lined games: each kind's load |
| `lineups.py` | The batting orders a side may send out and who starts on its mound: the game's own (`past_cards`), a lineup capture's (`cards_at`), or its orders of late (`projected`) |
| `league.py` | `load`, `update`, `due`, `refit` and its refusals, `fit_tables`, the margin's fit (`fit_margin`) |
| `tables.py`, `inputs.py`, `engine.py`, `plays.py`, `live.py`, `walk.py` | As the NBA's (§11) |

**A simulated game** is played a plate appearance at a time. One ends seven ways: a strikeout,
a walk (a hit batter and an intentional walk with it), a single, a double, a triple, a home run
or an out in play. The first six race, each at its own rate, against the out in play; the first
to come is how the plate appearance ends. Where the batter and each runner go on it is drawn
from what the store saw happen from the same bases and outs, the commonest two dozen ways of
each cell, so a double play, a sacrifice fly, an error and a runner thrown out at the plate
come as often as they do. Between plate appearances a runner with the next base open may try
to steal it, and a pitch may get away (a wild pitch, a passed ball, a balk, a pickoff), each as
the store saw from those bases and outs.

**A batter's chances** against a pitcher come of four things by the odds-ratio rule for more
than two outcomes: the league's rate of each kind between the side he stands on and the arm
he faces, the park's multiple of it, his own multiple and the pitcher's. Each multiple is his
count beside what the league gave the same plate appearances (same hands, same parks), pulled
toward 1 by a fitted prior over a fitted half-life. A starter is read off his starts alone,
beside the league's starters, and a bullpen beside the league's bullpens; the level of each
kind beside every pitcher then multiplies in. Starters walk 8 % fewer than the league's
pitchers and are homered off 6 % more, bullpens walk 11 % more and are homered off 8 % less,
so a pitcher pulled toward every pitcher's rates is pulled the wrong way. A starter's rates
also move with his time through the order, read slot by slot so the top of an order is not
mistaken for tiring. The bullpen is one pitcher a team: its relievers' rates taken together,
and the share of batters it throws left-handed to.

**The starter** leaves before a batter by a table of how far his pitches stand from his own
usual count, the runs off him so far and whether an inning is about to open. His usual count
is his starts' of late, pulled toward a first start's, and in the postseason the share of it
postseason starters threw (`postseason_leash`: 0.85 to 0.87 in each of three seasons, read off
every postseason start the store holds). Only a starter's pitching is kept in the
box: his earned runs are the fitted share of the runs charged to him, his win wants five
innings and the lead when he left held to the end, and a quality start six innings with three
earned runs or fewer.

**The order.** Each simulated game draws each side's batting order from those it may send out.
A posted lineup is one order. Before one posts, they are the side's last 30 orders against the
arm it faces, the newest weighing most by a fitted half-life, with the bench in for a batter
who has left the team or whom the injury report rules out. A lineup's starter is replaced
before his turn at the rate starters were by inning and margin, and the side's bench bats from
then on (its `other` row, at a substitute's rates). A starting pitcher no capture names is a
pitcher nobody has seen. A batter is priced on the simulated games he starts, so one in under
5 % of the drawn orders has no price until his side posts its lineup: off a few dozen games a
price moved by up to 0.33 from one seed to the next, where a regular's moves by 0.006.

**Strength** speeds each of the six kinds by its own load, the log rate a unit of strength
adds, and reaches the game no other way. The time a plate appearance took is drawn with it, so
a simulated game's weight at another strength follows exactly from its counts of each kind and
the time each rate was exposed (§4). The loads are read off pilots: the elasticity of each
kind's played count on how far the book's line stood from the engine's own.

**The line.** The engine meets the book's total and its no-vig moneyline as the NHL's does,
through the margin of §4: `margin_spread` and `margin_home`, both fitted weekly.

**Extra innings** open with a runner on second in the regular season and without one in the
postseason. The first inning and the first five innings are kept beside the full game.

**The weekly table** (`data/leagues/mlb/sim_tables.json`) reads two years of games: the league
tables; each park's multiples; the half-life and prior of each rate of a batter, a pitcher, a
bullpen and a team; the half-lives of a starter's pitches and of a side's orders; and, off
pilots of the latest 4,860 lined games (two regular seasons), the loads, the home edge (from
an even game's own gap, §4) and the book weight; off every lined game of the two years, the
margin's two numbers; and the postseason's leash. A
starter's pitches and a side's orders are tried at half-lives from one game to 25, the rest
from three to 800. The refusals are the NBA's, with `own_miss` bound at 0.9 of a run.

**The store** takes a game whose plays follow one from the next (the bases and outs each play
leaves are those the feed states before the next) and whose box is within one of the gamelog's
on the counts no scorer's later ruling moves. The feed is the stats API's `playByPlay`:
Savant's game feed misstates the bases. The gamelog holds no reliever, so the history is built
from the store's own box.
