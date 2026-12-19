# Lane brief — game simulation: the NBA, NHL, MLB and WNBA engines, and their panels

> Status: OPEN (opened 2026-12-04). Built: the simulation's shared core and its NFL, NBA,
> NHL, WNBA and MLB engines, wired into the EV stamp, `reflect` and `meditate`, each validated on
> its seasons ([simulation.md](../simulation.md) §8.2, §8.7, §8.8, §8.9, §8.10). The NFL has served on `devel` since
> 2026-12-04 with Stage 2's player half: the board's Projection and the detail dialog's Model
> tab pool the simulated values ([three-pillars.md](three-pillars.md) §4.1), and Lab
> Diagnostics grades the pillars (§4.2). Stage 2's game half is built too: the Games page and
> a line's detail dialog read a game's simulated lines.
> Next: Stage 7, the close.

## 1. Mission

Pillar 3 of [three-pillars.md](three-pillars.md) in every league. Each league gets an
event-level Monte Carlo engine that plays a game 10,000 times and keeps every simulated
game's box score, each player's stats and both teams' scores, for the full game and its
first segment: the first half in the NBA and WNBA, the first period in the NHL, the first
inning in MLB. An offer's `Sim Prob` is read off those games at its own line, and the EV fit
weighs it by what its settled picks earned. The dashboard shows a game's simulated lines and
a player's simulated distribution. Code is shared between leagues wherever it can be, and
what a later league teaches goes back into the earlier ones.

## 2. Read first (in order)

1. [simulation.md](../simulation.md), all of it: the shared core (§1, §2), a game's inputs
   (§3), how a game meets the book's line (§4), when a game is simulated (§5), the recurring
   jobs (§6), the `simulate` commands (§7), what a league must show before it serves and the
   leagues' reads (§8), the NFL engine as the worked example (§9), what a league's module gives
   (§10), the NBA engine (§11), the NHL engine (§12) and the MLB engine (§13). Nothing there is restated here.
2. `src/sportstradamus/simulation/__init__.py` (the contract, in its docstring), `run.py`,
   `anchor.py`, and `football/live.py`, the interface `simulation.LEAGUES` asks of a league.
3. [three-pillars.md](three-pillars.md) §3, §4 and §7: the pillars, the blend, how a pillar
   is accepted.
4. AGENTS.md "Judging model changes", and [profit-engine.md](profit-engine.md) §5.1 for the
   EV fit.
5. The plan the owner approved, for its reasoning:
   `~/.claude/plans/i-have-an-idea-curried-rabin-of-d785e14e-0025-4ef9-9025-2b6a8c6089cc.md`.
   What still binds is carried in §3 and §5 below.
6. The lane folders (each one's README): `~/backups/sportstradamus/2026-12-04-game-simulation/`,
   the dev scripts behind the NFL's numbers in simulation.md §8 and its walk of record, and
   `~/backups/sportstradamus/2026-12-10-sim-nba/`, the same for the NBA, with the scripts made
   to take a league (`combine.py`, `head2head.py`, `fill_run.py`, `wsim.py`,
   `reanchor_check.py`, `lg_timing.py`, `lg_quiet_run.py`) and the mutation runner
   (`mutate_run.py`). `~/backups/sportstradamus/2026-12-17-sim-nhl/` holds the NHL's, with
   `backport.sh` (both earlier leagues walked at the base and on the branch) and `fill_nhl.py`
   (a copy of history priced as each run could have priced it, which the repo no longer does).

## 3. Locked decisions (owner)

1. **Event-level engines**: every NBA and WNBA possession, every MLB plate appearance, and
   each NHL period's shots and goals (every NFL play).
2. **Inputs**: "Game lines should be included. Player prop lines should not. We do have
   access to the injury reports and weather." A book's game line sets a game's level
   (simulation.md §4); a player prop line is never an input.
3. **Outputs**: player stats and game scores, each with its first-segment projection ("First
   period or inning for NHL and MLB").
4. **Validation**: at least two years of historical outcomes a league, "primarily interested
   in accuracy on the game lines and stats for the stars of the game".
5. **Sharing**: "Share code between leagues whenever possible. Use potential improvements you
   learn in later league builds to improve the first ones you made."
6. **Order**: NFL, then NBA, then NHL (all built), and finally MLB and WNBA (the WNBA built).
7. **Extras**: the dashboard panels (stage 2). Pricing and settling team, matchup and game-line
   offers stays on [three-pillars.md](three-pillars.md) §6.2 and §6.6.
8. **Period store**: results by period, from the play-by-play requests already made, with a
   one-time backfill, so first-segment output can be validated.
9. **Simulation count**: "I don't want to compromise quality with a lower number of
   simulations, but I also want to make sure the simulations are able to track the latest
   news and game lines." Every game is simulated 10,000 times; speed comes from not repeating
   work (simulation.md §5).
10. **Pace**: the owner sets it. The NFL ended in a performance report and a pause ("pause the
    plan after the NFL sim is done and give me a report on its performance. Don't continue
    with the other leagues until prompted"). End each league with its report in the form of
    simulation.md §8.2, and pause where the kickoff says to.

The owner's standing rules hold as AGENTS.md and the saved feedback state them; four bite
here. No level or slope is fitted on a probability, to pass a check or otherwise. A recurring
fit runs in `reflect` (nightly) or `meditate` (weekly), is timed, and a `meditate` output prod
reads goes into `scripts/sync_to_prod.sh`. Every posted side keeps an honest EV, so a league
the simulation cannot price reads NaN, never a blank board. `devel` is the lab: a market that
misses is fixed or put to the owner with its numbers, never switched off silently.

## 4. Where the build stands

- The shared core, the engines and the CLI: simulation.md §1, §7, §9 and §11 to §13.
  What two leagues need alike lives in the core: a walk's frames (`walks.py`), the
  weekly table's keeping and refusals (`weekly.py`), the share of listed players who play
  (`roster.play_shares`), the strength fits (`run.strength_fits`), the clock a new season
  ages a rate by (`rates.game_clock`), the search of a fit's settings
  (`rates.best_setting`), a play-by-play store's files (`play_store.py`), a player's role and
  the league's rates by it (`roles.py`), and what a run before a past game could read
  (`past.py`).
- Wiring: `blend/ev_stamp.stamp_records` calls `simulation.stamp`; `nightly.py` runs
  `simulation.update`, `monitor.replay_finished`, `refit_due`, `prewarm` and,
  last, `health.check`; `training/cli.py` refits every league in `simulation.LEAGUES` once all
  have trained; `sync_from_prod.sh` leaves `data/runtime/sim_draws/` on prod.
- Each box fits its own weekly table, and the nightly health check watches it
  (simulation.md §6, §6.1).
- A league's first deploy is its push: that night's `reflect` stores its games, finds no table
  and fits one ([OPERATIONS.md](../OPERATIONS.md), the recurring fits). Until then a box logs a
  warning on each platform's stamp and prices no `Sim Prob` for the league.
- The prod-board rehearsal of the NFL push: prod's last board run through the base code and
  through the branch, with and without the NFL's table, in the lane folder's
  `rehearse_sim_board.py`.

## 5. The stages ahead

Each league stage ends with its simulation.md §8 read, its timing table and a back-port
pass: every shared-core change made in the stage is walked again on the earlier leagues
(`combine.py <new walk> <old walk>` compares posted Brier row for row) and kept where their
numbers improve or hold. Each league adds its read to simulation.md §8 in the NFL's form.

### Stage 2: dashboard panels

Built. Read [DESIGN.md](../../DESIGN.md) before changing a panel.

- The player half: `prophecize` writes the simulated values of the board's player-markets to
  `data/runtime/current_sim_legs.parquet`, and the detail dialog's Model tab pools them into
  the fit's distribution beside the model's and the books'
  ([three-pillars.md](three-pillars.md) §4.1). It supersedes the Simulation tab and the `sim`
  payload in `current_offer_details.parquet` this stage first planned.
- The game half's file: `prophecize` writes `simulation.games`, the run's simulated games, to
  `data/runtime/current_sim_games.parquet` (`persist.write_current_sim_games`): one row a
  game, as `simulation/snapshot.py` lays it out.
- Games page (`dashboard/components/game_lines.py`): a game with a row shows its simulated
  lines, full game and first segment: mean scores beside the books' team totals, the home
  team's win chance, the tie chance where one can happen, the even total and the home team's
  spread at the mean margin. They stand above the app's own line cards once those are priced.
  A game with neither keeps the "Game lines — coming" scar, so each league flips the night
  its engine serves.
- Deep dive (`dashboard/components/deep_dive_model.render_line_simulation`): a line whose
  game has a row draws its distribution over the simulated scores with the app's line marked:
  a game total, a team total, a spread as the margin of the team the bet backs, and the
  NFL's first-half forms of each. The labels it knows are Underdog's (`_FULL_GAME_LINES`,
  `_FIRST_SEGMENT_LINES`), and a league's first segment goes by its own slugs: add them with
  its engine. A moneyline, a quarter or a team's yards keeps the "Game simulation — coming"
  scar, as does a line whose game has no row.
- The dashboard reads parquet only, and none of its modules imports `simulation`
  (`tests/golden/test_dashboard_no_archive_lock.py`). Its process still loads the package
  once: Lab Training imports `training.graduation`, and the `training` package imports
  `meditate`, which refits the simulation.

### Stage 3: NBA

Built: the engine, its weekly table and its play-by-play store are simulation.md §11; its
read, timing and limits are §8.7. One engine serves the NBA and the WNBA: a league's rules
and tables are its only difference.

- **What its push starts on a box.** The nightly `pair links` fetch fills the play-by-play
  store, about 400 games a night ([OPERATIONS.md](../OPERATIONS.md)); `sportstradamus admin
  backfill-play-by-play` fills it in one run. `refit` writes no table until the store holds
  90 % of the gamelog's last two years, so the NBA prices no `Sim Prob` until then, and the
  Games page keeps its scar.
- **Open, each with its numbers in simulation.md §8.7**: the stars' court time and share of
  the plays read low on the posted lines; rates dealt among the five on the court compress
  toward the middle; the bench's minutes on the listed roster; the overtime share; the
  league's level by season on the engine's own rating.
- **Not built**: who starts tonight. The lineup capture's starting five is read for nobody's
  court time, and the store's stints could say who started a past game. Nor a place on the
  roster for a player back from a long absence or newly traded (simulation.md §8.7,
  **Limits**): the NFL leaves the same players unpriced.

### Stage 4: NHL

Built: the engine, its weekly table and its play-by-play store are simulation.md §12; its
read, timing and limits are §8.8.

- **What its push starts on a box.** The nightly `pair links` fetch fills the store only since
  its `FIRST_DATE`; `sportstradamus admin backfill-play-by-play --league NHL` fills the rest.
  `refit` writes no table until the store holds 90 % of the gamelog's last two years.
- **Open, each with its numbers in §8.8**: posted players' shots read 2.6 % high; one-goal
  games are over-produced; the archive's NHL totals move too far on juice; the book's weight
  fits between 0.39 and 0.51 from one cut of the table to another, off 2,600 pilots.
- **Live since 2026-12-18**: prod's first table took 387 s in that night's `reflect`, on 800
  pilots, and the next morning's run priced all 1,207 NHL offers. The table on 2,600
  pilots took 974 s the night after.
- **Not built**: a book weight of its own for the margin and for the total (the diagnostics put
  the margin's near 0.77 and the total's between 0.2 and 0.55).

### Stage 5: MLB

Built: the engine, its weekly table and its play-by-play store are simulation.md §13; its
read, timing and limits are §8.10. Its season runs late March to October, so nothing is priced
before spring 2027.

- **What its push starts on a box.** The nightly `pair links` fetch stores each new final game
  off the stats API's `playByPlay`. `refit` fits on two years of games, so it is refused,
  naming the command, until `sportstradamus admin backfill-play-by-play --league MLB` has
  filled the store: 7,416 games, two hours of requests a second apart, or minutes from a copy of the
  saved payloads with `--from-files` ([OPERATIONS.md](../OPERATIONS.md)).
- **Closing lines on prod**: its archive's backfilled game lines were moved onto their game
  dates on 2026-12-18 (`docs/archive/game_line_cutoff_design.md` §4, as dev's were in
  October), MLB's 163,604 rows of 2025-03 to 2026-07 among them. Count a box's lined games
  before trusting its first table (simulation.md §8.8, **The pilot window**).
- **On prod since 2026-12-19**: its store was filled from the saved payloads (7,398 of its
  gamelog's 7,402 games) and that night's `reflect` fitted the first table in 745 s. Prod's
  MLB gamelog ended 2026-10-11 then, a stale copy having replaced it in November; its 14
  postseason games after that date were refetched on 2026-12-19.
- **What joining `simulation.LEAGUES` costs in odds**: the first inning's and the first five
  innings' game lines are asked of the odds API with the full game's, in season up to about
  180 credits a day.
- **Open, each with its numbers in §8.10**: the engine's own rating scores 0.29 runs a game
  high; the home side's first inning reads 0.05 runs low, the engine giving one home edge all
  game; starters' outs trail the book's price, and September's and March's starts run long;
  the EV fit's replay and a read of posted lineups, neither possible before the 2027 season.
- **Not built**: an edge by inning; a player's own platoon split and a bullpen's matching of
  arms to batters; weather and the league's level by month; a starter's leash by month.

### Stage 6: WNBA

Built: the basketball engine under the WNBA's rules and its own store, table and walk
(simulation.md §11, the table of what differs); its read is §8.9. Its season runs May to
October, so nothing is priced before May 2027.

- **What its push starts on a box.** The nightly `pair links` fetch stores each new final
  WNBA game off stats.wnba.com. `refit` fits on four years of games, further back than that
  fetch reaches, so it is refused, naming the command, until `sportstradamus admin
  backfill-play-by-play --league WNBA` has filled the store: 1,615 games, which the host
  serves about 600 at a time before it stops answering for some minutes, or two minutes
  from a copy of the saved payloads with `--from-files`
  ([OPERATIONS.md](../OPERATIONS.md)). The first table also needs the NBA's on the same box.
- **On prod since 2026-12-19**: its store was filled from the saved payloads (1,553 of its
  gamelog's 1,608 games) and that night's `reflect` fitted the first table in 175 s, the
  process at 6.3 GB of the box's 7.7; the fits have kept no pilot's box since, and peak at
  a third of that (simulation.md §8.5).
- **Borrowed until May.** The share of listed players who go on to play is the NBA's
  table's, because no injury capture precedes a stored WNBA game. Once the 2027 season has
  100 captured games a lead, late in June (the hundredth game of 2026 fell on 06-21), the
  WNBA's own are fitted and the borrowing stops by itself; the refit logs a warning each
  week until then.
- **Open, each with its numbers in §8.9**: the EV fit's replay and a listed-roster replay,
  neither possible before the 2027 season; posted players' overs priced 2.5 points of
  chance low; the total on the engine's own rating in 2025; form's spread still moving
  between cuts of the store; a court-time half-life at the lowest the fit tries.
- **The data's faults, worked around and not mended**: the WNBA gamelog lacks Phoenix's rows
  of 110 games of 2021 to 2024 and some players' rows for a team in the seasons before 2026,
  and holds one game of 2025 as it stood mid-game (2026's holes, its first 20 games among
  them, were refetched on 2026-12-19: simulation.md §11); the archive's WNBA lines of 2022 put team totals on the
  wrong side about half the time, and are left out of the fits.
- **Not built**: a capture of the WNBA's lineup sheet, so nobody sits by one; the score
  corrections of `training/simulation_lines`, which read nightly replays the WNBA has none
  of yet.

### Stage 7: close

simulation.md trued, this brief archived, the roadmap row closed.

## 6. What the NFL taught

Apply each from the start, and back-port where a later league improves on it.

1. **The tilt must be exact.** A stored game is read at a moved line by weighing it with
   `GameDraws.tilt` (simulation.md §4); weighing on the scores a game ended at biased prices
   by up to 0.12 at the old floor. Every route by which `strength` reaches a game must be in
   the tilt. The engine test that weighs games simulated at one strength to another and sets
   them beside a fresh simulation there (`tests/golden/test_simulation_football.py`) is the
   template every engine copies.
2. **Fit on the scale you apply.** The home edge is a strength, fitted by `anchor.fit_edge`
   from pilots run at no edge, and the book weight by `anchor.fit_book_weight` on the same
   pilots; a league's `refit` reuses both on its latest lined games. A made-up fixture league
   can part home from away by more than any pilot reaches (`fit_edge` then raises): stub the
   fit in such a fixture and test it on the real engine.
3. **A book's total is its even-money line**, not a mean; the core already lifts it
   (simulation.md §4).
4. **The archive keeps quotes taken while a game is played.** A game's line is read no later
   than its start, inside the league's `TEAM_TOTAL_BAND` (pre-game quotes only).
5. **Run time on a 45-game day** (simulation.md §8.5). A run reads each game once (its
   `Simulated` is kept in `_Run`, shared by both platforms' calls) and a market's players
   once (`run.chances_and_legs`). For full simulations the NBA's play loop is compiled
   with numba (simulation.md §11), a game in a tenth of the time; the NFL's is still numpy
   array passes, with the same port open to it, and worker processes are not built.
6. **Disk.** A stored game is one deflated file of integer counts, and each league pre-warms
   as far ahead as its boards post its players (the module's `PREWARM_AHEAD`): simulation.md
   §5 and §8.5.
7. **Play shares.** The share of listed players who play is fitted on the NFL's official
   weekly reports, while a run reads ESPN's capture: a Questionable player played 80 % of the
   time on the live feed and 68 % on the official reports. The captures run from 2026-11-13
   for every league; the NBA's shares are fitted on them, by how long before a tip a run
   reads the report (simulation.md §11), and the NFL's wait for a season of them. A player's
   share is conditioned on who sits ahead of him in both leagues (`roster.active`,
   simulation.md §3), and an unnamed player who missed the last game plays at the share of
   his tier: one share for all of them sat a returning NBA regular in over half the
   simulated games and handed his minutes to the bench. A count of who plays hid it, and
   the listed replay's minutes beside the played one's found it, so read a new league's
   listed roster by expected minutes against minutes taken (simulation.md §8.7, Roster).
8. **Rows no book prices.** Over every player-game the NFL's means run 5 to 9 % high: a backup,
   or a player who leaves a game early, is played at his usual share whenever he takes the
   field. On the posted lines the same markets miss by under 1 %. Expect the basketball
   version on bench minutes and garbage time.
9. **Margins of exactly 3** are under-produced in the NFL (11.9 % against 15.5 % played), and
   on its own rating the NFL's spread fails the evenness bound. Both are open; neither moves a
   priced player market.
10. **Fit a spread on what the lines price, and let the walk choose the read.** Every spread a
   game draws is refitted weekly (simulation.md §6.2). Where a drawn lean reaches the count
   only in part, read it off pilots through its slopes (`anchor.fit_lean`) and draw the pilots
   at a set start near where it lands, so the read is not pinned to `anchor.FORM_RANGE`'s
   end. The NBA's usage read off the box matched how a night's plays spread and priced
   points worse; read off pilots' points it priced them better. The NFL's usage focus went the
   other way: read off pilots it priced worse than the box's read, which stands.
11. **Read a player's role once.** The NHL's half-life search first read each player's role at
    the half-life it was trying, so the errors it compared were measured against different
    baselines, and it chose a finishing half-life of 3 games where one fixed role gives 100. The
    NFL's and the NBA's `fit_pulls` still read the role at each rate's own half-life: a
    back-port to try.
12. **A league's rates drift.** Four seasons moved the NHL's shots and its scoring share by an
    eighth each way. Count every try against its day's level (`hockey/levels.py`) before asking
    how long a player's own rate lasts.
13. **Strength can speed events.** Where a league's scores spread no wider than their events
    make them, there is no draw of form to weigh by: the engine returns each game's `exposure`
    and `loads`, and the weight stays exact (simulation.md §4).
14. **Check what a posted result holds** before chasing a miss: the training matrices floor a
    result at zero, which read as half a point of error on goalies' fantasy scores.

## 7. Method

- A real-data diagnostic before any fix; the test first; every new branch of logic
  mutation-checked (`mutate.py`: each one-line mutation of a source must fail a named test).
- A performance change is proven by price parity: a quiet run's `Sim Prob` equal, offer for
  offer, to the run before it (`quiet_run.py`).
- The walk is the arbiter, at the serving count. A league's seasons run side by side, one
  process a season (about 25 minutes for the NFL's three on 16 cores).
- Keep and kill by error on the priced population with intervals that resample whole game
  dates; neutral is a keep.
- Commit each logical change on its own, with explicit pathspecs.

## 8. Working rules and traps

- Work in a worktree on a side branch off `origin/devel` (off `sim-pillar` while it is
  unpushed): the owner's editor pushes local `devel` within seconds.
- A worktree's `data/` holds symlinks into the main checkout. Never write through them (no
  `Stats.update()` there) and never run the integration suite or the whole golden suite
  there; run the clean-tree gates with `~/wt-sportstradamus/ci_worktree_check_ref.sh <sha>`.
  The simulation's own files (the period store, `sim_tables.json`, `sim_draws/`) are real
  files in the worktree.
- Read the archive with `SPORTSTRADAMUS_ARCHIVE_DB=<main checkout>/archive/archive.duckdb`
  and `SPORTSTRADAMUS_ARCHIVE_READ_ONLY=1`; never copy it, never open it writable.
- One heavy job at a time: at least 40 GB free on `/mnt/c` and 8 GB of memory before a walk
  or a backfill.
- A tqdm log is `\r`-joined: read it through `tr '\r' '\n'`.
- Before any review or push: `/tidy` on the Python diff; then price parity; then `scripts/check.sh --full` once.
- Before an engine push: rehearse prod's board (memory note
  `prod_board_rehearsal_scratch_tree`; the lane folder's `rehearse_sim_board.py` wraps the
  profit-engine lane's `rehearse_board.py` with the real simulation stamp). Outside
  `Sim Prob` the board stays byte-identical while the live fit's `w_sim` is unfitted.
