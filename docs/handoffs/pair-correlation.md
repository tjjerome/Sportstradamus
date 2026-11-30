# Lane brief — pair correlation: a pair table for every league

> Status: ACTIVE. Built: the NFL's table, served and refit weekly. Queued, in order: the NHL
> and NBA tables with their play-by-play links, then MLB and the WNBA.

## 1. Mission

A same-game entry is priced on how its legs go together. The NFL prices every pair of a game's
legs from one table fitted at posted lines and keyed by each leg's role
([profit-engine.md](profit-engine.md) §5.3, "The pair model"). The other four leagues still read
per-team tables that lose to no correlation at all on this season's boards (§5.3, "The other
leagues"). This lane gives each of them a pair table of the same build, carries what is specific
to two players through a link measured from play-by-play, and retires the per-team tables once
all five leagues have one.

## 2. Read first (in order)

1. [profit-engine.md](profit-engine.md) §5.3, from "Per-team correlation tables" through "The
   other leagues": the NFL's form, fit and acceptance, then every read behind this lane (what
   pools, which role each league keys on, the NBA's pass, the NHL's shared goal). The numbers
   live there and are not repeated here. §5.2 holds the keep rule.
2. `src/sportstradamus/prediction/pair_correlation.py` and
   `src/sportstradamus/training/pair_fit.py`: the model and its weekly refit, 450 lines together.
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
   keys"), so its table stands as built.
6. `devel` is the lab: no league's entries are switched off there. A league whose table fails
   its acceptance keeps its per-team tables.

## 4. The build

One build serves every league.

1. **The fit.** `pair_correlation.fit` takes two levels and one pooling rule in place of the
   hand-made market kinds (`MARKET_TYPES`) and the fixed strength (`SHRINK_PAIRS`): a market
   pair's constant with roles pooled, then the role cell around it. A constant keeps
   information · τ² / (information · τ² + 1) of itself, τ the spread of that level's real
   constants in its scope; a level with no spread adds nothing. Pairs are collapsed to counts
   first: a prop's chance takes one of ten values a market, so a pair is its cell, its two
   tenths and its four outcomes, and the NHL's 14.6 M pairs become about 500,000 rows with
   nothing lost. A league's table then holds its market pairs, its cells and its slopes.
2. **The role.** A league's role is one function of the listed position and the player's
   trailing shares going into the game (what `ROLE_SHARES` reads today), called by the fit and
   by serving in place of serving's digit-stripped slot. NHL: forward or defenseman with the
   power-play unit, from the share of his team's power-play time over his last eight games
   (.45 or more the first unit, .15 or more the second), goalies apart. NBA and WNBA: none.
   MLB: the lineup slot between teammates.
3. **The link.** A slope stays a per-group option, on a link read from play-by-play. The NBA's
   is the pass (a passer's assists prop with the scoring props of the teammate he feeds) and
   needs one `PlayByPlayV3` call a finished game. The NHL's is the goal two teammates shared
   off the power play and needs one request a finished game to the league's public game feed.
   Production makes neither pull today. Where each runs (the league's update, reflect or
   meditate) is decided by its measured run time (decision 4). The tables come first, the
   NHL's with its unit role and the NBA's on its market pairs; a league's link joins once its
   play-by-play is collected.
4. **Serving** keeps its lookup: the cell, else its market pair's constant, else zero. A
   league with a table stops reading its per-team tables. When all five have one,
   `_build_game_corr_map`, `_team_tables` and the per-team parquets retire with the 0.75 / 0.25
   team weights (§5.3, "How the entry search weighs the two teams"), and
   `corr_market_summary.parquet` keeps feeding the Lab's heat map and the combined markets.

The NFL moves onto this fit only if, fitted on pairs before 2026-08-01 and read on its
registered 24 dates (§5.3, "Acceptance"), its loss less the committed form's has a point
estimate under +1 and an interval not wholly above zero; `MARKET_TYPES` and the kind groups
then retire. Otherwise the NFL keeps its form.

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

The three-search money replay is reported, raw and at no leg luck, and decides nothing. A
league that fails keeps its per-team tables and the failure is reported.

**A role or a link** is kept only if its interval against the table without it clears zero on
held-out dates.

**MLB** is accepted on held-out seasons of real-line pairs, its boards being months away; the
**WNBA**'s table did not beat no correlation on its two seasons and is re-read on the NBA's
form before its season. Register each one's dates and lines here before its read.

## 6. Where things live

**Code.**

| Path | What |
|---|---|
| `src/sportstradamus/prediction/pair_correlation.py` | `tables`, `trailing_shares`, `correlation` (the serving lookup), `fit` |
| `src/sportstradamus/training/pair_fit.py` | `settled_props`, `settled_pairs`, `refit`; meditate calls `refit` once after every league has trained, on a whole-league pass only |
| `src/sportstradamus/prediction/correlation.py` | `find_correlation`, `_build_game_corr_map`, `_team_tables`: where a game's legs meet the table. 850 lines: new logic goes elsewhere |
| `src/sportstradamus/prediction/joint.py` | `pair_joint`: the Gaussian copula an entry is priced with |
| `src/sportstradamus/training/correlate.py` | The per-team parquets and `corr_market_summary.parquet`. It still writes the NFL's per-team tables, which nothing reads |
| `src/sportstradamus/data/config/pair_correlation.json` | Committed: a league's first table (the NFL's today) |
| `src/sportstradamus/data/leagues/{league}/corr_pairs.json` | The weekly refit, gitignored, sent by `scripts/sync_to_prod.sh` |
| `src/sportstradamus/stats/nba.py`, `stats/nhl.py` | Each league's `_update`, where a finished game's data is pulled today |
| `tests/golden/test_pair_correlation.py`, `test_pair_fit.py`, `test_correlation_helpers.py`, `test_parlay_search.py`, `test_job_modules_import_cold.py` | The contracts to extend |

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
  (`~/wt-sportstradamus/ci_worktree_check_ref.sh <sha>`). `refactoring-specialist` on every
  touched Python file before a review or a push. The fit, the refit and serving share one
  contract (the table's format, the role labels, the pair columns); the play-by-play pull is a
  separate module.
- A push to `devel` deploys to production at the next job's start. Ask the owner whether this
  lane may push before its first push, and push only between a prophecize `OK` and the next
  `:20` start. Production is read-only; `scripts/sync_to_prod.sh` is the owner's to run.
- Three `find_correlation` tests skip where a worktree has no league data, and the board
  rehearsal is the check before an engine push: memory notes
  `corr_gated_tests_skip_in_worktree_gates` and `prod_board_rehearsal_scratch_tree`.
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
- Open findings: the NBA's level of correlation moves with the phase of the season (the
  profit-engine lane's `research/entries/corr_level_by_month.py`); `_LEAGUE_POSITIONS`
  duplicates `Stats.positions`.
