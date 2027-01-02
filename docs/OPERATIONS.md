# Operations

The daily workflow and the production cron schedule. This is the canonical
runbook home; `<repo-dir>` below stands for wherever the repository is checked
out on the box running the jobs.

## Daily Workflow

```
morning:
  sportstradamus confer          # pull today's lines
  sportstradamus prophecize      # score + write dashboard snapshots

weekly, on the dev box (or when model accuracy drops):
  poetry run sportstradamus meditate --sync   # pull from prod, retrain, push to prod (below)
```

League activity — which leagues `confer` polls and `prophecize`/`meditate` update —
is derived automatically from the Odds API events feed, so season starts and ends
need no manual edits. The feed's opening night is captured once a season, when a
league comes back from an off-season (more than 60 days between games), and is kept
through breaks and idle spells. `Stats.load` starts the season on the gamelog's latest
opening day (its last game day after more than 60 days without one), and
`Stats.adopt_feed_opener` (run by `Stats.update`, and by `meditate --full-rebuild` after
`load()`) moves it to the feed's opening night only when that falls more than 300 days
later: a nearer one was captured inside the season the log already holds. The date typed
in each Stats class is read only by a box with no gamelog of the league, and by
`meditate`'s first check that a league is in season. At a season's turn the feed is the
only way in: with its snapshot missing or stale the log's last season stands until the
next `confer` refreshes it. To force a
gamelog update in the offseason, set `SPORTSTRADAMUS_FORCE_UPDATE=1`.

Pre-season is never priced: a game dated before the feed's opening night for its
league is archived and not scored (`_in_season_markets` in `model/serve.py`).
A new NBA season reads the newest earlier `player_data/NBA/nba_players_<season>.csv`
seed, with a warning in the log, until `reflect`'s `ctg fetch` writes that season's own file
(or the export is dropped in by hand).

## Deployment

The production box tracks `devel`, not `main`; `main` may lag, so reason about production
from `devel`'s HEAD. Every job runs through `scripts/run_job.sh`, which first pulls
`git pull --ff-only origin devel` under its own lock: a failed pull runs the existing
checkout, the two modifier configs are reset and re-folded from `modifier_overrides.json`
with `--prune` so corrections captured on the dashboard never block the pull, and
`GIT_PULL=0` skips the pull. The wrapper exports the job's limit as
`SPORTSTRADAMUS_JOB_DEADLINE` and waits up to 900 s for the shared archive lock. Ship
promotions on `devel` are one-line `stat_meta.json` edits (`shipped: "withheld"` →
`"devel"`); `sportstradamus ship config --branch devel` only validates and summarizes. A new
step joins the job of its cadence as a stage (`helpers/stages.py`), never a new cron line.

A pull that moves `pyproject.toml` or `poetry.lock` runs `poetry install` before the job
starts, inside the job's time limit, and logs `PULL_INSTALL job=<job> ok`. If the install
fails the log line is `PULL_WARN job=<job> reason=poetry_install_failed` and the job runs the
new code on the old packages. Release 5.1.0 is such a pull: its lock moves 20 packages
(Streamlit, numba and optuna among them) and drops cvxpy with its solvers, so the first job
after it carries the install.
The import guard (`tests/golden/test_declared_dependencies.py`) keeps every module the
package imports declared in the main group, so the lock always names what the code needs.

## Recommended Cron

Four jobs, one per cadence and each with a time limit, plus `vigil`, which watches for
closing lines between them. All run through [`scripts/run_job.sh`](../scripts/run_job.sh),
which adds a per-job `flock` (an overlapping run of the same job is skipped), a self-deploy
`git pull` before each job (restarting the dashboard when that pull moves its code — see
[Dashboard as a service](#dashboard-as-a-service)), a shared archive lock (DuckDB allows one
writer; `vigil` takes it itself, below), the time limit, and Healthchecks.io
start/fail/success pings. Each job pings `HEALTHCHECK_URL_<JOB>` (the job name uppercased,
e.g. `HEALTHCHECK_URL_VIGIL`), falling back to the shared `HEALTHCHECK_URL`.

Replace `<repo-dir>` with the checkout's absolute path: cron's shell reads a
leftover `<repo-dir>` as an input redirect, and the line never runs.

```cron
20 8-20 * * *            <repo-dir>/scripts/run_job.sh prophecize
5 8,14,17,18,20 * * 1-5  <repo-dir>/scripts/run_job.sh confer
5 8,11,14,17,18 * * 6,7  <repo-dir>/scripts/run_job.sh confer
0 2 * * *                <repo-dir>/scripts/run_job.sh reflect
*/10 11-23,0-1 * * *     <repo-dir>/scripts/run_job.sh vigil
```

| Job | Cadence | Limit | Purpose |
|---|---|---|---|
| `prophecize` | hourly, 8am–8pm | 25 min | score offers; write dashboard snapshots, forward captures, pickem pool and paper decisions |
| `confer` | 5 slots a day | 10 min | broad odds/props fetch, the credit governor deciding which leagues each slot fetches; then retry a pending paper decision |
| `reflect` | nightly 2am | 3 h | grade history and the gated offers, profit-sim + calibration summaries + simulated-bettor ledger, the money table, the EV fit's table, the sportsbook weights, each league's average team total, the game-line spreads, the NBA's and NHL's play-by-play links, the WNBA's play-by-play, the game simulation's nightly steps and the pair mix; then the upkeep that has come due (below) |
| `meditate` | weekly, by hand on the dev box | 8 h under `run_job.sh` | retrain models; `--sync` pulls before and pushes after (below) |
| `vigil` | every 10 min, game hours | 5 min | each game's lines once, 66 to 94 min before its start: ahead of the last `prophecize` run that can record it and of its training read; no-op tick when nothing is due or spooled |

`meditate` has no cron line: it runs by hand on the dev box as `poetry run sportstradamus meditate --sync
[args]`. In a terminal it draws a live view of the run: each league's update, a bar of trained
cells per league with the running cell's step (the hyperparameter search against its time
cap), the refits, failed stages and an ETA from the last three runs' stage times. The training
runs as a child process whose whole output goes to `logs/meditate.log`; the hidden `--plain`
prints those raw lines instead. Ctrl+C stops the child and pushes nothing. `--sync` runs
`scripts/sync_from_prod.sh` first, under the dev cron's lock (a failed pull trains nothing;
output in `logs/sync_from_prod.log`), and `scripts/sync_to_prod.sh` after (`--league L` sends
that league alone; output in `logs/sync_to_prod.log`, the deletion prompt on the terminal). A
clean run pushes; a run with a failed or skipped stage lists them and asks; a crash never
pushes. Through the wrapper, `GIT_PULL=0 DASHBOARD_UNIT= scripts/run_job.sh meditate [args]`
adds the 8 h limit and pings, with the raw lines in the same log (`GIT_PULL=0` leaves the dev
checkout where it is; the dev box runs no dashboard unit).

A job runs as named stages (`helpers/stages.py`). A stage that raises is logged with its
traceback and the stages after it still run; a stage that needs a failed one's output is
skipped; the job then exits 1. Past its limit a job starts no optional stage, while its core
stages finish, so a late board still publishes. The optional stages are `prophecize`'s
`captures`, `gated offers` and `prune feature log`, `reflect`'s upkeep, and `meditate`'s
`savant fetch` and each `train <league> <market>`, whose leftover cells wait for the next run;
`confer` has none. A run still going at twice its limit is killed.

Every ping carries a `?rid=` run ID and a body opening `job=<job> host=<host>
status=<verdict> duration=… limit=…`, then the run's stages as
[`scripts/stage_summary.sh`](../scripts/stage_summary.sh) reads them from the log:

```
failed: score Sleeper (KeyError: 'Platform')
skipped: entries Sleeper (needs score Sleeper)
unfinished: history
notes: 2 captures not written: NBA lineup, Underdog poll
slowest: score Underdog 630s, update NFL 212s, entries Underdog 190s
```

`notes:` carries what a run reports without failing (`helpers/stages.py` `note`): the
captures `prophecize` could not write, and `meditate`'s ship-gate warnings. It shows the
first three notes and counts the rest; the log holds them all.

The verdict is `ok`, `fail` (a non-zero exit), `overran` (a clean run that ended past its
limit) or `killed` (`unfinished` names the stage it was in). Every verdict but `ok` pings
`/fail` and appends a tqdm-stripped log excerpt; a lock timeout names the jobs that were
running instead. Give every job its own check (schedule type cron, the job's cron line,
timezone America/Chicago, grace of twice the job's limit plus 15 minutes, which covers a
killed run and the archive lock wait) and point its `HEALTHCHECK_URL_<JOB>` at it — with
one shared UUID any job's success still marks the check alive, so a job that fails every
run stays invisible.

`reflect` ends with the upkeep that has come due, each an optional stage. A stage due on a
date runs on the first night on or after it and stamps its success in
`data/runtime/stage_stamps.json`, so a night that failed or skipped it leaves it due for the
next. A stage with no stamp yet (a new box, or the first night after these stages took over
their old cron lines) is stamped its latest date and waits for the next one; to run one
early, run its command by hand. `--skip-update` skips the upkeep, since every stage of it
makes requests.

- `odds backfill`, nightly: buys odds history with the credit cycle's leftover, which it
  finds only on the cycle's last day (couplings, below).
- `early window backfill`, nightly: buys past games' first-half and first-period markets
  (back to 2023-05-03, newest game-date first across leagues) with what the day's
  game-market share and the morning's props share left unspent (couplings, below).
- `fp fetch`, due Thursdays: Fantasy Points endpoint snapshots; needs a fresh session cookie
  ([fantasypoints.md](fantasypoints.md)). It fails when every tool comes back empty for a
  week already played; from July until Week 1 finishes the empty replies pass.
- `ctg fetch`, due Mondays, November through April: Cleaning the Glass's NBA player tables,
  regular season to date; needs the CTG cookie in prod's `creds/keys.json`
  ([cleaningtheglass.md](cleaningtheglass.md)). The tables stop changing after April;
  October is left out because the page's answer for a season with no games is unverified.
  Besides the snapshots it rewrites the season's `nba_players_<season>.csv` roster seed in
  place, which the next `prophecize` update reads.
- `gate status`, due the 1st: the Gate-2 promote/demote PR against `main`
  (`scripts/gate_status_update.sh`); needs `gh` auth. It needs the night's `live metrics`.
- `headshots`, due the 1st: refreshes the player-headshot cache the constellation card draws.

Before scoring, `prophecize` saves Sleeper's main lines, alternates and Team Picks under
`data/runtime/sleeper_capture/<league>/date=<UTC date>/HHMMSS.parquet`. The path uses the
run's `Scored At`. Filter by `Observed At` (UTC when the scrape returned) for pregame replay.
A zero multiplier marks an unavailable side. Team Picks retain their quoted cost and timestamp
when supplied. A scoring or publishing failure leaves this file intact.

Forward capture (per-poll): `prophecize` also stores every Underdog feed and lobby
line it polled, with its state, at
`data/runtime/underdog_capture/{lines,matches}/date=<UTC date>/HHMMSS.parquet` on
every run (`get_ud(capture_dir=…)`, no extra request), then reads each pill the
feed points at for its per-line entry counts (`entry_counts/`, ~70 requests after
the board's own, under a 90 s budget) and refreshes the lineup-status decode. Each run
also stores, under `data/runtime/lineups/<league>/`, the MLB and NHL starters its league
updates read (no extra request; an MLB row carries its game's id, which the simulation reads
a posted order and a named pitcher by) and, with the NBA live, stats.nba.com's daily lineups while a
tip is within 2 h; under `data/runtime/weather/<league>/`, Open-Meteo's forecast for each
NFL and MLB game of the next seven days (one request per league; MLB adds a statsapi
schedule read); and under `data/runtime/injuries/<league>/`, ESPN's injury list for all
five leagues (one request each). [data_collectors.md](data_collectors.md) (Forward
capture collectors) covers what each file holds, how a reader joins it
and how a failure surfaces.
`scripts/sync_from_prod.sh` carries the directories down with the rest of
`data/runtime` (update mode, nothing to add).

Game lines on the board are priced at what the apps post, read on every run: Underdog's
displayed payout (its fee inside) and Sleeper's ask plus its two-cent fee for a dollar of
settlement. Nothing is entered by hand. The archive keeps sportsbook game ladders from `confer` and
`vigil`. Each day's first `confer` run is the morning quote: league props and the
first-half or first-period markets of each of that day's games, no alternates. Later runs
split their slot half to props and half to per-game markets: early windows across the
slate soonest first, then alternate ladders. `vigil` also reads the first-window markets of leagues with a simulation engine on its
existing closing pass, but no alternate ladders.

For replay, the history jobs keep each line's price from the last board published
before the league slate's first game; a board published after the slate starts cannot
replace it. Sleeper's public schedule links to active Team Picks for full-game moneylines
and half-point spreads and totals; their bid and ask give the fair midpoint.
[Underdog Prediction Picks](https://help.underdogsports.com/en/articles/14127507-what-are-prediction-picks)
[Sleeper Team Picks](https://support.sleeper.com/en/articles/13557313-entering-sleeper-team-picks)

Couplings to keep in sync:

- The number of `confer` slots must match `broad_slots_per_day` in
  `data/config/odds_api_budget.json` (currently 5). Fewer real slots than the
  config claims underspends the monthly credit budget; more overspends it.
- `vigil` is the per-game data floor and is never throttled by the
  governor — don't widen its hours without re-checking the credit budget. Nor is the
  morning run's buy of the day's early windows. Its props come next: a day's share of
  what that floor leaves, so when the share cannot buy every league's props it buys the
  longest-unbought league first and the rest the next morning. The first `confer` run after midnight Central is the morning
  run, whatever its hour.
- Every job but `vigil` holds the shared archive lock for its whole run.
- `prophecize` saves each published slate to `data/runtime/entry_boards/<day>/<stamp>/`
  and commits the simulated bettor's decisions. `confer` retries the latest unprocessed
  board. Morning and afternoon label runs before and after 17:00 Central. The budget
  resets at midnight Central. Nightly `reflect` writes `data/runtime/entry_results.parquet`.
  See [the v6 policy](handoffs/sim-bettor-ledger.md#policy-v6).
- `prophecize` logs two stories a menu (the one it headlines and one other) with their text
  and the legs it was written from, to `data/runtime/story_log/<game date>.parquet`; a
  rerun retells a story in place. It is the record an audit of story text reads
  (`helpers.io.read_story_log`), and nothing prunes it.
- The minutes follow the games: starts fall on the hour or the half hour and a run
  publishes its board once, at its end. `prophecize` at :20 lands it about a quarter of
  an hour before the :00 starts, and `confer` at :05 puts a fresh sportsbook poll in
  front of that run. `vigil` buys a game once and times it for the same board
  (`moneylines._capture_from`): the fetch opens a quarter of an hour ahead of the last
  run that can record the game, or of the game's training read an hour before its start
  (`helpers.archive.TRAINING_LOOKBACK`) where that comes first, so the board prices on
  quotes 10 to 50 minutes old at no added credit and a training row reads what that
  board read. A game starting after 21:44 Central has no later run and is bought at
  20:10 for the 20:20 one; one starting before 12:10 is bought at `vigil`'s first tick
  (11:00). The capture is also the game's closing line, read 66 to 94 minutes before the
  start where it was 5 to 25, so `Market CLV` of a row scored on that board reads near
  zero. Move `prophecize`'s minute, hours or limit and move `SCORING_MINUTE`,
  `LAST_SCORING_HOUR` and `SCORING_LEAD` with it. History records a row only when its board went out at least five
  minutes before the game, so a run that lands later than that records nothing for the
  game. Move either minute only with the reads in
  [handoffs/profit-engine.md](handoffs/profit-engine.md) §7 (M1) in hand.
- `vigil` runs a few seconds but must not queue behind those holds, or the
  games starting inside them lose their closing line. It takes the archive lock
  itself, only to archive what it fetched and for at most
  `moneylines.CLOSE_LINES_LOCK_WAIT_S` (2 min): it fetches each due game on time
  into `data/runtime/close_line_captures.json`; while a long job holds the lock
  the captures wait there, and the next tick that gets it archives them with
  their fetch time. Deleting that file loses the captures not yet archived and
  lets a game still in its window be fetched, and paid for, again.
- Open-Meteo's free tier is 10,000 calls a day per IP, and the dev and prod boxes
  share the home IP. `prophecize`'s weather capture bills about one call per open
  or retractable venue with a game in the next week (12 a run on an NFL week, so
  ~160 a day), the NFL simulation's weekly refit tops up its weather history with
  at most 200, and `fetch weather-history` stops at its `--max-cost` (8,000); keep
  them under the cap if any grows.
- The headshot cache is per-box and gitignored: prod's `reflect` refreshes its own and the
  dev box runs `sportstradamus fetch headshots` by hand. It is deliberately absent from
  `sync_to_prod.sh`'s `COLLECTOR_RELS` — don't "fix" that omission by adding it.
- Season starts/ends never require cron edits: idle leagues cost one free
  events call per broad run, and `prophecize`/`meditate` skip them.
- `reflect`'s `odds backfill` pays from the key `confer` and `vigil` poll with. The
  governor hands every spendable credit to props by the reset, so no credit is
  idle on its books and the stage takes only what
  `helpers/odds_budget.py:backfill_allowance` grants: in the cycle's last day
  (the 24 hours before the reset, midnight UTC), the balance above the
  governor's reserve and above a whole day of broad runs at their last-week rate
  (padded by `floor_safety_factor`). It runs every night, and each earlier night
  costs one free quota probe. The paying key and the leftover-only flags are
  constants beside the call (`upkeep.py`), because the same pull without
  `--surplus-only` buys its whole range at once; the `backfill` block of
  `data/config/odds_api_budget.json` names the pull. It walks back from the
  block's `end`, so what is held is one unbroken block. `dates_from` names two
  markets because a 49ers game leaves
  no `Moneyline` rows ([handoffs/honest-receipts.md](handoffs/honest-receipts.md)):
  the second market seeds the dates that team played alone, and every date is
  priced one game above the archive's count. A bought run therefore leaves
  credits over, and the stage plans again on the live balance until the next date
  no longer fits. Why this pull and what follows it are in
  [handoffs/nfl-ship15-recovery.md](handoffs/nfl-ship15-recovery.md) §6. Its
  resume file, `archive/backfill_progress.json`, is per box: the same pull run
  by hand on another box buys the dates twice. The rows reach the dev box by the
  usual archive pull ([merge_archives.md](merge_archives.md)).
- `reflect`'s `early window backfill` pays from the same key, with
  `helpers/odds_budget.py:game_backfill_allowance`: a day of the later runs' game-market
  half less what those runs spent on game markets over the last 24 hours, plus the
  morning's props share less what the morning spent. The `floor_safety_factor` pad
  feeds the morning share as the cycle runs down, so the pad buys history once props
  need none of it. On the cycle's last day it takes `backfill_allowance`'s leftover
  instead when that is larger. It prices a
  date as the props pull does (one events call plus ten credits a market for each
  archived game, one game over) and stops at the first date that does not fit, so what
  it holds is one unbroken block ending yesterday. Its resume key in
  `archive/backfill_progress.json` is `<league>|early-windows`.

Training runs dev-side, so prod runs no `meditate`: the two would overwrite each other's
models and serving artifacts. Each file a `meditate` pass reads or writes reaches the box
that needs it one of five ways:

| Files | Made by | Kept in step by |
|---|---|---|
| The odds archive; `data/runtime/` (captures, history); under `player_data/` and `team_data/` the Fantasy Points (NFL) and Cleaning the Glass (NBA) snapshots and the NBA roster seed, which prod's `reflect` fetches, and the NBA absence lists `prophecize` refreshes | prod | `scripts/sync_from_prod.sh` (the archive merged, the rest added or refreshed, never deleted) |
| `data/models/`; `book_weights.json`, `stat_calibration.json`; `training/model_stats.{parquet,csv}`; `training/feature_importances.csv`, which the board's detail reads; each league's `corr_market_summary.parquet`, `corr_metadata.json`, `corr_pairs.json` and `sim_tables.json`; MLB's two Savant comp tables and the Savant snapshots (`savant fetch`) | dev's `meditate` | `scripts/sync_to_prod.sh`, header for the detail: a full sync sends all of it, `--league` one league's share, leaving `feature_importances.csv` to the next full sync |
| League histories including gamelogs, rosters, starts, pairs, season tables, period and play-by-play stores, NFL schedule, drive efficiency and weather | both boxes | `scripts/sync_from_prod.sh` pulls histories in update mode so newer dev backfills survive |
| Test sets, `data/models/prior/`, the training matrices (`data/training_data/`), `feature_correlations.csv`, the injury history | dev | nothing: prod reads none of them |
| `data/config/` (`stat_meta.json`, `feature_filter.json`, `book_decode.json`, …), bar the gitignored files above | the owner | git: prod pulls `devel` before each job |

`tail-scorecard`, run by hand on the test sets, writes `data/training/tail_scorecard.parquet`,
which graduation shows beside the gates; a full sync sends it too. The models mirror skips
`data/models/prior/`, the superseded model files a retrain keeps on the box that trained it
(`training/prior_models.py` in [ARCHITECTURE.md](ARCHITECTURE.md)). Collectors:
[data_collectors.md](data_collectors.md).
The two history pulls, `fetch weather-history` and `fetch injury-history`, are
dev-side too and run in no job: run them by hand beside
`meditate` ([data_collectors.md](data_collectors.md), History pulls). Two exceptions
ride existing jobs: NBA's gamelog update refreshes the current season's per-game
absence lists on every `prophecize`, and the NFL simulation's weekly refit tops up its
weather history inside `reflect` (below).

Six fitted tables refit inside the recurring jobs, with no step of their own:

- **The book weights** behind the EV stamp's `Book Prob` refit nightly in `reflect`, after
  the EV fit's table (`book_consensus.refit`), into `data/runtime/book_consensus.json`. It grades each
  league's `ladder` quotes of its last 13 weeks of play with the gamelog `reflect` just
  updated, fetches the game starts the store lacks and takes about six seconds. The table is
  written on prod where it is read, so no sync carries it; `sync_from_prod.sh` brings it to
  the dev box with the rest of `data/runtime/`. History keeps the price each run stamped,
  so a refit moves only the offers scored after it
  ([handoffs/profit-engine.md](handoffs/profit-engine.md) §7, M1).
- **The average team totals** refit nightly in `reflect` (`Stats.average_team_total`, the mean
  of the gamelog's implied totals over its last 365 days), into
  `data/runtime/default_totals.json`. A game no book quoted reads its league's average, and the
  history's `O/U` ratio, MLB's market anchor and a short slate's game shape are taken over it.
  A league the file does not name reads the total typed in `helpers/archive.py`
  (`DEFAULT_TEAM_TOTALS`).
- **The game-line spreads**, how far each league's totals and home margins scatter about the
  gamelog's own pregame lines over three years, refit nightly in `reflect`
  (`game_line_spread.refit`) into `data/runtime/game_line_spread.json`. `confer` turns a posted
  total or spread and its no-vig price into an expected score with them. No sync carries the
  file to prod; `sync_from_prod.sh` brings it back with `data/runtime/`.
- **The pair model's tables** refit weekly inside `meditate`: a pass with no `--market`
  ends, once every league has trained, by refitting each league's table on the matrices it
  just refreshed (`training/pair_fit.py`; about 10 minutes for the five leagues, 7 of them
  MLB's at a 6.4 GB peak), into
  `data/leagues/{league}/corr_pairs.json`. `scripts/sync_to_prod.sh` sends it with the
  league's other `corr_*` files, in a full sync and in a `--league` send.
  `meditate --rebuild-correlations` refits it without retraining
  ([handoffs/profit-engine.md](handoffs/profit-engine.md) §5.3).
- **The pair mix**, what the pair table and the game simulation each count for in an entry's
  correlations, refits nightly in `reflect` after the finished games are replayed
  (`training/pair_mix.py`): each new game's pairs are judged against both estimates and summed
  into `data/runtime/pair_mix.parquet`, and every scoring run solves the weights from that file.
  It is written on prod where it is read, and `sync_from_prod.sh` brings it to the dev box. A
  league with no evidence reads its pair table alone. The file's first rows are past seasons
  replayed once on the dev box and copied to prod
  ([handoffs/pair-correlation.md](handoffs/pair-correlation.md) §5, "The mix").
- **The game simulation's tables** refit weekly inside `reflect` where one is due
  (`simulation.refit_due`), and inside `meditate` after the pair model's. Each simulated
  league's `refit` (`simulation.LEAGUES`) brings its store of played games, and the NFL's
  weather history, up to date and writes `data/leagues/{league}/sim_tables.json`. The NFL's
  takes about three minutes on the dev box and the NBA's under two, most of each the pilot
  games its home edge, book weight and spreads are read off ([simulation.md](simulation.md)
  §8.5). Both sync modes send the weekly table. A due refit in `reflect` can still
  rebuild a missing or outdated table.
- **Game lines** use the same whole-league pass. The game score fit writes under
  `data/models/` for each league. The NFL engine refreshes drive summaries before the score fit, and both sync modes send those summaries. After the engine refit, the simulation fit reads
  halftime and final scores, paired sportsbook quotes and the pre-calibration means
  that `prophecize` records in `data/runtime/sim_scores.parquet`. The runtime pull
  includes the public pregame boards and their forecast timestamps. Both full and
  league-scoped sends include the `<LEAGUE>_game*` models and calibration history.

The consensus, spread and pair fits have a committed file under `data/config/` of the same
name as their first table (`book_consensus.json`, `game_line_spread.json`,
`pair_correlation.json`): a box reads it until its own job-written file exists, so a
league's first pair table ships by commit and every refit after it by the sync. The
simulation has none: a box without a table logs a warning on each platform's stamp and
prices no `Sim Prob` for that league until `reflect`, which finds the missing table due,
fits it. A box new to the NFL also wants a copy of another box's
`data/leagues/nfl/weather_history.parquet`: a refit tops up only 200 calls a night and fits
the weather on whatever the file holds, none of it where there is no file. A box new to the
WNBA wants its store backfilled before its first table: the fit reads four years of games
and the nightly fetch reaches back to 2025-10-01 only, so `refit` is refused, naming the
backfill command, until `sportstradamus admin backfill-play-by-play --league WNBA` has run
(1,615 games; from a copy of saved payloads with `--from-files`, two minutes and no
request). Its table also reads the NBA's on the same box for the play shares
([simulation.md](simulation.md) §11).

`reflect` also collects what two players' play shares in each finished NBA and NHL
game (`stats/pair_links.py`) into `data/leagues/{league}/pair_links.parquet`: one
request a game the store lacks, about 20 seconds a night for both leagues (0.75 s an NBA
game, stats.nba.com's spacing; 0.5 s an NHL game). A box's first run would fetch every game
since 2025-10-01, about 35 minutes, so a run starts no new game after five minutes and the
backfill spreads over its first week of nights, newest games first. `--skip-update` skips it.
The league history sync includes this store. `meditate` also fills missing games
after each league's gamelog update, since its pair refit reads the NHL's store and the dev box
runs no `reflect`. The same request fills the simulation's play-by-play stores
([simulation.md](simulation.md) §11, §12), so a game either store lacks is fetched: a box whose
simulation store is empty spends the five minutes on about 400 games a night, held in memory
until the pass ends (about 0.7 MB an NBA game), until it has caught up. MLB and the WNBA
have the simulation's store alone. In season the same pass asks the stats API for each
finished MLB game's `playByPlay` (§13), a second apart, about 15 games a night. The WNBA's
come off stats.wnba.com, which stops answering for some minutes after about 600 requests in a
row whatever their spacing: a pass that meets it gives the league up for the night after three
failed games and takes it up again the next. To fill one at once:
`sportstradamus admin backfill-play-by-play --league NHL` (or `NBA`, `MLB`, `WNBA`), newest
games first; with `--from-files DIR` it reads payloads already saved and asks the league for
nothing.

`reflect` also runs the game simulation's nightly steps
([simulation.md](simulation.md) §5, §6):

- `simulation.update` stores the games each simulated league played: the NFL's reads the
  season's nflverse play-by-play anew, a few seconds. `--skip-update` skips it.
- `monitor.replay_finished` replays each finished game once its posted lines are graded, for
  at most 10 minutes a night (about 2.6 seconds a game on the dev box), into
  `data/runtime/sim_replay/`. A box's first nights work through the games since 2026-11-13.
- `pair_mix.keep_evidence` judges the newly replayed games' pairs for the pair mix (above).
- `simulation.refit_due` refits a table where one is due: weekly, once the week's games are
  stored, or after a push that wants a new layout. It adds the settings it chose to
  `data/runtime/sim_fits.parquet`. `--skip-update` skips it.
- `simulation.prewarm` simulates the games whose stored simulation fell behind, as far
  ahead as each league's boards post its players (the NFL's next seven days, the NBA's
  next day), about 1.8 seconds an NFL game and 3 an NBA one: 44 seconds for the 24 games of
  an eight-day NFL window from an empty store, 5 seconds when nothing changed.
- `health.check`, the run's last step, judges drift and plumbing into
  `data/runtime/sim_health.parquet`, which Lab Diagnostics draws
  ([simulation.md](simulation.md) §6.1).

A step that fails for a league is logged, recorded in `data/runtime/sim_failures.parquet`
and costs no other. `sync_from_prod.sh` brings these runtime files to the dev box with the
rest of `data/runtime/`.

Before the health check it grades every pillar on the EV fit's settled window
(`blend/pillar_scores.py`, about 7 seconds on prod's history) into
`data/runtime/pillar_scores.parquet` and `pillar_calibration.parquet`, which Lab Diagnostics
draws ([handoffs/three-pillars.md](handoffs/three-pillars.md) §4.2). Written on prod where it
is read; `sync_from_prod.sh` brings both to the dev box with the rest of `data/runtime/`.

The stored simulations live in `data/runtime/sim_draws/`, about 3 MB an NFL game and 5 MB
an NBA one (36 MB for a 13-game NFL slate), and a game's file is deleted once its date
passes. Each box keeps its own:
`sync_from_prod.sh` leaves the directory out.

Both sync scripts read where prod is from `.prod.env` at the project root of the box that runs
them. The file is gitignored, since the repo is public, and a script stops without it:

```bash
PROD_SSH="${PROD_SSH:-<user>@<host>}"
PROD_DIR="${PROD_DIR:-<repo-dir on prod>}"
```

The dev box's own crontab holds one line: the weekly pull of production's archive,
runtime outputs and collector snapshots (`scripts/sync_from_prod.sh`), so nothing
prod prunes (feature-log partitions, history rows) is lost before dev has a copy.

```cron
30 6 * * 1 cd <repo-dir> && { date -u +"start \%FT\%TZ"; PATH=<home>/.local/bin:/usr/bin:/bin flock -n /tmp/sportstradamus-sync-from-prod.lock timeout 2h scripts/sync_from_prod.sh; echo "exit=$?"; } >> logs/sync_from_prod.log 2>&1
```

Monday 06:30 CDT falls after `reflect` and before the first
`confer`, so the weekend's games arrive before the Monday reads. `timeout` bounds
the prod-side archive flock, which has no timeout of its own. After a green sync
the script keeps the newest 3 `archive.duckdb.bak-*` copies (`merge-archives` writes
one per sync, about 2.5 GB each) and deletes the rest; an older crontab line that
prunes them itself still works. The line skips `run_job.sh`, whose
self-deploy pull would move the dev checkout. A Monday with no `start` line in the
log means WSL was not running at 06:30: run the line by hand. The fold step can
leave `banned_combos.json` and `parlay_rake.json` modified in the checkout; review
them before they are committed.

That sync carries every league at once: the models mirror deletes any prod model
file the dev box lacks, and `book_weights.json`, `stat_calibration.json` and
`model_stats.{parquet,csv}` each hold every league's entries. When it would
carry a league that is not ready (its `--dry-run` lists every league's files;
a retrain may still be running), send the ready league alone:

```bash
scripts/sync_to_prod.sh --league NFL --dry-run   # proof and file list; writes nothing on prod
scripts/sync_to_prod.sh --league NFL             # send
```

`--league` copies prod's three shared files down, replaces only that league's
entries with the dev box's, and prints the proof: per league, how many entries
differ from prod's copy, which only the named league may. It then sends the
league's `models/<LEAGUE>_*` files, the merged shared files, the league's
`corr_*` files and, for MLB, the two comp tables. It deletes nothing on prod (a
model file the dev box no longer has stays until a full sync), sends no
collector snapshots, and refuses to send when the proof fails or a shared file
changed on prod after it was copied down. Send between board runs, after one
`prophecize` logs `OK` and well before the next starts, so no run reads half a
send.

A send that changes what a served model knows (a new input, target, anchor or `book_pull`
value) gets a line in `data/config/model_changes.json`, committed with the push that follows
it: `{"league": "NFL", "date": "<first game date the changed models score>", "note": "..."}`.
From that date the EV fit reads the league's served legs with a second model weight that earns
credit fast ([handoffs/profit-engine.md](handoffs/profit-engine.md) §5.1). The routine weekly
retrain gets no line: a change that is not real costs noise while it is earned.

Every file a send replaces is kept on prod in
`~/league-send-backup/<LEAGUE>-<UTC stamp>/`, laid out like the data folder, so
one command run on prod puts them all back:
`cp -a <that folder>/. <repo-dir>/src/sportstradamus/data/`. The send prints the
folder before it writes and the whole command as its last line. A send that
stops partway is finished by running it again. To take back several sends, run
their commands newest first. A file a send added rather than replaced (the
model of a cell prod never had; its line in the send's output reads
`<f+++++++++`) stays after the undo; delete it by hand.

## Dashboard as a service

Run the dashboard under systemd with the module-form entry point — it survives
`poetry install` re-registrations, which console-script stubs do not:

```ini
[Service]
User=<runtime-user>
WorkingDirectory=<repo-dir>
ExecStart=poetry run python -m sportstradamus dashboard
Restart=always
RestartSec=5
```

The dashboard is the only long-lived process in the system, and every cron job
self-deploys before it runs, so prod code routinely moves under a running
dashboard. Streamlit re-execs page scripts on each rerun but never re-imports
`sys.modules`, so a pulled page meets helper modules and config loaders from
before the pull — surfacing as an `ImportError` on a symbol that exists only in
the new module, or a `KeyError` on a config key the new schema dropped.

`run_job.sh` therefore restarts the unit whenever a pull moves anything under
`src/sportstradamus/`, logging `PULL_RESTART`: the pages import past `dashboard/`
(the Model tab redraws the board's curve through `blend/fit_curve`), so a pull
that moves only those modules would leave the old ones drawing. Two things must
line up:

- `DASHBOARD_UNIT` names the unit (default `sportstradamus-dashboard.service`);
  set it empty to skip the restart.
- The cron user needs a passwordless restart, since the wrapper runs unattended:

  ```
  # /etc/sudoers.d/sportstradamus-dashboard, mode 0440
  sportstradamus ALL=(root) NOPASSWD: /usr/bin/systemctl restart sportstradamus-dashboard.service
  ```

  The rule is pinned to the literal command, so the unit name here and in
  `DASHBOARD_UNIT` must match exactly. Validate with `visudo -cf` before it
  takes effect. A failed restart logs `PULL_WARN reason=dashboard_restart_failed`
  and never blocks the job.

## Incident recovery

Quick checks when collection or serving looks wrong:

- **Governor decisions**: `grep -h "budget decision" logs/*/confer.jsonl | tail -20`
  — per run: `tiers`, props `allowed`, `gameline` leagues, `reason`, `per_slot`,
  `game_credits`, `remaining`. A live league missing from `gameline` means the
  close-lines floor itself is breached; missing from `allowed` for more than a day
  means the morning's share cannot reach it — check its ledger cost vs the morning's
  `per_slot` (its day share). The ledger's `kind` tells the runs apart: `morning`,
  `broad`, `close_lines`, and `morning_games`, `broad_games`, `backfill_games` for
  per-game markets.
- **Last paid props run per league** (from the ledger):
  `jq -r 'select((.kind=="broad" or .kind=="morning") and .endpoint=="event_odds" and .cost>0) | [.league,.ts] | @tsv' src/sportstradamus/data/runtime/odds_api_usage.jsonl | sort -k2 | awk '{last[$1]=$2} END {for (l in last) print l, last[l]}'`
- **What the backfill bought**:
  `grep -hE "surplus:|credits spent|STOP|call failed" logs/reflect.log | tail` — one
  `surplus:` line per plan (credits remaining, the leftover granted, the dates
  it covers and the most they can cost), then the credits the job spent. A date
  with a failed Odds API call fails the job and stays unbought, so the next
  cycle starts there. One that fails every cycle blocks the walk and pays for
  its earlier calls each time: read the log for the call that fails, and to give
  the date up, add it to `archive/backfill_progress.json` under the job's key. The
  early-window pull logs `early windows:` (dates left, credits spare) and one line per
  date it bought.
- **NHL comp profile raises "lack the season sums"**: a stored gamelog row predates the
  per-game moneypuck sums. Dev: `sportstradamus admin backfill-gamelog --league NHL` (re-fetches
  every lacking game, ~1.5 s each). Prod heals its running season inside the hourly NHL update.
- **NHL report columns blank on old rows** (faceoffs taken, power-play / short-handed time,
  power-play shots and share): the hourly update fills only the last two weeks.
  `sportstradamus admin backfill-gamelog --league NHL --reports [--season N]` fills history from
  the NHL stats service (100 rows a request: ~13 min a season). It rewrites the gamelog, so on
  prod run it in a gap with no `prophecize`. `--dry-run`, for either league, counts the rows
  and games a run would fill, fetching and writing nothing.
- **MLB pitch columns blank on old rows** (`PITCH_COLUMNS`, `stats/mlb_pitch.py`): the update
  writes them only for the games it logs. `sportstradamus admin backfill-gamelog --league MLB
  [--season N]` re-reads Savant's game feed for every lacking game, a second apart (~3.3 s a game:
  2.3 hours a season, about 7 hours for the 7,400 games of 2024-26), writing the gamelog after
  each season; a stopped run resumes in the season it stopped in. On prod, run it while MLB is out
  of season or in a gap with no `prophecize`.
- **Withheld cell still serving**: the dev box's `meditate` prunes withheld
  pickles, and the next full `scripts/sync_to_prod.sh` removes them from prod
  (`--league` never deletes); a volume denominator in `VOLUME_STATS` keeps its
  pickle, no warning. Either way the cell's quoted offers serve the book consensus
  ([ship_gate.md](ship_gate.md) `withheld`); another pickle still on disk logs a
  "withheld but pickle on disk" warning. To prune immediately:
  `poetry run python -c "from sportstradamus.helpers.io import prune_model_pickle; print(prune_model_pickle('WNBA','PRA'))"`
- **Served cell failing fresh gates**: `meditate` only warns (SHIP-GATE
  WARNINGS table at the end of the run) — demotion is manual: flip the cell to
  `shipped: "withheld"`, or `sportstradamus ship config --branch devel --prune`.
- **Diverged dispersion fit**: serving logs "dispersion_cal … pinned at its fit
  bound" and serves the unscaled shape; retrain the cell to clear it.
- **`prophecize` pings FAIL**. The ping names the failed stages.
  A league whose `update <league>` failed sits that run out (`stats/live.py`): its lines
  are archived, the other leagues are scored, and the run exits 1 once its snapshots are
  written. It is not scored on the cached gamelog, because the day's schedule arrives
  only with an update. A failed `score <app>` or `entries <app>` sits that app out
  beside the other app's board. If `fit curves` fails or neither app scores, the last
  board and ledger pool stay in place. Both entry searches and publication are skipped.
  `archive write` runs whatever failed before it, so the run's DFS lines are kept. An NFL
  schedule fetch that fails is the exception: the update does not raise, keeps the
  stored gamelog and leaves that run's new rows to the next run (log line
  `Failed to fetch NFL schedule data`), and NFL is scored that hour without the
  day's schedule: every player away, no weekday (under 1 % of any NFL model's
  |SHAP|).
- **`reflect` pings FAIL**: the ping names the failed stages, and every stage after a
  failed one still ran unless it needs that one's output (a failed `grade history` skips
  each stage that reads history). A league whose `update <league>` failed is graded on its
  stored gamelog. A due upkeep stage that failed or was skipped runs again the next night.
- **A ledger stage fails** when the latest board is over two hours old or the paper
  selection fails. Check the publish and entry replay board stages. After a fresh
  publish, retry with `sportstradamus bet ledger-commit --run-slot morning` (use
  `afternoon` from 17:00 Central). Replaying a committed board adds nothing; on a board
  still over two hours old the command says to run `prophecize` and exits 1.
- **Whole league unfit to serve** (retrain in flight, schema break): prefix the
  cron line with `SPORTSTRADAMUS_HOLD_LEAGUES=NFL` (comma-separated for several).
  `league_is_live` then reports the league idle, so `prophecize` skips it while
  still archiving its DFS lines, and the ledger and `bet pickem`, which search its
  scored records, have none of the league's; `confer`'s fetches and `vigil` are
  unaffected. Clear it by removing the prefix — effective next tick, nothing to
  deploy. The hold also stops the league's gamelog `update()` in `prophecize`; the
  nightly `reflect` job still runs it, so the gamelog stays current through a hold.
  Keep it off `meditate --league All` lines: that loop honors the same gate.

## Related runbooks

- [merge_archives.md](merge_archives.md) — reconcile the production and dev odds
  archives when they drift apart.
- [dashboard_remote_access.md](dashboard_remote_access.md) — keep the dashboard
  always-on and reachable tailnet-only, without exposing it to the internet.
