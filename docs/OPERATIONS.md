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
  sportstradamus meditate        # retrain stale models, then scripts/sync_to_prod.sh
```

League activity — which leagues `confer` polls and `prophecize`/`meditate` update —
is derived automatically from the Odds API events feed, so season starts and ends
need no manual edits. The feed's opening night is captured once a season, when a
league comes back from an off-season (more than 60 days between games), and is kept
through breaks and idle spells. `Stats.adopt_feed_opener` (run by `Stats.update`, and by
`meditate --full-rebuild` after `load()`) adopts it as the season start only when it
falls more than 300 days after the hand-set `season_start` constant in the
Stats class: a nearer one was captured inside the season the constant already
names, and the constant stands. To force a gamelog update in the offseason, set
`SPORTSTRADAMUS_FORCE_UPDATE=1`.

Pre-season is never priced: a game dated before the feed's opening night for its
league is archived and not scored (`_in_season_markets` in `model/serve.py`).
A new NBA season reads the newest earlier `player_data/NBA/nba_players_<season>.csv`
seed, with a warning in the log, until `ctg-fetch` writes that season's own file
(or the export is dropped in by hand).

## Recommended Cron

All jobs run through [`scripts/run_job.sh`](../scripts/run_job.sh), which adds a
per-job `flock` (an overlapping run of the same job is skipped), a self-deploy
`git pull` before each job (restarting the dashboard when that pull moves its
code — see [Dashboard as a service](#dashboard-as-a-service)), a shared archive
lock (DuckDB allows one writer; `close-lines` takes it itself, below), and Healthchecks.io
start/fail/success pings. Each job pings
`HEALTHCHECK_URL_<JOB>` (the job name uppercased, `-` → `_`; e.g. `close-lines`
→ `HEALTHCHECK_URL_CLOSE_LINES`), falling back to the shared `HEALTHCHECK_URL`.

Every ping carries a `?rid=` run ID and a body opening `job=<job> host=<host>
status=…`; failures append the exit code and a tqdm-stripped log excerpt, and a
lock timeout names the jobs that were running instead. Give every job its own
check (schedule type cron, the job's cron line, timezone America/Chicago, grace
above the job's longest lock wait plus run) and point its `HEALTHCHECK_URL_<JOB>`
at it — with one shared UUID any job's success still marks the check alive, so a
job that fails every run stays invisible.

Replace `<repo-dir>` with the checkout's absolute path: cron's shell reads a
leftover `<repo-dir>` as an input redirect, and the line never runs.

```cron
20 8-20 * * *          <repo-dir>/scripts/run_job.sh prophecize
5 8,11,14,17,20 * * *  <repo-dir>/scripts/run_job.sh confer
45 8 * * *             ARCHIVE_LOCK_TIMEOUT=2400 <repo-dir>/scripts/run_job.sh ledger-commit --run-slot morning
45 14 * * *            ARCHIVE_LOCK_TIMEOUT=2400 <repo-dir>/scripts/run_job.sh ledger-commit --run-slot afternoon
# 0 1 * * 5            <repo-dir>/scripts/run_job.sh meditate   # off: models train dev-side (below)
0 2 * * *              <repo-dir>/scripts/run_job.sh reflect
*/10 11-23,0-1 * * *   <repo-dir>/scripts/run_job.sh close-lines
0 4 1 * *              <repo-dir>/scripts/run_job.sh gate-status
0 10 * * 3             <repo-dir>/scripts/run_job.sh fp-fetch
30 7 * 11-12,1-4 1     <repo-dir>/scripts/run_job.sh ctg-fetch
0 5 1 * *              <repo-dir>/scripts/run_job.sh headshots
15 4 28-31 * *         <repo-dir>/scripts/run_job.sh odds-backfill --league NFL --markets 'yards,qb yards' --start 2024-09-05 --end 2026-10-04 --dates-from 'Moneyline,rushing yards'
```

| Job | Cadence | Purpose |
|---|---|---|
| `prophecize` | hourly, 8am–8pm | score offers, write dashboard snapshots and the forward captures (below) |
| `confer` | 5 slots/day | broad odds/props fetch; the credit governor decides which leagues each slot fetches |
| `ledger-commit` | 2×/day (morning + afternoon) | simulated-bettor ledger commit (policy: [handoffs/sim-bettor-ledger.md](handoffs/sim-bettor-ledger.md) §10) |
| `meditate` | off on prod | retrain models — runs dev-side weekly; `scripts/sync_to_prod.sh` sends the results (below) |
| `reflect` | nightly 2am | grade history, profit-sim + calibration summaries + simulated-bettor ledger, the money table, the EV fit's table, the sportsbook weights, the NBA's and NHL's play-by-play links and the game simulation's nightly steps (below) |
| `close-lines` | every 10 min, game hours | closing-line capture for games starting in 5–25 min; no-op tick when nothing is due or spooled |
| `gate-status` | monthly | Gate-2 promote/demote PR against `main`; needs `gh` auth and `HEALTHCHECK_URL_GATE_STATUS` |
| `fp-fetch` | Wed 10am (NFL season) | Fantasy Points endpoint snapshots; needs a fresh session cookie and `HEALTHCHECK_URL_FP_FETCH` |
| `ctg-fetch` | Mon 7:30am, Nov–Apr | Cleaning the Glass NBA player tables, regular season to date; needs a CTG cookie in `creds/keys.json` and `HEALTHCHECK_URL_CTG_FETCH` |
| `headshots` | monthly | refresh the player-headshot cache the constellation card draws; needs `HEALTHCHECK_URL_HEADSHOTS` |
| `odds-backfill` | 4:15am, days 28–31 | buy odds history with the credit cycle's leftover: acts on the cycle's last day only, newest date first, and makes no API call once its range is held; needs `HEALTHCHECK_URL_ODDS_BACKFILL` |

Forward capture (per-poll): `prophecize` also stores every Underdog feed and lobby
line it polled, with its state, at
`data/runtime/underdog_capture/{lines,matches}/date=<UTC date>/HHMMSS.parquet` on
every run (`get_ud(capture_dir=…)`, no extra request), then reads each pill the
feed points at for its per-line entry counts (`entry_counts/`, ~70 requests after
the board's own, under a 90 s budget) and refreshes the lineup-status decode. Each run
also stores, under `data/runtime/lineups/<league>/`, the MLB and NHL starters its league
updates read (no extra request) and, with the NBA live, stats.nba.com's daily lineups while a
tip is within 2 h; under `data/runtime/weather/<league>/`, Open-Meteo's forecast for each
NFL and MLB game of the next seven days (one request per league; MLB adds a statsapi
schedule read); and under `data/runtime/injuries/<league>/`, ESPN's injury list for all
five leagues (one request each). [data_collectors.md](data_collectors.md) (Forward
capture collectors) covers what each file holds, how a reader joins it
and how a failure surfaces.
`scripts/sync_from_prod.sh` carries the directories down with the rest of
`data/runtime` (update mode, nothing to add).

Couplings to keep in sync:

- The number of `confer` slots must match `broad_slots_per_day` in
  `data/config/odds_api_budget.json` (currently 5). Fewer real slots than the
  config claims underspends the monthly credit budget; more overspends it.
- `close-lines` is the per-game data floor and is never throttled by the
  governor — don't widen its hours without re-checking the credit budget.
- Every job but `close-lines` holds the shared archive lock for its whole run,
  including ones like `gate-status` that never read the archive, which is why
  `gate-status` sits at 4am rather than inside `reflect`'s ~1.5 h hold from 2am.
  `ledger-commit` fires at :45, as the 8:20 and 14:20 `prophecize` runs end (17-35 min),
  and queues behind a long one, so its lines raise `ARCHIVE_LOCK_TIMEOUT` from 15 to
  40 min. It holds the lock about 25 minutes itself, so the 9:20 and 15:20 runs start
  late when it runs long.
- The minutes follow the games: starts fall on the hour or the half hour and a run
  publishes its board once, at its end. `prophecize` at :20 lands it about a quarter of
  an hour before the :00 starts, and `confer` at :05 puts a fresh sportsbook poll in
  front of that run. History records a row only when its board went out at least five
  minutes before the game, so a run that lands later than that records nothing for the
  game. Move either minute only with the reads in
  [handoffs/profit-engine.md](handoffs/profit-engine.md) §7 (M1) in hand.
- `close-lines` runs a few seconds but must not queue behind those holds, or the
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
- The headshot cache is per-box and gitignored, so `headshots` runs on the dev box
  and the prod box independently and is deliberately absent from `sync_to_prod.sh`'s
  `COLLECTOR_RELS` — don't "fix" that omission by adding it.
- Season starts/ends never require cron edits: idle leagues cost one free
  events call per broad run, and `prophecize`/`meditate` skip them.
- `odds-backfill` pays from the key `confer` and `close-lines` poll with. The
  governor hands every spendable credit to props by the reset, so no credit is
  idle on its books and the job takes only what
  `helpers/odds_budget.py:backfill_allowance` grants: on the cycle's last day,
  the balance above the governor's reserve and above a whole day of broad runs
  at their last-week rate (padded by `floor_safety_factor`). Cron cannot name a
  month's last day, so the line fires on days 28–31 and each earlier morning
  costs one free quota probe. It sits at 4:15am to clear `reflect`.
  `run_job.sh` holds the paying key and the leftover-only flags, because the
  same pull without `--surplus-only` buys its whole range at once; the cron line
  only names the pull. The job walks back from `--end`, so what is held is one
  unbroken block. `--dates-from` names two markets because a 49ers game leaves
  no `Moneyline` rows ([handoffs/honest-receipts.md](handoffs/honest-receipts.md)):
  the second market seeds the dates that team played alone, and every date is
  priced one game above the archive's count. A bought run therefore leaves
  credits over, and the job plans again on the live balance until the next date
  no longer fits. Why this pull and what follows it are in
  [handoffs/nfl-ship15-recovery.md](handoffs/nfl-ship15-recovery.md) §6. Its
  resume file, `archive/backfill_progress.json`, is per box: the same pull run
  by hand on another box buys the dates twice. The rows reach the dev box by the
  usual archive pull ([merge_archives.md](merge_archives.md)).

`export-line-movement` is **not** in the crontab either, because `prophecize`
already writes `current_line_movement.parquet` on every run — the Board's move
column tracks the hourly pipeline by default. Schedule it only to refresh that
snapshot between `prophecize` runs: it re-derives the movement from the archive
against the offers already on disk, so it costs one archive read and no scrape.

```cron
50 8-20 * * *          <repo-dir>/scripts/run_job.sh export-line-movement
```

Keep it off `prophecize`'s `:20` minute — it takes the same archive lock.

The dev-side collector `savant-fetch` (MLB) is **not** in the prod crontab — it
runs on the dev box beside the manual weekly `meditate`, then
`scripts/sync_to_prod.sh` uploads the models, the gitignored serving artifacts
(`book_weights.json`, `stat_calibration.json`, `model_stats.{parquet,csv}`,
per-league `corr_*` files with the pair model's `corr_pairs.json`, MLB's two Savant
comp tables — see the script header), and its snapshots
(snapshots additive, never `--delete`). The models mirror skips
`data/models/prior/` and the script never sends `data/test_sets/`: the superseded
model files and test sets a retrain keeps stay on the box that trained them
(`training/prior_models.py` in [ARCHITECTURE.md](ARCHITECTURE.md)). Training runs dev-side this way, so prod's
`meditate` cron line stays commented out — the two workflows would overwrite
each other's models and serving artifacts.
`savant-fetch` is a `run_job.sh` case, so scheduling it (with
`HEALTHCHECK_URL_SAVANT_FETCH` set) is possible. See [data_collectors.md](data_collectors.md).
The two history pulls, `fetch weather-history` and `fetch injury-history`, are
dev-side too and have no cron line or `run_job.sh` case: run them by hand beside
`meditate` ([data_collectors.md](data_collectors.md), History pulls). Two exceptions
ride existing jobs: NBA's gamelog update refreshes the current season's per-game
absence lists on every `prophecize`, and the NFL simulation's weekly refit tops up its
weather history inside `reflect` (below).

Three fitted tables refit inside the recurring jobs, with no step of their own:

- **The book weights** behind the EV stamp's `Book Prob` refit nightly in `reflect`, after
  the EV fit's table (`book_consensus.refit`), into `data/runtime/book_consensus.json`. It grades each
  league's `ladder` quotes of its last 13 weeks of play with the gamelog `reflect` just
  updated, fetches the game starts the store lacks and takes about six seconds. The table is
  written on prod where it is read, so no sync carries it; `sync_from_prod.sh` brings it to
  the dev box with the rest of `data/runtime/`. History keeps the price each run stamped,
  so a refit moves only the offers scored after it
  ([handoffs/profit-engine.md](handoffs/profit-engine.md) §7, M1).
- **The pair model's tables** refit weekly inside `meditate`: a pass with no `--market`
  ends, once every league has trained, by refitting each league's table on the matrices it
  just refreshed (`training/pair_fit.py`; about 10 minutes for the five leagues, 7 of them
  MLB's at a 6.4 GB peak), into
  `data/leagues/{league}/corr_pairs.json`. `scripts/sync_to_prod.sh` sends it with the
  league's other `corr_*` files, in a full sync and in a `--league` send.
  `meditate --rebuild-correlations` refits it without retraining
  ([handoffs/profit-engine.md](handoffs/profit-engine.md) §5.3).
- **The game simulation's tables** refit weekly inside `reflect` where one is due
  (`simulation.refit_due`), and inside `meditate` after the pair model's. Each simulated
  league's `refit` (`simulation.LEAGUES`) brings its store of played games, and the NFL's
  weather history, up to date and writes `data/leagues/{league}/sim_tables.json`. The NFL's
  takes about two and a half minutes on the dev box, 95 seconds of it the 256 pilot games its
  home edge and book weight are read off. Each box fits its own: no sync carries the file
  ([simulation.md](simulation.md) §6, §9).

The first two have a committed file under `data/config/` of the same name as their first
table (`book_consensus.json`, `pair_correlation.json`): a box reads it until its own
job-written file exists, so a league's first pair table ships by commit and every refit
after it by the sync. The simulation has none: a box without a table logs a warning on each
platform's stamp and prices no `Sim Prob` for that league until `reflect`, which finds the
missing table due, fits it. A box new to the NFL also wants a copy of another box's
`data/leagues/nfl/weather_history.parquet`: a refit tops up only 200 calls a night and fits
the weather on whatever the file holds, none of it where there is no file.

`reflect` also collects what two players' play shares in each finished NBA and NHL
game (`stats/pair_links.py`) into `data/leagues/{league}/pair_links.parquet`: one
request a game the store lacks, about 20 seconds a night for both leagues (0.75 s an NBA
game, stats.nba.com's spacing; 0.5 s an NHL game). A box's first run would fetch every game
since 2025-10-01, about 35 minutes, so a run starts no new game after five minutes and the
backfill spreads over its first week of nights, newest games first. `--skip-update` skips it.
Each box that runs it keeps its own store; no sync carries it. `meditate` makes the same pull
after each league's gamelog update, since its pair refit reads the NHL's store and the dev box
runs no `reflect`.

`reflect` also runs the game simulation's nightly steps
([simulation.md](simulation.md) §5, §6):

- `simulation.update` stores the games each simulated league played: the NFL's reads the
  season's nflverse play-by-play anew, a few seconds. `--skip-update` skips it.
- `simulation.fill_history` prices the settled history rows no scoring run priced, newest
  runs first, for at most 15 minutes a night. A box's first nights work through the rows
  since 2026-11-13 (about half an hour of simulation for three weeks of NFL rows); after
  that it has nothing to do.
- `monitor.replay_finished` replays each finished game once its posted lines are graded, for
  at most 10 minutes a night (about 2.6 seconds a game on the dev box), into
  `data/runtime/sim_replay/`. A box's first nights work through the games since 2026-11-13.
- `simulation.refit_due` refits a table where one is due: weekly, once the week's games are
  stored, or after a push that wants a new layout. It adds the settings it chose to
  `data/runtime/sim_fits.parquet`. `--skip-update` skips it.
- `simulation.prewarm` simulates the games of the next seven days whose stored simulation
  fell behind, about 1.8 seconds a game: 44 seconds for the 24 games of an eight-day NFL
  window from an empty store, 5 seconds when nothing changed.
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

The stored simulations live in `data/runtime/sim_draws/`, about 22 MB a game (520 MB for
those 24 games), and a game's file is deleted once its date passes. Each box keeps its own:
`sync_from_prod.sh` leaves the directory out.

`ctg-fetch` (NBA) runs on prod like `fp-fetch`. Cleaning the Glass's regular-season
tables stop changing after April, so the line covers November through April;
October is left out because the page's answer for a season with no games is
unverified. Monday 7:30 falls after `reflect`'s archive-lock hold and before the
first `confer` and `prophecize` runs, so it never queues (it takes the shared lock
like every job but `close-lines`). It needs the CTG cookie in prod's
`creds/keys.json` and `HEALTHCHECK_URL_CTG_FETCH` set; see
[cleaningtheglass.md](cleaningtheglass.md). Besides the snapshots it rewrites the
season's `nba_players_<season>.csv` roster seed in place, which the next `prophecize`
update reads. The weekly `sync_from_prod.sh` brings both to the dev box.

The dev box's own crontab holds one line: the weekly pull of production's archive,
runtime outputs and collector snapshots (`scripts/sync_from_prod.sh`), so nothing
prod prunes (feature-log partitions, history rows) is lost before dev has a copy.

```cron
30 6 * * 1 cd <repo-dir> && { date -u +"start \%FT\%TZ"; PATH=<home>/.local/bin:/usr/bin:/bin flock -n /tmp/sportstradamus-sync-from-prod.lock timeout 2h scripts/sync_from_prod.sh && ls -1 archive/archive.duckdb.bak-* | head -n -3 | xargs -r rm -fv --; echo "exit=$?"; } >> logs/sync_from_prod.log 2>&1
```

Monday 06:30 CDT falls after `reflect` and `odds-backfill` and before the first
`confer`, so the weekend's games arrive before the Monday reads. `timeout` bounds
the prod-side archive flock, which has no timeout of its own. After a green sync
the line keeps the newest 3 `archive.duckdb.bak-*` copies (`merge-archives` writes
one per sync, about 2.5 GB each) and deletes the rest. It skips `run_job.sh`, whose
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
  `remaining`. A live league missing from `gameline` means the close-lines floor
  itself is breached; missing from `allowed` for more than a day means the
  starvation escape isn't firing — check its ledger cost vs `per_slot × slots`.
- **Last paid props run per league** (from the ledger):
  `jq -r 'select(.kind=="broad" and .endpoint=="event_odds" and .cost>0) | [.league,.ts] | @tsv' src/sportstradamus/data/runtime/odds_api_usage.jsonl | sort -k2 | awk '{last[$1]=$2} END {for (l in last) print l, last[l]}'`
- **What the backfill bought**:
  `grep -hE "surplus:|credits spent|STOP|call failed" logs/odds-backfill.log | tail` — one
  `surplus:` line per plan (credits remaining, the leftover granted, the dates
  it covers and the most they can cost), then the credits the job spent. A date
  with a failed Odds API call fails the job and stays unbought, so the next
  cycle starts there. One that fails every cycle blocks the walk and pays for
  its earlier calls each time: read the log for the call that fails, and to give
  the date up, add it to `archive/backfill_progress.json` under the job's key.
- **NHL comp profile raises "lack the season sums"**: a stored gamelog row predates the
  per-game moneypuck sums. Dev: `sportstradamus admin backfill-gamelog --league NHL` (re-fetches
  every lacking game, ~1.5 s each). Prod heals its running season inside the hourly NHL update.
- **NHL report columns blank on old rows** (faceoffs taken, power-play / short-handed time,
  power-play shots and share): the hourly update fills only the last two weeks.
  `sportstradamus admin backfill-gamelog --league NHL --reports [--season N]` fills history from
  the NHL stats service (100 rows a request: ~13 min a season). It rewrites the gamelog, so on
  prod run it in a gap with no `prophecize`.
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
- **`prophecize` pings FAIL but a board was written**: grep its log for
  `update failed` and `failed this run`. A league whose gamelog update raised sits
  that run out (`stats.load_live_leagues`): its lines are archived, the other
  leagues are scored, and the run exits 1 once its snapshots are written. It is not
  scored on the cached gamelog, because the day's schedule arrives only with an
  update. `bet pickem` drops the league the same way and only logs it. An app whose
  scrape, scoring or search raised sits the run out the same way, beside the other
  app's board; fit curves that fail leave every offer its own price and no Projection
  (`prediction.scoring.score_platforms`). An NFL
  schedule fetch that fails is the exception: the update does not raise, keeps the
  stored gamelog and leaves that run's new rows to the next run (log line
  `Failed to fetch NFL schedule data`), and NFL is scored that hour without the
  day's schedule: every player away, no weekday (under 1 % of any NFL model's
  |SHAP|).
- **`ledger-commit` pings FAIL but entries were committed**: grep its log for
  `failed this slot`. An app whose scrape, scoring or search raised sits the slot out
  and the other app's entries commit; fit curves that fail leave the entries on each
  offer's own price. Re-running the slot adds nothing, since each replicate already drew
  in it. `bet pickem` builds its app's entries when only the other app or the curves
  failed, and fails when its own app did.
- **Whole league unfit to serve** (retrain in flight, schema break): prefix the
  cron line with `SPORTSTRADAMUS_HOLD_LEAGUES=NFL` (comma-separated for several).
  `league_is_live` then reports the league idle, so `prophecize` and
  `bet pickem` skip it while still archiving its DFS lines; `confer` and
  `close-lines` are unaffected. Clear it by removing the prefix — effective next
  tick, nothing to deploy. The hold also stops the league's gamelog `update()` in
  those two jobs; the nightly `reflect` job still runs it, so the gamelog stays
  current through a hold.
  Keep it off `meditate --league All` lines: that loop honors the same gate.

## Related runbooks

- [merge_archives.md](merge_archives.md) — reconcile the production and dev odds
  archives when they drift apart.
- [dashboard_remote_access.md](dashboard_remote_access.md) — keep the dashboard
  always-on and reachable tailnet-only, without exposing it to the internet.
