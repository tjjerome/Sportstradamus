# Merging two odds archives

The odds archive (`archive/archive.duckdb`) lives on two machines — the production
server (continuously appending today's odds via `confer`, and history through
`reflect`'s `odds backfill` stage) and a dev machine (where by-hand historical backfills run). They
drift apart: each holds observations the other lacks.

`sportstradamus admin merge-archives` reconciles them losslessly. The archive is
append-only time-series (the same observation key recurs with different `observed_at`
timestamps), so the merge is a **set-union** over `odds`, `lines` and `ladder`: every
observation in either database is kept, and only duplicates collapse. `lines` and
`ladder` dedup on the full row; `odds` dedups on the observation identity (every column
but the derived `under_prob` / `line` quote, whose populated value is kept). No
observation is ever dropped, and distinct timestamps for the same key both survive.

`ladder` is optional — a snapshot taken off a box predating its schema merges with the
ladder step skipped, reported as `ladder: skipped`. It is also the expensive table
(~22.5M rows), so an in-place merge's peak disk grows by roughly its size.

The source archive is opened read-only and never modified. The target is rebuilt in
place — with a timestamped `.bak-<epoch>` written first — unless `--output` sends the
union to a new file instead.

## Pull production into dev

This is the usual direction: fold the server's live rows into the dev machine.

1. **Snapshot production consistently.** DuckDB holds an exclusive file lock for the
   lifetime of a connection, so a plain `cp` during a `confer`/`prophecize` run can copy a
   torn database. Take the snapshot while holding the same archive flock the cron wrapper
   uses, which guarantees no job is mid-write:

   ```bash
   flock /tmp/sportstradamus-archive.lock \
       cp archive/archive.duckdb /tmp/prod_archive_snapshot.duckdb
   ```

   A clean shutdown leaves no `archive.duckdb.wal` sidecar — the single file is
   self-contained and safe to copy. If a `.wal` exists outside the flock, a writer is
   active or crashed; wait for the flock before copying.

2. **Ship it to dev:**

   ```bash
   scp prod:/tmp/prod_archive_snapshot.duckdb /tmp/
   ```

3. **Dry-run, then merge.** The target defaults to dev's `archive/archive.duckdb`, and a
   backup is written automatically before any in-place change:

   ```bash
   sportstradamus admin merge-archives --source /tmp/prod_archive_snapshot.duckdb --dry-run
   sportstradamus admin merge-archives --source /tmp/prod_archive_snapshot.duckdb
   ```

   The dry-run prints how many rows each table would gain. The real run reports the same
   counts and rebuilds the tables sorted, so read-time zone-map pruning stays effective.

## Round-trip back to production

The merge is union-based and idempotent, so folding dev's now-complete archive back into
production loses nothing. Snapshot dev, ship it to the server, and run the same command
there with dev's snapshot as `--source`. Re-running on already-merged data is a no-op.

## Options

| Option | Effect |
|---|---|
| `--source FILE` | Archive to merge FROM (read-only, never modified). Required. |
| `--target FILE` | Archive to merge INTO, rebuilt in place. Defaults to `$SPORTSTRADAMUS_ARCHIVE_DB` or `archive/archive.duckdb`. |
| `--output PATH` | Write the union to a new file and leave both inputs untouched. |
| `--dry-run` | Report row counts only; write nothing. |
| `--no-backup` | Skip the pre-merge `.bak-<epoch>` copy of the target. |

The command takes the shared archive flock itself (the lock `scripts/run_job.sh` holds
for every cron job but `vigil`, which takes it around its archive write), so it
waits for a running cron and fails after 15 minutes. A `--source` or `--target` that names
no file is refused before the wait. Run it
bare: wrapped in `flock` on the same lock file, it waits out its own timeout against the
wrapper's hold and then fails.
