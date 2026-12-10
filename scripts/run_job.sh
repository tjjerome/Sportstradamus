#!/usr/bin/env bash
# Wrapper for cron-driven Sportstradamus pipelines.
#
# Usage:
#   run_job.sh <job> [extra args passed through to the underlying command]
#
# Jobs, one per cadence, each with a time limit (all dispatch through `python -m sportstradamus`):
#   prophecize   hourly: the board                          20 min
#   confer       a few times a day: odds, props, ledger     10 min
#   reflect      nightly: grading, refits, due upkeep        3 h
#   meditate     weekly, by hand on dev: training            8 h
#   vigil        every 10 min: closing lines                 5 min
# The rest of the case map is the old cron names, kept while a crontab still calls them;
# each now also runs as a stage of reflect or confer (docs/OPERATIONS.md).
#
# Time limits:
#   SPORTSTRADAMUS_JOB_DEADLINE (epoch seconds) tells the job when its limit passes; past it
#   helpers/stages.py starts no optional stage. A run that ends past its limit pings /fail
#   (status=overran); one still going at twice its limit is killed (status=killed).
#   scripts/stage_summary.sh opens every ping body with the run's failed, skipped,
#   unfinished and slowest stages.
#
# Environment (optional):
#   HEALTHCHECK_URL_<JOB>   per-job healthchecks.io URL (e.g. HEALTHCHECK_URL_PROPHECIZE)
#   HEALTHCHECK_URL         fallback URL used if the per-job one is unset
#   SPORTSTRADAMUS_DIR      project root (default: parent of this script)
#   LOG_DIR                 log directory (default: $SPORTSTRADAMUS_DIR/logs)
#   ARCHIVE_LOCK_TIMEOUT    seconds to wait for the shared archive lock (default: 900)
#   GIT_PULL                set 0 to skip the pre-job devel pull (default: 1)
#   DASHBOARD_UNIT          systemd unit to restart when a pull moves dashboard
#                           code (default: sportstradamus-dashboard.service; set
#                           empty to skip the restart)
#
# Healthchecks pings:
#   Every ping carries a `?rid=` run ID and a body whose first line is
#   `job=<job> host=<host> status=…`, so an alert names its own job and its own
#   elapsed time even when several HEALTHCHECK_URL_<JOB> share one check UUID.
#
# Concurrency model:
#   - Per-job flock (-n): a second invocation of the *same* job is skipped.
#   - Pull flock (-n): only one job pulls devel at a time; concurrent jobs skip
#     the pull and run the checkout as-is. A failed pull never blocks the job.
#   - Shared archive flock (-w): every job but vigil serializes on the DuckDB
#     archive so they don't fight over the single-writer lock. A queued job waits up to
#     ARCHIVE_LOCK_TIMEOUT seconds, then logs FAIL_LOCK and exits 75 (EX_TEMPFAIL).
#     vigil takes the same lock from Python around its archive write alone, and
#     leaves what it fetched spooled for its next tick when the lock stays busy.
#
# Exit codes: propagates the wrapped command's exit code.

set -u
set -o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_DIR="${SPORTSTRADAMUS_DIR:-$(dirname -- "$SCRIPT_DIR")}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"
LOCK_DIR="${LOCK_DIR:-/tmp}"
DASHBOARD_UNIT="${DASHBOARD_UNIT:-sportstradamus-dashboard.service}"

if [[ $# -lt 1 ]]; then
    echo "usage: $(basename "$0") <prophecize|confer|reflect|meditate|vigil> [args...]" >&2
    exit 64
fi

JOB="$1"
shift

# Module form (python -m) never consults console-script stubs, so a job that
# fires mid-`poetry install` can't hit a half-written entry point.
UMBRELLA=(poetry run python -m sportstradamus)
# The old cron names' limit: generous, since each ran unbounded before.
LIMIT_S=7200
case "$JOB" in
    prophecize)   CMD=("${UMBRELLA[@]}" prophecize); LIMIT_S=1200 ;;
    confer)       CMD=("${UMBRELLA[@]}" confer); LIMIT_S=600 ;;
    reflect)      CMD=("${UMBRELLA[@]}" reflect); LIMIT_S=10800 ;;
    meditate)     CMD=("${UMBRELLA[@]}" meditate); LIMIT_S=28800 ;;
    vigil | close-lines) CMD=("${UMBRELLA[@]}" vigil); LIMIT_S=300 ;;
    gate-status)  CMD=(bash "$SCRIPT_DIR/gate_status_update.sh") ;;
    fp-fetch)     CMD=("${UMBRELLA[@]}" fetch fp run) ;;
    ctg-fetch)    CMD=("${UMBRELLA[@]}" fetch ctg run) ;;
    headshots)    CMD=("${UMBRELLA[@]}" fetch headshots) ;;
    ledger-commit) CMD=("${UMBRELLA[@]}" bet ledger-commit) ;;
    # The paying key and the leftover-only flags live here, not on the cron line: the
    # same pull without --surplus-only buys its whole range at once on the key live
    # polling spends.
    odds-backfill)
        CMD=(poetry run python -m sportstradamus.scripts.backfill_historical_odds
            --key-name odds_api_plus --props-only --newest-first --surplus-only)
        ;;
    *)
        echo "unknown job: $JOB" >&2
        exit 64
        ;;
esac
CMD+=("$@")

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${JOB}.log"
LOCK_FILE="$LOCK_DIR/sportstradamus-${JOB}.lock"
ARCHIVE_LOCK_FILE="$LOCK_DIR/sportstradamus-archive.lock"
ARCHIVE_LOCK_TIMEOUT="${ARCHIVE_LOCK_TIMEOUT:-900}"
# A run still going at twice its limit is hung, not slow.
KILL_AT_S=$((2 * LIMIT_S))
# Time for a terminated job to exit before it is killed outright.
KILL_GRACE_S=60
PULL_LOCK_FILE="$LOCK_DIR/sportstradamus-git-pull.lock"
# Nightly-folded dashboard modifier corrections dirty these two tracked files;
# they are reproducible from HEAD + data/runtime/modifier_overrides.json, so
# the pull path resets them and re-folds after (see pull_devel).
MODIFIER_CONFIGS=(
    src/sportstradamus/data/config/banned_combos.json
    src/sportstradamus/data/config/parlay_rake.json
)

# Resolve the healthcheck URL: per-job override wins, fall back to the shared one.
job_upper="$(echo "$JOB" | tr '[:lower:]-' '[:upper:]_')"
hc_var="HEALTHCHECK_URL_${job_upper}"
HC_URL="${!hc_var:-${HEALTHCHECK_URL:-}}"

# Pairs this run's /start with its own terminating ping. Without it healthchecks
# times the run from whichever job pinged /start last, so a shared check reports
# some other job's elapsed time on our failure.
RUN_ID="$(cat /proc/sys/kernel/random/uuid)"
HC_TAG="job=$JOB host=${HOSTNAME%%.*}"

ping_hc() {
    local suffix="$1" body="${2-}"  # "" for success, "/fail" for failure, "/start" for start
    [[ -z "$HC_URL" ]] && return 0
    printf '%s' "$body" | curl -fsS --max-time 10 --retry 3 --data-binary @- \
        -o /dev/null "${HC_URL}${suffix}?rid=${RUN_ID}" || true
}

# The logs are mostly tqdm carriage-return frames, so a raw tail is one
# unreadable progress bar. Split on \r and drop the frames.
log_excerpt() {
    tail -c 262144 "$LOG_FILE" | tr '\r' '\n' \
        | grep -vE 'it/s\]|s/it\]|\?it/s\]' | tail -n 40
}

# Names the live jobs when we lose the archive lock — the holder is one of
# them, and "waited 900s" alone doesn't say who starved us.
running_jobs() {
    local lock name found=()
    for lock in "$LOCK_DIR"/sportstradamus-*.lock; do
        name="${lock##*/sportstradamus-}"
        name="${name%.lock}"
        case "$name" in archive | git-pull | "$JOB") continue ;; esac
        flock -n "$lock" true 2>/dev/null || found+=("$name")
    done
    echo "${found[*]:-none}"
}

log() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >>"$LOG_FILE"
}

pull_devel() {
    (
        if ! flock -n 7; then
            log "PULL_SKIP job=$JOB reason=pull_in_progress"
            exit 0
        fi
        git checkout -- "${MODIFIER_CONFIGS[@]}" >>"$LOG_FILE" 2>&1 || true
        # What this pull moved, not the checkout's last move: HEAD@{1} still names
        # the previous deploy on every later job, which restarted the dashboard
        # at each one.
        local before pulled
        before=$(git rev-parse HEAD)
        if ! git pull --ff-only origin devel >>"$LOG_FILE" 2>&1; then
            log "PULL_WARN job=$JOB reason=pull_failed action=run_existing_checkout"
            exit 0
        fi
        pulled=$(git diff --name-only "$before" HEAD)
        # A pull that moves the dependency set must sync the venv before the
        # job runs, or the checkout imports against stale packages.
        if grep -qE '^(pyproject\.toml|poetry\.lock)$' <<<"$pulled"; then
            if poetry install --no-interaction >>"$LOG_FILE" 2>&1; then
                log "PULL_INSTALL job=$JOB ok"
            else
                log "PULL_WARN job=$JOB reason=poetry_install_failed"
            fi
        fi
        # Re-apply overlay corrections onto the fresh configs; entries devel
        # now carries are pruned from the overlay.
        if poetry run python -m sportstradamus.scripts.fold_modifier_overrides --prune \
            >>"$LOG_FILE" 2>&1; then
            log "PULL job=$JOB ok"
        else
            log "PULL_WARN job=$JOB reason=fold_failed"
        fi
        # The dashboard is the only long-lived process, so a pull that moves any
        # module or config it reads leaves it serving the sys.modules it imported
        # before the pull. Its pages import beyond dashboard/: the Model tab
        # redraws the board's curve through blend/fit_curve.
        if [[ -n "$DASHBOARD_UNIT" ]] \
            && grep -qE '^src/sportstradamus/' <<<"$pulled"; then
            if sudo systemctl restart "$DASHBOARD_UNIT" >>"$LOG_FILE" 2>&1; then
                log "PULL_RESTART job=$JOB unit=$DASHBOARD_UNIT ok"
            else
                log "PULL_WARN job=$JOB reason=dashboard_restart_failed"
            fi
        fi
    ) 7>"$PULL_LOCK_FILE"
}

run() {
    log "START job=$JOB cmd=${CMD[*]} limit=${LIMIT_S}s"
    ping_hc "/start" "$HC_TAG status=start
cmd=${CMD[*]}"

    local start_ts duration offset summary verdict status=0
    # This run's own lines, so the summary never reads an earlier run's stages.
    offset=$(stat -c %s "$LOG_FILE")
    start_ts=$(date +%s)
    # No stdin: a job run by hand from a terminal must not stop at a prompt (a collector's
    # curl prompt on a lapsed cookie) whose text goes to the log, unseen.
    SPORTSTRADAMUS_JOB_DEADLINE=$((start_ts + LIMIT_S)) \
        timeout --kill-after="$KILL_GRACE_S" "$KILL_AT_S" "${CMD[@]}" </dev/null >>"$LOG_FILE" 2>&1 \
        || status=$?
    duration=$(($(date +%s) - start_ts))
    summary=$(tail -c +$((offset + 1)) "$LOG_FILE" | bash "$SCRIPT_DIR/stage_summary.sh")

    if [[ $status -eq 124 || $status -eq 137 ]]; then
        verdict=killed
    elif [[ $status -ne 0 ]]; then
        verdict=fail
    elif [[ $duration -gt $LIMIT_S ]]; then
        verdict=overran
    else
        verdict=ok
    fi
    log "${verdict^^} job=$JOB duration=${duration}s limit=${LIMIT_S}s exit=$status"
    if [[ $verdict == ok ]]; then
        ping_hc "" "$HC_TAG status=ok duration=${duration}s limit=${LIMIT_S}s
$summary"
    else
        ping_hc "/fail" "$HC_TAG status=$verdict duration=${duration}s limit=${LIMIT_S}s exit=$status
$summary
log=$LOG_FILE
--- last 40 log lines ---
$(log_excerpt)"
    fi
    return $status
}

cd "$PROJECT_DIR"

# flock -n: bail immediately if a previous run of this same job is still going.
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    log "SKIP job=$JOB reason=already_running"
    exit 0
fi

# Self-deploy: refresh the checkout from devel before running (GIT_PULL=0 to
# skip). Never blocks the job — a failed pull runs the existing checkout.
[[ "${GIT_PULL:-1}" == "1" ]] && pull_devel

# Shared archive lock: serialize against any other job touching the DuckDB
# archive so we don't crash on DuckDB's single-writer constraint. Wait up to
# ARCHIVE_LOCK_TIMEOUT seconds for the holder to finish. vigil takes this lock
# itself, around its archive write only: a 2-second job queued behind a 20-minute
# prophecize misses the games it exists to capture.
case "$JOB" in
    vigil | close-lines) ;;
    *)
        exec 8>"$ARCHIVE_LOCK_FILE"
        wait_start=$(date +%s)
        if ! flock -w "$ARCHIVE_LOCK_TIMEOUT" 8; then
            waited=$(( $(date +%s) - wait_start ))
            log "FAIL_LOCK job=$JOB reason=archive_lock_timeout waited=${waited}s"
            ping_hc "/fail" "$HC_TAG status=fail_lock waited=${waited}s
$JOB never started: gave up waiting for the shared DuckDB archive lock.
jobs running: $(running_jobs)"
            exit 75  # EX_TEMPFAIL
        fi
        wait_end=$(date +%s)
        wait_duration=$((wait_end - wait_start))
        [[ $wait_duration -gt 1 ]] && log "WAIT job=$JOB archive_lock_wait=${wait_duration}s"
        ;;
esac

run
