#!/usr/bin/env bash
# Pull production's odds archive, runtime outputs, simulated-bettor ledger and
# player/team collector snapshots down to this dev machine and fold them in
# losslessly. Run from
# the dev box whenever you want to sync up (`meditate --sync` runs it first):
#
#   scripts/sync_from_prod.sh             # full sync
#   scripts/sync_from_prod.sh --dry-run   # print the commands without running them
#
# The prod archive is snapshotted under prod's archive flock (so the copy is
# never torn mid-write), pulled here, then merged into dev's archive via
# `merge-archives` (which backs up dev's archive first and never drops the
# local backfill). The runtime parquet/json outputs, plus the player_data/
# and team_data/ collector snapshot dirs — most importantly FantasyPoints'
# weekly NFL pulls, a prod-only cron dev has no way to regenerate
# independently (see docs/data_collectors.md) — all rsync in update mode
# (added / refreshed, never deleted). Dashboard modifier corrections riding
# in with the runtime files are folded into dev's committed configs (review
# + commit the dirty files). player_data/ and team_data/ pull whole-directory
# rather than scoped like `sync_to_prod.sh`'s push side — safe here because
# this pull direction never --deletes, so no prod-only sibling file is ever
# at risk, and future CTG (NBA) / Savant (MLB) snapshots land automatically
# with no script change needed. Every ssh/rsync uses a connect timeout so a
# powered-off prod fails fast instead of hanging.
#
# Environment. The repo is public, so where prod is lives in the gitignored .prod.env at the
# project root (docs/OPERATIONS.md), which the script reads:
#   PROD_SSH             ssh target for prod, user@host  (required)
#   PROD_DIR             prod project root               (required)
# Optional overrides:
#   SSH_CONNECT_TIMEOUT  seconds before giving up if prod is off (default: 15)
#   RSYNC_TIMEOUT        per-transfer I/O timeout in seconds      (default: 120)
set -euo pipefail

SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-15}"
RSYNC_TIMEOUT="${RSYNC_TIMEOUT:-120}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
LOCAL_DIR="$(dirname -- "$SCRIPT_DIR")"

# shellcheck source=/dev/null
[[ -r "$LOCAL_DIR/.prod.env" ]] && source "$LOCAL_DIR/.prod.env"
: "${PROD_SSH:?not set: put PROD_SSH and PROD_DIR in $LOCAL_DIR/.prod.env}"
: "${PROD_DIR:?not set: put PROD_SSH and PROD_DIR in $LOCAL_DIR/.prod.env}"

DRY_RUN=0
case "${1:-}" in
    -n | --dry-run) DRY_RUN=1 ;;
    "") ;;
    *)
        echo "usage: $(basename "$0") [-n|--dry-run]" >&2
        exit 64
        ;;
esac

ARCHIVE_LOCK="/tmp/sportstradamus-archive.lock"
# Archive backups kept after a sync: a few weeks to roll back to, ~7.5 GB of disk.
KEEP_BACKUPS=3
SNAPSHOT="/tmp/sportstradamus_prod_snapshot.duckdb"
# Data dirs pulled additively (update mode, never delete; see header).
PULL_RELS=(
    "src/sportstradamus/data/runtime"
    "src/sportstradamus/data/player_data"
    "src/sportstradamus/data/team_data"
    "data/ledger"
)
# Left on prod: the stored simulated games (docs/simulation.md). Each box simulates its own,
# a week of them is hundreds of MB, and this pull never deletes what prod has pruned.
PULL_EXCLUDES=(--exclude='/sim_draws/')
SSH_OPTS=(-o "ConnectTimeout=$SSH_CONNECT_TIMEOUT" -o BatchMode=yes)
RSYNC_SSH="ssh -o ConnectTimeout=$SSH_CONNECT_TIMEOUT -o BatchMode=yes"

# Echo every command; run it unless we're in --dry-run.
run() {
    printf '+ %s\n' "$*"
    [[ "$DRY_RUN" -eq 1 ]] && return 0
    "$@"
}

echo ">> sync_from_prod: $PROD_SSH:$PROD_DIR -> $LOCAL_DIR"
[[ "$DRY_RUN" -eq 1 ]] && echo ">> DRY RUN (no changes)"

# 1. Fail fast if prod is off / off the LAN / outbound ssh not set up.
if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '+ %s\n' "ssh ${SSH_OPTS[*]} $PROD_SSH true"
elif ! probe_err="$(ssh "${SSH_OPTS[@]}" "$PROD_SSH" true 2>&1)"; then
    if [[ "$probe_err" == *"Permission denied"* ]]; then
        echo "ERROR: prod refused non-interactive auth at $PROD_SSH." >&2
        echo "       This script needs key-based ssh (BatchMode rejects password prompts)." >&2
        echo "       Set it up once:  ssh-keygen -t ed25519   # if you have no key" >&2
        echo "                        ssh-copy-id $PROD_SSH" >&2
    else
        echo "ERROR: prod unreachable at $PROD_SSH (is it on? on the LAN? outbound ssh set up?)" >&2
        echo "       ssh: $probe_err" >&2
    fi
    exit 1
fi

# 2. Snapshot prod's archive under its flock so the copy is consistent against
#    prod's run_job.sh crons. Local-side expansion of the paths is intended.
# shellcheck disable=SC2029
run ssh "${SSH_OPTS[@]}" "$PROD_SSH" \
    "flock $ARCHIVE_LOCK cp '$PROD_DIR/archive/archive.duckdb' '$SNAPSHOT'"

# 3. Pull the snapshot down.
run rsync -a --partial --timeout="$RSYNC_TIMEOUT" -e "$RSYNC_SSH" \
    "$PROD_SSH:$SNAPSHOT" "$SNAPSHOT"

# 4. Pull the PULL_RELS dirs (update mode, never delete dev-only files).
#    Runtime files are written atomically on prod and periodically refreshed;
#    player_data/team_data collector snapshots are written atomically once per
#    season/week and never touched again — both guarantee a live read never
#    catches a partial write. The ledger is the exception: its entries/*.jsonl
#    files are appended, and a copy caught mid-append is replaced by the next
#    pull, because prod's newer mtime wins under -u. The ledger lives only on
#    prod, so this pull is its one copy off the box.
for rel in "${PULL_RELS[@]}"; do
    run mkdir -p "$LOCAL_DIR/$rel"
    run rsync -au "${PULL_EXCLUDES[@]}" --timeout="$RSYNC_TIMEOUT" -e "$RSYNC_SSH" \
        "$PROD_SSH:$PROD_DIR/$rel/" "$LOCAL_DIR/$rel/"
done

# Meditate also reads the histories that reflect and prophecize extend. Leave fitted
# tables and tracked configs alone. A newer local backfill wins under -u.
league_dir=src/sportstradamus/data/leagues
run mkdir -p "$LOCAL_DIR/$league_dir"
run rsync -au --prune-empty-dirs --timeout="$RSYNC_TIMEOUT" -e "$RSYNC_SSH" \
    --include='*/' --include='season_tables/***' --include='players.json' \
    --exclude='corr_*' --include='*.parquet' --exclude='*' \
    "$PROD_SSH:$PROD_DIR/$league_dir/" "$LOCAL_DIR/$league_dir/"

# 5. Fold prod's rows into dev's archive losslessly. Run from the repo root so
#    merge-archives' default relative target resolves to dev's archive. Module
#    form avoids needing a fresh `poetry install` to register the entry point.
cd "$LOCAL_DIR"
run poetry run python -m sportstradamus.scripts.merge_archives --source "$SNAPSHOT"

# 5b. Fold dashboard-captured modifier corrections (modifier_overrides.json
#     rode in with data/runtime/ above) into dev's committed configs, pruning
#     entries devel already carries. May leave banned_combos.json /
#     parlay_rake.json dirty — review and commit them.
run poetry run python -m sportstradamus.scripts.fold_modifier_overrides --prune

# 6. Clean up the temp snapshots (remote and local).
# shellcheck disable=SC2029
run ssh "${SSH_OPTS[@]}" "$PROD_SSH" "rm -f '$SNAPSHOT'"
run rm -f "$SNAPSHOT"

# 7. merge-archives backs dev's archive up on every sync, about 2.5 GB a copy: keep the
#    newest KEEP_BACKUPS and delete the rest.
#    The stamps are fixed-width epoch seconds, so the glob's order is oldest first.
shopt -s nullglob
backups=("$LOCAL_DIR"/archive/archive.duckdb.bak-*)
if ((${#backups[@]} > KEEP_BACKUPS)); then
    for old in "${backups[@]:0:${#backups[@]}-KEEP_BACKUPS}"; do
        run rm -f "$old"
    done
fi

echo ">> sync complete."
