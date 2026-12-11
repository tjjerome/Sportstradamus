# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## Writing code in this repo — applies every session

This is a solo-maintained project. Every abstraction, fallback, and helper is
something **one person** has to understand and fix later, often months from now.
The default is *less code*, not more. Match the codebase you find; do not impose
textbook patterns over it. The rules in this section are binding on their own —
they do not depend on you having opened another file first.

**Avoid over-engineering.** Only make changes that are directly requested or
clearly necessary for the task. Keep solutions simple and focused.

* **Scope.** Don't add features, refactor, or make "improvements" beyond what was
  asked. A bug fix does not need the surrounding code cleaned up. If you notice
  unrelated work worth doing, say so — don't just do it.
* **Defensive coding.** Don't add error handling, fallbacks, or validation for
  scenarios that can't happen. Trust internal code and framework guarantees. Catch
  only the specific exceptions you can actually handle and let everything else fail
  loud — a clean traceback beats a swallowed error. No bare `except:`. Python is
  EAFP: prefer `try`/act over pre-checking conditions that are almost always true,
  and don't sprinkle `hasattr`/`getattr`-with-default to paper over our own code.
* **Edge cases.** Handle what the task names and what demonstrably occurs in this
  project's data. Ask before writing code for speculative inputs.

**Don't narrate code with comments.** Over-commenting is the most common tell of
machine-written code and the fastest way to make a file tiring to read.

* Comments explain **why**, never **what**. Delete any comment that just restates
  the line under it (`# increment counter`, `# loop over the rows`).
* No section-divider banners and no `# Note:` / `# Important:` spam. Flag a real
  gotcha when one exists; otherwise stay quiet.
* Docstrings go on public functions, classes, and modules only, and only when they
  add something the signature doesn't. Don't add docstrings, comments, or type
  annotations to code you didn't otherwise change. (See STYLE_GUIDE.md for the
  ratchet — D1xx is being lifted file by file, not back-filled in bulk.)

**Prefer a few deep functions over many thin ones.** A coherent 40-line function
beats six 7-line fragments you have to read together to follow one thought.

* A function must earn its name with real logic. No wrappers that only rename and
  forward a call, and no build-and-invoke thunks (`def main(): _build_cli()()`): name
  the command at module level and point the entry point at it (`module:command`). Keep
  a single logical operation within ~3 layers of our own calls.
* No new class where a function does the job. No factory / strategy / config-object /
  dependency-injection scaffolding unless **three** real implementations already
  need it (rule of three). Build for today's task, not a hypothetical future one.

**Reuse before you write.** Duplicated logic is the largest measured source of
drift in AI-assisted codebases.

* Before writing a utility, grep `helpers/` and the relevant package for one that
  already exists, and use it. `sportstradamus.helpers` is the shared home (see the
  package table below).
* Don't reimplement the standard library or our existing stack. Reach for
  `itertools`, `collections`, `pathlib`, and vectorized pandas/numpy/polars before
  hand-rolling a loop.
* Find the same logic in two places? Consolidate it — don't copy it a third time.
* **Any parallelism must be justified.** Per-league / per-grain blocks that look
  alike are not automatically fine: if they encode the *same* knowledge,
  consolidate (base-class method, shared helper, or a store parameterized by the
  differing values). A block may stay parallel only when it is the *same shape
  over genuinely different knowledge* — e.g. league-specific physical constants —
  and consolidating would force a banned pure-forwarder; then it carries an
  explicit `# pylint: disable=duplicate-code` pragma with a one-line rationale.
  The blocking `tests/golden/test_no_duplicate_code.py` gate fails on any
  unjustified clone (pylint R0801).

**Type hints in moderation.** Annotate public signatures and module boundaries;
skip the obvious locals. Avoid `Any` — model real structures with `dataclass`,
`TypedDict`, or `Protocol`. Don't build elaborate generics where a concrete type
reads fine.

## Mandatory reading — do this first

Before touching any code, read these documents once:

1. **[CONTRIBUTING.md](CONTRIBUTING.md)** — contribution workflow: how to make changes,
   how to add a league or market — plus **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**
   for the package map, data flow, and where to find things. Required reading. Not optional.
2. **[docs/STYLE_GUIDE.md](docs/STYLE_GUIDE.md)** — formatting, naming, docstrings, type
   hints, dead-code rules. Cite sections by number in commits and comments.

If you skip these and make changes that violate the layout or style, you will be asked
to redo the work.

## General Rules

* Talk like caveman except when /writing-clearly-and-concisely overrides
* **Documentation: write to not drift.** Before editing any `.md`, skim
  [docs/STYLE_GUIDE.md §16](docs/STYLE_GUIDE.md). One canonical home per fact
  (cross-ref, don't restate); revise stale statements in place rather than layering
  new ones beside them; living docs describe current state. Changelogs stay short
  and caveman — one-line entries, newest-first, cap the recent few, detail in git;
  no dated narrative build-log blocks in the body. The `docs-style.py` hook nudges
  when an edit adds one.
* Use `click` over `argparse` for CLI args
* Long-running scripts: add a status bar with `tqdm`
* Money values are always `Decimal`, never `float`
* Program roadmap: [docs/sportstradamus_roadmap_v3.md](docs/sportstradamus_roadmap_v3.md)
  (swimlane index). Working a lane? Read its brief in `docs/handoffs/` first.
* **Multi-module work uses subagent-driven development by default.** When a
  task touches two or more modules, dispatch one subagent per module rather
  than serializing through the main session. The main session orchestrates,
  reviews diffs, and runs the quality gates. **One module per subagent** —
  the same scope discipline as the old "one module per session" rule, just
  parallelized. Single-module work stays in the main session; deviating from
  the per-subagent scope (e.g. one subagent touching two modules) needs an
  explicit reason recorded in the plan.
* Before claiming anything is "done", run `poetry run pytest tests/golden/`
  (now parallel via pytest-xdist), `poetry run pytest -m integration -n0`
  (fake-mode, no network; `-n0` because the integration suite is not xdist-safe),
  and `poetry run ruff check src/sportstradamus/`. All three must be clean.
* Dashboard banner/caption timestamp lines show only the timestamp. Do not append
  feature descriptions, announcements, or other text to them.
* **Dashboard UI work: read [DESIGN.md](DESIGN.md) first.** It holds the committed visual
  identity — FIXED design tokens mirrored in `.streamlit/config.toml` — plus the NEVER list
  that keeps the app from looking AI-generated (no default-red, no purple gradients, no
  Inter/Roboto, Material icons not emoji). Treat the FIXED tokens as inviolable and do not
  supplement them with your own defaults. The `design-lint` hook nudges live and
  `tests/golden/test_design_tokens.py` is the hard gate. The UX redesign spec (surfaces,
  slip rail, taxonomy, scars) is
  [docs/dashboard_ux_redesign.md](docs/dashboard_ux_redesign.md); the closed lane brief is
  [docs/archive/dashboard-ux.md](docs/archive/dashboard-ux.md).

## Agentic workflow conventions

These conventions pair with the hooks in `.claude/hooks/`.

* **The refactoring-specialist runs no pytest.** It refactors and runs `ruff`
  on its scope only. The main agent owns the single authoritative gate run —
  after the specialist returns, run `poetry run ruff check src/sportstradamus/`,
  `poetry run pytest tests/golden/`, and the integration command below, exactly
  once. If they fail, isolate cause via `git diff` of the specialist's changes.

* **Integration gate before a push.** The push-gate hook reads
  `.claude/.state/integration_green`. Run the authoritative integration suite as:
  `poetry run pytest -m integration -n0 && touch "$CLAUDE_PROJECT_DIR/.claude/.state/integration_green"`
  so a clean run clears the push prompt. Editing any `.py` afterward re-arms it.

* **Research-first.** Before building any `docs/handoffs/model_improvement_track.md`
  §8.2-flagged lever, or
  changing a distribution family / dispersion mechanism, dispatch the
  `research-analyst` subagent first and cite its `/tmp/researcher_*.md` brief.
  The research-gate hook enforces the discrete cases (a `shipped:` flip in
  `stat_meta.json`, edits to a distribution-family file in
  `.claude/research_gated.txt`); this convention covers the judgment calls a
  path matcher cannot see. To proceed without a brief on a gated edit, write a
  one-line justification to `.claude/.state/research_waiver`.

* **Session memory capture.** When a unit of work completes — notably before or
  at a push — offer to capture any durable, non-obvious, repeatable lesson to the
  memory dir in the standard format. Do not force a memory from every session.

## Judging model changes

* **The priced population is the validation set.** Keep or kill a candidate (a
  feature, a row rule, a fit change, a data source) by its error on held-out rows
  that match what we price live: props an app or sportsbook actually posted, at the
  posted line. The realized replay's `posted` rungs are that set exactly
  ([docs/ship_gate.md](docs/ship_gate.md), "The realized replay"); where the archive
  ladder holds no rungs, use held-out rows whose `QuoteAuthenticity` is `pickem` or
  `authentic`. Stand-in (`synthetic`) and `derived` lines are never priced, so a
  number over all held-out rows is a diagnostic, not a verdict. Report the mean
  error and the probability at the line (Brier) with intervals that resample whole
  game dates.
* **Agreement with the line is information, not a verdict.** Edge starts with
  representing the line accurately. Never discard a candidate because it moves the
  model toward the book ("hygiene", "it learns what the line knows"), and never keep
  one because it moves away; only its error on the priced population decides.
* **Error is the floor; the scoreboard decides above it.** Lower error at the posted
  line has not moved the money. A change that passes on error is kept only if its
  information weight on the rows it targets rises and its play's return does not
  fall, both read against the control on the same later dates
  ([docs/handoffs/profit-engine.md](docs/handoffs/profit-engine.md): §5.2 states the
  rule, §7 the scoreboard and how much of it is built).
* **Older verdicts predate this rule.** Many keep/kill calls made before it were
  judged on all held-out rows, on the offline gates, on what a candidate adds beyond
  the book, or on the recommended legs alone. Treat such a verdict as unverified:
  re-judge it on the priced population before building on it or citing it to rule a
  candidate out. [docs/gbdt_feature_study.md](docs/gbdt_feature_study.md) §15 lists
  the most exposed.

## Hard rules — these caused the last major refactor

The codebase was refactored from several 1,000–7,000 line monoliths into packages.
Do not undo that work:

* **No new monoliths.** If a file you are editing exceeds ~300 lines, stop and check
  whether you are adding to the right module. Consult docs/ARCHITECTURE.md §Package Map.
* **No back-compat shims.** The old `train.py`, `sportstradamus.py`, and `stats.py`
  shims have been deleted. Import from the canonical package paths:
  - Stats classes → `sportstradamus.stats`
  - Training pipeline → `sportstradamus.training`
  - Prediction pipeline → `sportstradamus.prediction`
  - The pillars → `sportstradamus.consensus`, `sportstradamus.model`,
    `sportstradamus.simulation`; their blend → `sportstradamus.blend`
  - Shared utilities → `sportstradamus.helpers`
* **No commented-out code.** Delete it; git history keeps it if it might return.
* **No orphan methods.** Before finishing any work that removes a caller, grep for all
  call sites of the affected method. Delete a method left with no caller, with the tests
  that only cover it, rather than leaving it to the next refactor's surprise pile. Git is
  the archive: `git log --diff-filter=D -- <path>` finds deleted code.
* **No magic numbers.** Named constants at module level with a one-line reason comment.
  See STYLE_GUIDE.md §9.
* **Dashboard never touches the DuckDB archive.** The Streamlit dashboard reads
  pre-computed parquet snapshots only (`data/runtime/`: `history.parquet`, the
  `parlay_hist/` day partitions, the `current_*` snapshots, `profit_sim_summary`,
  `calibration_summary`, `live_metrics_per_market`, `live_gap_per_cell`,
  `pillar_scores`, `pillar_calibration`, `sim_health`, `sim_fits` and its own `user_slips`;
  `data/training/model_stats.parquet` and `tail_scorecard.parquet`;
  each league's `gamelog.parquet` and
  `corr_market_summary.parquet`). DuckDB holds an
  exclusive file lock for the entire lifetime of any read-write connection;
  the dashboard is the only long-lived process in the system, so any archive
  connection it opens — even accidentally via a module-level `Archive()` in
  a transitively-imported module — blocks every cron job (prophecize, confer,
  vigil) that needs to write odds. If a dashboard page ever needs
  archive-derived data, export it to parquet from a cron job and read the
  parquet from the dashboard; do not query DuckDB directly. New dashboard
  pages must not import any module whose top-level code constructs
  `Archive()` — use `LazyArchive` from `sportstradamus.helpers` if a module
  needs an `archive` binding shared with the prediction or training pipelines.
  Pinned by `tests/golden/test_dashboard_no_archive_lock.py`.

## MANDATORY: run refactoring-specialist before any push, PR update, or review

This is not a suggestion. You MUST invoke the `refactoring-specialist` subagent
on every Python file you touched in the current session **before** any of:

1. `git push` to any remote
2. Calling any GitHub MCP tool that creates or updates a PR
3. Replying "done" on a task that edited Python sources
4. **Dispatching any code-review subagent** (`superpowers:code-reviewer`, the
   spec-compliance reviewer or code-quality reviewer in the subagent-driven
   development workflow, or any future review agent)
5. **Asking the user for review feedback** on Python edits (e.g., "does this
   look right?", "ready for your review", surfacing a diff for sign-off)

Triggers 4 and 5 exist because reviewers — human or subagent — should spend
their attention on substance, not style nits the refactoring-specialist
would have caught. Running it first compresses the review loop.

No exceptions for "small" edits, "obvious" fixes, doc tweaks that grazed a
`.py`, or tests-only changes. If you wrote to a `.py` file under
`src/sportstradamus/`, the subagent runs before any of the five gates above.

How to invoke:

* Use the `Agent` tool with `subagent_type: "refactoring-specialist"`.
* In the prompt, list every Python file you modified, created, or moved this
  session. The subagent refuses to scan the whole repo on its own; you must
  hand it the scope.
* Wait for its report. Do not push while it is still running.
* If it reverts any of your edits or flags a behavior risk per STYLE_GUIDE
  §18.9, address the items it raised — re-invoke if needed — before pushing.

Skipping this step is the single most common way Claude sessions ship code
that violates the style guide. The PR review will catch it and you will redo
the work. Just run the subagent.

The subagent definition lives at `.claude/agents/refactoring-specialist.md`.
Read it once per session so you know its scope and limits.

## Commands

```bash
# Install dependencies
poetry install
poetry run pre-commit install   # required once after clone

# Required once — puts `sportstradamus` on PATH, which is how every CLI example
# below is spelled. Dev tools (pytest, ruff) still go through `poetry run`.
ln -sf "$(poetry env info --path)/bin/sportstradamus" ~/.local/bin/sportstradamus

# CLI entry points
sportstradamus prophecize       # prediction pipeline → dashboard snapshots
sportstradamus confer           # fetch current odds/props
sportstradamus meditate         # train/retrain ML models
sportstradamus reflect          # historical parlay performance
sportstradamus dashboard        # Streamlit dashboard
sportstradamus simulate game NFL AWAY@HOME   # one game's simulation report (also: slate, validate)
sportstradamus bet pickem       # Underdog/Sleeper Power/Flex recommendations YAML
sportstradamus bet kelly        # re-size a recommendations YAML offline

# Quality gates — all three must pass before committing
poetry run ruff check src/sportstradamus/
poetry run pytest tests/golden/             # parallel via pytest-xdist (-n auto lives in addopts)
poetry run pytest -m integration -n0        # fake-mode end-to-end, no network; -n0: integration is not xdist-safe

# Dev-only diagnostic-script tests (zinb-routing, icc, tail-scorecard, feature-parity), excluded from the default loop
poetry run pytest -m diagnostics

# Regenerate CLI help snapshots after an intentional flag change
REGENERATE_SNAPSHOTS=1 poetry run pytest tests/golden/test_cli_help.py
```

Python 3.11 required. PyTorch CPU-only (2.9.1) via custom Poetry source.

## Production deployment

* **The remote server tracks `devel`, not `main`.** Cron pulls run against the
  `devel` branch — `main` is allowed to lag. Don't assume the production code
  matches `main`; check `devel` HEAD when reasoning about server behavior.
* **All cron jobs go through `scripts/run_job.sh`.** The wrapper adds:
  - per-job `flock -n` (a second invocation of the same job is skipped),
  - a self-deploy `git pull --ff-only origin devel` before each job (own
    `flock -n`; a failed pull runs the existing checkout; the two modifier
    configs are reset then re-folded from `modifier_overrides.json` with
    `--prune` so dashboard-captured corrections never block the pull;
    `GIT_PULL=0` skips),
  - a dashboard restart when that pull moves anything under `src/sportstradamus/`
    (the only long-lived process, so it otherwise serves pre-pull
    `sys.modules`, its pages' imports from `blend/` among them; unit from
    `DASHBOARD_UNIT`, empty to skip),
  - a shared archive `flock -w 900` held for the whole job (serializes against
    DuckDB's single-writer lock so jobs don't collide on `archive.duckdb`);
    `vigil` skips it and takes the lock itself around its archive write,
  - the job's time limit, exported as `SPORTSTRADAMUS_JOB_DEADLINE`: past it no
    optional stage starts, a run that ends late pings `/fail` (`overran`), and one
    still going at twice its limit is killed (`killed`),
  - Healthchecks.io `/start` / `/fail` / success pings whose body opens with the
    run's failed, skipped, unfinished and slowest stages (`scripts/stage_summary.sh`),
  - structured `START` / `OK` / `FAIL` / `OVERRAN` / `KILLED` / `WAIT` / `PULL` log
    lines per job.
* **One job per cadence, each run as named stages.** Hourly work goes in
  `prophecize` (20 min limit), a few times a day in `confer` (10 min), nightly in
  `reflect` (3 h), weekly in `meditate` (8 h, by hand on the dev box); `vigil`
  watches closing lines every 10 minutes. Add a step to the job of its cadence as a
  stage (`helpers/stages.py`), not as a new cron job: a stage that raises is logged
  and named in the job's alert, the stages after it still run, and one whose `needs`
  failed is skipped. Mark a stage `optional` when a late run should drop it; weekly
  and monthly upkeep is a `run_due` stage of `reflect`.
* **Production crontab** (run as `sportstradamus@<host>`): the canonical
  schedule, limits and optional stages live in [docs/OPERATIONS.md](docs/OPERATIONS.md).
  Key coupling: the number of confer slots must match `broad_slots_per_day`
  in `data/config/odds_api_budget.json`.

  `reflect` ends with the upkeep that has come due: the odds backfill every night
  (it acts on the credit cycle's last morning, buying historical odds on the live
  polling key with only what `odds_budget.backfill_allowance` calls leftover; the
  `backfill` block of `odds_api_budget.json` names the pull), the Fantasy Points
  fetch on Thursdays and the Cleaning the Glass fetch on Mondays November through
  April (session cookies in `creds/keys.json`: `docs/fantasypoints.md`,
  `docs/cleaningtheglass.md`), and on the 1st the gate-status PR and the headshot
  refresh. The Fantasy Points fetch walks the Data Suite endpoint catalog
  (`src/sportstradamus/data/config/fantasypoints_endpoints.json`) into
  `src/sportstradamus/data/{player,team}_data/NFL/{season}/week_NN/`; the Cleaning the Glass
  fetch snapshots the regular-season player tables to
  `src/sportstradamus/data/player_data/NBA/cleaningtheglass/{season}/{date}/` and
  rewrites that season's `nba_players_<season>.csv` roster seed in place.

  The gate-status PR promotes/demotes cells in `main`'s `stat_meta.json` based on
  live Gate-2 graduation (a human merges — `main` is the public branch); it needs
  `gh` authenticated on the box (`GH_TOKEN` or `gh auth`). On `devel`, ship
  promotions are one-line edits to `stat_meta.json` (`shipped: "withheld"` →
  `shipped: "devel"`) the human commits directly;
  `sportstradamus ship config --branch devel` only validates + summarizes.

  The Baseball Savant collector (MLB) is **dev-side**: `meditate`'s first stage on
  a pass with no `--market` that includes MLB. A full `scripts/sync_to_prod.sh` then pushes its
  date-stamped snapshots up (it also sends every league's models and serving files;
  `--league LEAGUE` sends one league and no snapshots — docs/OPERATIONS.md). The
  collectors share one framework (`sportstradamus.collectors`); `StatsNBA`/`StatsMLB`
  fold the snapshots in via the `_join_fp_*_features` hooks once each source's join
  schema is pinned. Canonical guide: `docs/data_collectors.md`.

  The simulated-bettor ledger commits inside `confer`, its morning slot at the first
  run after the day's first board and its afternoon slot at the first run at or after
  17:00, searching the scored offers `prophecize` left in
  `data/runtime/ledger_pool.parquet` rather than scoring the board again.

  `prophecize` and `vigil` both fire at `:20` during peak hours.
  vigil does not queue behind prophecize: it fetches on time, and while
  the archive is held its captures wait in `close_line_captures.json` for a
  later tick (docs/OPERATIONS.md, couplings).

## Package structure (canonical paths)

The old single-file modules no longer exist. Use these paths:

| What you need | Import from |
|---|---|
| `Stats`, `StatsNBA`, `StatsMLB`, `StatsNFL`, `StatsNHL`, `StatsWNBA` | `sportstradamus.stats` |
| `Archive`, `Scrape`, `fused_loc`, `get_ev`, config dicts | `sportstradamus.helpers` |
| `meditate` CLI, `report`, `correlate` | `sportstradamus.training` |
| `train_market` | `sportstradamus.training.pipeline` |
| `main` (prophecize) CLI, `process_offers`, `score_platform`, `find_correlation` | `sportstradamus.prediction.cli`, `.scoring`, `.correlation` (the package `__init__` re-exports nothing) |
| `model_prob`, `score_league` (the model pillar: LightGBMLSS serving) | `sportstradamus.model.model_prob`, `sportstradamus.model.serve` |
| `stamp`, `legs`, `games`, `update`, `fill_history`, `refit_due`, `prewarm`, `LEAGUES` (the simulation pillar: `Sim Prob` and `Sim Mean` off each game's 10,000 simulated box scores, the values behind them and each game's simulated lines; the NFL and the NBA; `monitor.replay_finished` and `health.check` are its nightly health check, [docs/simulation.md](docs/simulation.md)) | `sportstradamus.simulation` |
| `is_line`, `same_subject`, `lines_allowed` (team, matchup and game lines in the entry search) | `sportstradamus.prediction.team_legs` |
| `confer`, `get_props`, `get_moneylines` | `sportstradamus.moneylines` |
| `get_ud`, `get_sleeper` | `sportstradamus.books` |
| `posted_sides`, `play_record`, `entry_record` (the money tables) | `sportstradamus.plays` |
| `fit`, `score`, `picks`, `walk_forward` (EV's fitted win chance, and the board's picks by it) | `sportstradamus.blend.live_fit` |
| `stamp_records`, `price_curves` (every pillar's stamp and the fit's price per app, then every app's player offers repriced off their player-market's one curve) | `sportstradamus.blend.ev_stamp` |
| `curve`, `shares`, `stamp` (the fit's distribution, one per player-market: the pillars pooled and tilted to its offers' `Fit Prob`; its median is the board's Projection) | `sportstradamus.blend.fit_curve` |
| `fit` (the one tilt of a player-market's pool, to its offers' fitted chances) | `sportstradamus.blend.tilt` |
| `scores`, `calibration` (the pillars' nightly scorecard against the app's price) | `sportstradamus.blend.pillar_scores` |
| `stamp`, `fill_history` (the sportsbooks' weighted consensus at an offer's line) | `sportstradamus.consensus.book_stamp` |
| `fit`, `quote_weights`, `tables`, `refit` (the book weights behind that consensus) | `sportstradamus.consensus.book_consensus` |
| `correlation`, `tables` (the pair model: two legs' correlation by scope, role and market) | `sportstradamus.prediction.pair_correlation` |
| `fit`, `fit_share_slopes`, `fit_link_slopes` (the pair model's tables from settled pairs) | `sportstradamus.training.pair_table` |

Full per-submodule breakdown is in docs/ARCHITECTURE.md §Package Map.

## Architecture

### Data Pipeline

1. **Collection** (`books/`, `moneylines.py`): Scrapes Underdog and Sleeper directly
   (Underdog covers player props, team/game markets and alternate lines; endpoints,
   payloads, caching: [docs/underdog_api.md](docs/underdog_api.md)); fetches all other
   sportsbook props via the Odds API. Uses `Scrape` helper with ScrapeOps header
   rotation.
2. **Enrichment** (`stats/`): `Stats` subclasses fetch player game logs from league APIs
   (mlb-statsapi, nba-api, nfl-data-py), compute rolling features, and build KNN
   player-comparable feature sets.
3. **Training** (`training/`): `train_market` in `training/pipeline.py` builds feature
   matrices per market, tunes LightGBMLSS with Optuna, calibrates against bookmaker
   lines, and writes model pickles.
4. **Prediction** (`prediction/`): `prophecize` scores each app in its own stage
   (`scoring.score_platform`), then reprices them together; an app or curve that fails is
   logged and named in the job's alert, and the run publishes the rest and exits 1.
   `process_offers` sends a league's player lines to the
   model pillar (`model/serve.score_league` → `model_prob`) and its team, matchup and game
   lines to `score_team_offers` (the pricer's seam); `blend/ev_stamp.stamp_records` adds the
   consensus and simulation pillars and the fit's `Fit Prob` / `EV`, then
   `ev_stamp.price_curves` reads every app's player offers off their player-market's one
   distribution, whose median, `Fit Median`, is the board's Projection
   ([docs/handoffs/three-pillars.md](docs/handoffs/three-pillars.md));
   `find_correlation` builds the entries, and `persist.py` writes the parquet snapshots
   (`current_offers`, `history`) the Streamlit dashboard reads.

### Core Class Hierarchy

**`Stats`** (`stats/base.py`) → `StatsNBA`, `StatsWNBA`, `StatsMLB`, `StatsNFL`, `StatsNHL`

Key methods:
- `load()` / `update()` — load/fetch game logs from league APIs
- `get_training_matrix(market, cutoff_date=None)` — one frame per market: features,
  quote/provenance columns and the `Result` target
- `get_stats(market, offers, date)` — feature rows for every offer of one market
- `profile_market()` — aggregate stats for defense/offense profiling

**`Archive`** (`helpers/archive.py`): DuckDB singleton persisting odds at
`archive/archive.duckdb`. Three tables — `odds(league, market, game_date, entity, book, ev,
observed_at, under_prob, line)`, `lines(league, market, game_date, entity, line,
observed_at)` and `ladder(league, market, game_date, entity, book, line, p_over,
observed_at)` — no PRIMARY KEY (the PK index alone bloats the DB ~10× for this row count;
sorted-on-disk data + zone-map pruning give ~1 ms point lookups without it). Writes
accumulate in in-memory buffers (`_pending_odds`, `_pending_lines`, `_pending_ladder`) and
`Archive().write()` appends them: each poll keeps its `observed_at`, and readers take the
latest. Public methods: `get_ev`, `get_line` (sportsbook consensus line),
`get_reference_line` (that, else the entry's line of record), `get_composite_under_prob`,
`get_moneyline`, `get_total`, `get_team_market`, `get_team_market_map`, `get_team_quotes`,
`get_book_line_histories`, `get_ladder_rungs`, `get_ladder_dates`, `get_pregame_rungs`,
`get_training_book_quotes`,
`get_training_quote_inputs`, `get_ev_line_inputs`, `to_pandas`, `add_dfs`, `add_ladder`,
`merge_player_books`, `set_team_books`, `write`.

**`Scrape`** (`helpers/scraping.py`): HTTP client with ScrapeOps browser-header rotation;
a 403/429 raises `BlockedError` (no proxy fallback).

### ML Pipeline

**LightGBMLSS** for distributional regression — predicts full probability distributions.

Distribution types (set per cell by `dist` in `data/config/stat_meta.json`, which always
wins; a cell without one gets the data-driven pick in `training/pipeline.py`):
- **SkewNormal** (`skew_normal.py`) — custom PyTorch distribution for continuous stats; the
  data-driven pick when `global_mean >= 2`
- **Negative Binomial** / **ZINB** — count stats, optional zero-inflation; the data-driven
  pick otherwise
- **DPO**, **Mixture** — set through stat_meta `dist` only

**Player Comparables**: z-scored profiles → weighted BallTree KNN → comp outcomes as
features. Weights optimized via `src/sportstradamus/scripts/optimize_comp_weights.py`.

**Feature selection**: Per cell. A cell with a `Selected` list in `feature_filter.json`
trains on that list: a held-out pruning that passed the pipeline's own chain (Part B,
2026-11; `tests/golden/test_feature_filter_selected.py` pins that a list keeps the columns
training reads by name). Every other cell trains on the full unfiltered candidate set
returned by `Stats.get_stat_columns(market)` (Common + per-league Common + ALL
player/team/defense profile columns, ~440 features per NFL cell), per the 2026-05-27
no-filter rewire (researcher Option C; Akhiat & Touchanti 2024 arXiv:2411.05937 — tree
ensembles statistically tie FS-filtered vs no-FS across 960 XGBoost experiments). The
matrix keeps every column either way. `feature_filter.json` also ships the
`Common`/`Always` buckets; `Filtered` is gone.
`training/shap.py:compute_market_importance` runs after each cell trains, writing
per-cell |SHAP| + corr to `feature_importances.csv` / `feature_correlations.csv` for
drift monitoring and the board detail's top features — those CSVs no longer drive selection.

### Training stats (`data/training/model_stats.parquet` + `.csv` mirror)

Single source of truth for per-cell training diagnostics. Written by
`training/report.py:report()` at the end of each league pass of a `meditate`
run as **one wide row per `(league, market)` cell**; consumed by:

* The Streamlit dashboard (`dashboard/surfaces/lab_training.py`) — tab views
  by metric family with `lifecycle_state` joined in from
  `training/graduation.py:lifecycle_table()`.
* The dashboard's slip rail (`dashboard/components/slip_builder.py:slip_shrinkage`)
  — the lowest `kelly_shrinkage` among a slip's cells is its stake's trust weight.
* `training.graduation.read_gate1` → `ship graduation` /
  `ship config` for Gate 1 ↔ Gate 2 promotion logic.

`model_stats.csv` is a literal mirror written next to the parquet so the
same numbers are browseable from VSCode without a parquet viewer; the
parquet is authoritative on disagreement and is the only file readers
consult.

**Column groups** (one row per cell, ~127 columns):

| Group | Columns | Owner |
|---|---|---|
| Identity | `league`, `market`, `distribution`, `shipped` | `meditate` + `stat_meta.json` |
| Sample | `n_validation`, `historical_zero_rate` | `meditate` + scorecard |
| Scoring | `brier_book`, `brier_model`, `brier_skill_score` (↑), `log_loss_book`, `log_loss_model`, `nll` | `meditate` |
| ECE | `ece_equal_mass`, `ece_null_bias`, `ece_debiased` (↓) | `training.scorecard.compute_gates` |
| Discrimination | `roc_auc` (↑), `accuracy` (↑), `precision_over` (↑), `precision_under` (↑), `prediction_std` | `meditate` |
| Over rates | `predicted_over_rate`, `empirical_over_rate`, `over_pct_ev_gt` (↑), `over_pct_ev_lt` (↓) | `meditate` |
| EV / line | `model_ev`, `mean_line`, `result_mean`, `mean_ev_diff` (↑), `median_ev_diff` (↑), `frac_ev_gt_line` | `meditate` |
| Plain baseline (report-only) | `plain_mse_ratio` (a plain LightGBM squared-error fit's test MSE over the model's own mean's; below 1 the plain fit wins), `plain_mse_ratio_priced` (the same on `pickem` / `authentic` rows), `plain_rounds`; the dump's `Plain` column holds its mean (`training/plain_baseline.py`) | `meditate` |
| Refit (report-only) | `refit_through`, `refit_rows`, `refit_rounds`: blank unless the cell's `refit: "all"` served booster(s) refit on every matrix row (`training/refit.py`); every other column describes the 70 % fit either way | `meditate` |
| Kelly | `kelly_shrinkage` (↑), `model_weight`, `n_authentic_validation` (sportsbook-priced validation rows; `pickem` DFS-only rows excluded), `n_blend_fit_clusters` (rows and distinct clusters behind the weight fit; below the cluster floor `model_weight` is 1.0 and the skill / Kelly columns are NaN) | `meditate` |
| Book level (report-only) | `book_citl_offline` (mean book P(over) − outcome on the test half's sportsbook rows), `book_citl_native` / `_redecoded` / `_ladder` and `book_share_*` (the same, split by the quote's I6d levelling class) | `meditate` |
| Shape | `model_shape`, `empirical_shape`, `shape_ratio`, `marginal_shape`, `dispersion_cal` | `meditate` |
| Ship gates | `g1_brier_diff_mean` (↓), `g1_brier_diff_ci_lo/hi`, `g1_brier_diff_mean_oracle` (+ oracle CI), `g2_star_z` (↓), `g3_bench_z` (↓), `g4_pit_ks`/`g4_pit_ks_max` (↓; `g4_iqr_ratio` reported), `g5_ece_debiased` (↓), `g6_star_ci_hi`/`g6_star_ref`, `g6_citl_ci_hi`, `g6_over_ci_lo` (all cells), `g1_book_thin`, `g1_pass`…`g6_pass`, `ship` | `training.scorecard.compute_gates` |
| HP | `hp_rounds`, `hp_leaves`, `hp_lr`, `hp_min_child`, `hp_l1`, `hp_l2` | `meditate` |
| Calibration | `cv`, `std` (from `stat_calibration.json`); `temperature` (the over-probability temperature; at its cap meditate's ship-gate warnings list the cell even when every gate passes) | `meditate` |

**Reading the parquet**:

- `brier_skill_score > 0` ⇔ model beats book on Brier;
  `kelly_shrinkage = clip(brier_skill_score, 0, 1)` — the value the slip
  rail's stake reads (`slip_shrinkage`).
- `over_pct_ev_gt` high & `over_pct_ev_lt` low ⇒ EV-positive picks
  actually win more.
- `shape_ratio` ≈ 1.0 ⇒ well-calibrated dispersion;
  `dispersion_cal = 1.0` ⇒ no fix needed; `< 1.0` ⇒ model over-dispersed.
- `model_weight` near 0 ⇒ bookmaker dominates; near 1 ⇒ model dominates.
- `ship == True` ⇔ all six offline gates pass on the most recent
  test-set CSV; see `docs/ship_gate.md` for the threshold rationale.
- `g1_book_thin == True` ⇒ the cell's sportsbook rows span fewer than 10 players
  (dates for team markets), so Gate 1 fails instead of passing as book-less.
- A push is half an Over in training's label (`training/labels.over_label`):
  the Brier, ECE, `empirical_over_rate` and Gate 1 / Gate 5 columns score it as
  ½, while `log_loss_*`, `roc_auc`, `accuracy` and `precision_*` use settled
  rows only. The ECE and gate columns follow the rule for every cell at once;
  the columns copied from a model file follow it as that cell retrains.

**Standalone A/B-test harness** for testing model updates without
touching production:

```bash
sportstradamus ship scorecard \
    --baseline data/test_sets/NBA_PTS.csv \
    --candidate /tmp/NBA_PTS_centered.csv
```

The CLI never writes `model_stats.parquet` — that file is owned by
`training.report.report()`. In `--scorecard-out` mode the CLI writes a
sandbox CSV (defaults to `/tmp/scorecard.csv`) so A/B runs can't clobber
production data.

### Key Configuration Files (`src/sportstradamus/data/`)

| File | Purpose |
|------|---------|
| `config/stat_meta.json` | **Committed.** Per-cell `{dist, shipped, target_normalization, posthoc}` (distribution family, release surface — `"withheld"` / `"devel"` / `"main"`, target normalization and post-hoc slugs) plus optional knobs (`blending`, `dist_training_loss`, `sn_param`, `hpo_selection`, `zinb_mode`, `count_dispersion_objective`, `book_leg`, `mean_anchor`, `book_pull`, `refit`) |
| `config/stat_calibration.json` | **Gitignored.** Per-cell `{cv, std, zi, book_shape}` — runtime-recomputed by `meditate` each run |
| `config/stat_map.json` | Stat name mappings across APIs/sportsbooks |
| `config/odds_api_budget.json` | **Committed.** Odds API credit governor knobs: cycle quota/reset day, `enforce` kill switch, slots/day (must match the confer crontab), floor safety factor, per-league seed costs + priority. Consumed by `helpers/odds_budget.py`; ledger at `data/runtime/odds_api_usage.jsonl` |
| `config/book_decode.json` | **Committed.** The I6d decode table: per migrated archive block (league, market, layer, block) whether the training read re-decodes, keeps or drops its book rows. Written by `scripts/fit_book_decode.py` under `docs/handoffs/i6d-decode-preregistration.md`; applied by `helpers/book_levelling.py` |
| `config/model_changes.json` | **Committed.** The register of model changes the EV fit lets earn their own model weight: a list of `{league, date, note}`, `date` the first game date the changed models scored. A line goes in when a send changes what a served model knows, never for the routine retrain ([docs/handoffs/profit-engine.md](docs/handoffs/profit-engine.md) §5.1) |
| `config/feature_filter.json` | League-shared (`Common`) + per-market locked-in (`Always`) feature lists, and per-cell `Selected` training lists (see Feature selection above). The historical `Filtered` SHAP-ranked buckets were removed in the 2026-05-27 no-filter rewire |
| `config/playerCompStats.json` | Learned player comp weights per league/position |
| `config/book_weights.json` | **Gitignored.** Sportsbook reliability weights for consensus lines |
| `runtime/book_consensus.json` | **Gitignored.** The weights behind the EV stamp's `Book Prob`: per league, each book's log-weight on a two-sided quote and on a one-sided one, and each market's tilt per book. Refit nightly by `reflect` (`book_consensus.refit`); read by `book_consensus.tables`. The committed `config/book_consensus.json` is the table a box reads until its first `reflect` |
| `leagues/{league}/corr_pairs.json` | **Gitignored.** The league's pair model table: the correlation of two legs of one game by scope, role and market (market pairs and the role cells around them, the NFL's slopes on a catcher's trailing target share beside his own quarterback, and the NHL's and NBA's on two teammates' play-by-play link). Refit by `meditate` at the end of a whole-league pass (`training/pair_fit.py`) and sent to prod by `scripts/sync_to_prod.sh`; read by `prediction.pair_correlation.tables`. Every league's same-game entries are priced from its table. The committed `config/pair_correlation.json` carries a league's first table: it is read until that league's weekly file reaches the box |
| `leagues/{league}/sim_tables.json` | **Gitignored.** A simulated league's weekly table: its play tables and league rates, the half-lives and priors behind a player's shares and efficiencies, the home edge, how often a listed player plays by report status, weather's pull and the weight on the book's team totals. Refit by `reflect` where one is due (`simulation.refit_due`) and by `meditate` at the end of a whole pass (`simulation.LEAGUES[league].refit`); each box fits its own, so no sync carries it; read by the league's `load`. No first table is committed: a box without one prices no `Sim Prob` for the league until its first refit ([docs/simulation.md](docs/simulation.md) §6, §9) |
| `leagues/{league}/corr_market_summary.parquet` + `corr_metadata.json` | Market-pair correlations by scope (`same_team`, `opposing`, `same_player`) from residualized game logs, written by `training/correlate.py`: the Lab's heat map and the combined markets' same-player ρ |

### Data Storage

- `data/models/` — Trained LightGBMLSS model pickles
- `data/training_data/` — Cached training matrices
- `data/leagues/{league}/` — game logs (`gamelog.parquet`, `teamlog.parquet`, `players.json`),
  correlation parquets, and a simulated league's period store (the NFL's
  `periodlog.parquet`, `period_scores.parquet`, `fielded.parquet`; the NBA's play-by-play
  store, `pbp_events.parquet`, `pbp_stints.parquet`, `pbp_box.parquet`, `pbp_refused.parquet`)
- `data/runtime/sim_draws/` — each upcoming game's stored simulation, deleted once its date
  passes; each box keeps its own
- `data/runtime/sim_replay/`, `sim_health.parquet`, `sim_fits.parquet`,
  `sim_failures.parquet` — the simulation's finished games replayed, nightly health checks,
  refit settings and failed steps ([docs/simulation.md](docs/simulation.md) §6)
- `data/player_data/` — roster seeds, MLB affinity CSVs, collector snapshots
- `data/test_sets/` — Holdout test data
- `creds/` — API keys (`keys.json`)
