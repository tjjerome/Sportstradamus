# Architecture

Reference map of the Sportstradamus codebase: how the packages fit together,
where data flows, and where to find things. For setup, quality gates, and the
PR workflow, see [CONTRIBUTING.md](../CONTRIBUTING.md).

---

## Table of Contents

1. [Repository Layout](#repository-layout)
2. [Configuration and Data](#configuration-and-data)
3. [Package Map](#package-map)
4. [Data Flow](#data-flow)
5. [Where to Find Things](#where-to-find-things)
6. [Stable Seams](#stable-seams)
7. [Adding a New League](#adding-a-new-league)
8. [Adding a New Market](#adding-a-new-market)
9. [Onboarding a New Kind of Line](#onboarding-a-new-kind-of-line)
10. [Modifying the Training Pipeline](#modifying-the-training-pipeline)

---

## Repository Layout

```
Sportstradamus/
├── src/
│   └── sportstradamus/          # installable package
│       ├── helpers/             # shared utilities (HTTP, archive, distributions, config, IO)
│       ├── stats/               # per-league Stats classes + feature engineering
│       ├── training/            # meditate pipeline (train, calibrate, report, gates)
│       ├── prediction/          # prophecize pipeline (score, parlay search, snapshots)
│       ├── consensus/           # pillar 1: the sportsbooks' weighted consensus (Book Prob)
│       ├── model/               # pillar 2: LightGBMLSS serving (Win Prob)
│       ├── simulation/          # pillar 3: the game simulation (Sim Prob, Sim Mean; the NFL, NBA, NHL and MLB)
│       ├── blend/               # the EV fit that weighs the pillars (Fit Prob, EV, Fit Median)
│       ├── strategies/          # Kelly sizing, Underdog pick'em builder, simulated ledger
│       ├── collectors/          # authenticated data-collector framework (fp/ctg/savant) + forward-capture collectors
│       ├── dashboard/           # Streamlit dashboard package
│       ├── scripts/             # standalone maintenance / backfill / diagnostic scripts
│       ├── books/               # DFS scrapers
│       │   ├── __init__.py      # re-exports get_ud, get_sleeper
│       │   ├── underdog.py      # Underdog: props, team/game markets, alternate lines
│       │   └── sleeper.py       # Sleeper props
│       ├── moneylines.py        # Odds API ingest (confer and vigil commands)
│       ├── nightly.py           # reflect command (prediction resolution)
│       ├── upkeep.py            # reflect's last stages: odds backfill, collectors, monthly jobs
│       ├── analysis.py          # outcome resolution for reflect, profit-sim precompute, scoring rules
│       ├── clv.py               # closing-line-value computation
│       ├── skew_normal.py       # custom LightGBMLSS distributions, with
│       │                        #   skew_normal_centered.py, double_poisson.py, hurdle.py
│       ├── history_schema.py    # prediction-history frame schema (+ leg_schema.py)
│       ├── creds/               # API keys (git-ignored; see README)
│       └── data/                # JSON config, per-league data, models, snapshots
├── tests/                       # behavioral unit tests, golden/ snapshots, integration/ smoke
├── docs/                        # this file, STYLE_GUIDE.md, subsystem guides
├── scripts/                     # ops scripts (cron wrapper, prod sync, pre-commit check) + dev probes
├── archive/                     # runtime DuckDB odds archive (git-ignored contents)
├── .github/                     # CI workflow, PR/issue templates
├── pyproject.toml
└── README.md
```

---

## Configuration and Data

### Configuration files (`src/sportstradamus/data/`)

| File | Purpose |
|------|---------|
| `config/stat_meta.json` | **Committed.** Per-cell `{dist, shipped, target_normalization, posthoc}` (distribution family, release surface — `"withheld"` / `"devel"` / `"main"`, target normalization and post-hoc slugs) plus optional knobs (`blending`, `dist_training_loss`, `sn_param`, `hpo_selection`, `zinb_mode`, `count_dispersion_objective`, `book_leg`, `mean_anchor`, `book_pull`, `refit`) |
| `config/stat_calibration.json` | **Gitignored.** Per-cell `{cv, std, zi, book_shape}` — runtime-recomputed by `meditate` each run |
| `config/stat_map.json` | Stat name mappings across APIs/sportsbooks |
| `config/odds_api_budget.json` | **Committed.** Odds API credit governor knobs: cycle quota/reset day, `enforce` kill switch, slots/day (must match the confer crontab), floor safety factor, per-league seed costs + priority. Consumed by `helpers/odds_budget.py`; ledger at `data/runtime/odds_api_usage.jsonl` |
| `config/book_decode.json` | **Committed.** The I6d decode table: per migrated archive block (league, market, layer, block) whether the training read re-decodes, keeps or drops its book rows. Written by `scripts/fit_book_decode.py` under `docs/handoffs/i6d-decode-preregistration.md`; applied by `helpers/book_levelling.py` |
| `config/model_changes.json` | **Committed.** The register of model changes the EV fit lets earn their own model weight: a list of `{league, date, note}`, `date` the first game date the changed models scored. A line goes in when a send changes what a served model knows, never for the routine retrain ([docs/handoffs/profit-engine.md](handoffs/profit-engine.md) §5.1) |
| `config/feature_filter.json` | League-shared (`Common`) + per-market locked-in (`Always`) feature lists, and per-cell `Selected` training lists (see [Modifying the Training Pipeline](#modifying-the-training-pipeline)). The historical `Filtered` SHAP-ranked buckets were removed in the 2026-05-27 no-filter rewire |
| `config/playerCompStats.json` | Learned player comp weights per league/position |
| `config/book_weights.json` | **Gitignored.** Sportsbook reliability weights for consensus lines |
| `runtime/book_consensus.json` | **Gitignored.** The weights behind the EV stamp's `Book Prob`: per league, each book's log-weight on a two-sided quote and on a one-sided one, and each market's tilt per book. Refit nightly by `reflect` (`book_consensus.refit`); read by `book_consensus.tables`. The committed `config/book_consensus.json` is the table a box reads until its first `reflect` |
| `runtime/game_line_spread.json` | **Gitignored.** How far each league's results scatter about its totals and spreads. Refit nightly by `reflect` (`game_line_spread.refit`); read by `confer` over the committed `config/game_line_spread.json`, which a new league needs an entry in |
| `runtime/default_totals.json` | **Gitignored.** Each league's average team total. Refit nightly by `reflect` (`nightly.refit_default_totals`); read by `Archive.default_totals`, over the typed `DEFAULT_TEAM_TOTALS` a box reads until its first `reflect` |
| `leagues/{league}/corr_pairs.json` | **Gitignored.** The league's pair model table: the correlation of two legs of one game by scope, role and market (market pairs and the role cells around them, the NFL's slopes on a catcher's trailing target share beside his own quarterback, and the NHL's and NBA's on two teammates' play-by-play link). Refit by `meditate` at the end of a whole-league pass (`training/pair_fit.py`) and sent to prod by `scripts/sync_to_prod.sh`; read by `prediction.pair_correlation.tables`. Every league's same-game entries are priced from its table. The committed `config/pair_correlation.json` carries a league's first table: it is read until that league's weekly file reaches the box |
| `leagues/{league}/sim_tables.json` | **Gitignored.** A simulated league's weekly table: its play tables and league rates, the half-lives and priors behind a player's shares and efficiencies, the home edge, how often a listed player plays by report status, weather's pull and the weight on the book's team totals. Refit by `reflect` where one is due (`simulation.refit_due`) and by `meditate` at the end of a whole pass (`simulation.LEAGUES[league].refit`); sent by `scripts/sync_to_prod.sh`; read by the league's `load`. No first table is committed: a box without one prices no `Sim Prob` for the league until its first refit ([docs/simulation.md](simulation.md) §6, §9) |
| `leagues/{league}/corr_market_summary.parquet` + `corr_metadata.json` | Market-pair correlations by scope (`same_team`, `opposing`, `same_player`) from residualized game logs, written by `training/correlate.py`: the Lab's heat map and the combined markets' same-player ρ |

### Data storage

- `data/models/` — Trained LightGBMLSS model pickles
- `data/training_data/` — Cached training matrices
- `data/leagues/{league}/` — game logs (`gamelog.parquet`, `teamlog.parquet`, `players.json`),
  correlation parquets, and a simulated league's period store (the NFL's
  `periodlog.parquet`, `period_scores.parquet`, `fielded.parquet`; the NBA's and the WNBA's
  play-by-play stores, `pbp_events.parquet`, `pbp_stints.parquet`, `pbp_box.parquet`,
  `pbp_refused.parquet`)
- `data/runtime/sim_draws/` — each upcoming game's stored simulation, deleted once its date
  passes; each box keeps its own
- `data/runtime/sim_replay/`, `sim_health.parquet`, `sim_fits.parquet`,
  `sim_failures.parquet` — the simulation's finished games replayed, nightly health checks,
  refit settings and failed steps ([docs/simulation.md](simulation.md) §6)
- `data/runtime/pair_mix.parquet` — how the pair table and the simulation each did on every finished game's pairs, one row a game and scope: the evidence behind the mix that prices same-game entries
- `data/player_data/` — roster seeds, MLB affinity CSVs, collector snapshots
- `data/test_sets/` — Holdout test data
- `creds/` — API keys (`keys.json`)

---

## Package Map

### `helpers/` — Shared utilities

| Module | What's in it |
|---|---|
| `config.py` | Loads the JSON config files at import time. Exposes `stat_meta` (per-cell union of committed `stat_meta.json` and the runtime-recomputed `stat_calibration.json`), the per-field views `stat_cv` / `stat_dist` / `stat_std` / `stat_zi`, plus `stat_map`, `book_weights`, `feature_filter`, `name_map`, `abbreviations`, and the other config dicts; `book_leg(league, market)` reads a cell's book-leg mode (`"quote"`, the decode, or `"rung"`); `mean_anchor(league, market)` reads a cell's served-mean source (`"none"`, or `"plain"`: training stores the plain squared-error booster in the pickle and `training/baselines.decode_model_params` re-centres every decode on it); `book_pull(league, market)` reads a cell's book pull (the share of the way from the model's price to the book's), which `meditate` copies into the pickle; `refit(league, market)` reads whether a cell's served booster(s) refit on every matrix row (`"all"`) or serve the 70 % fit (`"none"`) |
| `archive.py` | `Archive` — DuckDB singleton at `archive/archive.duckdb` with `odds(league, market, game_date, entity, book, ev, observed_at, under_prob, line)`, `lines(...)`, and `ladder(...)` tables. A one-row `schema_version` table stamps the archive: a writable connect upgrades the schema only when the stamp is missing or differs from `_SCHEMA_VERSION`, then stamps it. Reads: `get_ev`, `get_line`, `get_reference_line`, `get_slate_lines` (both lines for every player of a slate in one read, what the board publishes), `get_moneyline`, `get_total`, `get_team_market`, `get_team_quotes` (every stored poll of a team market, for a caller that forms its own consensus as of a moment), `get_ladder_rungs` (each sportsbook's latest ladder for a slate, optionally as of a time), `to_pandas`. `get_line` is the sportsbook consensus line, the median of each sportsbook's latest `odds.line` and `0.0` when no sportsbook posts one; `get_reference_line` falls back to the line of record in `lines`, which also logs each pick'em platform's own line and so never feeds the consensus. Writes buffer in memory and flush on `write()`: `add_dfs`, `add_ladder`, `merge_player_books`, `set_team_books`. `LazyArchive` defers connection for modules the dashboard imports. `archive_market` gives a market its league's own key (NHL `AST` is `assists`); `cell_market` does it from a platform's raw label |
| `scraping.py` | `Scrape` — `requests.get` calls (`get`, `get_csv`, `get_bytes`) with ScrapeOps browser-header rotation on retry (one static browser header, `BROWSER_USER_AGENT`, when ScrapeOps is down) and no proxy; `get_bytes` raises `BlockedError` on a 403/429 instead of retrying |
| `odds_budget.py` | Odds API credit-budget governor: usage ledger, cycle math, cost estimates, broad-run league admission, the leftover a historical backfill may spend (`backfill_allowance`), season/activity windows (`league_is_live`, `update_window_open`, `season_opener`). Loads `config/odds_api_budget.json` itself, not through `config.py` |
| `distributions.py` | Model/bookmaker fusion math: `fused_loc`, `get_ev`, `get_odds`, `no_vig_odds` |
| `integer_distribution.py` | Exact CDF endpoints and settlement for nonnegative-integer outcomes |
| `rng.py` | `key_rng` — one seeded generator per scope key, so a run over one key draws what a run over every key draws for it (the scripts' bootstrap intervals, the simulation's games) |
| `bootstrap.py` | Percentile bootstrap intervals on a mean or a ratio of sums, by row and by whole cluster (`bootstrap_mean_ci_clustered` resamples whole game dates), with the fixed resample count, seed and 95 % bounds the ship gates, the blend fit, the replays and the simulation drift check share |
| `combined_markets.py` | Scrambled-Sobol NORTA kernel (`ComboComponent`, `combo_sum_quote`) that combines weighted component marginals into one combo-market predictive under a same-player residual correlation |
| `io.py` | Atomic parquet/JSON IO and schema converters for the data hot path (history, parlay history, model pickles); `newest_capture`, a capture table's newest poll no later than a moment |
| `locks.py` | Advisory file locks serializing the long-running jobs that share one checkout |
| `stages.py` | `Stages`, a cron job's named stages: a stage that raises is logged and recorded, the stages after it still run, one whose `needs` failed is skipped, an `optional` one is skipped past the job's deadline (`SPORTSTRADAMUS_JOB_DEADLINE`, set by `scripts/run_job.sh`), and `run_due` runs a weekly or monthly stage once per date. Each stage prints one `STAGE` line to the job log, which `scripts/stage_summary.sh` reads into the Healthchecks ping; `plan`, `progress` and `note` print the lines `meditate`'s live view reads |
| `logging.py` | Structured JSON logging for CLI entry points (`get_logger`) |
| `plain_log.py` | The shared `log` logger the pipeline modules import: INFO to a timestamped file under `logs/`, WARNING and above to stdout, an uncaught exception logged at CRITICAL. Importing it installs the handlers, which `logging.py` never does |
| `market_display.py` | Market slug → human display name |
| `parlay_modifiers.py` | Expected-vs-actual quote reconciliation for pick'em correlation modifiers |
| `provenance.py` | Code-version stamps for training artifacts |
| `frames.py` | `concat_rows` — stacks frames with a blank column taking its dtype from the frames holding values, so persisted dtypes hold across the pandas 3 concat change |
| `training_quotes.py` | Training-quote resolution with explicit provenance |
| `book_levelling.py` | The I6d training read's levelling of archived sportsbook rows: ladder repair of native rows, re-decode or drop of migrated rows by `data/config/book_decode.json` |
| `cli_options.py` | `LOG_LEVEL_OPTION`, the `--log-level` option the pipeline CLIs share |
| `text.py` | Name normalization (`remove_accents`), `ABBR_MAP` (the team-abbreviation corrections both DFS scrapers and MLB's schedule map apply) and the MLB schedule readers (`get_mlb_pitchers`, `mlb_game_is_over`, the finished-state sets) |
| `__init__.py` | Re-exports the public API — `from sportstradamus.helpers import X` is the canonical import |

### `stats/` — Player statistics and feature engineering

| Module | What's in it |
|---|---|
| `base.py` | `Stats` base class. All shared logic: `load`, `update`, `parse_game`, `get_training_matrix`, `get_stats`, `get_volume_stats`, `profile_market`, the per-week comp-pool cache (`update_player_comps`, `_ensure_comps`), `trim_gamelog` |
| `combo_quote.py` | `combo_quote`: a combo or fantasy market priced as the weighted sum of its components' own book quotes, for the training join (`Stats.resolve_player_market_odds`) and the serving second pass (`model/book_quotes.py`). `ComboSpec` is the component list a league's `_fantasy_combo_spec` hook returns |
| `volume.py` | Volume projections. `load_volume_model_params` is the head every league's `get_volume_stats` shares: it builds the volume market's feature rows, decodes the cached volume model and joins `proj {market} mean` / `std` onto the player profile. `apply_volume_budget` and `scale_team_volume_to_budget` then fit a team's projections to the total it can share out |
| `comp_pool.py`, `comp_features.py` | Player comps. `build_comps` turns the tree a league class fits over a position's profiles into each player's nearest neighbours and distances; `apply_comp_features` writes a market's profile-level comp columns (`comps mean` and its spread, band and trend) and `nonmlb_comp_features` / `mlb_comp_features` the matchup-conditional ones of a `get_stats` row (`Player comps z`, `Defense comp n`) |
| `nba.py` | `StatsNBA(Stats)` — NBA loading and features via `nba_api`; `nba_client.py` is its reliable transport wrapper for stats.nba.com / stats.wnba.com; `nba_season_tables.py` reads the NBA's and the WNBA's season-to-date bio and shot-location tables as of a day (stored per day in `data/leagues/<league>/season_tables/`), which the comp pool reads as of its date's eve |
| `wnba.py` | `StatsWNBA(StatsNBA)` — WNBA, inherits from `StatsNBA` |
| `mlb.py` | `StatsMLB(Stats)` — MLB via `statsapi`; `mlb_pitch.py` keeps per player-game pitch counts from Savant's game feed (`parse_game` going forward, `admin backfill-gamelog --league MLB` for history); `mlb_profile.py` turns them, with lineup spots and handedness, into profile and matchup inputs |
| `nfl.py` | `StatsNFL(Stats)` — NFL via `nflreadpy` |
| `nfl_columns.py` | The NFL gamelog's and teamlog's column lists and the stat groups a profile is built from, as constants `StatsNFL.__init__` copies |
| `nfl_comp_profile.py` | The NFL comp lookback rule (`lookback_windows`: current season only after week 4, the prior season's back half blended in before) and the FantasyPoints frames read through it: `compute_comp_profile` for the comp pool, `compute_fp_asof_features` for the `_asof` feature columns. `StatsNFL` resolves the target week and caches them |
| `nfl_pbp_game.py` | One game's play-by-play computed into a team's or a player's stat line (`team_pbp_stats`, `player_pbp_stats`); `StatsNFL.parse_pbp` loads the season's plays and calls it |
| `nhl.py` | `StatsNHL(Stats)` — NHL; `nhl_position_policy.py` holds the fail-closed training-market position policy; `nhl_reports.py` fills faceoffs taken, power-play and short-handed time, power-play shots and share from the NHL stats service's game reports (the hourly update fills the last two weeks) |
| `nfl_fp_*.py`, `nfl_pbp_agg.py` | FantasyPoints snapshot loaders/aggregators and PBP/NGS-derived season aggregates feeding the NFL comp and team/defense profiles |
| `collector_snapshots.py` | Date-keyed snapshot loader for the collector framework (CTG / Savant) |
| `availability.py` | NBA absence features: each row's absent teammates and opponents, weighted by their recent minutes, points, assists, rebounds and attempts, and the player's own recent absences. Training reads the official per-game lists, serving the newest ESPN injury capture |
| `weather_features.py` | NFL and MLB weather features: wind, gusts, temperature, precipitation, snow and humidity over the hours around kickoff, the forecast's lead, indoor and retractable-roof flags, and MLB's wind toward centre field. Training reads the stored forecast history (the one-day lead where stored), serving the newest weather capture |
| `game_starts.py` | Each league's game start times by gamelog game id (`data/leagues/<league>/game_starts.parquet`; fetches only missing games: ScheduleLeagueV2 for NBA/WNBA, api-web for NHL, statsapi for MLB, nflverse for NFL); `read_times` gives each training row its book-quote read, its start minus `TRAINING_LOOKBACK` (1 h), or 12:00 UTC on the game date when no start is listed |
| `pair_links.py` | What two players' play shares in a game, read off its play-by-play (`data/leagues/<league>/pair_links.parquet`; one request a game the store lacks since 2025-10-01, newest first, under a 300 s budget): the NBA's passes by passer and scorer (`PlayByPlayV3`) and the NHL's goals two teammates both earned a point on off the power play (api-web). `update` runs in `reflect` and follows each league's gamelog update in `meditate`, and hands each payload to the simulation's play-by-play store of its league as well ([simulation.md](simulation.md) §11, §12). MLB and the WNBA have a store and no link file: MLB's games' stats API `playByPlay` (§13), one request a second, and the WNBA's `PlayByPlayV3` on stats.wnba.com are fetched for the simulation alone; `trailing` reads two teammates' link over their last 15 games together, which the NHL's and NBA's pair tables slope on |
| `model_dependencies.py` | Versioned, serving-independent model dependencies for matrix reconstruction |
| `live.py` | `LIVE_LEAGUES` and `load_live`, the league loading `prophecize` and the offline pickem search share: a league that is not live is left out. `prophecize` updates each one in its own stage, and a league whose update fails sits the run out |
| `__init__.py` | Re-exports the five league classes |

### `training/` — The `meditate` pipeline

| Module | What's in it |
|---|---|
| `cli.py` | `meditate` click command — orchestrator: validates per-cell ship config, loads/updates each league's `Stats`, loops markets calling `train_market`. In a terminal, or with `--sync`, it hands the run to `supervisor.py` |
| `supervisor.py` | `supervise` — runs the training as a `--plain` child process whose output goes to `logs/meditate.log`, under `monitor.py`'s live view; `--sync` pulls from prod before (`scripts/sync_from_prod.sh`) and pushes after (`scripts/sync_to_prod.sh`) |
| `monitor.py` | `RunState` — folds the job log's `STAGE`/`PLAN`/`PROGRESS`/`NOTE` lines and tqdm frames into a run's state and renders it with `rich`; `stage_history` gives the ETA each stage's median over the last runs |
| `pipeline.py` | `train_market(league, market, ...)` — the per-market training orchestrator: it calls the stage modules below in order, and holds the steps with no other home (`_step_init_market`, the book-shape fit, strategy validation, the hyperparameter-search step) |
| `matrix.py` | The matrix steps — `_step_load_matrix`, `_step_synthesize_odds`, `_step_persist_matrix`, run in order by `step_prepare_matrix` |
| `splits.py` | `step_build_splits` — the date-ordered train split, the hash-halved validation and test rows, and the pruning of columns LightGBM cannot split on |
| `distribution_selection.py` | `step_select_distribution` — the cell's family (stat_meta `dist`, else the data-driven rule) and its LightGBMLSS distribution object; the family constants and the `auto` loss sentinel |
| `lss_fit.py` | Fit and predict primitives for LightGBMLSS and the hurdle model; `seed_everything`, `LGB_DETERMINISM` |
| `model_fit.py` | `step_build_lss_model`, `step_fit_model`, the affine expert fit and `step_predict_splits` |
| `calibrated_search.py` | The calibration-aware search (`hpo_selection: calibrated`): out-of-fold predictions from the search's fold boosters, `build_calibration_penalty` (a trial's served PIT-KS) and `pick_calibrated_candidate` |
| `calibration_chain.py` | `step_calibrate_and_serve` — decode, fuse with the book, correct the fused mean, calibrate dispersion, fit the temperature, then the post-hoc corrector or the structural method |
| `crossfit.py` | `step_crossfit_calibrate_and_serve` — the same chain cross-fitted over player-disjoint folds, for a holdout-blind run |
| `decode.py`, `fusion.py`, `dispersion.py`, `line_probabilities.py`, `book_evidence.py` | The chain's stages: prediction decode, model and book fusion with its blend weight, dispersion calibration, the posted-line probabilities and temperature, and the row masks for authentic book quotes |
| `fit_diagnostics.py` | `step_evaluate_served` — skill against the book, mode accuracy and shape diagnostics on the held-out rows |
| `model_pickle.py`, `artifacts.py` | `build_filedict` (the pickle's fields and its version stamp); `step_persist_artifacts` (the pickle, the scored test set, the deterministic sandbox root) |
| `baselines.py` | Target-normalization strategy registry for the SkewNormal branch — slug → forward transform + decode pair |
| `calibration.py` | `fit_book_weights`, `fit_model_weight`, blending slugs |
| `posthoc.py` | Per-cell calibration-method selector, fit on the validation split and reapplied at inference |
| `labels.py` | `over_label` — the over/under outcome label every fit, metric and ship gate shares (a push is ½) |
| `group_conditional_cdf/` | Structural calibration methods (group-conditional CDF maps: affine, two-part) |
| `hyperparams.py` | `run_hyper_opt` — Optuna search utilities; `step_select_hyperparams` (search, warm seed, fixed deterministic params or a pinned pickle's), `LGB_THREADS`, `DETERMINISTIC_FIXED_PARAMS` |
| `data.py` | `trim_matrix` — training-data preparation |
| `markets.py` | `ALL_MARKETS` per-league market lists; `select_markets` narrowing for `--market` |
| `correlate.py` | `correlate(league, stat_data)` — builds `corr_market_summary.parquet` (market-pair correlations by scope: the Lab's heat map and the combined markets' same-player ρ) and `corr_metadata.json` under `data/leagues/{league}/` from player stat history (intermediate cache at `data/training_data/{LEAGUE}_corr.parquet`) |
| `pair_table.py` | The pair model's fit: `fit` estimates a league's table from its settled pairs' counts by the copula's likelihood (a market pair's constant, then the role cell around it, each the value that fits its pairs best held toward zero by its own level's spread), `fit_share_slopes` and `fit_link_slopes` the slopes on top |
| `pair_fit.py` | The pair model's weekly refit: `settled_props` (a league's settled props at posted lines from the cached matrices of each market holding 200 or more, each labelled with its player's role going into the game), `in_games` (posted props with the game, team and role each was played in), `settled_pairs` (every two props of one game), `pair_counts` (those pairs collapsed to counts one date at a time), `linked_pairs` (two teammates' legs of the markets `LINK_MARKETS` names, each with its link going into the game) and `refit`, which fits the league's table (`pair_table.fit` on the counts, with `fit_share_slopes` on the settled pairs where `ROLE_SHARES` names the league and `fit_link_slopes` on the linked pairs where `LINK_MARKETS` does) and writes `data/leagues/{league}/corr_pairs.json`. Meditate calls `refit` for each league the committed `data/config/pair_correlation.json` names, once a pass with no `--market` has trained every league |
| `pair_mix.py` | `keep_evidence`, a nightly step of `reflect`: what the pair table and the simulation each said of a finished game's posted pairs, set against how they settled and summed by game and scope into `data/runtime/pair_mix.parquet`, which `pair_correlation.mixes` solves for the weights of the mix |
| `report.py` | `report()` — walks model pickles and writes the wide one-row-per-cell `data/training/model_stats.parquet` + `.csv` mirror |
| `testset.py` | `load_test_set` — reads a cell's test-set dump (`data/test_sets/{LEAGUE}_{market}.csv`) and checks its column contract; the dump's column names (`ACTUAL_COL`, `DECILE_COL`, the `ComponentSum` endpoint columns, the two-part structural columns) |
| `predictive.py` | A test-set row's predictive distribution: names the family from the columns present, decodes its parameters to outcome scale, and evaluates quantiles (`pred_ppf`) and the CDF/PMF at the realized outcome (`pred_cdf_pmf`) |
| `gate_shape.py` | Gate 4: randomized-PIT KS of the predictive CDF and its threshold, with the over-tail KS, the IQR spread and the dispersion diagnostics reported beside it |
| `skewnorm_dispersion.py` | `fit_skewnorm_dispersion_c` / `fit_skewnorm_dispersion_skew` — the post-hoc SkewNormal scale and skew-shift fit training runs on validation rows, minimizing the Gate 4 statistic |
| `gate_probability.py` | Gate 1 (paired Brier against the sportsbook quote, interval over whole game dates) and Gate 5 (equal-mass ECE, Roelofs-debiased) measurements |
| `gate_mean.py` | Gates 2 and 3 (star and bench bias against the segment's outcome spread) and the Gate 6 anti-shrinkage legs |
| `gate_thresholds.py` | The six gates' pass/fail thresholds: `apply_thresholds` (per-gate verdicts and `ship`), `min_gate_slack` (the strategy sweep's ranking objective), `recent_form_fired` |
| `gate_rows.py` | `gate_row` measures a cell's six gates (paired Brier CI, star/bench z, PIT-KS, debiased ECE, anti-shrinkage) from its test-set frame; `compute_gates` is the thresholded form `report()` calls inline. Thresholds: [docs/ship_gate.md](ship_gate.md) |
| `supersede.py` | `supersede_verdict` — the S1/S2/S3 test of a candidate against a cell's incumbent: the six gates, a paired Brier CI on the shared events, and Memmel's paired Sharpe test on a backdated Kelly simulation |
| `scorecard_live.py` | Shapes settled history like a test-set dump for `ship scorecard --live-window`, rebuilding `MeanYr` from the league gamelog |
| `scorecard.py` | `ship scorecard` — the standalone A/B CLI over test-set dumps (cell audit, baseline-vs-candidate diff, live window) and the compression summary it logs; it never writes `model_stats.parquet` |
| `plain_baseline.py` | `fit_plain_baseline` — a plain squared-error LightGBM fit on the cell's own training columns; `plain_diagnostics` scores it beside the served mean: `plain_mse_ratio`, `plain_mse_ratio_priced`, `plain_rounds` in `model_stats` and the dump's `Plain` column. Report-only unless the cell sets `mean_anchor: "plain"`, whose pickle carries the booster as its served mean; `refit_plain_booster` refits that booster on every matrix row for refit-carry (`refit.py`) |
| `refit.py` | Refit-carry for a cell whose stat_meta sets `refit: "all"`: `resolve_refit` reads the knob and refuses hurdle, affine-expert and holdout-blind runs; `train_market` refits the served booster(s) on every matrix row and `finish_refit` records `refit_through`, `refit_rows`, `refit_rounds` and `sibling_booster_sha256` in the pickle. Gates and dumps stay on the 70 % fit ([docs/ship_gate.md](ship_gate.md)) |
| `graduation.py` | Shared lifecycle classification for `(league, market)` cells |
| `ship_config.py` / `config.py` | Per-cell ship-config resolution and JSON I/O for the split config files |
| `shap.py` | Post-train drift-monitoring SHAP only — writes `feature_importances.csv` / `feature_correlations.csv`; does not drive feature selection |
| `prior_models.py` | `keep_prior_model` — before a retrain overwrites a served pickle and its test set, copies the pickle to `data/models/prior/{LEAGUE}_{market}__{version}.mdl` and gzips the test set to `data/test_sets/prior/{LEAGUE}_{market}__{version}.csv.gz`, both named for the `Model Version` that model stamped in history, so an offline pass (`sportstradamus report feature-parity --versions`, or a re-read of a version's offline gates) can use the previous model and the test set it was graded on. The same call deletes prior files of either kind superseded more than `PRIOR_MODEL_RETENTION_DAYS` (400) ago. Nothing serves from either `prior/`, and `sync_to_prod.sh` sends neither. `retire_test_set` moves a withheld cell's test set into `test_sets/prior/` (under the pickle's version when the pickle is still on disk, else a file-time stamp) before `meditate` prunes the pickle, so no offline reader scores a test set no model serves |
| `lineage.py` / `matrix_audit.py` | Deterministic matrix manifests for quarantined rebuilds; read-only cache integrity audit |
| `model_strategy/` | Per-cell strategy sweep/confirm harness: registry, TPE search, the sweep (`sweep` is the command and the parallel board run; `sweep_cells` the cells in scope and their training-matrix contract, `sweep_corners` the corners scored ahead of the sampler, `sweep_trials` one `meditate` trial, `sweep_scoring` a corner through the ship gates, `sweep_search` one cell's study and its ranking, `sweep_board` the board CSV and what a resume reuses, `sweep_priced` the PR-1 objective, `sweep_ledger` the nominee-ledger discounts, `sweep_report` the printed summaries), and the confirm walk (`confirm` walks the cells, `confirm_nominees` picks each cell's nominees, `confirm_runs` runs and scores them); `priced_select` is rule PR-1, which ranks and guards a priced cell's recipes on the rows we price |
| `role_specs.py`, `structural_context.py`, `structural_strategies.py` | Role/position group columns and shared context for the structural calibration methods |
| `__init__.py` | A docstring only: its re-exports loaded `training.cli`, torch and SHAP into every job that touched one training module, so import each module by its own path |

### `prediction/` — The `prophecize` pipeline

| Module | What's in it |
|---|---|
| `cli.py` | `main` click command, run as stages — loads/updates `Stats` for active leagues, scrapes and scores each app's DFS offers (Underdog, Sleeper; `scoring.score_platform`), reprices both apps' off each player-market's one curve (`blend.ev_stamp.price_curves`), builds each app's entries from those prices (`find_correlation`), snapshots scored offers + parlays as parquet for the dashboard, persists `history.parquet` / the `parlay_hist/` day partitions, and writes the scored records to `data/runtime/ledger_pool.parquet` for the offline pickem search. An app or league whose scoring or gamelog update fails sits the run out. If the curve stage fails, the previous board and ledger pool stay in place. The run exits 1 on failure. History records a row only when its game was still five minutes ahead as the board went out (`recordable_rows`): a later scoring leaves the stored row alone, and an offer first seen that late is never stored. Last, `record_gated_offers` stores what the unquoted gate dropped in `data/runtime/gated_offers.parquet`, the columns and rules history's, each at its own price (the board's margins, no player-market curve); `reflect` grades it and nothing else reads it |
| `scoring.py` | `process_offers` — the outer loop over a platform's scraped offers. A league's offers split by `Market Level`: a player's go to `model.serve.score_league`, the rest to `score_team_offers`, the seam the team-market pricer fills. Then the EV stamp, each offer priced alone; it hands back the stamped records. `score_platform` scrapes one app and runs it, the app's stage in `prophecize` |
| `correlation.py` | `find_correlation` — pools each game's priced legs by `EV`, reads the correlation of every pair of the game's legs (from the league's pair table through `pair_correlation`, mixed with the game's simulated games by `game_correlation`), assembles Σ and builds the game's entries (calls `parlay.beam_search_parlays`) |
| `parlay.py` | `beam_search_parlays` (the entry search: per size, the entries the fitted chances value most, each with the model's claim beside it), `GameArrays`, `GameScoringContext`, `leg_market_map` (a platform's market labels under the league's own cell keys), `resolve_leg_stat` |
| `team_legs.py` | How a team, matchup or game line differs in the entry search: its slot (`SLOTS`, `TEAM` / `GAME` in place of a position), `MAX_GAME_LINES` (a game's lines in the pool, outside the player caps), `same_subject` (two lines of one team or game never share an entry) and `lines_allowed` (a line needs a player of each of its game's teams beside it) |
| `line_movement.py` | `build_line_movement` — one row per offer from the archive's ladder: the main line and the fair line its price implies, per poll |
| `payouts.py` | `payout_curve_for`, `expected_payout_with_pushes`, clip constants — platform payout tables/curves |
| `joint.py` | `parlay_payout_prob`, `pair_joint` (the chance both legs of a pair hit, the grid the entry search ranks leg sets by) with its two pieces `pair_excess` and `bivariate_density` (the pair model's fit reads them), `psd_or_none` — Gaussian-copula joint pricing, the swappable Σ seam |
| `pair_correlation.py` | The pair model: two legs' latent correlation from one league-wide table keyed by scope (one player's two markets, two teammates, two opponents) and each leg's role and market. `roles` labels a leg (the NFL's listed position, the NHL's forward or defenseman with his power-play unit, one role in the NBA and WNBA, MLB's lineup slot), `correlation` looks a pair up (its role cell, else its market pair, else zero; the NHL's and NBA's slope two teammates' legs of the markets `LINK_MARKETS` names on their play-by-play link; the NFL's slope a catcher's role cell beside his own quarterback on the catcher's trailing target share, where `ROLE_SHARES` names it), `tables` reads each league's weekly `data/leagues/{league}/corr_pairs.json` (else its first table, the committed `data/config/pair_correlation.json`), `trailing_shares` is the share both the fit and serving read; `training/pair_table.py` fits a table and `training/pair_fit.py` refits each league's inside meditate. Every league has one. Design and evidence: [handoffs/pair-correlation.md](handoffs/pair-correlation.md) and [handoffs/profit-engine.md](handoffs/profit-engine.md) §5.3 |
| `game_correlation.py` | `with_simulation` — mixes a simulated game's read of two players' legs into the pair table's by the league's fitted weights (`pair_correlation.mixes`), and reads a game line beside a player off the simulation where the table names no such pair |
| `stories/` | The Games page's story menu and the dashboard's narrative: `families.py` finds a game's families of tightly correlated entries and the two presets each loads, `menu.py` writes them up, `compose.py` composes each headline from its legs in the league's own stat words; game context, offer "why" text, parlay theses, offer details. `Why` and the story dek voice the simulation's script reads (`simulation.scripts`) without a figure; the voice contract is `docs/story_voice.md` |
| `persist.py` | Atomic parquet snapshot writers (`write_current_offers`, game corr + pair modifiers, context/stories/details, line movement, and the simulation's two sidecars: `write_current_sim_legs`, the simulated values of the board's player-markets, and `write_current_sim_games`, one row a simulated game) — the `current_*` snapshots the dashboard reads |
| `__init__.py` | A docstring only: its re-exports closed an import cycle through `training`, so import each module by its own path |

### Pillars and the blend — `consensus/`, `model/`, `simulation/`, `blend/`

Each pillar stamps one chance of the offer's `Bet` side at the offer's own line (`Book Prob`,
`Win Prob`, `Sim Prob`); they meet only in `blend/`, whose fit weighs each by its record on
settled posted picks. Imports run `prediction` → `blend` → {`consensus`, `model`,
`simulation`}. Lane brief: [handoffs/three-pillars.md](handoffs/three-pillars.md).

| Module | What's in it |
|---|---|
| `consensus/book_stamp.py` | The sportsbooks' weighted consensus at an offer's own line (`book_consensus`), with the plain mean of the same quotes beside it, as its scoring run saw the archive's ladder. `stamp` takes a loaded `Archive` at scoring time |
| `consensus/book_consensus.py` | The book weights behind that consensus: one table per league holding each book's log-weight on a two-sided quote and on a one devigged from one posted side, and each market's tilt per book; a line's price is the weighted mean of its quotes (`quote_weights`). `fit` estimates a table from the books' own graded quotes (`graded_quotes`: each book's last pre-game quote at a rung over the league's last 13 weeks of play, read through a loaded `Archive`), with a ridge toward even weights; `refit` is reflect's nightly step, written to `data/runtime/book_consensus.json`, which `tables` reads (else the committed `data/config/book_consensus.json`). Design and evidence: [handoffs/profit-engine.md](handoffs/profit-engine.md) §7, M1 |
| `consensus/game_line_spread.py` | The expected score a posted game total or spread implies: the line plus its no-vig price's normal quantile times the league's own spread of results about its lines (`even_line`). `refit` is reflect's nightly step, written to `data/runtime/game_line_spread.json`, which `spreads` reads (else the committed `data/config/game_line_spread.json`); `confer` prices every game line it archives with it |
| `model/serve.py` | `score_league` — a league's player offers matched to their stats (`match_offers`) and scored market by market through `model_prob`; `archive_markets` archives a platform's lines |
| `model/model_prob.py` | `model_prob` — loads a trained model, computes blended probability distributions for a league/market/platform batch, decodes per the cell's target normalization. Temperature and post-hoc price an offer at its authentic sportsbook quote line; an offer at another line moves off that price by the model's own logit gap (`helpers/distributions.anchor_to_reference`; `scripts/tail_pricing.serve` does the same at a test row's authentic `Test Line`) |
| `model/book_quotes.py` | Per-player book quotes both scoring paths read: admission (a DFS platform's own line is not support), the model path's book leg (`book_evs_for_players`; `apply_rung_book_leg` re-legs it from the sportsbook rungs on a cell whose `stat_meta.json` carries `book_leg: "rung"`), the book-fallback path's prices |
| `model/offer_records.py` | `book_over_prob` (devigs the book leg into `Market EV`) and `finalize_records`, the last stage both scoring paths share: boost-aware payouts, the chosen side, the cap on `Win Prob` (`Uncut Win Prob` keeps what it cut) and the gate that holds unquoted offers far from the app's price off the board |
| `model/feature_log.py` | `upsert_feature_log`, `prune_feature_log` — the serve-time feature log, `data/runtime/feature_log/date=YYYY-MM-DD/{LEAGUE}_{market}.parquet`: one row per scored player and game holding the frame fed to the model, its outputs before the book blend, and the decision-time book leg (row contract in the module docstring). Train/serve parity diagnostics, read by `sportstradamus report feature-parity` and kept `FEATURE_LOG_RETENTION_DAYS`; not a dashboard input and never part of `history.parquet` |
| `simulation/` | An event-level engine plays each game 10,000 times at the strength that meets the books' team totals, keeps every simulated box score, and reads `Sim Prob` and `Sim Mean` off them at the offer's own line. `__init__.py` is the serving face: `stamp(offers, scored_at, stats, archive)` for a scoring run, `legs(scored_at)` for the values each of its player-markets was priced off, `games(scored_at)` for each game's scores and game lines (`snapshot.py`), and `update`, `refit_due` (the weekly table refit) and `prewarm` for `reflect`; `LEAGUES` holds each simulated league's module (the NFL's `football/`, the NBA's and the WNBA's `basketball/`, one engine under each league's rules and tables, and the NHL's `hockey/`, each with its play-by-play store; another league reads NaN). A game's simulated games are stored under `data/runtime/sim_draws/` and simulated afresh only when its inputs change or its line moves far. `cli.py` holds the `simulate` commands: a game's report, a slate's, and the validation. Each night `monitor.py` replays finished games on the table that served them, and `health.py` judges them for drift (`drift.py`) and the plumbing for faults (`plumbing.py`), which Lab Diagnostics shows. The pillar's one home, module by module: [simulation.md](simulation.md) |
| `blend/ev_stamp.py` | `stamp_records` — lays the EV stamp on one platform's scored records: the sportsbooks' weighted consensus at the offer's own line as this run read the archive (`book_stamp.stamp`), the simulation's chance (`simulation.stamp`), the fitted win chance and `EV` (`live_fit.score` against the nightly `live_fit.parquet`), that chance kept as `Offer Fit Prob`, the pillars' shares (`fit_curve.shares`) and the slate's picks by that `EV` (`live_fit.picks`). `price_curves` — run once over every platform's stamped records before `find_correlation` sees them: each player offer's `Fit Prob` read off its player-market's one curve (`fit_curve.stamp`), `Fit Prob Low` and `EV` moved with it, `Fit Mean` and `Fit Median` stamped and the picks drawn again. `EV_STAMP_COLS` names the columns, which ride to `current_offers` and history |
| `blend/live_fit.py` | EV's win chance: one penalized logistic fit per league, app, class of sportsbook coverage and market level, on settled posted picks, of the app's fair price and each pillar's chance at the same line, a term each (`TERMS`, `PILLAR_PROBS`; a pillar that did not price an offer adds zero, and a term no row feeds is never fitted) (`fit`; the fit has no level of its own, each pick kind keeps its own slope on the app's price, an app's offers with one side posted are priced from that side's payout less the app's overround and fitted apart, and a model change registered in `data/config/model_changes.json` earns its own model weight from its date); `score` prices offers with the table on the side the model took, with a one-sided lower bound; `strata` yields each fitted row with the offers it prices, for `score` and `fit_curve.shares`; `picks` names a slate's picks by that `EV`; `walk_forward` prices each game date from earlier dates only. Nightly writes the table (`data/runtime/live_fit.parquet`) and prophecize prices each offer's `EV` with it. Design and evidence: [handoffs/profit-engine.md](handoffs/profit-engine.md) §5.1, §5.3 |
| `blend/fit_curve.py` | The fit's distribution, one per player-market: each of its offers' model, book and simulation distributions in a log pool weighted by what each earned in the fit (`shares`), censored at 0, averaged over every line both apps post and tilted to those offers' fitted chances (`curve`, the tilt in `tilt.py`); `stamp` reads each offer's chance off it and writes `Fit Mean` and `Fit Median`, the board's Projection. The dashboard redraws a curve from the snapshot and `current_sim_legs.parquet` with the same `curve`, so the module imports no simulation and opens no archive. Design: [handoffs/three-pillars.md](handoffs/three-pillars.md) §4.1 |
| `blend/tilt.py` | `fit` — the one tilt of a player-market's pool, exp(θ₁z + θ₂z²) in the pool's standard scores: θ₁ alone meets one line's mean target by root-finding, and over two or more lines both minimise the log loss against every offer's fitted chance, with the pool first stretched on a log scale from its median by s (`STRETCH_SPAN`) at `STRETCH_PRICE` per unit of log s. `TILT_SPAN` bounds θ₁; `SPREAD_SPAN` keeps θ₂ at most 0, so θ₂ narrows and the stretch widens |
| `blend/pillar_scores.py` | The pillars' nightly scorecard on the fit's settled window: each pillar's Brier and log-loss gain on the app's price, its bias and reliability bins, and its mean's error by market (`scores`, `calibration`). `reflect` writes `pillar_scores.parquet` and `pillar_calibration.parquet`, which Lab Diagnostics draws: [handoffs/three-pillars.md](handoffs/three-pillars.md) §4.2 |

### `strategies/` — Bet sizing and contest construction

| Module | What's in it |
|---|---|
| `kelly.py` | `fractional_kelly_stake`, taking the trust weight its caller supplies (`model_shrinkage`; `NO_EVIDENCE_SHRINKAGE` is the weight for a cell with no measured skill), and the `kelly` CLI, which sizes a recommendations YAML's entries by Kelly on their fitted hit chance. pyyaml / tabulate are ordinary runtime dependencies imported at module top |
| `underdog_pickem.py` | `PickemConfig`, `RecommendedEntry`, `construct_entries`, and the `bet pickem` command. Pure orchestrator — no math: it takes the entry search's rows over the last board run's scored records (`pool_load`), ranks them by their fitted `EV` and stakes none ([profit-engine.md](handoffs/profit-engine.md) §5.3). Covers Power and Flex; emits `data/recommendations/{date}_{platform}.yaml` |
| `_pickem_emit.py` | YAML-emit helpers split out of `underdog_pickem.py` |
| `ledger.py`, `_ledger_*.py`, `entry_boards.py`, `entry_replay.py` | Freeze dashboard prices, select and settle paper entries, and summarize for Receipts. See [policy v6](handoffs/sim-bettor-ledger.md#policy-v6) |
| `profit_sim.py` | Kelly-sized profit / ROI / Sharpe / drawdown backtest |
| `slip_engine.py` | Live slip scoring for the dashboard's builders and the bettor ledger's selection, on the legs' fitted chances with the model's claim beside it, and the payout at which a slip breaks even — the one sanctioned live calc |
| `README.md` | Module-level docs: pick'em entries, the trust weight, dependencies |

### `collectors/` — Authenticated data collectors

Shared framework (`transport.py`, `auth.py`, `catalog.py`, `runner.py`,
`report.py`, `tabular.py`, `dispatch.py`, `commands*.py`, `_options.py`, `cli.py`)
for cookie/bearer authenticated sources, plus one subpackage per source:
`fantasypoints/` (`fetch fp`), `cleaningtheglass/` (`fetch ctg`),
`baseballsavant/` (`fetch savant`). Each writes period-keyed snapshots — by game
week for FP, by date for the other two — that `stats/` loaders fold into
features. Beside them sit modules that are not a `Source`: `headshots.py`
(`fetch headshots`) fills the dashboard's player-headshot cache;
`underdog_capture.py`, `lineup_capture.py`, `weather_capture.py` and
`injury_capture.py`, written from each `prophecize` run, store what the run could
know (line states and starters for the T2a / T2b reads, game-window forecasts and
injury lists for the model build) as parquet under `data/runtime/` the dashboard
never reads (the last three store each league through `capture.py:capture_league`);
and `weather_history.py` (`fetch weather-history`, sharing
`weather.py` and the venue table `data/config/venues.json` with the capture) and
`injury_history.py` (`fetch injury-history`, with `game_absences.py`'s per-game
NBA / WNBA / NHL lists) pull the training-side history dev-side; NBA's gamelog update also keeps its current season's per-game lists fresh, since `stats/availability.py` reads them at serving. Canonical guide: [docs/data_collectors.md](data_collectors.md).

### `dashboard/` — Streamlit dashboard

| Module | What's in it |
|---|---|
| `__init__.py` | `run` behind the `sportstradamus dashboard` subcommand — launches Streamlit on `dashboard/app.py` with the file watcher off |
| `app.py` | Main Streamlit app: page registry and navigation |
| `data.py` | Mtime-keyed cached loading of the parquet snapshots |
| `theme.py` | Non-Streamlit mirror of the design tokens (see [DESIGN.md](../DESIGN.md)) |
| `assets.py` | Ambient-art loader over `data/assets/ambient/ambient_manifest.json` — a slot renders only when it names a file on disk (downscaled to 1600 px WebP at import), else the token gradient; `placement` picks hero crop vs. the Tonight card-deck tiling (slot catalog: [art_assets.md](art_assets.md)) |
| `static/` | Hand-authored favicon; the `st.logo` files land here when commissioned |
| `columns.py`, `legs.py`, `lenses.py`, `narrative.py`, `viewport.py` | Scoring-column semantics; leg lookup and the picks' record line; preset filter lenses; narrative display; mobile detection |
| `surfaces/` | The pages: board, tonight, games, receipts, and the lab_* diagnostics surfaces |
| `components/` | Reusable widgets: slip dock/builder, offer cards, tickets, deep-dive, gate matrix, the simulation health panel (`sim_health.py`), and the constellation family — `constellation.py` orchestrates the figure; `_spring` (shapeless layout), `_slate` + `_shapes` (dealt templates), `_traces` (node/edge/label builders), `_spacing` + `_layout` (px geometry), `_deep` + `_deep_layer` and `_wider` + `_sky` (the two lenses) |

The dashboard reads pre-computed parquet snapshots only — it never opens the
DuckDB archive. DuckDB holds an exclusive file lock for the lifetime of any
read-write connection, and the dashboard is the only long-lived process in the
system, so an accidental `Archive()` import would block every writer job.
Enforced by `tests/golden/test_dashboard_no_archive_lock.py`; modules shared
with the pipelines use `LazyArchive` from `sportstradamus.helpers`. The same
test file pins that no dashboard module imports `sportstradamus.simulation`: a
player-market's simulated values reach the dashboard in
`current_sim_legs.parquet` and a game's simulated scores and lines in
`current_sim_games.parquet` (`data.load_current_sim_games`), which the Games
page's lines panel (`components/game_lines.py`) and a line's detail dialog
(`components/deep_dive_model.render_line_simulation`) read.

### Other top-level modules

| Module | CLI command | What it does |
|---|---|---|
| `moneylines.py` | `confer`, `vigil` | Odds API ingest for game-level and player-prop markets: `get_moneylines`, `get_props`; `confer` then retries a pending paper decision. `vigil` fetches the games due their capture, each ahead of the last `prophecize` run that can record it |
| `books/` | (called from `prediction/cli.py`) | Underdog (`underdog.py:get_ud` — player props, team/game markets, alternate lines) and Sleeper (`sleeper.py:get_sleeper`) scrapers. Underdog API reference: [underdog_api.md](underdog_api.md) |
| `nightly.py` | `reflect` | Resolves predictions against results; historical parlay performance |
| `upkeep.py` | (`reflect`'s last stages) | The odds backfill every night, then the Fantasy Points and Cleaning the Glass fetches, the gate-status PR and the headshot refresh when each is due |
| `analysis.py` / `clv.py` | — | Outcome resolution for `reflect` (`resolve_history`, `annotate_offer_outcomes`, Kelly at the platform payout), the nightly profit-sim precompute, proper scoring rules (Brier skill, Murphy decomposition, coverage); closing-line-value computation, each row's close read as of its kickoff (`clv.commence_times`) |
| `realized.py` | — | The one pricing truth for realized performance: settled offers the platform posted, priced at the platform payout and counted once per prop from `COUNT_ONCE_FROM` (`settled_offers`; `last_scored_lines` is that count-once mask alone, taken by the Receipts filter before it drops pushes), windows, the posted / recommended cohorts (`recommended`), the play `ev_edge`'s rule (`lower_bound_clears`), the by-side ledger and the calibration summary. Receipts, Lab › Diagnostics and `reflect` all read it |
| `plays.py` | — | Plays: named rules that pick sides from the board, scored in money. `posted_sides` lays out both sides of every settled offer, each graded at its own payout; `play_record` is the money table (per play, league and pick kind: legs, hit rate against break-even with an anytime-valid bound, return a leg, and the exact return of the one-leg-per-game Power entries those legs could have built); `entry_record` scores the engine's own graded entries. Lane brief: [handoffs/profit-engine.md](handoffs/profit-engine.md) |
| `skew_normal.py`, `skew_normal_centered.py`, `double_poisson.py`, `hurdle.py` | — | Custom PyTorch distributions for LightGBMLSS (SkewNormal, centered parametrization, Double Poisson, HurdleZINB) |
| `history_schema.py`, `leg_schema.py` | — | Canonical schemas for the prediction-history frame and structured parlay legs |

---

## Data Flow

```
confer  (moneylines.py)
  get_moneylines() / get_props()   ← Odds API
        │
        ▼
  Archive.write()  →  archive/archive.duckdb

meditate  (training/cli.py)
  Stats{League}.load() / update()  ← league APIs / cached artifacts in data/leagues/{league}/
  Stats{League}.get_training_matrix(market)
        │
        ▼
  training/pipeline.train_market()
    ├─ distribution_selection.step_select_distribution()  (stat_meta dist, else data-driven)
    ├─ hyperparams.run_hyper_opt()  (Optuna)
    ├─ LightGBMLSS.fit()
    ├─ dispersion calibration + temperature scaling
    └─ model pickle → data/models/{LEAGUE}_{market}.mdl
  training/report.report() → data/training/model_stats.parquet (+ .csv mirror)

prophecize  (prediction/cli.py)
  books.get_ud() / get_sleeper()   ← Underdog / Sleeper APIs
  Archive.get_slate_lines() / get_reference_line() / get_ev()
  Stats{League}.get_stats(market, offers, date)
        │
        ▼
  prediction/scoring.score_platform()   (one stage per app: a failed app is logged; the run goes on, exits 1)
    └─ process_offers()
         ├─ model/serve.score_league()  →  model_prob.model_prob()   (player lines)
         │    └─ model/feature_log.py  →  data/runtime/feature_log/  (diagnostics)
         ├─ score_team_offers()   (team, matchup and game lines: the pricer's seam)
         └─ blend/ev_stamp.stamp_records()   (book_stamp, simulation.stamp, live_fit.score, fit_curve.shares)
  blend/ev_stamp.price_curves()   (every app's records at once: fit_curve.stamp, live_fit.picks)
  prediction/correlation.find_correlation()
  prediction/parlay.beam_search_parlays()
  prediction/stories.*
        │
        ▼
  prediction/persist.py  →  parquet snapshots the dashboard reads
  history.parquet / parlay_hist/ day partitions / gated_offers.parquet (held off the board)
  helpers/io.write_ledger_pool()  →  data/runtime/ledger_pool.parquet   (offline pickem)
  strategies/entry_boards.capture_board()  →  data/runtime/entry_boards/  →  strategies/ledger.run_commit()

sportstradamus bet pickem  (strategies/underdog_pickem.py)
  strategies/underdog_pickem.pool_load()   (both apps' records off the last board run's ledger_pool.parquet)
  prediction/correlation.find_correlation(contest_variant=...)
  strategies/_pickem_emit.rank_and_dedupe()   (by fitted EV; no stake)
        │
        ▼
  data/recommendations/{date}_{platform}.yaml
        └─ sportstradamus bet kelly    (offline sizing)
```

**NFL comp data:** Player-comp aggregates for NFL come from FantasyPoints
season exports (refreshed to `src/sportstradamus/data/player_data/NFL/{year}/`)
plus PBP-derived aggregates from `nflreadpy` via `stats/nfl_pbp_agg.py`.
These are distinct from the `nflreadpy` weekly logs that drive training
features. `scripts/comp_feature_stability.py` validates year-over-year
stability as a gate before `scripts/optimize_comp_weights.py --save`.

---

## Where to Find Things

| I want to... | Look here |
|---|---|
| Change which markets a league trains | `training/markets.py` → `ALL_MARKETS` |
| Change which distribution a stat uses | `src/sportstradamus/data/config/stat_meta.json` (`dist` field) |
| Control which cells train and serve | `stat_meta.json` per-cell `shipped` field — `"withheld"` (matrix kept warm, training skipped, test set moved to `test_sets/prior/`, pickle pruned) / `"devel"` / `"main"` release surfaces |
| Change which books feed consensus lines | `moneylines.py` — `confer` keeps every sportsbook the Odds API returns for the `us` region (`us2` for `US2_ONLY_MARKETS`); `helpers/training_quotes.py:DFS_PLATFORM_BOOKS` keeps pick'em platforms out of the consensus (`helpers/archive.py:_sportsbook_line`) |
| Add a player name alias | `src/sportstradamus/data/config/name_map.json`, applied by `helpers/text.py:remove_accents`. Point it at the spelling the archive holds the sportsbook quotes under: training joins quotes to the gamelog by name. Moneypuck drops the non-ASCII letters of some NHL names (`Tim Sttzle`), so an NHL rookie whose name has one needs an alias; `StatsNHL.load` respells the stored gamelog and rosters through it |
| Understand a training stats metric | `training/report.py` (schema owner) + [docs/ship_gate.md](ship_gate.md) for the gate columns |
| Know where `kelly_shrinkage` is read | `dashboard/components/slip_builder.py:slip_shrinkage` — the slip rail takes the lowest of its legs' cells from `data/training/model_stats.parquet` |
| Tune the Kelly sizing constants | `strategies/kelly.py` — `DEFAULT_KELLY_FRACTION`, `MAX_FRACTION_OF_BANKROLL`, `NO_EVIDENCE_SHRINKAGE` |
| Change the Optuna hyperparameter search | `training/hyperparams.py` → `run_hyper_opt` |
| Change how distributions blend with bookmaker lines | `helpers/distributions.py` → `fused_loc` |
| Update the season start date for a league | Nothing: `Stats.load` reads it off the gamelog, and `Stats.adopt_feed_opener` moves it to the feed's opening night when a new season nears ([OPERATIONS.md](OPERATIONS.md)) |
| Run a `Stats.update()` in the offseason | `SPORTSTRADAMUS_FORCE_UPDATE=1` — bypasses the season window (`helpers/odds_budget.py:update_window_open`) |
| Refresh the per-cell SHAP diagnostic CSVs | `training/shap.py:see_features` — diagnostics only; training uses the full unfiltered candidate feature set |
| Change book reliability weights | `training/calibration.py` → `fit_book_weights`, or edit `data/config/book_weights.json` |
| Refit the book weights behind the EV stamp's `Book Prob` | Nothing to run: `reflect` refits them nightly (`book_consensus.refit`; [OPERATIONS.md](OPERATIONS.md)) |
| Refit the pair model behind a league's entry correlations, or give a league one | `meditate` refits a league's table at the end of its whole-league pass, and `meditate --rebuild-correlations --league X` without retraining; `scripts/sync_to_prod.sh` sends it ([OPERATIONS.md](OPERATIONS.md)). A league gets a table by committing its first one, fitted by `pair_fit` and accepted as [handoffs/pair-correlation.md](handoffs/pair-correlation.md) §5 sets out, to `data/config/pair_correlation.json` |
| Let a shipped model change earn its own weight in the EV fit | Add `{league, date, note}` to `data/config/model_changes.json` (`date` = the first game date the changed models score) when a send changes what a served model knows; never for the routine weekly retrain ([handoffs/profit-engine.md](handoffs/profit-engine.md) §5.1) |
| Refit how the training read levels historical book prices | `scripts/fit_book_decode.py` writes `data/config/book_decode.json` under the frozen protocol in `docs/handoffs/i6d-decode-preregistration.md`; then re-inject the cached matrices (`scripts/inject_backfilled_odds.py`) and retrain |
| Find why a comp feature has a certain weight | `data/config/playerCompStats.json` + `scripts/optimize_comp_weights.py` |
| See how a cell's recommended legs would have done on held-out rows | `sportstradamus report tail-scorecard` (`scripts/tail_scorecard.py`; re-serve in `tail_pricing.py`, information test in `tail_information.py`) — the 5 %-edge rule (the paper play `model_edge`) replayed at the archived DFS rungs; a diagnostic, never a gate |
| See the 5 %-edge rule replayed at posted rungs and market lines, read against the live record | `sportstradamus report realized-replay` (`scripts/realized_replay.py`) — the offline realized-money replay: the `posted` scope (dumps priced at the posted rungs by their own pickle) and the first replay's scopes with the L2 league gap column; a report, never a gate (`docs/ship_gate.md`) |
| See what each play's legs, and the engine's own entries, returned in money | `sportstradamus report play-replay` (`scripts/play_replay.py`) — the money tables (`plays.play_record`, `plays.entry_record`) over a window of game dates, from this box's history and parlay history or frozen copies, written to a sandbox directory; a report ([handoffs/profit-engine.md](handoffs/profit-engine.md)) |
| Judge a candidate against a baseline on the rows we price | `sportstradamus ship priced` (`scripts/priced_score.py`) — KEEP / KILL / NEUTRAL on posted rungs and priced held-out rows, intervals over whole game dates; the rule is in `docs/ship_gate.md`, "The priced-row verdict" |
| Price a cell's book leg from the sportsbook rungs instead of the decode | `stat_meta.json` `book_leg: "rung"` per cell (the owner flips it after the X3 read; default `"quote"`) — `model/book_quotes.py:apply_rung_book_leg` through `Archive.get_ladder_rungs`; `docs/ship_gate.md`, "The rung book leg" |
| Serve a cell's mean from the plain squared-error model, keeping the distribution's shape | `stat_meta.json` `mean_anchor: "plain"` per cell (default `"none"`; the owner sets it on a KEEP; `meditate --mean-anchor` overrides it in a sandbox) — the pickle carries the booster under `mean_anchor`, so serving reads no stat_meta; an anchored dump adds `MeanAnchor` |
| Pull a cell's served price toward the sportsbook | `stat_meta.json` `book_pull` per cell, the share of the way to the book's price (set at a league send from its book-pull read; absent: no pull) — `helpers/distributions.apply_book_pull` in `model/model_prob.served_over_and_push`, `training/calibration_chain.py` and `scripts/tail_pricing.serve`; the pickle carries the knob, so serving reads no stat_meta; the rule is in `docs/ship_gate.md`, "The book pull" |
| Fill the simulation's NBA, NHL, MLB or WNBA play-by-play store with past games | `sportstradamus admin backfill-play-by-play --league NBA`, `NHL`, `MLB` or `WNBA` (`scripts/backfill_play_by_play.py`) — [simulation.md](simulation.md) §11, §12, §13 |
| Check that serving feeds a model the features it trained on | `sportstradamus report feature-parity` (`scripts/feature_parity.py`) — re-scores the serve-time feature log through the model file each row names (the served pickle or its `data/models/prior/` copy), compares each logged row with its training-matrix row feature by feature and by the model's own probability, flags a cell whose difference has a root mean square above one percentage point at the lower end of its player-clustered 95% interval, ranks cells by that RMS as served times their settled live legs, and lists settled cells and dates the log missed; `--fixed-file` scores every logged row through the served pickle instead, and `--versions` adds the paired same-leg difference between model versions. Dev-side and read-only; a diagnostic, never a gate |
| Capture what a run could know | `collectors/underdog_capture.py` (per prophecize poll: line states, pill entry counts), `collectors/lineup_capture.py` (per prophecize run: MLB / NHL / NBA starters), `collectors/weather_capture.py` (per run: NFL / MLB game-window forecasts), `collectors/injury_capture.py` (per run: ESPN injury lists, all leagues); parquet under `data/runtime/`, never read by the dashboard |
| Pull weather or injury history for training | `sportstradamus fetch weather-history` (`collectors/weather_history.py`: archived forecasts for played games, `data/leagues/<league>/weather_history.parquet`), `sportstradamus fetch injury-history` (`collectors/injury_history.py` + `collectors/game_absences.py`: `player_data/<league>/injuries/<season>.parquet` for all five leagues, NHL injured-reserve moves in `player_data/NHL/injured_reserve/<year>.parquet`); dev-side |
| Read removed code | git is the archive: `git log --diff-filter=D --name-only -- <path>` finds the commit that deleted it |

---

## Stable Seams

These boundaries are designed to be extended by **importing** them, not by
editing them. New work plugs into a seam; a seam itself changes only when the
change is about the seam.

| Seam | Home | Who imports it |
|---|---|---|
| Data collectors | `collectors/` — subclass `Source`, wire with the command builders | any new data source (the fp/ctg/savant pattern) |
| Cell lifecycle | `stat_meta.json` `shipped` flag; serving a new strategy touches `stat_meta.json`, `training/baselines.py`, and the `model/model_prob.py` decode | model ships/demotes |
| Target normalizations | `training/baselines.py` registry — add a slug + forward/decode pair; no pipeline edit | new target transforms |
| Payout curves | `prediction/payouts.py` + `data/config/underdog_payouts.json`; Sleeper is a per-leg-multiplier EV path, not a table entry | every product pricer |
| Joint pricing (Σ/copula) | `prediction/joint.py`; Σ is assembled only in `correlation.py` → `GameArrays`; consumed only via `joint.parlay_payout_prob` (an entry's price) and `joint.pair_joint` (the search's pair grid) | parlay pricing; dashboard/stories read-only |
| Money sizing | `strategies/kelly.py` — `fractional_kelly_stake` | whatever stakes money sizes through it: the slip rail, `bet kelly` |
| Dashboard snapshots | `prediction/persist.py` atomic parquet writers; the dashboard reads parquet only: it opens no `Archive` and its modules import no `simulation` (golden-enforced) | anything surfacing data in the dashboard |
| Pillars | each pillar's `stamp` writes one `<X> Prob` column; they meet only in `blend/`: `live_fit.PILLAR_PROBS` and `TERMS` price them, `fit_curve` pools their distributions and `pillar_scores.PILLARS` grades them (three-pillars.md §4) | a new pillar |
| Simulated leagues | `simulation.LEAGUES`: a league's module gives its store, weekly table, inputs and engine ([simulation.md](simulation.md) §10) | the MLB engine |
| Line legs | `prediction/team_legs.py` (slot, identity, pairing rule) and `prediction/scoring.py:score_team_offers` (the pricer's seam) | the team-market pricer, the pair table's line cells |
| Game scoring bundle | `prediction/parlay.py:GameScoringContext` (subset re-pricing) | story menu, slip engine, product engines |

---

## Adding a New League

1. **Create `stats/{league}.py`** — subclass `Stats` from `stats/base.py`:
   - seed `self.league` and the `season_start` a box with no gamelog yet falls back on
   - implement `_update()` and the game parser it calls (`parse_game` in MLB and NHL) —
     parse one raw API game into the standard gamelog columns
   - override `load()` / `update()` only for league-specific post-processing;
     the base class provides the uniform artifact load and the season-windowed
     update loop
   - ensure `get_stats` and `get_training_matrix` produce the same feature
     columns (most of this is inherited; league hooks fill the league-specific
     profiles)

2. **Export it** from `stats/__init__.py`.

3. **Add markets** to `training/markets.py` → `ALL_MARKETS["{LEAGUE}"]`.

4. **Add per-cell entries** in `data/config/stat_meta.json` for each market —
   see [Adding a New Market](#adding-a-new-market) for the cell shape. New
   cells start `"shipped": "withheld"`.

5. **Add stat name mappings** in `data/config/stat_map.json` and
   **abbreviations** in `data/config/abbreviations.json`.

6. **Register the class** in the explicit `(league, class)` tuple in
   `training/cli.py` and in the class tuple of `stats/live.py`, and add the league
   to the `--league` `click.Choice` list in `training/cli.py`.

---

## Adding a New Market

A "market" is a betting category for a single stat in a single league (e.g.
"assists", "strikeouts"). To add one:

1. **`data/config/stat_meta.json`** — add a per-cell entry:

   ```json
   "{LEAGUE}": {
     "{market}": {
       "dist": "SkewNormal",
       "shipped": "withheld",
       "target_normalization": "ratio_meanyr",
       "posthoc": "none"
     }
   }
   ```

   Pick the distribution family from whether the stat is continuous or
   count-valued and whether it is zero-inflated (`SkewNormal`, `NegBin`,
   `ZINB`, `DPO`, `Mixture` — the families `distribution_selection.FORCEABLE_DISTS` accepts).
   `Mixture` is research-only: its strategy trains and scores in the sweep but
   lacks the `serve` capability (`model_strategy/specs.py`), so serving refuses it.
   `shipped: "withheld"` keeps the cell's model out of training and serving (its
   quoted offers serve the book consensus) until it clears the offline gates (see [docs/ship_gate.md](ship_gate.md)). Optional
   knobs (`blending`, `zinb_mode`, `dist_training_loss`, `sn_param`,
   `hpo_selection`, `count_dispersion_objective`) default sensibly when absent.

2. **`data/config/stat_map.json`** — map the sportsbook's name for the stat to
   the internal name.

3. **`training/markets.py` → `ALL_MARKETS`** — append the market string to that
   league's list.

4. **`stats/{league}.py`** — ensure `get_training_matrix` handles the new
   market key and produces a valid matrix with its `Result` column, and
   `get_stats` produces the same feature columns for live offers.

5. Run `sportstradamus meditate --league {LEAGUE} --market {market}` and review the
   new row in `data/training/model_stats.csv` (mirror of the parquet).

---

## Onboarding a New Kind of Line

A kind of line is a market level, window and platform no fit table has seen: Underdog's matchup
spreads, Sleeper's game totals, an NHL first period. A player market has its own ladder
(`shipped: "withheld"` above); a kind earns its picks on the live replay:

1. **Listed.** A posted line prices at once at its app's own fair price (`Game Fair Prob`),
   with no interval, and its EV is that price's return at the price the app posts:
   Sleeper's ask plus its fee for $1 of settlement, Underdog's displayed payout
   (`scoring._app_price`). `Pick` stays off.
   Evidence gates a line's *claims*, never its presence: a line with no EV never reaches the
   board or `history.parquet`, so no fit row is ever built for it.
2. **Recorded.** `prophecize` writes each pre-slate row to history, stamped `Game Published At`,
   and saves the app's whole pre-slate board to the live replay (`GAME_APP_REPLAY_DIR`).
3. **Fitted.** The nightly `ev fit` stage fits the kind on history's game rows plus the live
   replay's settled selections (`game_app_replay.replay_legs`; the replay holds the app's
   whole board, history only the lines that reached ours). It adds the kind's row once it
   holds `MIN_FIT_LEGS` legs. From then the fit prices the kind's lines, so the board shows
   their edges, negative ones included.
4. **Validated.** `blend/game_validation.validated_game_prices` reads the live replay's
   pre-slate board on `MIN_TRAIN_DATES` dates: Brier under 0.25 in the 14-day and 3-month
   windows, and a positive return from the top three daily edges, no worse than the
   controls'. The nightly `game app replay` stage writes the same grading by market to
   `game_app_replay_scorecard.parquet` (Games page, replay panel). Validation gates `Pick`
   alone: only a validated kind's lines can be picks.

To add a kind:

- Stamp its `Market Level` (and `Game Market` / `Game Window` for a game selection) where the
  scraper builds the offer, and score it in `prediction/scoring.py`.
- Add a case to `_FIRST_LINES` in `tests/golden/test_ev_stamp.py`: the test prices it against a
  fit table that has never seen it and asserts a finite EV, `Pick` off.
- After its first run read the log for `lines scored but none reached the board`
  (`prediction/cli._build_entries`): that line names a platform, league and level whose scored
  lines the entry search dropped whole.
- Let it sit in shadow until step 4 passes; a kind that fails shows its fitted edge but is
  never a pick. Do not loosen a replay threshold to graduate it.

A `team` line (team totals, team TDs) is archived for training and not scored: it has no
pricer, so it never reaches the board.

---

## Modifying the Training Pipeline

The training loop is `training/pipeline.py` → `train_market`, an orchestrator that calls one
step per stage; each stage's code is in the module named here (`training/`). The stages in
order:

1. **Data loading** — `matrix.step_prepare_matrix`: `Stats.get_training_matrix` →
   `data.trim_matrix`; then `splits.step_build_splits`
2. **Distribution selection** — `distribution_selection.step_select_distribution`: the hidden
   `--dist` override when given, else the cell's `stat_meta.json` `dist`; an
   unset cell gets SkewNormal when `global_mean >= 2`, else ZINB when its zero
   rate clears `GATE_PUBLISH_THRESHOLD`, else NegBin
3. **Target normalization** — SkewNormal targets pass through the
   `training/baselines.py` strategy named by the cell's
   `target_normalization` slug (decode happens in `model_prob`)
4. **Hyperparameter search** — `hyperparams.step_select_hyperparams`: Optuna via
   `hyperparams.run_hyper_opt`, warm-seeded from the previous pickle's best params when one
   exists; `calibrated_search.py` ranks the trials for a cell with `hpo_selection: calibrated`
5. **Model fit** — `model_fit.step_fit_model` (`LightGBMLSS.fit`), then
   `model_fit.step_predict_splits`
6. **Dispersion calibration** — `dispersion.step_calibrate_dispersion`: CRPS-loss scalar
   minimization on the validation set
7. **Temperature scaling** — `line_probabilities.step_calibrate_temperature`: Brier-loss
   minimization on the validation set
8. **Calibration-method selection** — `training/posthoc.py` fits the cell's
   `posthoc` slug on the validation split. Stages 6 to 8 run inside
   `calibration_chain.step_calibrate_and_serve`, after the decode (`decode.py`) and the fusion
   with the book (`fusion.py`); a holdout-blind run cross-fits them (`crossfit.py`)
9. **Evaluation + diagnostics** — `fit_diagnostics.step_evaluate_served`: held-out test set
   scoring; diagnostics are written into the model pickle alongside the model
10. **Save** — `model_pickle.build_filedict`, then `artifacts.step_persist_artifacts`: pickle
    to `data/models/{LEAGUE}_{market}.mdl`, after
    `prior_models.keep_prior_model` sets aside the served file and test set it replaces;
    `report()` then rebuilds `model_stats.parquet` and computes the ship gates

A cell with a `Selected` list in `feature_filter.json` trains on that list (a
held-out pruning that passed the pipeline's own chain); every other cell trains on the
full candidate set returned by `Stats.get_stat_columns(market)`. `training/shap.py`
runs after each fit for drift monitoring only.
