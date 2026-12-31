# AGENTS.md

Rules for every coding agent (Claude Code, Copilot, Codex) and human in this repo. This file is
the one canonical home for them; `CLAUDE.md` imports it, `.github/copilot-instructions.md`
points here. Reference docs are read when a task needs them (see "Where to look").

## Project

Sportstradamus prices player props and DFS pick'em entries from three pillars (sportsbook
consensus, LightGBMLSS models, a game simulation) blended by a fitted EV. Python 3.11 + Poetry,
package `src/sportstradamus/`. Production is cron jobs on a remote box that runs the **`devel`**
branch (`main` lags); a push to `devel` deploys. Solo-maintained: every helper and fallback is
something one person fixes months later.

## Gates — run before saying done

```bash
scripts/check.sh          # fast: ruff check + format, the default pytest run (≤ 30 s)
scripts/check.sh --full   # + mypy, vulture, slow tests, integration (fake mode), pylint duplicate-code
```

Run the fast gate after every change and `--full` before a push (the git pre-push hook runs it;
install once with `poetry run pre-commit install --hook-type pre-commit --hook-type pre-push`).
CI runs `--full`. CLI flag change: `REGENERATE_SNAPSHOTS=1 poetry run pytest tests/golden/test_cli_help.py`.

## Writing code

Default is less code. Match the code around you; no textbook patterns over it.

- **Scope.** Only what was asked or clearly necessary. Unrelated work worth doing: say so, don't do it.
- **No defensive code.** No handling, fallbacks or validation for cases that can't happen. Catch
  only exceptions you can handle; no bare `except:`; let the rest fail loud. EAFP over pre-checks;
  no `hasattr`/`getattr`-default papering over our own code.
- **Comments say why, never what.** No banners, no `# Note:`. Docstrings only on public API and
  only when they add to the signature. Don't annotate code you didn't otherwise change.
- **Few deep functions.** No wrapper that only renames and forwards, no build-and-invoke thunk;
  one logical operation within ~3 layers of our calls. No class where a function does; no
  factory/strategy/DI scaffolding before three real implementations.
- **Reuse first.** Grep `sportstradamus.helpers` and the package before writing a utility; use
  stdlib/pandas/numpy before a hand loop. Same logic in two places: consolidate. Parallel
  per-league blocks stay only if they are the same shape over different knowledge, marked
  `# pylint: disable=duplicate-code` with a one-line reason (the duplicate-code gate enforces it).
- **Types in moderation.** Annotate public signatures; avoid `Any`; model shapes with
  `dataclass`/`TypedDict`/`Protocol`.
- Complexity limits (enforced by `.claude/hooks/complexity-gate.py` in pre-commit): cyclomatic
  ≤ 10 (`# style: allow-complexity` + reason up to 49), nesting ≤ 4, function ≤ 200 lines.

## Hard rules

- No new monoliths: a file past ~300 lines means check you're in the right module
  (`docs/ARCHITECTURE.md` §Package Map).
- No back-compat shims or re-export bridges; move a symbol, fix every caller, delete the old path.
- No commented-out code. No orphans: removing a caller means grep and delete what it leaves unused.
- No magic numbers: module-level constant with a one-line reason.
- Money is `Decimal`, never `float`. CLIs use `click`; long scripts show `tqdm`.
- The dashboard reads parquet snapshots only and never opens the DuckDB archive (its lock blocks
  every cron job); use `LazyArchive` in modules it imports. Dashboard UI work: read `DESIGN.md`
  first; its FIXED tokens are inviolable. Banner/caption timestamp lines show only the timestamp.
- New cron work is a stage of the job of its cadence (`helpers/stages.py`), never a new job.
- Docs: one canonical home per fact, cross-reference instead of restating, revise stale text in
  place; changelogs are short one-line entries (`docs/STYLE_GUIDE.md` §16).

## Tests

- Test behaviour at a seam a production job uses (CLI, pipeline stage, persisted-file writer or
  reader, dashboard render, public function), one representative per behaviour family. No pins on
  internal helpers whose behaviour a higher seam already covers.
- Add to the module's existing test file before creating one. Loop over config tables (or use
  pytest's `subtests`) instead of parametrize cross-products.
- A test over ~1 s gets `@pytest.mark.slow`. Research/diagnostic-script tests live in
  `tests/diagnostics/` (CI only). Characterization tests written before a refactor are deleted
  when it lands. Closing a lane prunes its tests to representatives.

## Judging model changes

The priced population is the validation set: keep or kill a candidate by its error on held-out
props an app or book actually posted, at the posted line (the realized replay's `posted` rungs, or
held-out rows with `QuoteAuthenticity` `pickem`/`authentic`), mean error and Brier, intervals
resampling whole game dates. Agreement with the line is information, not a verdict. Error is the
floor; a change that passes is kept only if its information weight rises and its play's return
does not fall against the control on later dates. Older verdicts judged on all rows are
unverified. Detail: `docs/ship_gate.md`, `docs/handoffs/profit-engine.md` §5.2 and §7,
`docs/gbdt_feature_study.md` §15.

## Research first

Before changing a distribution family or dispersion mechanism, flipping a `shipped:` value in
`stat_meta.json`, editing a file listed in `.claude/research_gated.txt`, or building a lever
flagged in `docs/handoffs/model_improvement_track.md` §8.2: write a cited brief to
`/tmp/researcher_<topic>.md` first (or a one-line justification to `.claude/.state/research_waiver`).

## Boundaries

- Never read `creds/keys.json` or print the crontab. The production box is read-only unless the
  owner asks.
- Don't commit unvetted work on the shared `devel` checkout: the owner's editor syncs it, and a
  push deploys. Work on a branch in a worktree; fast-forward `devel` after the gates pass.
- Multi-module work: one worker per module, the coordinator reviews diffs and runs the gates.

## Where to look

| Task | Read |
|---|---|
| Package map, data flow, config files, adding a league or market | `docs/ARCHITECTURE.md` |
| Cron jobs, stages, deployment, sync to prod, incidents | `docs/OPERATIONS.md` |
| Ship gates, `model_stats.parquet` columns, serving control | `docs/ship_gate.md` |
| Simulation pillar | `docs/simulation.md` |
| Roadmap and active lanes | `docs/sportstradamus_roadmap_v3.md`, then `docs/handoffs/<lane>.md` |
| Underdog/Sleeper endpoints | `docs/underdog_api.md` |
| Dashboard look and UX | `DESIGN.md`, `docs/dashboard_ux_redesign.md` |
| Style detail, glossary, smell → rule table | `docs/STYLE_GUIDE.md` |
| Setup, credentials stubs for tests | `CONTRIBUTING.md` |
