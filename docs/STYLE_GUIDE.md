# Sportstradamus Style Guide

Code conventions for this repository. Cite sections by number (`§N`) in commits, comments and
review notes. `AGENTS.md` carries the short rules every contributor follows; this guide is the
detail behind them, read when a task needs it.

**The thesis.** In a solo-maintained numeric Python project the dominant failure is not wrong
code (the tests catch that) but *too much* code: wrappers that forward a call, fallbacks for
cases that can't happen, comments that narrate, abstractions for a future that never comes. The
default is **less code, written for a human reading it months from now.** When this guide and a
textbook habit disagree, this guide wins.

---

## 1. Precedence

1. `AGENTS.md` — project rules for every contributor, human or agent.
2. This guide — code conventions.
3. `ruff` / `mypy` configuration in `pyproject.toml` — mechanical enforcement.
4. Python defaults (PEP 8, 257, 484, 20).

If this guide disagrees with `ruff`, fix whichever is wrong; don't paper over the gap with a
blanket `# noqa`.

---

## 2. Core Principles

1. **Preserve behavior unless the task asks to change it.** A refactor that changes an output,
   a key or a metric is not a refactor.
2. **Clarity over micro-optimization.** Readability is the long-running cost here, not CPU.
3. **Make data flow explicit.** Name an intermediate that is a real step, so the next step is
   reviewable; don't alias single-use expressions to `result` temps (§10).
4. **Keep numerically sensitive areas stable and documented.** Training, calibration, EV
   blending, distribution fusion and the Archive schema get the extra docstring fields (§7)
   and the stop-and-flag treatment (§18.9).
5. **Test before structural refactors.** Characterization pins first, then the seam (§15).
6. **Simplest correct implementation (YAGNI / KISS).** Three similar lines beat a premature
   abstraction; extract on the third concrete reuse (rule of three, §18.18).
7. **No hidden control logic** — fallbacks, retries, line searches, damping, secondary loops —
   unless asked. Silent fallbacks are how training reports start lying.
8. **Flat orchestrators.** `meditate`, `prophecize`, `confer`, `reflect` read like a numbered
   list of named steps. Don't hide a core step behind indirection or dump the workflow inline as
   one wall; extract a step when it has branching worth naming (§10).
9. **Reuse before you build.** Grep `helpers/` and the package first; prefer stdlib and the
   existing stack (`itertools`, `collections`, `pathlib`, vectorized pandas / numpy / polars)
   (§13). Same logic twice: consolidate. **Parallelism must be justified:** per-league blocks
   encoding the *same* knowledge are consolidated (base method, shared helper, or a store keyed
   by the differing values); one stays parallel only when it is the same shape over different
   knowledge *and* merging would force a banned pure forwarder (§2.10), and then it carries
   `# pylint: disable=duplicate-code` with a one-line reason. The duplicate-code gate (pylint
   R0801, `min-similarity-lines = 6`, in `scripts/check.sh --full`) tolerates nothing else.
10. **Deep functions and modules over shallow ones.** A function earns its existence by hiding
    real complexity behind a simple interface. A coherent forty-line function beats six
    seven-line fragments read together to follow one thought (§10, §12).

---

## 3. Standards We Adopt

- **PEP 8 / 257** via `ruff` (`D` rules for docstrings); **PEP 484 / 604** type hints, advisory
  `mypy` (§8); **PEP 20** — flat beats nested, explicit beats implicit, errors never pass
  silently.
- **A Philosophy of Software Design (Ousterhout)** — the primary design reference: deep modules,
  comments carry the intent code cannot. Where it and Clean Code conflict (function size,
  decomposition, comments), Ousterhout wins.
- **Google Python Style** — docstring *format* only.
- **Refactoring (Fowler)** — named techniques (Extract Function, Introduce Parameter Object…).
- **Clean Code (Martin)** — selectively: intention-revealing names, named constants, no flag
  arguments. Not its class proliferation or tiny-function dogma (§2.10).
- **The Pragmatic Programmer** — DRY as one authoritative representation of each piece of
  knowledge, tempered by the rule of three (§2.6).

---

## 4. Formatting

- `ruff format`, 100-character lines, double quotes, 4-space indents, trailing commas on
  multi-line collections and signatures.
- Blank lines: 2 between top-level definitions, 1 between methods, none inside a function except
  between genuine logical sections (four of those means four helpers, §10).
- **Match the file you are in.** Consistency within a file beats your global preference.

---

## 5. Imports

- Three alphabetized groups — stdlib, third-party, `sportstradamus.*` — sorted by `ruff`'s `I`.
  No wildcards. Prefer module-qualified access (`np.array`) unless a name is used often or is a
  type or constant. Relative imports inside a package are fine.
- Imports go at the top; no optional imports. The one exception is a function-local import that
  keeps a heavy dependency off a specific path (e.g. `torch` off dashboard startup in
  `strategies/underdog_pickem.py:pool_load`), with a comment saying why. Fix cycles; don't
  dodge them with late imports.
- Remove an import in the commit that orphans it (`F401`).

---

## 6. Naming

- `snake_case` modules, functions, variables; `PascalCase` classes and type aliases;
  `UPPER_SNAKE_CASE` constants; leading underscore for private.
- **Names reveal intent**: a caller should be able to skip the body. Banned placeholders:
  `data`, `result`, `info`, `val`, `tmp`, `obj`, `item` (outside a tight comprehension),
  `helper`, `process`, `handle`, `do_work`, `manager`, `util`. A name you can only make generic
  means the thing does too much or isn't decided yet.
- Single letters only where they mirror a cited formula (`mu`, `sigma`), never `l`, `O`, `I`.
- Methods are named from the caller's view (`get_training_matrix`). No `step1` / `phase_2`
  unless citing a published equation.

---

## 7. Docstrings

- Every module in `src/sportstradamus/` (scripts exempt) opens with a docstring: one line of
  purpose, then any non-obvious behavior. Every public function and class has one; a private
  helper only when the *why* is non-obvious.
- **No signature-echo docstrings** that restate the name and parameters (PEP 257). Write the why
  or nothing.
- Google sections in order — summary, elaboration, `Args:`, `Returns:`, `Raises:` — skipping any
  that don't apply.
- Numerical, statistical and distribution functions also state the data convention (column
  order, keys, shapes), units (probabilities, log-odds, dollars) and numerical assumptions
  (zero-inflation regime, clip ranges, shape ceilings).
- Use glossary terms (§17); math in plain ASCII or Unicode, not LaTeX.

---

## 8. Type Hints

- Required on public signatures, return included, and on internal functions whose shapes aren't
  obvious at a glance. Not on tiny private helpers or obvious locals (`count: int = 0` is noise).
- PEP 604 unions (`str | None`). A `dict` or `list` with a stable shape becomes a `TypedDict`,
  `dataclass` or `NamedTuple`. **Avoid `Any`**; an opaque `dict[str, Any]` needs a comment
  saying why the shape can't be modeled. No elaborate generics where a concrete type reads fine.
- `mypy` is blocking for every module outside the ratchet list in `pyproject.toml`
  (`[[tool.mypy.overrides]]`): a new module starts clean, and a listed module leaves the
  list when its errors are fixed.

---

## 9. Comments

Over-commenting is the most common tell of machine-written code.

- **Why, never what.** Comment a hidden constraint, invariant, bug workaround, non-obvious value,
  numerical heuristic, domain assumption, or a sequencing dependency between lines that look
  independent.
- No narration (`# loop over offers`), no section banners inside a function (promote the section
  to a helper, §10), no `# Note:` / `# Important:` without a real gotcha, no emoji anywhere.
- Every `# TODO` carries a name, date or issue. No commented-out code (§12). No stray `print`
  debugging; use the logger, and not in hot numeric paths.

**Magic numbers.** A literal that encodes a policy — threshold, rate, cap, page size, Kelly
fraction — becomes a module-level constant with a one-line comment naming the decision:

```python
# Confidence cutoff — below this, filter picks as too uncertain to publish.
MIN_CONFIDENCE: float = 0.54
```

Bare math constants (`0.5`, `2 * math.pi`) stay inline.

---

## 10. Functions

- **Length:** aim ≤ 60 logical lines, ~120 at most; an orchestrator past ~200 is a mandatory
  refactor (§2.8). The complexity gate enforces cyclomatic ≤ 10 (`# style: allow-complexity`
  with a reason, up to 49), nesting ≤ 4, 200 lines.
- **One purpose.** A summary that needs "and" is two functions. **But don't over-fragment:**
  split only for a cleaner interface a reader can understand on its own (§2.10).
- **A function must add value.** One that forwards its arguments to one call, or wraps an
  expression already readable at the call site, is a dead wrapper: inline it (§12, §18.7). So is
  a build-and-invoke thunk (`_build_cli()()`); a console-script entry point names the command
  object itself (`module:command`).
- **Name steps, not echoes.** `x = f(a); return x` is `return f(a)`.
- Guard clauses and early returns over `else` ladders. No boolean flag arguments that switch
  behavior. Defaults are immutable (never `def f(x=[])`).
- **Reach for the idiom:** comprehensions (not nested past readability), `with` for resources,
  `enumerate` / `zip` over index arithmetic, `pathlib` over `os.path`, unpacking over indexing.

---

## 11. Error Handling

Python is **EAFP**: try the operation and handle the exception rather than pre-check conditions
that are almost always true. A loud traceback beats a quiet wrong answer.

- **Validate at system boundaries** (HTTP responses, file I/O, user input, external payloads).
  Interior code trusts its own types and invariants.
- **No handling for impossible cases**: no `try` around code that won't raise, no `hasattr` /
  `getattr`-with-default over our own code, no `None` checks our call sites rule out. Handle the
  edge cases the task names and our data shows; ask before handling speculative ones.
- **Catch narrowly**, never a bare `except:`. Catching `Exception` means logging it and
  re-raising or returning a documented sentinel — never swallowing it.
- Raise specific built-ins (`ValueError`, `KeyError`); custom exceptions only when a caller must
  tell them apart. A missing model or config at load raises; it never degrades into a fallback.

---

## 12. Dead Code

- Delete unused code, imports (`F401`) and locals (`F841`) in the commit that orphans them. Code
  that may return is still deleted: `git log --diff-filter=D -- <path>` finds it.
- No commented-out code. A layer that only forwards is dead code (§10, §18.7).
- **Orphans:** after removing a caller, grep every call site; delete a zero-caller method along
  with the tests that cover only it.
- `vulture` (`[tool.vulture]` in `pyproject.toml`, run by `check.sh --full`) fails on an unused
  function, class, variable or attribute. A name it cannot see being used (a record field read
  by name, a library protocol attribute) goes in `ignore_names` with how it is used; anything
  else it reports is deleted.

---

## 13. Dependencies

- Add a dependency only when it pulls real weight; a thirty-line helper is cheaper than a new
  transitive tree. Equally, don't reimplement what the stdlib or an installed library does
  (§2.9).
- Pin via Poetry. Heavy dependencies are core dependencies imported at module top (§5).
- PyTorch is CPU-only from a custom Poetry source; weigh the production install before changing
  it.
- CI audits the installed lockfile with `pip-audit` on every push and weekly. An advisory with
  no fixed release is ignored by id in the workflow, with why it cannot be reached here.
  Dependabot raises one grouped PR a week for minor and patch bumps and a PR of its own for a
  major one.

---

## 14. Testing Expectations

The test policy is `AGENTS.md` "Tests" (seam tests, one representative per behaviour family,
extend the module's file, loops over parametrize cross-products, `slow` past ~1 s, diagnostics
in `tests/diagnostics/`); the gate is `scripts/check.sh`. Beyond it:

- **Characterization tests are scaffolding**: pin behaviour before a deep structural edit (§15),
  delete the pins in the change that lands it. Closing a lane prunes its tests.
- **Keep regression tests for real incidents**; a docstring naming the bug, date or commit earns
  the place.
- A flaky test is a real test until proven otherwise. No vacuous coverage-padding tests.
- Regenerate CLI help snapshots only for an intentional flag change:
  `REGENERATE_SNAPSHOTS=1 poetry run pytest tests/golden/test_cli_help.py`.

---

## 15. Refactor Workflow

1. **Capture the baseline** you mean to keep: training-report numbers, CLI snapshots, dashboard
   snapshot columns, archive rows.
2. **Add tests** around weakly covered behaviour at the seam.
3. **One seam at a time**; multi-module work goes one worker per module (AGENTS.md "Boundaries").
4. **Re-run tests after each seam**; fix drift before the next.
5. **Update every call site in the same change** and delete the old path (§18.2). No
   half-migrations, no re-export bridges.
6. **Check contract drift before committing:** signatures, keys, schemas, output formats, paths,
   snapshot column order.

---

## 16. Documentation Updates

Update a doc in the commit that changes the contract or workflow it describes. The doc that owns
each topic is listed in `AGENTS.md` "Where to look"; `docs/ship_gate.md`'s training-stats columns
must stay in step with `training/report.py`. When a contract is clarified, freeze it in a test.

### 16.1 Write docs that don't drift

Docs rot by accretion: each edit appends instead of revising, until a clean doc is a
contradictory pile.

- **One canonical home per fact**; cross-reference it everywhere else.
- **Revise in place, never layer.** When a fact changes, fix or delete the old statement, then
  grep the doc for the thing you changed and reconcile every hit.
- **Describe the current state**; history lives in git.
- **Changelogs stay short**: one-line caveman entries, newest first, the recent ~5. A dated
  narrative build-log block in the body is the anti-pattern; keep the verdict, drop the
  play-by-play.
- **Resolve contradictions.** A finding that overturns a claim changes the claim; if it can't be
  resolved yet, mark one labelled open tension.
- **Sprawl is the cue to consolidate**, not to append another paragraph.

Explanatory prose stays clear and normal; caveman is for changelog entries only. The
`.claude/hooks/docs-style.py` hook nudges when an edit adds a dated build-log block.

---

## 17. Domain Glossary

- **Offer** — one posted prop: player, market, line, odds; from `books/` and
  `moneylines.get_props`.
- **Market** — one player stat in one game ("NBA: points"); each trained model is one
  `(league, market)` cell.
- **Line** — the threshold a book or app posts; bets go over or under it.
- **Book** — a sportsbook (DraftKings, FanDuel, Pinnacle…). Only books set the consensus line
  and the blend's book leg.
- **DFS platform** — a pick'em app (Underdog, Sleeper, PrizePicks, ParlayPlay;
  `DFS_PLATFORM_BOOKS` in `helpers/training_quotes.py`). Models are judged at its line, but it
  never enters the consensus or the book leg.
- **Archive** — the DuckDB store behind `helpers/archive.py` (`odds`, `lines`, `ladder`);
  details in `docs/ARCHITECTURE.md`.
- **Stats** — `stats/base.py:Stats` and its league subclasses: load game logs, build features
  and training matrices.
- **Gamelog** — a league's per-player game history, keyed by `log_strings["game"]` and
  `log_strings["player"]`; features roll over it.
- **LightGBMLSS** — distributional regression on LightGBM: a full outcome distribution per
  offer, family per cell in `data/config/stat_meta.json`.
- **Comp features** — aggregated outcomes of a player's k nearest neighbours in z-scored profile
  space; weights from `scripts/optimize_comp_weights.py`.
- **fused_loc** — `helpers/distributions.py`'s blend of the model's and the book's location;
  its docstring carries the math.
- **Model stats** — `data/training/model_stats.parquet`, one row per cell from
  `training/report.py:report()`; columns in `docs/ship_gate.md`.
- **Pillars** — the consensus (`consensus/`), model (`model/`) and simulation (`simulation/`)
  prices of an offer, blended by `blend/`.
- **Jobs** — `meditate` trains (`training/`), `prophecize` scores offers and writes the
  dashboard snapshots (`prediction/`), `confer` fetches odds (`moneylines.py`), `reflect` runs
  the nightly resolution (`nightly.py`), `dashboard` serves the Streamlit UI (`dashboard/`).

---

## 18. Automated contributors

Agents follow `AGENTS.md`. The rules this guide cites by number:

- **§18.2 Preserve external contracts, not old import paths.** Output keys, file schemas,
  snapshot column order, training-report numbers, archive rows and CLI flags stay stable;
  internal layout does not. Moving a symbol means fixing every caller and deleting the old path
  in the same change (§15).
- **§18.6 No speculative performance changes** without a baseline: a faster version that changes
  a number is a behaviour change.
- **§18.7 No dead helper layers**: a one-line pass-through is not a helper (§10, §12).
- **§18.8 No backwards-compatibility bloat**; call out any change that forces regenerating a
  large artifact (model pickle, training matrix, archive).
- **§18.9 Unsure of the numerical impact? Stop at structural cleanup** and name what a reviewer
  should validate.
- **§18.18 No speculative abstraction.** Two similar lines stay two; three earn a helper named
  for what it does (§2.6).

**Machine-code smells and the rule that bans each** — any of these fails review before
substance:

| Smell | Banned by |
|---|---|
| Wrapper that only forwards a call | §10, §12, §18.7 |
| Build-and-invoke thunk (`f()()` as a function body) | §18.7 |
| Back-compat shim / dual old+new path | §18.2, §18.8 |
| `try`/fallback/validation for impossible cases | §11 |
| Comment that narrates the code | §9 |
| Signature-echo or padded docstring | §7, §9 |
| Generic name (`data`, `result`, `helper`, `manager`) | §6 |
| Premature abstraction / class where a function fits | §2.6, §2.10, §18.18 |
| Duplicated logic instead of reuse | §2.9, §13 |
| Reinvented stdlib / library functionality | §2.9, §13 |
| `Any` where the shape is known; annotated obvious locals | §8 |
| Commented-out or orphaned code | §12 |
| Stray `print` debugging / log spam | §9 |
| Speculative perf change without a baseline | §18.6 |
| Vacuous coverage-padding test | §14 |
| Emoji in code or commit messages | §9 |

---

## 19. Enforcement

Every layer binds every contributor; `scripts/check.sh` is the one home of the commands.

| Tool | Where | Blocking? |
|---|---|---|
| `ruff check`, `ruff format --check` | pre-commit (staged), `check.sh`, CI | yes |
| complexity ratchet (`.claude/hooks/complexity-gate.py`, §10 limits) | pre-commit (staged), Claude edit hook | yes |
| no bare/optional-import `except` (`scripts/check_defensive_except.py`) | pre-commit | yes |
| `pytest` (default run: everything but `slow`, `integration`, `diagnostics`) | `check.sh`, CI | yes |
| `mypy` (modules outside the ratchet list), `vulture`, `pytest -m slow`, `pytest -m integration -n0`, pylint duplicate-code | `check.sh --full`: pre-push, CI | yes |
| `gitleaks` (new secrets; history findings baselined in `.gitleaksignore`) | pre-commit (staged), CI | yes |
| `pip-audit` (lockfile advisories) | CI, weekly | yes |
| `pytest -m diagnostics` | CI | yes |

Claude Code sessions add edit-time hooks, the `/tidy` skill for a diff and `/deep-clean` for the
whole repo before a major version (`.claude/README.md`); nothing depends on them that this table
does not also enforce. Configuration lives in `pyproject.toml`
(`[tool.ruff]`, `[tool.mypy]`, `[tool.vulture]`, `[tool.pylint]`, `[tool.pytest.ini_options]`)
and `.pre-commit-config.yaml`.

Every entry in the Ruff `ignore` list is a standing decision with its reason beside it; a rule
with no entry is enforced. When `ruff` flags something that feels wrong, fix this guide or the
rule set; an inline `# noqa` needs a comment citing the reason.
