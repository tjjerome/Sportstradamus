# Code checklist

The owner's nine-pass checklist is reproduced unchanged in the second half of this file. The
first half says how each pass reads in this repo: what two full runs settled, so the next run
does not re-argue it. Work the verbatim list box by box; use the readings to decide.

## How each pass reads here

**Pass 1, correctness and error handling.** Narrow a broad handler to the exceptions the call
can raise. Keep a broad handler only at an isolation boundary, where one league, market or stage
failing must not stop the job (`helpers/stages.py`, the scoring bulkhead, a collector's per-source
loop), and give it a one-line reason. `scripts/check_defensive_except.py` (pre-commit) is the
gate. A defect is fixed test-first. A defect whose fix moves a served probability, price, stake,
board row or ledger row is not landed: it is deferred with the measured difference.

**Pass 2, security and dependencies.** CI runs gitleaks and `pip-audit`.
`tests/golden/test_declared_dependencies.py` fails when the package imports a module the main
group does not declare. Prove the lock on a fresh clone outside the repo (`poetry check --lock`,
`poetry install --only main`, import every module, `--help` on every CLI node, then `--with dev`
and `scripts/check.sh`). A lock change makes prod run `poetry install` inside the next job's time
limit, so no dependency edit rides in a cleanup batch without a reason. Security findings go to
the owner in chat, never into a public PR or commit message.

**Pass 3, performance and reliability.** No performance change without a measurement before and
after. A file the dashboard reads is written atomically. A warning in prod's job log is a finding:
trace it to the line (rerun the stage under `-W error`), fix the cause, never filter it.

**Pass 4, dead code and clutter.** `vulture` is in the full gate; `[tool.vulture] ignore_names`
lists names read by string, each with a reason. Before deleting a name, grep it as a bare word
across `src tests scripts docs` and `*.json *.sh *.js`. Not dead, whatever a tool says: commands
mounted as `"module:attr"` strings in `cli.py`; arguments of cached Streamlit loaders (they are
cache keys); the `STAGE`/`PLAN`/`PROGRESS`/`NOTE` prints (a protocol `scripts/stage_summary.sh`
and `training/monitor.py` read); the four JS component build folders.

**Pass 5, duplication.** `pylint --enable=duplicate-code` is in the full gate. Two constants merge
only when bit-equal (compare the values, do not read them). Parallel per-league blocks that are
the same shape over different knowledge stay, marked `# pylint: disable=duplicate-code` with a
reason.

**Pass 6, overengineering.** Inline a wrapper that only forwards. No shim, no re-export bridge: a
moved symbol has every caller fixed in the same commit. A monolith is split only with a parity
recording made before the first move (`parity.md`), one move per commit.

**Pass 7, architecture and consistency.** No module imports another module's underscore name
(`tests/golden/test_private_imports.py`; its allowlist carries a reason per entry). A rename or
move runs the pickle scan first and the changed-string audit after (`SKILL.md`, landing rules).
The dashboard never opens the DuckDB archive (`tests/golden/test_dashboard_no_archive_lock.py`).

**Pass 8, readability, comments, docs.** Comments say why. One canonical home per fact. A doc
sentence about what a script or job does is checked against the script, not against another doc.
Changelog entries are one line each.

**Pass 9, tests, static analysis, CI.** The mypy ratchet list (`[[tool.mypy.overrides]]`) only
shrinks: run mypy with a copy of the config that has the list removed, and list only the modules
that still report an error. Tests sit at a production seam; a test that
reaches a private name is rewritten through the public function, deleted where a seam test covers
it, or the helper is promoted when it is the unit worth pinning (the worker brief for this is in
`briefs.md`). `tests/ci_skips.txt` pins the skip set under `CI=1`: compare the `-rs` skip list
before and after, because a newly skipped test is a hidden break. A mutation run is a one-off on
the pricing modules, not a gate.

**Guiding principles.** "Do not change correct behaviour solely to eliminate perceived signs of AI
authorship" outranks every style finding. "Keep refactoring small, reviewable, behaviour-
preserving" means one finding family per commit.

---

Codebase Cleanup Checklist

Pass 1 — Correctness and Error Handling

- [ ] Eliminate silently swallowed exceptions ("except: pass", empty catch blocks).
- [ ] Replace overly broad exception handling with specific exceptions and meaningful recovery.
- [ ] Remove fallback values that conceal failures (e.g., returning zero when a sensor read fails).
- [ ] Verify algorithm implementations against requirements and mathematical definitions.
- [ ] Check boundary conditions, off-by-one errors, empty inputs, and invalid states.
- [ ] Review numerical stability, division by zero, NaN handling, and floating-point tolerances.
- [ ] Verify units, coordinate frames, sign conventions, indexing, and transformation directions.
- [ ] Resolve unexplained magic numbers and hardcoded assumptions.
- [ ] Fix inconsistent return types, unintended mutations, and uninitialized variables.
- [ ] Verify external API signatures and behavior against actual installed versions.
- [ ] Resolve placeholder implementations masquerading as completed functionality.

Pass 2 — Security and Dependencies

- [ ] Remove hardcoded credentials, secrets, and machine-specific paths.
- [ ] Verify the legitimacy and necessity of every external dependency.
- [ ] Remove unused, deprecated, and redundant dependencies.
- [ ] Resolve known dependency vulnerabilities.
- [ ] Configure Dependabot for supported dependency ecosystems and GitHub Actions, including security updates and periodic version updates.
- [ ] Review dependency manifests, version constraints, and lockfiles.
- [ ] Verify input validation at external system boundaries.
- [ ] Review unsafe shell commands, SQL construction, deserialization, and dynamic execution ("eval", "exec").
- [ ] Remove insecure defaults and unjustified security bypasses (e.g., "verify=False").
- [ ] Ensure sensitive information is not exposed through logging.
- [ ] Verify that the project builds and runs in a clean environment.

Pass 3 — Performance and Reliability

- [ ] Eliminate repeated calculations and unnecessary memory allocations in frequently executed code.
- [ ] Remove unnecessary data copies, type conversions, and serialization.
- [ ] Identify inefficient algorithms and unnecessary nested loops.
- [ ] Review repeated file, database, and network operations.
- [ ] Remove arbitrary sleeps, busy-wait loops, and unbounded retries.
- [ ] Review race conditions, deadlocks, and improper concurrency primitives.
- [ ] Verify resource cleanup, thread termination, and cancellation behavior.
- [ ] Review timeouts, queue limits, and stale-data handling.
- [ ] Remove blocking operations and excessive logging from time-critical execution paths.
- [ ] Verify initialization, shutdown, communication-loss, and fault-recovery behavior.
- [ ] Benchmark performance-critical code rather than assuming it is optimized.

Pass 4 — Dead Code and Repository Clutter

- [ ] Remove unused imports, variables, constants, and arguments.
- [ ] Remove unreachable code and impossible conditional branches.
- [ ] Remove unused functions, methods, classes, and modules after verifying their references.
- [ ] Remove commented-out implementations and obsolete compatibility code.
- [ ] Remove abandoned implementations ("_old", "_new", "_v2", "_legacy").
- [ ] Remove temporary debugging statements and diagnostic scaffolding.
- [ ] Remove unused configuration options, feature flags, and environment variables.
- [ ] Remove speculative features that do not satisfy current requirements.
- [ ] Resolve obsolete TODOs, FIXMEs, and placeholders.
- [ ] Remove temporary scripts, implementation summaries, and abandoned planning documents.

Pass 5 — Duplicate and Redundant Functionality

- [ ] Consolidate duplicate or nearly identical functions and classes.
- [ ] Reuse existing project utilities instead of introducing parallel implementations.
- [ ] Consolidate overlapping utility modules ("utils.py", "helpers.py", "common_utils.py").
- [ ] Consolidate duplicated domain logic, algorithms, and application rules.
- [ ] Remove redundant input validation and type conversions.
- [ ] Consolidate constants representing the same underlying quantity.
- [ ] Establish a single source of truth for configuration and application state.
- [ ] Replace custom implementations with suitable standard-library functionality.
- [ ] Check for bug fixes that were applied to one implementation but not its duplicates.
- [ ] Avoid consolidating superficially similar code that represents genuinely independent responsibilities.

Pass 6 — Overengineering and Unnecessary Abstraction

- [ ] Remove wrapper functions that add no meaningful functionality.
- [ ] Remove classes that could reasonably be straightforward functions.
- [ ] Remove abstract interfaces with only one implementation and no justified extension requirement.
- [ ] Eliminate unnecessary factories, managers, adapters, builders, and registries.
- [ ] Remove excessive layers of indirection and function forwarding.
- [ ] Remove unnecessary helper functions that obscure simple operations.
- [ ] Remove excessive configurability for hypothetical use cases.
- [ ] Simplify deeply nested conditionals and complicated control flow.
- [ ] Remove excessive defensive checks where established invariants already guarantee validity.
- [ ] Simplify verbose boolean logic ("if condition: return True; else: return False").
- [ ] Prefer straightforward, idiomatic implementations over elaborate design patterns.

Pass 7 — Architecture and Consistency

- [ ] Ensure each module has a clear responsibility.
- [ ] Ensure code follows established project architecture rather than introducing parallel patterns.
- [ ] Eliminate circular dependencies and inappropriate coupling between modules.
- [ ] Standardize public interfaces, return types, and error propagation.
- [ ] Standardize configuration loading, logging, initialization, and shutdown.
- [ ] Centralize ownership of mutable state.
- [ ] Remove unnecessary global variables and singletons.
- [ ] Eliminate inappropriate access to private members and internal state.
- [ ] Break up monolithic functions and classes where justified.
- [ ] Consolidate excessively fragmented functions that cannot be understood independently.
- [ ] Standardize terminology and naming across the project.

Pass 8 — Readability, Comments, and Documentation

- [ ] Remove comments that merely restate the code ("# Initialize the counter").
- [ ] Remove unnecessary numbered step-by-step comments.
- [ ] Remove excessive decorative banners and section separators.
- [ ] Remove boilerplate docstrings that provide no additional information.
- [ ] Remove conversational comments and remnants of AI prompts.
- [ ] Remove comments describing how previous implementations were changed.
- [ ] Correct inaccurate, stale, and misleading comments.
- [ ] Remove unsupported claims such as "robust," "optimized," "thread-safe," and "secure."
- [ ] Preserve comments explaining design decisions, mathematical assumptions, units, constraints, and non-obvious behavior.
- [ ] Replace generic names ("data", "result", "manager", "handler") with meaningful domain terminology where appropriate.
- [ ] Shorten unnecessarily verbose names and remove redundant intermediate variables.
- [ ] Use idiomatic language constructs without sacrificing readability.
- [ ] Consolidate redundant README files and documentation.
- [ ] Verify that documented functionality and commands match the actual implementation.
- [ ] Standardize formatting, indentation, and import organization.

Pass 9 — Testing, Static Analysis, and CI

- [ ] Remove tautological tests and tests without meaningful assertions.
- [ ] Replace weak assertions ("assert result is not None") with meaningful correctness checks.
- [ ] Verify expected test results independently of the implementation being tested.
- [ ] Remove excessive mocking that bypasses the functionality under test.
- [ ] Add coverage for failure paths, boundary conditions, and invalid inputs.
- [ ] Add regression tests for corrected defects.
- [ ] Ensure tests are independent, reproducible, and deterministic where appropriate.
- [ ] Remove redundant tests and arbitrary sleep durations.
- [ ] Review skipped tests, expected failures, and weakened assertions.
- [ ] Verify that tests check observable behavior rather than incidental implementation details.
- [ ] Configure tidy skill to prevent future regressions.
- [ ] Use mutation testing to evaluate the effectiveness of critical test suites.
- [ ] Review unjustified linting and type-checking suppressions ("noqa", "type: ignore", "NOLINT").
- [ ] Configure automated formatting and linting.
- [ ] Configure static analysis and type checking (Ruff, Pyright, clang-tidy, Cppcheck).
- [ ] Configure dead-code detection and duplicate-code analysis.
- [ ] Configure security scanning and secret detection.
- [ ] Integrate automated builds, tests, and quality checks into CI.
- [ ] Configure CI to prevent new quality regressions.
- [ ] Establish a permanent pull request review checklist.

Guiding Principles

- Every piece of code should have a justified purpose.
- Prefer simplicity over hypothetical extensibility.
- Prefer existing functionality over new implementations.
- Prefer explicit failures over silent incorrect behavior.
- Comments should communicate information that cannot easily be inferred from the code.
- Tests should demonstrate correctness rather than merely increase coverage.
- Fix underlying problems rather than suppressing their symptoms.
- Do not change correct behavior solely to eliminate perceived signs of AI authorship.
- Keep refactoring changes small, reviewable, and behavior-preserving wherever possible.
