# Worker briefs

A worker knows only what its brief says. Write each brief to a file in the run's durable folder and
hand the worker the path plus its worktree, branch and file list; a brief on disk survives a
worker that is cut off and resumed, and a reboot. Every brief is the common block plus one lane block, filled in.

## Common block (every worker)

```
You work in your own git worktree: <path>, branch <branch>, checked out at <sha>. Work only
there. You edit only the files in your lane; a defect in another lane's file is reported, not
fixed.

Read first: AGENTS.md (binding), then <lane documents>, then the checklist at <path>.

The worktree has the CI stubs for credentials and config already staged and no real data, so a
data-backed test skips; that is expected.

Rules:
- Behaviour-preserving unless the commit names the defect it fixes; a defect is fixed test-first.
- Nothing that changes a served probability, a price, a stake, a board or ledger row, a persisted
  schema, a file name, a stage name or an archive row. If a fix would, do not land it: report it
  as deferred with the evidence and, where you can measure it, the difference.
- Never edit a file listed in .claude/research_gated.txt, or src/sportstradamus/data/config/
  stat_meta.json. Never read creds/keys.json. Never open the DuckDB archive; never reach the
  network; never run meditate, prophecize, reflect, confer, vigil or fetch for real.
- No git stash, no --no-verify, no push, no git command that moves HEAD in another checkout.
- One commit per finding family, plain prose saying what was wrong and what is true now, ending
  with the Co-Authored-By line the coordinator gives you.
- Run only your lane's tests (other workers share the box; the coordinator runs the full gate):
    PYTHONPATH=<worktree>/src <main checkout>/.venv/bin/python -m pytest -p no:cacheprovider -q <files>
  (tests/diagnostics need -m diagnostics; tests/integration need -m integration -n0; slow tests
  -m slow), then ruff check and ruff format on what you changed, and mypy before you finish.
- "Nothing found" for a checklist box is a valid result when you say how you checked. Do not
  manufacture changes.

Return, as your final message and nothing else:
  BRANCH, HEAD, one line per commit (sha, subject)
  CHECKLIST LEDGER: every box, one line: fixed (commit) | no finding (how checked) |
    deferred (tag) | needs-owner (tag) | not applicable (why)
  FIXED: finding -> commit -> test
  DEFERRED: tag, file:line, what is wrong, what it could move, proposed change, why not landed
  DEFECTS OUTSIDE YOUR LANE: file:line, what goes wrong
  TESTS: files run, pass counts before and after, mypy result
```

## Lane: one package, code checklist

Stage the CI stubs in the worktree before you hand it over: without them no test imports.

Lane documents: `checklists/code.md` (readings first), the package's rows in
`docs/ARCHITECTURE.md` §Package Map, `.claude/skills/tidy/SKILL.md`.

Add to the brief: the package's files; the tests whose subject is that package; the isolation
boundaries inside it whose broad handlers stay; the names in it that pickles store (from the
scan) and that therefore keep their module and name; "a rename or move of a name another package
imports is the coordinator's job: report it".

## Lane: move tests off private names

For when `tests/golden/test_private_imports.py`'s allowlist has grown or tests reach
`module._name`. The worker edits test files only, never `src/`. Per test function, in order:

1. Delete the pin when a test at a production seam already covers the behaviour; name that test.
   Prove it where you can: break the behaviour and see the covering test fail.
2. Rewrite it through the public function that reaches the helper, keeping the independently
   computed expected value. Never weaken an assertion to make the rewrite fit.
3. Promote: when the helper is the unit worth pinning (a closed-form kernel, a parser, a pure
   domain rule, a stage a job runs) and no public call reaches it with a checkable value, leave
   the test as it is and report `module:_name -> public name | reason`. The coordinator renames.
4. A private constant: promote it if the test checks behaviour at that value; inline the literal
   with a reason if the test only borrows it.

A string target in `monkeypatch.setattr(mod, "_name", ...)` is out of scope. The ledger adds
DELETED, REWRITTEN, PROMOTE, LITERAL and LEFT headings; every name in the input list appears
under exactly one.

Split the work by test file, never by source module, so no two workers touch one file.

## Lane: CLI, UI checklist

Lane documents: `checklists/ui.md` (the CLI reading), `docs/OPERATIONS.md` for what cron runs.
Files: `cli.py`, every module that defines a click command, the hand-run scripts in `scripts/`,
`tests/golden/test_cli_help.py` and its snapshots, each command module's own test file.
Add: "`--help` and `CliRunner` with temp paths are your tools"; the inconsistencies table
(option spelled or behaviour done two ways, where, landed or deferred) as an extra ledger heading.

## Lane: dashboard, UI checklist (two or three workers)

Lane documents: `DESIGN.md`, `docs/dashboard_ux_redesign.md`, `checklists/ui.md` (the default
split and the dashboard reading), and the screenshot folders the coordinator captured.
Split by files: money loop (Tonight, Board, Games, the slip and offer components, `data.py`,
`strategies/slip_engine.py`, `legs.py`, `lenses.py`, `columns.py`, `narrative.py`, `grid.py`); Receipts and
Lab; theme (`theme.py`, `app.py`, the launch command, `viewport.py`, `assets.py`, `hero.py`,
`glyphs.py`, the constellation modules and the JS components). List the package and check that
every file has one owner; `data.py` above all. Shared test files (`test_dashboard_render_smoke.py`, `test_dashboard_components.py`)
take new tests next to related ones, never at the end, so cherry-picks do not collide.
Add: "do not start Streamlit or a browser: the coordinator does the live checks"; the extra
ledger headings DEFERRED LOOK ITEMS (tag, page, element, now, proposed, checklist box,
screenshot file) and CONTRAST TABLE; for the money-loop worker, the end-to-end `AppTest`.
