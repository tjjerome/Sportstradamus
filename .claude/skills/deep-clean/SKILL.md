---
name: deep-clean
description: Use when the owner asks for a deep clean, a full cleanup sweep, a pre-release review of the whole codebase or of the dashboard and CLI, or types /deep-clean, before a major version or a large refactor. Not for a single commit or branch diff, which is what tidy is for.
argument-hint: "[code|ui|all]"
disable-model-invocation: true
---

# deep-clean

A whole-repo sweep against the owner's two checklists, run by a coordinator (you) with workers.
`tidy` keeps each commit clean and is fast; this catches what slipped past it and costs hours and
many agents. Run it only when asked. The argument picks the checklist: `code`
(`checklists/code.md`), `ui` (`checklists/ui.md`), or `all` (default).

Read the checklist file for your scope now, readings first. Read `briefs.md` before you dispatch
a worker, and `parity.md` before any structural change and for how to build a tree that has data.
A script named below without a path (`pickle_refs.py`) is in this skill's `scripts/`;
`scripts/check.sh` and `scripts/run_job.sh` are the repo's.

## 1. Ask before starting

Ask these in one round, each with its default, and start the read-only baseline while you wait.

1. **Release.** Is this a release (version bump, changelog section, PR `devel` to `main`), or a
   sweep that lands on `devel` with no version change? Default: no release.
2. **What may land.** Default for code: behaviour-preserving fixes land; anything that moves a
   price is deferred. Default for UI: fix function, defer look (`checklists/ui.md`).
3. **Structural work.** May monoliths be split and cross-module private names renamed this time?
   Default: renames yes, splits only for files the owner names.
4. **Push.** May you push to `devel` yourself after the gates, in a job gap? Default: no; leave a
   gated branch and the command. A push deploys. The release PR is `devel` to `main`, so without a
   push it cannot be opened: leave its text in a file.

## 2. Ground rules

- Work on one integration branch in a worktree under `.worktrees/`. Never commit in the shared
  `devel` checkout (the owner's editor pushes it). Each worker gets its own worktree, branch and
  disjoint files; you read every worker diff, cherry-pick it, and run the gates.
- At most five workers at once. More exhausts the usage limit mid-task and overloads the box.
  A cut-off worker is resumed with a message, not restarted: its commits are on its branch. It
  resumes on the model it started with; if that model's limit is what stopped it, start a fresh
  worker with the old one's prompt, its step log and the state of its worktree.
- A worker's report is a claim. Check what matters in it (changed contracts, deleted tests,
  anything it calls unreachable) against the diff before you rely on it.
- Keep the findings ledger, worker briefs, baseline screenshots and any harness in a durable
  folder (`~/.claude/plans/deep-clean-<version>/`) from the first minute, not in the scratchpad:
  a reboot empties `/tmp`, and the conversation will be summarised. They are what survives.
- Security findings (credentials in history, hosts in scripts, scanning switched off) go to the
  owner in chat only. They never enter a commit message, the changelog or a public PR.

## 3. Waves

Do them in this order; each wave ends with the proof in section 5 before the next begins.

1. **Baseline.** Steps 2 to 4 of section 5 on the base commit, with the skip lists saved
   (`PYTEST_ADDOPTS=-rs`; compare them without line numbers, which move). If the base is red, stop
   and say so. Run `pickle_refs.py --check` over `models`, `model_dependencies` and `runtime`
   under the main checkout's `src/sportstradamus/data/` and save the list. Read prod's last job
   log for warnings (read-only): the log is cumulative and a warning line carries no date, so cut
   from the last `START job=` line, never grep by day. For `ui`: run `page_shots.py` (1440 px, and
   `--phone`) against a scratch tree (`parity.md`) on real data, on the documented stubs with no
   snapshots, and with the config stubs missing too. Open one image from each run before you
   trust it.
2. **Dead code and dependencies** (code passes 2 and 4): vulture, unused dependencies, the
   fresh-clone install proof.
3. **Structural moves** (passes 5 to 7), only what question 3 allowed: parity recording first
   (`parity.md`), then renames, moves and splits, coordinator only, one family per commit.
4. **Per-package review** (passes 1, 3, 6, 8; the worker answers every box and lands these
   passes): the code-lane brief, one worker per package or group of small ones, in batches of at
   most five. Every package takes part, `dashboard` included, and so do the top-level modules and
   `scripts/`; list them from `docs/ARCHITECTURE.md` and check that none is left over.
5. **Tests** (pass 9): the test-move lane if tests reach private names; weak assertions; the
   mypy ratchet list regenerated; the skip pin compared.
6. **UI sweep**: the CLI worker and the dashboard workers, then your own browser checks on the
   merged result (keyboard walk of the money loop with visible focus, 200% zoom, widths 360, 768,
   1440 and 2560, `prefers-reduced-motion`, page scroll width against the viewport, long names,
   zero and thousands of rows, a missing and a half-written snapshot, repeat clicks), then the
   "after" screenshots compared page by page with the "before" set. Serve both trees side by side
   and capture them together: countdowns and "today" change with the clock. Every pixel
   difference is named as one of the landed fixes or it is a regression.
7. **Docs and gates** (pass 8 and the rest of 9): docs match the code; changelog entries.
8. **Close out**: the deliverable in section 6. Push, PR and tag only on the owner's word.

## 4. Landing rules

- **Behaviour-preserving unless the commit names the defect it fixes.** A defect is fixed
  test-first: the test fails on the old code.
- **A finding whose fix would move a served probability, price, stake, board row or ledger row
  is never landed.** Defer it with a tag, the evidence and the measured difference. Also deferred:
  a persisted schema or file name, a stage name, a flag a cron job or doc recipe uses, a
  dependency change without need, a `shipped:` value, a research-gated file's arithmetic.
- **Unsure whether it moves a number: it is deferred.** A deferral costs the owner one line; a
  wrong landing is a deployed pricing change.
- **Before any rename or move**: check the name against the pickle list. A listed name keeps its
  module and spelling, with a comment saying why. Rename by token within the files that define
  or import the name, never by a repo-wide regex. **After**: run `changed_strings.py
  <base>` and read every line (a rename tool once rewrote a parquet file name inside an
  f-string; the tests did not notice); grep the old name across docs, `*.toml`, `*.sh`, `*.json`;
  rerun `pickle_refs.py --check` and load every model pickle on the new code; run
  `rename_proof.py <old> <new>` and read every pair it prints. No shape difference, and no pair
  you did not mean, proves the commit changed names and nothing else, so a pure rename needs no
  parity recording.
- **A name-only edit to a research-gated file** needs the one-line waiver the gate asks for
  (`.claude/.state/research_waiver`); write it, commit, remove it, and say so in the ledger.
- **One finding family per commit**, subject in plain words saying what is true now.
- Run `new_line_tells.py <base> src tests scripts` on your own branch before each push and read
  the hits.

## 5. Proof before a wave is done

1. `/tidy` on the Python diff.
2. `scripts/check.sh --full` and `pytest -m diagnostics`, with the skip list equal to the
   baseline's. One full gate at a time; never edit a worktree while its gate runs.
3. The same commit on a clean tree with `CI=1 TZ=UTC`, CI's own clock (a detached worktree of
   the sha with only `tests/ci_fixtures` staged, as CI does): default, slow, integration and
   diagnostics tiers.
4. The tests that need real data, in a data tree (`parity.md`): `pytest -m integration -n0`, and
   every other test the skip list names. About thirty integration tests, the train-to-serve and
   determinism ones among them, skip everywhere else, so a green gate says nothing about them.
5. Parity equal to the recording, every difference explained, for a wave that moved code.
6. An independent review, by a fresh agent given the commit range and the diff, of every
   commit that is not mechanical. Fix what it finds or record why not.
7. If pushing: prod's checkout is clean and its installed versions match the lock (read-only);
   push the sha (`git push origin <sha>:devel`) just after a `prophecize` logs `OK` and well
   before the next one starts, never near the 02:00 `reflect`; then CI green, the next
   `prophecize` `OK` with no new warning in its log, and the dashboard's health endpoint 200.

## 6. The deliverable

- **The ledger**: every box of every checklist in scope, marked `fixed` (commit),
  `no finding` (how it was checked), `deferred` (tag), `needs owner` (tag) or `not applicable`
  (why). No box left blank and none marked done on a worker's word alone.
- **Left for the owner**: every deferred item by tag, standing alone: file and line, what is
  wrong in plain words, what it could move, the proposed change, why it was not landed. Order by
  money impact.
- **Deferred look items** on one private page with before and after screenshots; the public PR
  lists them by tag in words.
- **What only the owner can tick**: user testing, human design review, a domain expert's read.
- **What was not checked**, plainly, and anything you changed that you did not create.
- For a release: `version` in `pyproject.toml`, the changelog section, the PR body carrying the ledger, and the tag command for
  after the merge. `main` moves only when the owner merges.

## Traps

- `poetry run` in a worktree without a `.venv` runs the main checkout's code when `VIRTUAL_ENV`
  is set and creates an empty environment when it is not. Either `poetry install` once in the
  integration worktree and call `env -u VIRTUAL_ENV poetry run ...`, or use the main checkout's
  venv with `PYTHONPATH=<worktree>/src`; print `sportstradamus.__file__` once to be sure. A commit
  also needs that venv's `bin` on `PATH` for the hooks.
- A worktree has none of the git-ignored config or credentials the package reads at import: stage
  the stubs (CONTRIBUTING.md, "Credential and config stubs") before the first test runs in it.
- mypy ignores errors in every module on the ratchet list: a rename inside one is checked only
  by tests, ruff's undefined-name rule and your own grep.
- `importlib.import_module("...")` aliases and re-exported names hide `module._name` uses from
  an import scan. Grep attribute access too.
- A doc sentence about what a job or script does is checked against the script.
- A promoted name that starts with `test_` is collected by pytest once a test module imports
  it, and a promoted name can equal a local variable in its own module: pick another word.
- The pickle scan sees this box's pickles only. Leave a function that a distribution class hands
  to its response map alone whatever the scan says: a cell trained elsewhere may store it.
- A dashboard page imported as a plain module runs past `st.stop()` and "crashes" on empty
  data. Judge empty and error states under `AppTest` or in a browser, never by import.
- A markdown `<a href>` in Streamlit is a full page load and a new session: slip, bankroll and
  query flags are gone on arrival. In-app navigation is a widget plus `st.switch_page`.
- Pass pytest a sorted file list. Use absolute paths for anything a harness writes.
- The host disk guard blocks copies and new worktrees when the disk is low. It is deliberate:
  free space, do not work around it.
- Scratch worktrees, branches, clones and preview servers you made are yours to remove at the
  end; list any you leave.
