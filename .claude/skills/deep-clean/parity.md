# Parity recordings

A parity recording proves that a structural change (a file split, a module move, a mass rename,
a consolidation) left every output alone. Tests alone do not: they cover the paths someone
thought of. Nothing is committed for this: build the harness in the run's durable folder each time, because
the code it has to reach changes between deep cleans.

## When one is required

Before the first commit of any change that moves or rewrites code in `training/`, `stats/`,
`model/`, `prediction/`, `blend/`, `simulation/` or `strategies/` without meaning to change what it
computes. Not for comment, docstring or dead-code commits, and not
for a pure rename: `rename_proof.py` proves that from the syntax trees in seconds.

## The shape

One script per area, run twice: once on the base code, once on the changed code. Each run
writes one pickle of named outputs to a folder outside the repo. A compare script walks both
pickles and reports every leaf that differs.

1. **Inputs are frozen copies.** Copy the real files the harness reads (test-set dumps, a few
   cached gamelogs, model pickles) into that folder once, and point both runs at the copies.
   The live data tree changes under you between runs; a copy does not.
2. **No network, no archive.** Replace `socket.socket.connect` with a function that records the
   attempt and raises. Point `SPORTSTRADAMUS_ARCHIVE_DB` at a small DuckDB file the harness
   builds in a temp folder. Never open the real archive: even a reader's lock blocks cron.
3. **Fixed seeds.** Seed numpy and any generator the code takes; where the code seeds itself from
   a constant, record the constant too.
4. **Record everything a caller can see.** Every public function's return value on every input,
   every file a writer produces (read it back), every line a CLI prints (through
   `click.testing.CliRunner` with temp paths), and the module's constants. Record the inside of
   long pipelines too (each stage's output), so a difference names the stage.
5. **Look symbols up by name across modules.** The harness asks for `load_test_set`, not
   `scorecard.load_test_set`: a small `sym(name)` function searches a list of candidate modules
   and takes whichever defines it, so the same script runs before and after a move. For a rename,
   give `sym` the old-to-new map and let it try both. Patch a function the same way (in every
   module that holds the name).
6. **Compare exactly.** Frames with `pandas.testing.assert_frame_equal(check_exact=True)`, arrays
   with `numpy.array_equal(equal_nan=True)`, floats by `==` with NaN equal to NaN, dicts and
   dataclasses leaf by leaf. Count the leaves and print the count: "PARITY=OK 3,325 leaves" means
   something, "no differences" from an empty recording does not.
7. **Explain every difference before going on.** A path string that names the checkout, a
   timestamp, a log line you reworded on purpose: list each as expected. Anything else stops the
   wave.

## What to record, by area

| Area | Record |
|---|---|
| Scorecard and ship gates | each gate's table and verdict on eight real test-set dumps across the distribution families, plus synthetic frames for families no live cell uses; the `ship scorecard` CLI output; bootstrap constants |
| Model-strategy sweep | cell context, seed/frontier/enqueued corners, the board after a search with the trainer replaced by a deterministic fake, ledger rows, the report text |
| Stats loaders | per league: every public method on cached gamelogs against a synthetic archive (features for a fixed slate, the training matrix rows, volume and usage tables) |
| Training pipeline | each stage's output for a few small cells with a tiny fixed hyperparameter budget; the persisted artifact read back |
| Prediction | the board frame, parlay search output and story snapshot for one frozen slate with model probabilities replaced by fixed columns |

## Running the two sides

The base side is any checkout at the base commit that holds the data: the main checkout is one
when it sits at the base. The changed side is the worktree's code over the same data. A worktree
has no gitignored data, so build a scratch tree: a folder `src/sportstradamus/` holding a *copy*
of the worktree's code (not symlinks: `Path(__file__).resolve()` follows a symlink back to the
worktree and paths stop agreeing) and a `data/` folder of symlinks into the main checkout's data,
with `config/` built from the main checkout's files overridden by the worktree's tracked ones.
Run with `PYTHONPATH=<scratch>/src`. Read-only work only: a write through a symlink changes the
real data.

**For the dashboard** the scratch tree also needs the worktree's `.streamlit/`, real copies of the files
directly under `data/runtime/`, and the stub credentials from `tests/ci_fixtures/creds/` (never the
real ones; without any, every page is an error box). Serve it, and
stop it when you finish, with

    PYTHONPATH=<scratch>/src SPORTSTRADAMUS_ARCHIVE_READ_ONLY=1 <main checkout>/.venv/bin/python \
      -m streamlit run <scratch>/src/sportstradamus/dashboard/app.py \
      --server.port <port> --server.headless true --browser.gatherUsageStats false

**A data tree, for tests.** The integration suite rewrites config and runtime files, so it never
runs over symlinks. Add a detached worktree of the commit, *copy* `training_data`, `models`,
`model_dependencies`, `leagues`, `player_data`, `team_data`, `training`, `fantasypoints` and
`runtime` from the main checkout's data folder into it (about 7 GB), copy the `config/` files the
commit does not track, and stage the stub credentials. `tests/diagnostics/test_star_lean.py` also
reads `test_sets/NFL*`: link those files for that one test. Leave out `archive/`: no test may reach
the real one. Remove the worktree when the wave is done.

Give a harness an absolute output path if it changes directory.
