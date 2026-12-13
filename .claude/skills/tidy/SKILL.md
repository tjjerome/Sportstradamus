---
name: tidy
description: Behaviour-preserving style pass over the Python you changed, before a push or a review request. Catches what ruff, the complexity gate and the duplicate-code check cannot - buried workflow steps, misplaced helpers, narrating comments, magic numbers. Use when about to push, open a PR, or ask for review on Python edits in src/sportstradamus/.
---

# tidy

Run it yourself, inline, on your own diff. No subagent.

1. Scope: `git diff --name-only <base>...HEAD -- 'src/sportstradamus/*.py'` plus uncommitted
   edits. Only those files, and the direct callers a move in step 3 forces.
2. Read each changed function in full. Check, in order:
   - **Orchestrators read as named steps** (`prediction/cli.py`, `training/cli.py`,
     `moneylines.py`, `nightly.py`, `train_market`, `process_offers`). Two failures: a step buried
     in a wrapper a reader must chase (inline it), or a wall of inline phases marked by section
     comments, closures over many locals, or a docstring listing 3+ phases (extract `_step_*`
     helpers). STYLE_GUIDE §10, §2.8.
   - **Dead wrappers**: forwards every argument unchanged, wraps a readable one-liner, or renames
     an import for one caller. Inline, update callers. §12, §18.7.
   - **Rule of three**: two similar blocks stay; three earn a helper named for what it does; a
     helper with one caller goes back inline unless its name clarifies. §2.6.
   - **Misplaced helper**: a domain utility living in a CLI or orchestrator moves to the module
     whose purpose it fits; promote to `helpers/` only when two packages use it. Update every
     import in the same change; drop the underscore if it is now imported. §2.8.
   - **Loops**: `range(len(x))`, mutating the iterable, `while True` with the exit buried,
     unclear `for…else`.
   - **Magic numbers** encoding a policy (threshold, rate, cap) → module constant with a one-line
     why. Bare math stays. §9.
   - **Comments**: delete narration, divider banners, empty `# Note:`, signature-echo docstrings.
     Keep anything stating a constraint, invariant, workaround or unit. When unsure, keep. §9, §7.
   - **Hard rules** (AGENTS.md): no commented-out code, no orphans left by your change, no shims.
3. Fix what you find. Never change outputs, schema keys, snapshot columns, CLI flags, report
   numbers or archive rows; if a fix would, stop and name the risk instead (§18.9). No new
   error handling, dependencies or speculative abstraction.
4. Run `scripts/check.sh`. Report each change in one line with its §.

Read a STYLE_GUIDE section only when you need its detail to decide or to cite it.
