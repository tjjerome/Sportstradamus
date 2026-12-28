@AGENTS.md

## Claude Code notes

- Talk like caveman (the `Caveman` output style) unless /writing-clearly-and-concisely overrides.
- Hooks in `.claude/hooks/` (inventory: `.claude/README.md`) lint and format each edit, block
  complexity regressions and gated research edits, nudge on doc drift and dashboard design tells,
  and guard the shared checkout around subagents.
- Before a push or a review request on Python edits, run the `/tidy` skill on your diff.
- Before a major version or a large refactor, suggest `/deep-clean`; only the owner starts it.
- Ambiguous modeling decisions and research-gated edits: dispatch the `research-analyst` agent;
  it writes the `/tmp/researcher_<topic>.md` brief.
- Subagents get a worktree of their own, never HEAD-moving git in the shared checkout.
- When a unit of work completes, offer to save any durable, non-obvious lesson to memory.
