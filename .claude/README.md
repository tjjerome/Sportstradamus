# .claude/ — Claude Code tooling

Project rules live in `AGENTS.md` (every agent); `CLAUDE.md` imports them and adds the
Claude-only notes. The hard gates are harness-agnostic: `scripts/check.sh`, run by pre-commit
(complexity ratchet), the git pre-push hook (`check.sh --full`) and CI. What lives here only
speeds a Claude session up.

## Hooks (`hooks/`, wired in `settings.json`)

- Inline in `settings.json`: `ruff check --fix` + `ruff format` on every edited `.py`; a prompt
  before destructive shell commands.
- `complexity-gate.py` — blocks an edit (and, through pre-commit, a commit) that adds or worsens
  a function over the STYLE_GUIDE §10 limits (cyclomatic > 10, > 200 lines, nesting > 4) or a
  dead wrapper (§18.7). A ratchet: untouched debt never blocks. Waive an irreducible case with
  `# style: allow-complexity` / `-length` / `-nesting` / `-wrapper` / `-all` plus a reason.
- `research-gate.py` — blocks a research-gated edit (a `shipped:` flip in `stat_meta.json`, or a
  file matching `research_gated.txt`) until `/tmp/researcher_*.md` or `.state/research_waiver`
  exists.
- `docs-style.py` — nudges when a repo Markdown edit adds a dated build-log block (§16).
- `design-lint.py` — nudges when a dashboard edit adds a design tell DESIGN.md bans.
- `pretask-snapshot.py` / `posttask-diff.py` — warn when a subagent moved HEAD or changed files
  outside its assignment in the shared checkout.
- `session-start.sh` — provisions remote (web) sessions; no-op locally.
- `tests/` — pytest for the hooks.

## Agents and skills

- `agents/research-analyst.md` — cited statistical brief for ambiguous model decisions.
- `skills/tidy/` — behaviour-preserving style pass over your Python diff before a push or review
  (Copilot reads `.claude/skills/` too).
- `skills/deep-clean/` — `/deep-clean [code|ui|all]`: the whole-repo sweep against the owner's
  code and UI checklists, before a major version or a large refactor. Hours and many agents, so
  only the owner starts it.
- `handoff-template.md` — skeleton for a lane brief in `docs/handoffs/`.

`.state/` (gitignored) holds runtime markers such as `research_waiver`.
