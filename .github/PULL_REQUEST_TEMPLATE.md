## What

<!-- One or two sentences: what does this change do, and why? -->

## Checklist

- [ ] `scripts/check.sh --full` passes
- [ ] Follows [docs/STYLE_GUIDE.md](../docs/STYLE_GUIDE.md); no new files over ~300 lines
- [ ] CLI `--help` snapshots regenerated if flags changed (`REGENERATE_SNAPSHOTS=1 poetry run pytest tests/golden/test_cli_help.py`)
- [ ] Docs updated where behavior changed (one canonical home per fact)

## Review

Read the diff once per line below; tick it when the answer is yes.

- [ ] **Correctness.** Failures raise or are logged with their cause: no swallowed exception, no
      placeholder value standing in for a failed read. Boundaries, units, signs and empty inputs hold.
- [ ] **Security and dependencies.** No secret, key or machine path in the diff or its logs. A new
      dependency is imported by `src/`, declared in the right group, and justified in a comment.
- [ ] **Performance and reliability.** Network calls have timeouts, retries are bounded, resources
      close on every path. A speed claim comes with a measurement.
- [ ] **Dead code.** Nothing unused is added; what this change orphans is deleted with its tests.
- [ ] **Duplication.** The helper it needs did not already exist; a quantity has one constant.
- [ ] **Simplicity.** No wrapper, class, flag or option that only one hypothetical caller would use.
- [ ] **Architecture.** Code sits in the module whose purpose it fits; no new cycle, no reach into
      another module's private names.
- [ ] **Readability.** Comments say why; names are domain words; docs and commands match the code.
- [ ] **Tests.** Each behaviour change has a test at a production seam whose expected value was
      worked out independently of the code; a fixed defect has its regression test.
- [ ] **Interface.** A new or changed page, component, token or command was looked at by a person
      in a browser or terminal, on real data and on none.
