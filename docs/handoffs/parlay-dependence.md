# Parlay Dependence — copula on PIT residuals

> Status: BLOCKED (on: D3 — owner gate, roadmap v3 §7). All three D3 inputs exist: breadth (§3),
> the stage-0 research brief (R3, [archive/researcher_copula_stage0.md](../archive/researcher_copula_stage0.md))
> and sleeper-parity (merged to `devel` 2026-07-14, `b9f8a95e`); the census is a one-session
> Sonnet task.
> Premise revised (2026-10-04): the R2 brief
> [archive/researcher_parlay_engine.md](../archive/researcher_parlay_engine.md) found Underdog does tax
> same-game correlation (per-game m ≤ 1) and Sleeper bans the pairs, so parlay EV is leg EV compounded;
> the §1 money logic and the §3 volatile assumption carry the brief's text
> ([honest-receipts.md](honest-receipts.md) §6, I5e).

## 1. Mission & money logic

Upgrade parlay joint-probability pricing from the incumbent Gaussian copula
over a pairwise-assembled Pearson correlation matrix to a copula fit on
PIT-transformed historical residuals `U_{i,t} = F̂_i(y_{i,t})` — fit within
same-game leg groups and per leg-type pair (e.g. QB pass-yds × WR rec-yds on
the same offense), per-pair correlations EB-shrunk across teams, priced by
sampling jointly and inverting through the marginals. Add a dependence
diagnostic: average pairwise rank correlation of residual PITs within
same-game groups vs the under-independence prediction. At parlay dimensions
2–6 a Gaussian copula suffices and vines are overkill (archived v2 §1.2);
Gaussian-vs-t is the open question for the research brief.

Money logic: the five ship gates certify **marginals only**; the product is
**parlays**. Underdog does tax same-game correlation: it prices each same-game
pick set with its own Gaussian ρ per pair type and pays T × Π b × m with m ≤ 1,
and Sleeper bans the correlated pairs outright, so a correlated stack earns its
independence EV times P_true / P_platform — at most break-even on the one
untaxed pair type where the truth departs from the platform (opposing RB
carries Over/Under, EV 0.96–1.07 at even picks) and never enough to carry an
entry without leg edge. Parlay EV is therefore leg EV compounded: post-fix,
admitted legs read 8–11 pp above their hit rate, the joint over-prediction
grows with entry size (realized/priced 0.71–0.77 at two legs, 0.41–0.44 at
five), and no Σ or payout repair moves it; only selection-calibrated leg
probabilities do. T is the payout-table entry for the slip's size, b a pick's
own multiplier and m the per-game modifier
([underdog_api.md §6.8](../underdog_api.md#68-entry-slip-pricing)); post-fix
is Date ≥ 2026-08-31; the evidence is the R2 brief
([archive/researcher_parlay_engine.md](../archive/researcher_parlay_engine.md)).

## 2. Read first (in order)

1. [`model_improvement_track.md`](model_improvement_track.md) §1 + §2 —
   the lens (calibration is the product; Gate 4 PIT-KS is the real bar) and
   the doc map for the marginals this lane consumes.
2. [`archive/sportstradamus_roadmap_v2.md`](../archive/sportstradamus_roadmap_v2.md)
   §1.2 — the design sketch this brief restates, plus the open Phase 1.2.x
   audit findings.
3. [`PARLAY_AUDIT.md`](../PARLAY_AUDIT.md) — prior audit of
   `find_correlation` / `beam_search_parlays`; its line cites predate the
   `parlay.py` split but the logic analysis stands.
4. `src/sportstradamus/prediction/joint.py` — incumbent pricing (the swap
   seam, post parlay.py split): analytical `multivariate_normal.cdf` path in
   `parlay_payout_prob`, `_nearest_psd` repair. The 50K-draw MC push/flex
   path (`_PUSH_MC_SAMPLES`, `expected_payout_with_pushes`) lives in
   `prediction/payouts.py`; beam search stays in `prediction/parlay.py`.
5. `src/sportstradamus/prediction/correlation.py` — how Σ is assembled today:
   `find_correlation` reads a game's pair correlations from the league's pair table
   (`prediction/pair_correlation.py`, the NFL; [profit-engine.md](profit-engine.md) §5.3)
   or, without one, from the stratified `corr_same_team` / `corr_opposing` parquets →
   `_build_game_corr_map`; then per-leg-pair sums in `_build_correlation_matrices`.
6. `src/sportstradamus/training/correlate.py` — the residual machinery to
   REUSE: `_residualize_gamelog` rolling residualization
   (`ROLLING_WINDOW_GAMES` = 8), stratified same-team/opposing matrices
   (`_stratify_team_pairs`), Spearman→Pearson remap `2·sin(πρ_s/6)` (in
   `_correlate_teams`), linear overlap-credibility shrinkage
   (`_shrink_correlations`, `MIN_OVERLAP_FOR_FULL_WEIGHT`).
7. `src/sportstradamus/scripts/audit_parlay_calibration.py` — the calibration
   harness this lane must re-run; already separates copula vs independence
   gaps (`gap_copula` / `gap_indep`).
8. [`handoffs/sleeper-parity.md`](sleeper-parity.md) — the lane serialized
   ahead of this one (roadmap v3 §5.1); read its status before touching code.

## 3. Verify before you trust

Rule, verbatim: if command output contradicts brief prose, the output wins —
fix the brief in place (minor) or stop and ask the owner (material).

```bash
git fetch origin && git log --oneline origin/devel -3

# D3 input 1 — breadth: ≥2 leagues at target (roadmap v3 §2; targets
# NBA ≥ 16/21 · WNBA ≥ 14/18 · NFL ≥ 15/20). PITs of uncalibrated
# marginals are noise (roadmap v3 §5.2).
python3 -c "import json,collections; m=json.load(open('src/sportstradamus/data/config/stat_meta.json')); [print(l, dict(collections.Counter(c['shipped'] for c in v.values()))) for l,v in m.items()]"

# D3 input 2 — the Opus research brief exists (stage 0 output)
ls /tmp/researcher_*copula* docs/archive/researcher_*copula* 2>/dev/null

# D3 input 3 — sleeper-parity merged (roadmap v3 §5.1: do not interleave;
# both lanes rebuild parlay.py / correlation.py internals)
head -3 docs/handoffs/sleeper-parity.md

# Stage-4 input — resolved parlay history (day partitions production writes;
# scripts/sync_from_prod.sh copies them to dev)
ls src/sportstradamus/data/runtime/parlay_hist/ | tail -3
```

### Volatile product assumptions

- **Platforms price leg correlation** (Underdog's per-game m, Sleeper's bans).
  Re-verify the payout table and the pair-type ρ by owner in-app quote each
  season (`docs/underdog_api.md` §6.8, §7.4); any edge in this lane lives only
  in pair types where the platform's ρ departs from the hit-event ρ at posted
  lines.
- **Payout curves / leg caps** (`data/config/underdog_payouts.json`,
  `data/config/sleeper_payouts.json`, the Sleeper size caps in
  `prediction/payouts.py`) feed `payout_curve_for`. On drift: stop, re-verify
  stage-0 facts, revise this brief in place, resume. The decision lanes own
  the payout tables; this lane only consumes them.

## 4. Locked decisions

- 2026-06-10 — Entry gate D3 is **owner-only** (roadmap v3 §7). Sessions
  prepare decision packets; they never flip the gate.
- 2026-06-10 — `research-analyst` (Opus) dispatch is **HARD-REQUIRED before
  any stage-1 code**. Questions it must answer: Gaussian vs t copula at
  dimensions 2–6; EB shrinkage strength and structure across teams; minimum
  same-game pair counts per league; PIT extraction window and handling of
  discrete/hurdle marginals (randomized PIT). No waiver — do not use
  `.claude/.state/research_waiver` for this lane.
- 2026-06-10 — The incumbent path stays behind a flag until the offline A/B
  verdict. Default stays incumbent until stage 3 acceptance. The `legacy`
  flag this decision named as the pattern to mirror was removed in
  `7509b77c` (2026-08-09).
- 2026-06-10 — Never loosen gates, harness thresholds, or test tolerances to
  pass (model_improvement_track.md §1/§8 discipline).
- 2026-06-10 — Vine copulas are out of scope at dims 2–6 (archived v2 §1.2);
  relitigating that is owner-only.

## 5. Module footprint & canonical paths

- `sportstradamus.prediction` — `prediction/joint.py` (pricing, sampling, PSD
  repair — the swap seam; docs/ARCHITECTURE.md §Stable Seams),
  `prediction/payouts.py` (payout curves, consumed not owned),
  `prediction/correlation.py` (Σ/group assembly, `find_correlation`).
- `sportstradamus.training` — `training/correlate.py`. The residual machinery
  already lives here (`_residualize_gamelog` 8-game rolling residualization;
  stratified same-team/opposing matrices) — **REUSE it, don't
  duplicate it**. PIT extraction extends this module or a sibling under
  `training/`, not a new parallel pipeline.
- `src/sportstradamus/scripts/audit_parlay_calibration.py` — harness; it
  recovers each stored parlay's payout from its persisted `Boost` (already
  `payout_base × boost`, clipped to 1–100), so there is no payout table to
  keep in sync.
- `tests/golden/` — copula-vs-hand-computed joints, flag-path equivalence.

Serving path is touched ⇒ the inference-path compatibility checklist applies
([`model_improvement_track.md`](model_improvement_track.md) §7.3 — reference,
don't restate). **File-conflict constraint:** this lane never interleaves with
another lane's edits to the same files (roadmap v3 §5.1): `sleeper-parity`'s
code merged in `b9f8a95e`, and `dfs-products` stage 5 works the same Σ
assembly. Editing outside this footprint is a stop condition (§8).

## 6. Stage plan

**Stage 0 — Research dive + data census. Research half DONE (R3); census remains.**
- Goal: an Opus statistician's brief answering the §4 questions, plus a
  census of usable history.
- **Research verdict (done early, Fable R3 — `docs/archive/researcher_copula_stage0.md`):** Gaussian
  copula default; **t-copula only as a tested branch** (adopt iff pooled exceedance-Spearman clears
  a simulated Gaussian null in both tails AND pooled pseudo-MLE with one ν per league gives ΔAIC≥10,
  ν̂≤15 — never per-pair ν). EB shrinkage is **two-level hierarchical in Fisher-z** (team → pair-type
  mean → 0), not the incumbent's shrink-thin-pairs-toward-zero. Rivals-first was a YES (2-dim,
  incumbent ρ suffices at d=2) but the product is retired (Underdog dropped Rivals 2026-09-10,
  model_improvement_track.md §6.11).
  Full stage-acceptance gates and the PIT-source recipe are in the brief and mirrored in §6.11.
- **Remaining Stage-0 work: the census script** `census_parlay_pairs.py` (read-only Sonnet task
  over the `{LEAGUE}_corr.parquet` caches). **Kill rule: a league is viable iff ≥15 fit-eligible
  pair-types reach N≥300.**
- Entry: none — read-only; may run early pre-D3 (it is a D3 input). Does not touch `prediction/`.
- Acceptance: a census **table** — historical same-game leg-pair counts per league and market-pair,
  from the same gamelog window `correlate.py` uses; the R3 verdict pointer is committed to §10.
- Est. 1 session (census only; research done).
- Kill: census shows pair counts too thin to beat the incumbent's shrunk
  matrix in any league → record verdict, close lane DONE(no-ship).

**Stage 1 — PIT-residual extraction.**
- Goal: per-cell PITs `U_{i,t} = F̂_i(y_{i,t})` from shipped marginals on
  historical gamelogs, leak-free, reusing `correlate.py` residual plumbing.
- Entry: D3 flipped; stage-0 brief in hand.
- Scope: `sportstradamus.training` only.
- Acceptance: PITs of shipped cells ≈ Uniform(0,1) by KS on holdout;
  discrete/count markets via randomized PIT per the brief's prescription.
- Est. 1–2 sessions.
- Kill: PITs materially non-uniform on shipped cells → the marginals aren't
  ready; set BLOCKED (on: model-track calibration), park.

**Stage 2 — Copula fit + EB shrinkage.**
- Goal: per leg-type-pair copula correlations within same-game groups,
  EB-shrunk across teams (strength/structure per the brief).
- Entry: stage-1 PITs accepted.
- Scope: `sportstradamus.training`.
- Acceptance: held-out joint log-likelihood beats independence **and** beats
  the incumbent Pearson-matrix approach on the same groups.
- Est. 1–2 sessions.
- Kill: no held-out log-lik gain over incumbent → lane-level if-it-fails
  (below).

**Stage 3 — Pricing integration behind a flag + offline A/B.**
- Goal: sample jointly from the fitted copula, invert through the marginals,
  price; incumbent stays the default behind the flag.
- Entry: stage-2 accepted; sleeper-parity not mid-flight in these files.
- Scope: `sportstradamus.prediction` (one module per subagent if both files
  move).
- Acceptance: offline A/B vs incumbent on cached test sets shows a
  joint-calibration gain; golden tests pin both flag paths.
- Also in scope per PARLAY_AUDIT.md §4 dispositions: explicit
  `multivariate_normal.cdf` tolerances (or MC routing) at d≥5; ID-based
  same-player guard.
- Est. 2–3 sessions.
- Kill: A/B flat or negative → lane-level if-it-fails (below).

**Stage 4 — Dependence diagnostic + production calibration re-run.**
- Goal: the diagnostic (avg pairwise rank correlation of residual PITs within
  same-game groups vs under-independence) and a populated
  `audit_parlay_calibration.py` re-run on production's resolved parlay
  history (the `data/runtime/parlay_hist/` day partitions, which
  `scripts/sync_from_prod.sh` copies to dev).
- Acceptance: diagnostic table committed; populated reliability artifacts
  with the new path's decile gap ≤ incumbent's.
- Est. 1 session + owner time.
- Then ship via `devel-ship-curator`; flag default flips only in that PR.

**Lane-level if-it-fails:** if the dependence diagnostic shows the incumbent
already captures same-game dependence (no exploitable gap), or the A/B shows
no joint-calibration gain → keep the incumbent, record the verdict + evidence
pointer in the ledger, close the lane DONE(no-ship). A KILL is a valid,
valuable verdict.

## 7. Working rules

- Conflict order: command output > CLAUDE.md/CONTRIBUTING.md >
  [`model_improvement_track.md`](model_improvement_track.md) > this brief >
  roadmap v3.
- Reuse before you write (CLAUDE.md): residualization, stratification, and
  shrinkage exist in `training/correlate.py`; the lane parameterizes or
  extends them, never re-implements them beside themselves.
- Marginals are read-only here. This lane never edits distribution families,
  `stat_meta.json`, or gate code — joint structure only.
- The audit harness recovers `joint_p = Model EV / Boost` from the stored
  `Boost` (the full payout); a pricing change that stops persisting the full
  payout in `Boost` silently breaks that recovery.

## 8. Escalation & stop conditions

**STOP and ask the owner when:** entry criteria unmet (D3 not flipped; Opus
brief missing); gates red at session start through no fault of yours; smoke
regression; any change to gate constants, harness thresholds, or test
tolerances; anything touching credentials, paid APIs, cron, or ToS surface;
two consecutive sessions with no acceptance criterion moving (grind
detector).

**PARK AND PIVOT when blocked externally:** append a ledger line with the
blocking reason, set the status line to BLOCKED (on: …), flip the roadmap v3
§4 row, and point the owner at the swimlane index.

**DISPATCH a subagent when:**
- `research-analyst` (Opus-backed) — named triggers: the stage-0 brief
  (hard-required, §4) and any later copula-family or dependence-mechanism
  change. The research-gate hook's path list (`.claude/research_gated.txt`)
  doesn't see `prediction/` files, so this rides the CLAUDE.md research-first
  convention — the judgment call a path matcher cannot see; the Opus brief
  satisfies it.
- `devel-ship-curator` — every devel-bound PR.
- `prompt-engineer` — new briefs / major re-briefs.
- `refactoring-specialist` — per the five CLAUDE.md triggers.

## 9. Session definition of done

- refactoring-specialist ran on every `.py` touched this session
  (CLAUDE.md five-trigger rule).
- `poetry run ruff check src/sportstradamus/` clean.
- `poetry run pytest tests/golden/` clean.
- `poetry run pytest -m integration -n0` clean, then
  `touch .claude/.state/integration_green`.
- One ledger line appended to §10; status line updated if a stage boundary
  was crossed.
- Never push `devel` directly — devel-ship-curator carves ship PRs.
- Durable non-obvious lesson? Offer a memory capture (CLAUDE.md §Agentic
  workflow conventions).

## 10. Ledger (append-only, newest first, cap ~15 — older lines live in git)

- 2026-07-10 · audit refresh inbound · PARLAY_AUDIT.md refreshed (dispositions table): stage 3 gains MVN-tolerance/beam-bound/ID-guard scope lines; copula brief rescued to docs/archive/researcher_copula_stage0.md; parlay-path Kelly no-shrinkage flagged for owner routing (audit §2.6); mixed player×game-line slips owned by new dfs-products lane · next: unchanged (D3 owner-gated)
- 2026-07-07 · research done early · Fable R3 copula brief (`/tmp/researcher_copula_stage0.md`) settles the §4 questions — Gaussian default + t-branch test, hierarchical Fisher-z EB, Rivals-first YES. Stage 0 research half DONE; census script `census_parlay_pairs.py` is the remaining Stage-0 work. Verdict mirrored in model_improvement_track.md §6.11 (WS-4). sleeper-parity named the live D3 blocker (needs owner scheduling) · next: census script (early, owner-optional); D3 still owner-gated
- 2026-06-10 · created · brief drafted from roadmap-v3 migration · next: wait for D3; stage-0 census can run early if owner wants
