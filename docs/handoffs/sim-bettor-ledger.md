# Simulated-Bettor Ledger

> Current policy is [v6](#policy-v6). Earlier designs and decisions below describe historical ledgers.

## 1. Mission & money logic

A pre-registered paper-trading ledger: a defined *reasonable-bettor policy*
selects and sizes entries from each day's recommendations **at decision time**,
the entries are committed to an append-only ledger, settled nightly, and rolled
into a simulated bankroll with ROI/CLV and circuit-breaker analytics.

Nobody can place every entry the engine outputs; real-bet logging is
logistically impossible (owner). This lane is the substitute that still
answers the only question that matters: **is the system actually making money,
forward, without hindsight?** It converts "the gates passed" into measured
walk-forward ROI/CLV, detects live drift the offline gates can't see, and is
the evidence gate D7 (real-stake scaling) reads. Every week not logging is
evidence permanently lost — the lane's value accrues with calendar time.

The existing [`strategies/profit_sim.py`](../../src/sportstradamus/strategies/profit_sim.py)
+ the Receipts strategy simulator ([`dashboard/components/profit_sim.py`](../../src/sportstradamus/dashboard/components/profit_sim.py))
are **retrospective** Monte Carlo over resolved history — strategy exploration
with hindsight and selection effects. This ledger is the forward sibling, not a
replacement: `profit_sim.py` is load-bearing for the S3 supersede gate
([`ship_gate.md`](../ship_gate.md) §S3 paired Sharpe) and for Gate-2 yield
(`nightly._profit_sim_kelly_yield`). **Do not modify it in this lane.**

## 2. Read first (in order)

1. [`strategies/entry_boards.py`](../../src/sportstradamus/strategies/entry_boards.py)
   and [`strategies/ledger.py`](../../src/sportstradamus/strategies/ledger.py) capture and commit.
2. [`strategies/_ledger_selection.py`](../../src/sportstradamus/strategies/_ledger_selection.py)
   and [`strategies/entry_replay.py`](../../src/sportstradamus/strategies/entry_replay.py)
   select and compare entries.
3. [`clv.py`](../../src/sportstradamus/clv.py) +
   [`nightly.py`](../../src/sportstradamus/nightly.py) `run` (the `reflect`
   command) — the settlement + CLV machinery stage 2 extended
   (`_resolve_ledger`).
4. [`strategies/profit_sim.py`](../../src/sportstradamus/strategies/profit_sim.py)
   — read-only; the retrospective sibling whose presets inform the policy.
5. [`docs/OPERATIONS.md`](../OPERATIONS.md) — `run_job.sh` semantics (flock,
   healthchecks) before any cron wiring.
6. `data/config/underdog_payouts.json` — payout/push rules settlement applies.

## 3. Verify before you trust

If command output contradicts brief prose, the output wins — fix in place
(minor) or stop and ask (material).

```bash
git fetch origin && git log --oneline origin/devel -3
ls data/recommendations/ 2>/dev/null | tail -3   # `bet pickem` output present?
ls data/ledger/ 2>/dev/null                       # prior-stage artifacts
grep -n "due_slot" src/sportstradamus/moneylines.py  # confer's ledger stage
sportstradamus bet pickem --help                    # CLI alive
```

See [OPERATIONS.md](../OPERATIONS.md) for refresh timing and retry instructions.
Cron edits are owner-approved.

### Volatile product assumptions

- Underdog payout multipliers + push/void rules
  (`data/config/underdog_payouts.json`) — re-verify against the live product
  each season; settlement math inherits them.
- Sleeper payout/push rules: `sleeper-parity` stage 4 landed 2026-07-14
  (merged to `devel`, PR #85 `b9f8a95e`) — `build_candidate_universe`
  now pulls both platforms into one shared candidate pool/budget per persona;
  see `sleeper-parity.md` §10 stage-4 line for the merge-design rationale and
  two push-refund pricing bugs it fixed along the way.

## 4. Locked decisions

- 2026-06-10 — Simulated bettor replaces placed-bet logging; never resurrect a
  `tracking/` package (owner; roadmap v3 §8).
- 2026-06-10 — Entries are committed **at decision time** and are immutable:
  append-only store, no backfill code path may exist, settlement never mutates
  an entry. Pre-registration is the lane's entire epistemic value.
- 2026-06-10 — Policy is versioned (`policy_v1`, `policy_v2`, …); any change
  to its parameters is a new version logged alongside, never an in-place edit
  — mid-stream changes break comparability.
- 2026-06-10 — Money is `Decimal`, never float (AGENTS.md "Hard rules").
- 2026-06-10 — `strategies/profit_sim.py` untouched by this lane (§1).

## 5. Module footprint & canonical paths

New `sportstradamus.strategies` module (e.g. `strategies/ledger.py`) +
`sportstradamus.nightly` (settlement extension) + one new dashboard surface
(`dashboard/surfaces/`) + `scripts/run_job.sh` job entry (owner-approved) +
`tests/golden/`. Reads `sportstradamus.strategies.kelly` and `clv`; the
dashboard surface reads parquet snapshots only — never DuckDB (AGENTS.md
"Hard rules"; `tests/golden/test_dashboard_no_archive_lock.py`).

## 6. Stage plan

0. **Policy spec v1 → D6.** Draft the reasonable-bettor policy for owner
   sign-off: max entries/day, EV floor, allowed entry sizes/variants,
   quarter-Kelly sizing via `fractional_kelly_stake` with its shrinkage blend,
   fixed paper bankroll, decision cadence (policy v1 settled it at two runs
   a day, §10 Cadence). Acceptance: owner flips D6. 1 session.
   *If it stalls:* park lane `BLOCKED (on: D6)`.
1. **Commit path.** `policy_v1` selects from the day's recommendations and
   appends to `data/ledger/entries/{date}.jsonl`: legs, lines, model probs,
   book devig, stake, policy version, git SHA, `committed_at`. Idempotent
   (re-runs don't duplicate); committed twice a day by `confer`'s
   `ledger <slot>` stage (§10). Acceptance: two
   consecutive live days produce entries; re-run produces no dupes. 2 sessions.
   *If recommendations are empty on quiet days:* that's data, not failure —
   log the empty decision.
2. **Settlement.** Extend `nightly.py` `run` (the `reflect` command): resolve
   each ledger entry's legs, apply push/void rules and the payout curve, join
   per-leg CLV via `clv.fill_from_archive`, write
   `data/ledger/bankroll.parquet` (daily series) + settled-entry parquet.
   Resolve the *union of distinct legs* once per day and map outcomes onto
   every replicate entry that cites them — never per entry (§10 Ensemble
   sizing; keeps settlement cost flat across the 40-replicate ensemble).
   Acceptance: hand-checked settlement of a known day matches; CLV populated
   for ≥ 90% of settled legs. 2 sessions.
3. **Analytics + dashboard.** New dashboard surface (parquet only): bankroll
   curve, ROI, CLV per segment, drawdown; circuit-breaker state written to a
   small file the ledger commit reads — drawdown > 20% from peak ⇒
   policy halves stakes, > 30% ⇒ halt new entries until owner reset (reads
   **replicate 0's** lived drawdown, never the ensemble mean — §10 Ensemble
   sizing). Reports each persona's ensemble-mean ROI/CLV/bankroll plus an
   IQR/±1 SE spread band, labeled as selection-policy spread, not outcome
   uncertainty; a one-time knee-check (ensemble-mean ROI vs `M` at
   `M ∈ {10,20,40,80,160}`, after ~2 weeks live) validates or revises
   `LEDGER_REPLICATES = 40`.
   Acceptance: breaker state flips on a synthetic drawdown fixture.
   1–2 sessions.
4. **Hindsight-proofing tests.** Golden tests: `committed_at` strictly before
   the earliest leg's game start; settlement is append/derive-only (entry
   files byte-identical after settle); no code path writes a past date's
   entry file. Acceptance: tests in `tests/golden/`, red if anyone adds a
   backfill. 1 session.

Lane-level if-it-fails: if the policy proves degenerate (e.g. EV floor never
met, near-zero entries/week), that is a finding about the engine — record it,
loosen only via `policy_v2` with owner sign-off, never silently.

## 7. Working rules

- Conflict order: command output > AGENTS.md/CONTRIBUTING.md > this brief >
  roadmap v3.
- Owner is open to improvements on the Monte Carlo methodology — propose in a
  ledger note or dispatch `research-analyst` (Opus) for breaker-threshold /
  policy-design literature; don't improvise silent changes.
- Timestamps UTC; two decision runs per day (morning and afternoon slots, §10
  Cadence) — a re-run of a slot replaces nothing and adds nothing
  (idempotency, §10 Policy v4 Retry).

## 8. Escalation & stop conditions

**Stop and ask the owner:** D6 unmet; any crontab/`run_job.sh` change; any
schema change after live entries exist (migration needs sign-off); breaker
thresholds (owner parameters); gates red at session start; grind detector
(two sessions, no acceptance movement).

**Park and pivot:** blocked externally ⇒ ledger line + `BLOCKED (on: …)` +
flip roadmap v3 §4 row, pick another lane.

**Dispatch:** `research-analyst` (Opus) optional for policy/breaker design.

## 9. Session definition of done

- `scripts/check.sh --full` clean.
- `/tidy` run on the session's Python diff.
- One ledger line appended below; status line updated on stage boundaries.
- Work on a branch in a worktree; fast-forward `devel` after the gates pass (AGENTS.md
  "Boundaries").
- Durable non-obvious lesson? Offer a memory capture.

## 10. Policy

### Policy v1

Three independent simulated-bettor personas, each run as a **40-replicate
Monte Carlo ensemble** (§ Ensemble sizing) against its own fixed $5,000
paper bankroll per replicate. All three read the same candidate universe
but differ in how they score and select from it. Decisions commit twice
daily. Any future change is a new version (`policy_v2`, …) appended below
policy v1, never an in-place edit of this section (§4 locked decision).

**Bankroll.** $5,000 fixed per persona, per replicate — every one of the 40
replicates tracks its own independent bankroll trajectory (needed for a
well-defined per-replicate ROI). Passed to `construct_entries` as a
constant `bankroll=Decimal("5000")` on every run — never recomputed against
a replicate's drifting settled balance. Keeps stake sizing from fighting
the stage-3 circuit breaker's drawdown response (a compounding bankroll
would shrink stakes mid-drawdown right when the breaker is also halving
them). Only **replicate 0's** bankroll is the canonical pre-registered
capital path (§ Ensemble sizing); replicates 1–39 are notional, for
variance measurement only.

**Candidate universe (shared).** Power (2–3 legs) + Flex (4+ legs) only —
Rivals retired (Underdog dropped the product 2026-09-10); Ladders and Game
Lines out of scope (unimplemented — `dfs-products.md` Stages 3/4). **Scar:** when
either ships, policy_v2 decides whether to admit it. `PickemConfig
.entry_sizes = (2, 3, 4, 5, 6)` (widened from the live dashboard's `(3, 5)`
default), `contest_variants = ("power", "flex")`, `min_ev = 0.05` (upstream
default, unchanged), `top_k = 100` (raised from the live default of 20 so
the size/variant partition — keep `power` + size∈{2,3}, keep `flex` +
size≥4, drop everything else — never
truncates a valid candidate before it's evaluated; `underdog_payouts.json`
currently defines a flex-3 tier this partition treats as not applicable to
selection, flagged not fixed).

**Cross-game / cross-league candidates (new, additive).** The same-game-only
limitation is real, but it lives in
`prediction/correlation.py:_process_league_games`, which partitions legs by
team/game before `beam_search_parlays` ever runs — not in the beam search
itself, which has no game-awareness and would combine legs from anywhere if
given the chance. Natively fixing this means editing
`correlation.py`/`parlay.py`/`joint.py`'s Σ assembly, which both
`dfs-products.md` ("No `parlay.py`/`correlation.py` edits at v1... an edit
to either file is a stop condition, not a judgment call") and the roadmap's
file-conflict-queueing rule (§5.1) gate behind cross-lane coordination this
lane doesn't have. Instead, a new module in the stage-1
`strategies/ledger.py` footprint (import-only against
`prediction.scoring.process_offers`) builds cross-game/cross-league
candidates directly from the day's already-scored single-leg offers — the
same input `pool_load`'s per-variant entry searches start from, upstream of
the per-game split — and treats every cross-game leg pair as independent (ρ = 0). This
is the same fallback the current code already applies to any leg pair with
no correlation-matrix entry, so it's a conservative extension of existing
behavior, not a new modeling claim (same-game correlation is the entire
reason the copula machinery exists; cross-game correlation between
unrelated players/games is presumably close to zero anyway). A cross-game
candidate's probability is the plain product of its legs' individual
(shrinkage-adjusted) win probabilities — no MVN/copula machinery needed.
Every committed entry carries a `game_span` field (count of distinct games)
so stage-3 analytics can split same-game vs. cross-game profit.

**Personas.**
- *Safe* — priority score = `joint_prob` (win probability), descending.
  Skews toward smaller, higher-hit-rate entries, since joint probability
  falls as leg count grows.
- *High-EV* — priority score = today's existing `rank_and_dedupe` key,
  `(ev * joint_prob) / stake` (EV-per-dollar-staked). Chases edge magnitude
  regardless of size or hit rate.
- *Kelly-growth* — candidates are first de-overlapped by the same
  Jaccard-decay draw used for selection (below), then sized by
  `strategies/kelly.py:joint_kelly_portfolio` — the existing cvxpy/SCS
  portfolio log-growth optimizer — instead of independent per-entry Kelly
  stakes. This is a genuinely different *selection*, not a relabeled
  ranking: the portfolio solve can allocate zero to a candidate simple
  EV-ranking would take, if funding it doesn't improve joint log-growth
  enough relative to spending that budget elsewhere.
  `joint_kelly_portfolio`'s own docstring assumes independent candidates
  ("callers should de-overlap legs before invocation") — the Jaccard draw
  is what satisfies that precondition; the two are complementary, not
  duplicated machinery.

**Selection (Monte Carlo, Jaccard-similarity-weighted).** Within a run,
candidates are drawn one at a time, without replacement, from the
remaining pool — sequential weighted sampling, rhyming with the pattern in
`strategies/profit_sim.py:_pick_day_bets` (not imported — that function is
private, in a file this lane doesn't touch; policy_v1 uses the same
*shape* in new code). Each candidate's draw weight is its persona-specific
priority score, percentile-normalized against the day's full pool, decayed
by similarity to what's already been drawn:

```
effective_weight = percentile_score * exp(-K * max_jaccard * (1 - percentile_score))
```

`max_jaccard` is the highest Jaccard similarity — on player sets, not legs
or markets — between this candidate and any already-selected entry,
checked against both this run's picks so far and anything the same persona
already committed earlier today (see Cadence). A high-percentile candidate
tolerates more overlap than a marginal one, matching "if the shared legs
rank highly, they'd still take both." `K` is a single named module
constant — an explicit v1 default, not a fitted value; this doc's own §7
already invites tuning knobs like this later. The number of entries
actually taken per draw is itself stochastic, not a hard target of 5 — a
small, mean-reverting-to-the-cap distribution, so a persona doesn't
robotically fill its budget every run. That's the v1 lever for "a real
bettor misses some opportunities"; simulating literal intraday check-in
timing would need offer-arrival timestamps `construct_entries` doesn't
expose today, and is out of scope.

**Cadence.** Two decision runs per day per persona: morning and
mid-afternoon (exact clock times are a stage-1/owner-approved cron
decision, not fixed here). Each run queries fresh live data — it does not
replay the morning's candidate list. The **daily entry budget (5) is
shared across both runs, not five per run**: before drawing, the afternoon
run reads what that persona already committed today and (a) folds those
entries' players into the similarity-decay "already chosen" set, so it
won't stack a near-duplicate parlay on a morning pick, and (b) draws only
up to the remaining budget. For the Kelly-growth persona specifically, the
afternoon run re-solves `joint_kelly_portfolio` using the *remaining*
Kelly-fraction budget (original fraction minus what morning's entries
already allocated) — true portfolio accounting across the whole day, not
two independent half-days. This supersedes the original draft's "one
decision snapshot per day" language; §6 stage 1 picks up the matching
update when that stage is built. The cadence and shared daily budget apply
independently within each of the 40 replicates — a replicate's afternoon
run only checks dissimilarity against, and shares budget with, its *own*
morning run, never another replicate's.

**Ensemble sizing (Monte Carlo replicates).** Each persona runs as a
**40-replicate ensemble** (`LEDGER_REPLICATES = 40`; 120 replicate-ledgers
total), not the single realized draw the first cut of this policy
specified. A `research-analyst` review
(`docs/archive/researcher_sim_bettor_mc_ensemble.md`, 2026-07-12) found
that framing this as a finite ensemble of a stochastic selection policy —
not "more Monte Carlo is safer" — puts the knee of the ensemble-mean
convergence curve near `M ≈ 40` (proper-score convergence goes as
`1 + 1/M`; 40→100 replicates buys under 1%, invisible against real-world
ROI noise at this bankroll/entry-cap scale), while a 5th/95th-percentile
**range** off any live-forward ensemble this size would need 2,000+
replicates to stabilize and would just reintroduce noisy-path jitter one
level up. Two consequences:

- **Replicate 0 is the canonical pre-registered ledger** — seeded exactly
  as § RNG/idempotency specifies, and the *only* replicate that drives the
  stage-3 circuit breaker and the stage-4 hindsight-proofing tests.
  Replicates 1–39 exist solely to quantify selection-variance around it;
  the breaker must never read the ensemble mean (a fragile policy's
  occasional bad draw would wash out in an average that never lives
  replicate 0's actual bad week).
- **Reporting is mean + central-spread, never tail percentiles.** Stage-3
  analytics report each persona's ensemble-mean ROI/CLV/bankroll as the
  headline skill estimate, plus a ±1 SE band and the replicate
  distribution's IQR (25th–75th) as the selection-variance envelope —
  explicitly *not* 5/95 or min/max, which are unstable at `M = 40`. The
  band must be labeled "spread across equivalent policy draws," not "range
  of outcomes" — it is selection-algorithm noise, not uncertainty about
  whether the system makes money. The full tail-distribution question is
  deferred to a retrospective, `profit_sim.py`-style large-`N`
  characterization run on the *accumulated real ledger* once enough has
  settled — that is what `profit_sim.py` already exists for (§1); the live
  ledger stays lean.

Within a given `(date, run_slot, replicate_id)`, all three personas draw
from **one shared random stream, consumed in a fixed order** (Safe, then
High-EV, then Kelly-growth) — common random numbers, so the day's shared
slate noise cancels out of the cross-persona *comparison*, which is the
lane's actual deliverable. Different `replicate_id`s get independent
streams (§ RNG/idempotency). This trades a small, bias-free coupling
between personas for a real variance reduction on the contrast between
them — flag to the owner if "three independent personas" (as phrased
above) should instead mean fully independent randomness; the tradeoff is
standard CRN practice, not a free lunch. A one-time knee-check (stage 3,
after ~2 weeks live: plot ensemble-mean ROI vs `M ∈ {10,20,40,80,160}` per
persona) validates or revises `LEDGER_REPLICATES = 40` via `policy_v2` —
not a recurring job.

**EV floor.** Unchanged: reuse `PickemConfig.min_ev = 0.05`, enforced
upstream in `construct_entries`; no second ledger-only threshold.

**RNG / idempotency.** Each replicate's draw is seeded deterministically
from `(date, run_slot, replicate_id)` — shared across all three personas
within that tuple (the CRN mechanic above), not a single fixed constant
like `profit_sim.py`'s backtest seed (`42`). Streams are derived via
`numpy.random.default_rng(...).spawn(...)`-style independent spawning, one
child per `replicate_id`, never seed-plus-`replicate_id` arithmetic (which
can silently correlate streams). A retry of an already-simulated run
reproduces the same draw instead of drifting, preserving the
append-only/no-backfill requirement (§4 locked decision) even under a job
retry.

**Schema additions stage 1 will need** (beyond what §6 stage 1 already
lists — legs, lines, model probs, book devig, stake, policy version, git
SHA, `committed_at`): `persona` (`safe` / `high_ev` / `kelly_growth`),
`run_slot` (`morning` / `afternoon`), `replicate_id` (int, 0–39; 0 is
canonical — § Ensemble sizing), `game_span` (int; see Cross-game above).
These feed the stage-3 analytics split (same-game vs. cross-game profit,
per-persona ROI/CLV, ensemble mean/spread) — not built this session, only
tagged at commit time so it's available later. Stage 2's settlement must
resolve the *union of distinct legs* once per day and map outcomes onto
every replicate entry that cites them, never resolve leg-by-leg per entry
— verified against `clv.py`'s already-group-invariant fill and
`analysis.py`'s per-(player, date) resolution, this keeps nightly
settlement cost flat in replicate count (~3,000 entries/day at `M = 40` is
sub-second additional work, not a bottleneck).

**Config shape for stage 1** (illustrative — not yet wired):
```
shared = PickemConfig(
    entry_sizes=(2, 3, 4, 5, 6),
    contest_variants=("power", "flex"),
    min_ev=0.05,
    kelly_fraction=0.25,            # Safe/High-EV personas; Kelly-growth uses joint_kelly_portfolio directly
    max_stake_pct_bankroll=0.005,
    top_k=100,
    max_overlap=2,                  # coarse backstop only; the Jaccard draw is the real dissimilarity control
)
PERSONAS = ("safe", "high_ev", "kelly_growth")
bankroll_per_replicate = Decimal("5000")
max_entries_per_day = 5             # shared across the morning + afternoon runs, per replicate
RUN_SLOTS = ("morning", "afternoon")
LEDGER_REPLICATES = 40              # ensemble-mean knee (1+1/M law); replicate 0 = canonical path
# per (date, run_slot, replicate_id): one shared RNG stream (CRN across personas, fixed order)
# per persona, per replicate: fresh candidates -> partition filter -> cross-game module (independence-assumed)
#          -> persona priority score -> Jaccard-decay weighted draw
#          -> Kelly-growth only: joint_kelly_portfolio over the draw, remaining-budget-aware
# replicate 0 drives the circuit breaker + hindsight tests; 1-39 are the variance envelope only
```

### Policy v2

Policy v1 with the changes below; whatever v1 states and this section does
not replace still holds. The commit path stamps every new record
`policy_v2`.

**Payouts.** Candidates are priced, and entries settled, on the platform's
live payout table, and no Underdog same-game pair modifier exceeds 1.0
([`underdog_api.md`](../underdog_api.md) §6.8 holds the table, the
modifiers and the payout formula). A settled entry pays its table tier for
the real outcome, times the pick multipliers the platform quotes that tier
on, times the entry's pair modifier. One function,
`prediction.payouts.outcome_payouts`, applies that rule to the pricers'
sampled outcomes and to settlement's real one, so an entry is scored the
way it was priced; its docstring carries the push and refund cases.
Sleeper pays its own curve times the product of its posted multipliers.
**Scar:** a Sleeper Flex entry settles on the stand-in table
(`payout_curve_for("Sleeper", "flex")`), which has no loss tiers; the
per-entry curve the search prices it on is not on the record.

**Records.** Each `canonical_legs` entry's `boost` is the platform's raw
multiplier for that pick, on the same-game and the cross-game path alike,
and the record adds `pair_modifier`: the product of the entry's same-game
pair modifiers as the search priced it, 1.0 for a cross-game entry.

**Cross-game candidates.** Priced on each pick's raw multiplier, pick by
pick rather than as one fused product, so their Flex loss tiers follow the
settlement rule. v1 priced an Underdog pick on its multiplier scaled by
the per-pick baseline, which overstated every cross-game Underdog EV. A
side the platform does not post is never a leg. A cross-game candidate is
sized, ranked and recorded as a same-game one: `payout_multiplier` is what
the entry pays when every pick hits (table tier × pick multipliers) and
`joint_prob` the win probability that payout makes worth the priced EV.
v1 sized on the bare table tier and the all-hit probability, blind to the
pick multipliers and the Flex loss tiers: every Sleeper cross-game entry
and nearly every Flex one sized to $0, and a $0 stake ranks first for the
EV-per-dollar personas.

**Personas.** A fourth, *Even-picks* (`even_picks`), takes only Underdog
entries whose every pick carries a raw multiplier of exactly 1.00 and
ranks them as High-EV does. Its pool is built beside the shared universe,
by the same builders under the same shared config, from Underdog's even
picks alone: the all-even parlays of the same-game search, and cross-game
combos over the even-pick offers. The shared universe filtered to even
picks would hold only what the `top_k` cut and the cross-game beam keep
after ranking those picks against every other leg. Building the pool
leaves the shared universe as it is, and entry sizes, the Power/Flex
split, the daily budget and same-game stake sizing are those of v1. Even-picks
draws last on each replicate's shared stream, so for a given
`(date, run_slot, replicate_id)` the first three personas draw exactly
what they would without it. **Scar:** the pool is thin on many days all
the same: the same-game search's EV floors and the shared `min_ev` bind
on even picks before any cut does.

**Versions stay apart.** `policy_v1` records stay in the store as
committed and settle as they always have: on the bare tier of the live
table, with no pick multiplier and no pair modifier. Settlement never
reads a v1 record's `boost` (on a v1 cross-game Underdog leg it is the raw
multiplier scaled by the per-pick baseline). Every settled row carries its
`policy_version`, and `bankroll.parquet` keeps one trajectory per
`(policy_version, persona, replicate_id)`, so a v2 replicate starts from
the $5,000 seed instead of continuing a v1 balance. Stage-3 analytics
report the versions apart, never pooled (§4).

**Store scar (v1 to v3).** `_ledger_store.append_entries` refuses a
record whose `id` is already in the day's file, whichever bettor wrote
it. Replicate 0's morning draw is therefore whole, and every later draw
(replicates 1–39, the afternoon run) keeps only the entries no bettor
committed earlier that day: the store holds close to one replicate plus a
de-duplicated union, not 40 independent ledgers. Keying the check on
`(id, persona, replicate_id)` restores the ensemble: Policy v4, below.

### Policy v3

Policy v2 with the Even-picks bettor rebuilt and one key fixed; whatever
v1 and v2 state and this section does not replace still holds. The commit
path stamps every new record `policy_v3`. No `policy_v2` record exists:
v2 committed nothing before it was replaced (2026-10-05).

**Even-picks.** This replaces v2's paragraph on the bettor. It takes the
Underdog even picks the product recommends for games on the slate date:
a side whose raw multiplier is exactly 1.00 and whose edge at the
per-pick payout clears the Receipts floor (`realized.recommended`: served
`Win Prob` × 1.83 − 1 ≥ 0.05, a read of .574 or more). Its legs skip the
shared leg gate and the trust haircut and are priced, sized and recorded
at the served read, because the bettor exists to put the recommendation
rule on paper as real entries (honest-receipts decision 12). Entries are
dealt evenly: up to 200 at each size from 2 to 6, each a random set of
the day's legs with a game per leg, so the table payout is exact and no
leg carries the pool. The pool holds no same-game entry. Pricing on the
pooled curve, the `min_ev` floor, quarter Kelly under the 0.5 % cap, the
High-EV ranking and the daily budget of five entries are v2's cross-game
path.

**Why v2's pool was empty.** v2 built the pool behind the shared leg
gate (`filter_legs`: read and book both above .5 and within .04 of each
other). A recommended leg has the model well away from the book. On
production's morning board of 2026-10-05, 25 of the 155 even picks were
recommended and none of the 25 passed the gate; the 12 even picks that
did pass priced a best entry of +0.8 % after the haircut, against the
+5 % floor. Replayed on that board, v3's pool holds 99 candidates (25
two-pick, 38 three-pick, 28 four-pick, 8 five-pick) over the day's 8
recommended even picks in 5 games: every entry those legs allow. A first
cut that reused the shared beam (the 200 entries with the highest joint
read at each size, legs of any game date) put one leg in 53 % of its
candidates and would have re-entered a Sunday leg on every commit day of
the week; hence the even deal and the game-day rule.

**Scars.** Measured by running the commit path on two boards production
saved on 2026-10-05 (99 and 735 candidates), into a scratch store. (1)
The draw still ranks as High-EV does, so it leans inside the pool: the
stronger half of the legs held 55 % and 59 % of the leg slots, and on
the larger board the four-pick Flex took 45 % of the 104 records against
27 % of the candidates, the six-pick one record against 15 %. In the five
weeks before the bettor started the strongest reads hit no better than
the rest (honest-receipts §7). (2) A slate needs recommended even
picks in two games to give an entry and in six to give a six-pick, and a
game that starts before the morning run (14:05 UTC) is missed. (3) The
pool is scored at commit time, while Receipts grades the stored snapshot.
For games before 2026-10-09 that was an earlier one for half of a
game-day board, so the two recommended sets differ there (honest-receipts
decision 15). (4) The store scar above cost more on a small pool: from
the 99 candidates the store kept 58 records where forty independent
copies hold 113 (Policy v4), and ten copies held none.

**Cross-game leg keys.** A cross-game leg's `stat`, and the shared
path's trust lookup, use the league's own market key
(`helpers.cell_market`). An NHL Assists leg carries `assists`, the
gamelog's column; v1 and v2 wrote `AST`, which the gamelog lacks and
settlement would have read as a push. NHL Points moves the same way
(`PTS` to `points`), and NBA and WNBA Underdog fantasy points move to
the model cell's key, a column that holds the same number. No stored
record holds an NHL leg.

**The three shared bettors are unchanged but for that key, and
silent**; their last entries are dated 2026-09-20. On the 2026-10-05
board 598 of the 1,267 Underdog rows passed the leg gate, at a mean pick
multiplier of 0.71 and 2 % even picks: discounted favorites. The trust
figure (`resolve_market_shrinkage`) was 0 for 81 % of them, so a mean read of
.681 became .505, and the best two-pick the beam kept priced at −24.9 %
(−17.5 % at the served read; Sleeper −19.3 % and −12.5 %). Across the 70
served cells the figure is 0 in 34, at most .05 in 27 more and above .3
in four (NFL receptions .475, NFL rushing yards .455, NHL goals .361,
NHL skater fantasy points .331). Training skill is above 0 in 40 of the
70, and the live rung sets 24 of those to 0. That rung is
`clip(2 × (share of closed legs that beat the close − .5))`; a line that
did not move counts as not beaten (20 % of 498,882 closed rows, against
39.5 % moved for the bet side and 40.1 % against), and on rows closed
before 2026-10-09 the close it reads was stamped before the game
(honest-receipts decision 15).

### Policy v4

Policy v3 with the store's forty copies made independent and the bankroll
chain repaired; whatever v1 to v3 state and this section does not replace
still holds. The commit path stamps every new record `policy_v4`.

**Forty copies.** Within a slate date an entry is its candidate `id`
plus the copy holding it (`_ledger_store.entry_key`: `id`, `persona`,
`replicate_id`). The store refuses a record only when that copy already
holds that candidate that day, on disk or earlier in the same batch. A
candidate's `id` is the same whoever draws it, so two copies that draw
one candidate each hold an entry of their own. This closes the store scar
of v1 to v3.

**Retry.** A commit run leaves alone a replicate that already holds a
record from the slot (`_ledger_store.committed_replicates`). Drawn again,
it would count its first draw against the daily budget and add other
entries. On the same board a re-run adds nothing; after a crash it
completes the replicates that had not written.

**Settlement match.** A v4 record is matched to its settled row on the
same key. Records of v1 to v3 keep the match on `id` alone
(`_ledger_settlement._ID_KEYED_POLICIES`): production's `policy_v1` files
of August 2026 carry empty leg labels, so every entry of one size shares
an `id`, and 80 committed v1 records have no settled row because that id
held them back. Matched by copy, 42 of them would settle now, two months
late. On copies of production's tables the new code settles exactly the
rows the old code settles, and the 301 settled rows and 165 bankroll rows
already written are untouched.

**Bankroll chain.** A trajectory continues from the last row written for
it. The lookup used to take the first row at the trajectory's latest
date, which loses a pass whenever one slate date settles in two (the
entries of 2026-10-05 settled 42 one night and 61 the next, behind the
Monday-night NFL game) or a late pass of an older date is written after a
newer date's row. Rows written before the change keep their numbers:
production holds 7 broken links, and 5 of its 74 trajectories end away
from the seed plus their settled P&L (v1 safe, copy 0: $4,482.97 against
$4,382.97). A late pass keeps its slate date, so the table is not in date
order and a trajectory is read in row order.

**Payout table.** The 4-pick Flex pays 1.4× with one miss, as the owner
read it in the app on 2026-10-08; the file held 1.8×, a September
capture. The 59 v3 four-pick Flex rows with one miss through 2026-10-07
settled at 1.8, $590 above the true payout: the 456 v3 entries settled
through that date returned $15,425 on $11,400 staked at the table then
on file and $14,835 at the corrected tier, over three nights of shared
legs, which is no evidence either way. A v3 entry of 2026-10-08 settles
at 1.4.

**Replay.** The commit path into a scratch store, on the two boards
production saved on 2026-10-05. Afternoon board: 117 records against v3's
104; all forty copies hold one and 12 hold the full five; 100 distinct
candidates, 15 of them held by two or three copies, none twice by one
copy; a second run adds none. Morning then afternoon in one store:
113 + 58 = 171, with 25 copies at five and none above.

**Scars.** (1) A candidate's `id` carries no platform, so an Underdog
and a Sleeper entry with identical leg labels share one and a copy keeps
only the first. (2) An afternoon draw that lands on an entry the copy
already holds is refused, not redrawn. (3) A re-run still scrapes before
it skips. (4) `nightly` writes the settled rows and then the bankroll
rows; a crash between the two leaves P&L in the settled table that never
reaches a trajectory. (5) At the corrected tier a four-pick entry reads
higher as a 12× Power than as Flex once its legs read above .5385 a pick,
which every four-pick entry of the replay does (modeled EV +0.61 as
Flex, +0.83 as Power), while four to six picks are built as Flex
(`payouts.POWER_MAX_SIZE` = 3). The two kinds break even within .0003 of
each other; left as built (honest-receipts §8). (6) The shared bettors'
same-game pool comes from the dashboard's parlay search, whose trust
lookup now uses the league's own market key (honest-receipts decision
23), so their pool gains NBA Underdog fantasy-points legs when the NBA
opens.

### Policy v5

Policy v4 with every pool read off the fitted number; whatever v1 to v4
state and this section does not replace still holds. The commit path stamps
every new record `policy_v5`, and a v5 copy starts its own trajectory from
the $5,000 seed (Policy v2, Versions stay apart). What changed from v4, and
why: the fitted number replaces the served read, as the owner decided
([`profit-engine.md`](profit-engine.md) §4, decision 3), and on it no leg of
the live board is worth its stake (fitted EV 0.76 to 0.97), so v4's 5 %
floor and Kelly stakes would record nothing; v5 ranks instead and stakes
flat.

**Legs.** Every pool prices a leg at its fitted chance, `Fit Prob`: the
chance its side wins, fitted on settled posted picks
([`profit-engine.md`](profit-engine.md) §5.1). The served read and the
trust figure price nothing. A side posted alone has no fitted chance and is
never a leg. A cross-game record's `model_probs` keeps its name, since
records are append-only, and holds the fitted chances its legs were priced
at; a same-game record leaves it empty, as before, and each of its
`canonical_legs` carries the leg's `fit_prob`.

**Pools.** No pool drops an entry for its value: the personas' ranks choose
among what it holds, and its size is bounded by the search's 100 entries a
platform and the beam's or the deal's 200 a size.

- *Shared universe* (Safe, High-EV, Kelly-growth), per platform: the
  same-game search's entries over every scored offer, each valued at its
  fitted `EV` (`construct_entries`, as `bet pickem` builds its own), plus
  the beam's cross-game combinations of that platform's picks (`Pick`, the
  board's picks by fitted EV, [`profit-engine.md`](profit-engine.md) §5.3)
  for games on the slate date.
- *Even-picks* keeps the Policy v3 pool, the paper record of the old rule:
  entries dealt evenly over Underdog's even picks that
  `realized.recommended` recommends on the slate date.
- *EV-picks* (`ev_picks`), the paper record of the board's picks inside
  entries: entries dealt evenly, a game per leg, over each platform's picks
  for games on the slate date, a platform's picks in entries of their own.
  It draws last on each replicate's shared stream, so the other four
  personas draw exactly what they would without it.

**Ranks.** Safe ranks by `joint_prob`, every other persona by `ev`, the
entry's fitted value less 1, as `bet pickem` ranks its entries. EV per
dollar staked times `joint_prob`, v1's key, ranks a likely entry below a
long shot worth less once every entry is worth less than its stake. An
entry's `joint_prob` is its fitted value over what it pays when every pick
hits.

**Stakes.** Safe, High-EV, Even-picks and EV-picks stake a flat $25 an
entry (`_ledger_selection.FLAT_STAKE`: the copy's $5,000 times the 0.5 %
cap v4's Kelly stakes were clipped at). Kelly-growth keeps its joint Kelly
portfolio, now over the drawn entries' fitted chances: it commits nothing
until a drawn entry's fitted value clears 1, and that silence is its
reading. A run in which it commits nothing, or a pool is empty, is no
error. A same-game entry is staked flat too, though `bet pickem` gives it
no stake (`recommended_stake` 0: no entry is staked until the entries'
money record supports one, [`profit-engine.md`](profit-engine.md) §5.3)
and `construct_entries` takes no bankroll.

**Scar.** The draw weights a pool's lowest-ranked entry at 0, so it never
draws, and a pool of one entry draws nothing.

### Policy v6

Each published board freezes the offered player prices, fitted probabilities, opposing
multipliers, pair correlations, modifiers, kickoff, timestamps and code revision.
New captures retain the run's weighted player and game distributions in
`sim_legs.parquet` and `sim_games.parquet`, plus the fitted team and game lines in
`game_forecasts.parquet`. These are marginal distributions from one simulation.
They cannot recover joint paths. For player curves use all posted rungs of the
player and stat with their matching simulation row. Older captures without these
files support replay at their recorded prices only. A board
belongs to its Central publication date. Only that day's fixtures with known kickoffs
at least five minutes away qualify. A successful paper pass marks the snapshot even if
it found no bets. Receipts separates replay of captured boards, partial history and
actually committed v6 paper entries. It never displays the selected slips.

Receipts counts a captured date when either app posted a same-day pregame player
offer, including days without fitted probabilities or retained history. A missing
grade leaves the stake pending. The audit reports paper passes against those
eligible publications. A date enters the forward sample only with a pass on an
eligible publication. A pass on a future-only or game-only Board cannot stand
in for one. Partial history still requires at least one fitted record.

- All strategies use one unit per entry and stop at three per day. Within a path, a
  league, player and normalized stat cannot recur at a new line, side or app. Other
  stats are available on later entries. Each slip still has to satisfy app rules.
- Each leg must clear its contextual break-even price and the full entry must clear
  one unit of expected return. Power covers two through four, Flex five and six.
  Sleeper four-pick Max requires an app quote, so the paper search skips it. Only
  player picks enter the pool. Same-game pairs require recorded correlations and
  allowed, positive modifiers. The paper ledger locks each tier and records estimates.
- Per platform and size the search keeps the best line for each of the first 16
  distinct player stats by contribution and evaluates up to 80 correlated combinations.
  Strongest maximizes total expected profit in that pool with the remaining budget at
  each refresh. No strategy sees later boards. Each of the other three runs 40 copies,
  drawing an available app and size uniformly, then choosing uniformly, by all-hit
  probability or by expected profit. The draw seed includes the board timestamp.
- Compare graded stakes, averaging copies within a day before bootstrapping whole
  dates. A pending entry still consumes a slot. Days without a bet count toward
  coverage. Missing outcomes and unpriceable reductions stay ungraded.

#### Daily user benchmark

In the entry audit, each of the three sampled approaches contributes 40 equally
weighted paths per active date. Average net settled units over those 120 paths
first, then average the dates, including zero-entry days. Count paths reaching
two or three entries before averaging. The graded counts show how often the
same paths reached each threshold with resolved payouts alone. Pending slots
stay locked in both measures. Resample whole dates for 95% intervals on
selection rates, settled net, net minus forecast and the stress test. Compare
net and forecast on the same graded entries. A difference interval spanning
zero gives no clear direction for recalibration. The stress test subtracts one
unit per unresolved stake on its original date. Report pending and estimated
counts separately. The strongest strategy is a separate comparator. A partial
history, a material capture gap, an unresolved stake or an unverified payout
leaves the result provisional.

The targets are at least +0.06 net units per active date, two or more qualifying
entries on 80% of user-days and three on 60%. Fix the eligible sports and apps
before measuring activity. Every date with an actionable board counts, even
if all displayed EVs fall short. Freeze each candidate before its untouched
validation period, compare it with the incumbent on the same dates and require
separate forward evidence before claiming profitability. The model gates in
[the model lane](profit-engine.md#7-the-model-lane) still apply.

#### Repeated Board prices

Run `poetry run python -m sportstradamus.scripts.entry_recheck HISTORY --since START --until END`
on captured Boards. Dates are inclusive. Use `--boards-dir` for a local copy of
`entry_boards`. This read-only diagnostic covers NBA, NFL and NHL players on both
apps. It keeps every supported date seen in history or on a pregame Board. Review
the daily counts for missing captures and zero rechecks. Dates missing from both
sources cannot be counted. Partial history alone cannot reconstruct a recheck.

Start with the first eligible Board in each Central window beginning at 9 a.m.,
1 p.m. and 5 p.m., or use `--every` for all publications. Check the next Board
that day. Its scoring must have started after the previous publication. Both
observations must leave five minutes until kickoff at the later publication.
Require the same displayed side, line and both prices. Freeze the earlier
forecasts. Either reject changed entries after selection or remove changed
offers before selecting. Only surviving entries use a slot and lock their stats.
Restrict both arms to cross-game entries without estimated payouts. A repeated
price establishes neither app acceptance nor a forward result.

#### Forward paper recheck

The same publication and retry stages run a second paper policy, `recheck_v1`.
It uses the check-first rule above on every refresh. The ordinary v6 paper
policy and Receipts keep their existing population. Both policies share the
append-only entries and nightly settlement jobs. Each has its own entry IDs,
daily limits, player-stat locks and bankroll. A recheck entry records the
earlier forecast Board, the later confirmation Board, both decision and
publication times, the locked payout tiers and the code revision. Selection
uses the earlier Board timestamp for the same random draws as the replay.
The five-minute rule applies to both fixtures' start-time observations
at the actual time of the check.

Nightly settlement matches Board team codes to league game logs. An absent
player in a completed game voids the leg. If the stat column is missing or
a participant's value is blank, the entry stays pending with its slots
locked. Nightly retries it without regrading previously settled entries.

Each processed publication's `committed` file records the policy, UTC check
time, recheck count and revision, even on the first Board or a zero-entry pass.
An older empty marker only establishes a v6 pass. A missing marker or a count
mismatch leaves the publication unverified.

Run the read-only forward audit on a matching Board and ledger snapshot.

```bash
poetry run python -m sportstradamus.scripts.entry_recheck HISTORY --since START --until END --boards-dir BOARDS --ledger-dir data/ledger
```

The audit replays each decision from the earlier Board with its original
cutoff and previously committed locks. It checks both prices, player-stat
identity, policy, probabilities, payout, budget and commitment time. It
reports any missing or invalid decision and never fills one from replay.
Recorded locks still consume slots. Only matching settled paper entries
supply returns. The history file identifies supported dates and cannot supply
a missing forward settlement. A date with history but no capture stays in
the denominator. Counts in the audit table include all paths and the
optimizer. The daily user statistics exclude the optimizer.

Treat a period with any incomplete day or multiple code revisions as
provisional. Reconciliation alone establishes neither a frozen model nor a
profitable strategy. Check the model artifacts, data coverage and separate
validation requirements in the [daily benchmark](#daily-user-benchmark).

#### Daily top five on captured Boards

The entry audit reports two rankings over eligible captured dates. Both require
a positive gap to the fair app price and positive reference EV. Players use
the two-pick Power hurdle. Game contracts require a quote still fresh at
publication and use the recorded cost, proceeds and tie rule. A later preview
in history cannot supply a missing price. Each league's player or game takes
at most one slot per date across apps. Game contracts stay out of player entries.

The chronological ranking locks the best available gaps at each publication
until the five slots fill. The retrospective ranking takes the five largest
gaps over the whole day. Both keep unresolved slots. The per-slot forecast
and return use identical graded selections. Daily forecasts and net returns divide
graded contributions by all eligible captured dates, including idle dates.
These contributions have no shared entry payout. Keep them separate from the
paper ledger and from the last-retained-price report.

#### Reproduce the partial-history audit

```bash
poetry run python -m sportstradamus.scripts.entry_audit src/sportstradamus/data/runtime/history.parquet --since 2026-11-30 --until 2026-12-15 --ledger-dir data/ledger --parlay-dir src/sportstradamus/data/runtime/parlay_hist
```

History retains last scores and misses earlier boards. The top five pool counts one
slot per player or quoted game. The extra two-pick row ranks positive EVs by
the positive difference between fitted probability and the app’s fair price.
It removes the player app margin per scoring run and uses the recorded fair
probability for a game contract. Other rows keep the original EV ordering.
The size rows measure individual contributions with
reference partners. The two-pick pair diagnostic counts all matching same-time,
same-app, distinct-game pairs among those five, including overlaps. The strategies
below it independently select without reuse from the wider board. Old boards lack
pair prices so only simultaneous cross-game entries qualify. Over those 16 dates
the 21 diagnostic pairs returned −18.7% against +6.7% expected. Strongest entered
33, graded 31 and returned +24.1% against +4.5% expected (95% interval −34.3%
to +80.4%). It reached two entries on 12 dates and three on nine. No Flex entries
qualified and only one strongest entry was on Sleeper. These data do not establish
positive returns or consistent daily availability.

Including the five earlier partial dates (use `--since 2026-11-25`) tests sensitivity to
the start date. Of 92 top-five legs in the two-pick context, 88 graded at +2.85%
expected and −3.87% observed reference return. Their 26 overlapping same-time pairs
returned −34.31% against +6.72% expected. Across all 21 available dates the broader
search gave the following flat-unit returns. Counts for the sampled strategies average
40 paths. Two strongest entries remained ungraded.

| Approach | Entries | Graded | Expected ROI | Graded ROI | 95% interval | Days with 2+ | Days with 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exploratory | 34.73 | 32.75 | +3.86% | +15.63% | −37.08% to +61.23% | 55.8% | 42.9% |
| Probability | 34.80 | 32.80 | +3.72% | +12.51% | −38.73% to +57.96% | 56.2% | 42.9% |
| EV | 34.85 | 32.85 | +4.14% | +16.99% | −37.75% to +65.72% | 56.4% | 42.9% |
| Strongest available | 36 | 34 | +4.55% | +13.13% | −48.16% to +66.26% | 61.9% | 42.9% |

The saved search also contained 15,875 same-game player pairs with two resolved legs.
Independence, current correlation and 1.5 times current correlation scored 0.216453,
0.216235 and 0.216201 on conditional Brier. The stronger setting's change had a 95%
interval from −0.000315 to +0.000218. This selected sample cannot verify live availability
or a return from changing the correlation. Keep the existing strength.

Policy v5 used incomplete Sleeper tiers. All 346 no-push, one-miss Sleeper Flex
records in that period settled at zero. The optional ledger audit estimates replacement
multipliers only where every leg has the same score time and matching two-sided prices
and fitted probabilities before commitment. None of those 346 matched. Preserve the
ledger and keep these estimates separate from v6 results.

## 11. Ledger (append-only, newest first, cap ~15)

- 2026-12-16 · v6 shares entry selection with Receipts and commits each refreshed board.
- 2026-12-10 · slots move into `confer` (morning: first run after the day's first board,
  14:05 weekdays / 11:05 weekends; afternoon: first at or after 17:00) · candidates read
  from the board's ledger pool, not rescored · policy unchanged · detail OPERATIONS.md
- 2026-11-26 · policy_v5 · legs at `Fit Prob`, no trust cut · shared
  cross-game = board's picks · no EV floor, rank decides · flat $25 but
  kelly_growth · rank by fitted `ev` (safe: `joint_prob`) · + `ev_picks` ·
  why: live fitted EV < 1, v4 floor + Kelly recorded nothing · detail §10
  Policy v5 · next: first production run
- 2026-10-08 · policy_v4 (`0c464fae`) · entry = id + copy, so each of the
  forty copies keeps what it drew · per-replicate retry guard ·
  settlement match by copy from v4, v1 to v3 on id · bankroll chains
  from the last row written · 4-pick Flex one-miss tier 1.4 (owner's app
  read; v3 rows through 10-07 settled at 1.8) · replay: 117 records
  against 104 · detail §10 Policy v4 · next: first production run, the
  morning slot of 2026-10-09
- 2026-10-05 · policy_v3 (`6adcfae8`) · Even-picks rebuilt on the
  recommendation rule at the served read: game-day legs, entries dealt
  evenly, a game per leg · v2's pool sat behind the shared leg gate,
  which no recommended leg passes (0 of 25 on the 2026-10-05 board), and
  v2 committed nothing · cross-game `stat` and trust lookup on the
  league's own key · shared bettors unchanged, silent since 2026-09-20
  (trust figure 0 in 34 of 70 served cells) · replay on that board: 99
  candidates · detail §10 Policy v3 · next: first production runs, then
  the four-week read
- 2026-10-05 · policy_v2 built (local, unpushed) · settle = table × pick
  multipliers × pair modifier, one rule shared with pricers; record
  +`pair_modifier`; cross-game priced per pick on raw multipliers; persona
  `even_picks` (dev data, 53 days with parlay history: own pool under 5
  candidates on 23, shared universe's even entries under 5 on 27);
  cross-game stake on the all-hit payout and the priced EV; bankroll per
  version; v1 keeps bare table · store scar found (replicate 0 holds 223
  of 341 live records) · detail §10 Policy v2 · next: owner review + push
- 2026-07-14 · cross-lane note (sleeper-parity stage 4, landed on
  `feature/sleeper-parity`, not yet merged `devel`) · Sleeper candidates now
  flow through this ledger: `build_candidate_universe`/`run_commit` draw both
  platforms from one shared pool/budget per persona — no bankroll-schema
  change needed (`_ledger_bankroll.py`'s `(persona, replicate_id)` grouping
  was already platform-agnostic), but the committed-record schema gained an
  additive `platform` field (pre-existing records on disk have none;
  `settle_entry` reads it via `.get("platform", "Underdog")`, never
  `record["platform"]`, since settlement never rewrites old append-only
  entries) · fixed two latent push-refund pricing bugs on the Sleeper path
  found while wiring this in (cross-game combo pricing, settlement's
  `realized_multiplier`) — detail in `sleeper-parity.md` §10 · covered by new
  `tests/golden/test_ledger_cross_platform.py` +
  `tests/integration/test_ledger_fake_mode.py` · next: unchanged — this
  lane's own stage 1+2 still await owner review + push, then stage 3
- 2026-07-12 · stage 2 settlement built (local, unpushed): additive
  prerequisite patch first — entries stored legs as rendered display
  strings, not this codebase's canonical structured-leg schema
  (`leg_schema.py`; `leg_label`'s own docstring: "never parsed back").
  Threaded `canonical_legs` (the `build_leg`-shaped dicts already sitting
  on the parlay search DataFrame, previously dropped) through
  `RecommendedEntry` → `LedgerCandidate` → the JSONL record, and fixed a
  latent bug where `_ledger_cross_game.py` left `stat` as the raw platform
  market name instead of the canonical key. Free to amend — zero live
  entries existed anywhere on disk. Settlement itself: 2 new modules
  (`_ledger_settlement.py` — dedup/resolve/CLV-join/payout,
  `_ledger_bankroll.py` — parquet persistence + compounding bankroll), a
  thin `nightly.py:reflect` hook (`_resolve_ledger`), `_gameday_rows_for`
  relocated `nightly.py` → `analysis.py` (removes a backwards
  `strategies/ → nightly` import). Resolves the day's distinct legs once
  and broadcasts outcomes across every citing entry, not per-entry, per
  §10; CLV joined via one `clv.fill_from_archive` call over the
  deduplicated set, with `Dist`/`CV`/`Gate`/`Step` bridged from
  `history.parquet` (the likely source of the "≥90%, not 100%" acceptance
  bar). `README.md` §Recommended Cron gained the `ledger-commit` lines
  stage 1 never added. refactoring-specialist + all 3 gates green (ruff,
  3549/3550 golden [same pre-existing dashboard-render flake noted in the
  stage-1 entry below], 24/24 integration) · next: owner review + push,
  then stage 3 (analytics + dashboard, circuit breaker)
- 2026-07-12 · stage 1 commit path built (local, unpushed): 4 new modules
  (`_ledger_store.py` JSONL append+idempotency, `_ledger_selection.py`
  `LedgerCandidate`+RNG+Jaccard-draw+personas, `_ledger_cross_game.py`
  independence-assumed cross-game builder pricing via
  `prediction.payouts.expected_payout_with_pushes` not a hand-rolled
  Poisson-binomial, `strategies/ledger.py` orchestrator) + 4 helpers in
  `underdog_pickem.py` promoted public for reuse; one live scrape shared
  across same-game+cross-game paths; `ledger-commit` CLI wired into
  `pyproject.toml`+`run_job.sh` (crontab lines proposed only, NOT
  activated — owner-gated per §8); refactoring-specialist + all 3 gates
  green (ruff, 3516/3517 golden [1 pre-existing unrelated dashboard-render
  flake], 24/24 integration) · next: owner review + push, then stage 2
  settlement (`nightly.py:reflect` extension)
- 2026-07-12 · stage 0 refinement · research-analyst (Opus) verdict on MC
  ensemble sizing folded into policy v1: 40 replicates/persona (120 total,
  not the originally floated 300) at the ensemble-mean convergence knee;
  replicate 0 canonical (drives breaker + hindsight tests), 1–39 variance
  envelope only; common random numbers across personas per replicate;
  mean + IQR/SE reporting, never 5/95 percentiles; tail-distribution
  question deferred to a retrospective `profit_sim.py`-style study on
  accumulated real data · brief:
  `docs/archive/researcher_sim_bettor_mc_ensemble.md` · next: stage 1
  commit path unchanged in shape, sized for 120 replicate-ledgers
- 2026-07-12 · stage 0 · policy v1 drafted + owner-approved via plan review
  (D6 resolved): 3 personas (safe / high-ev / kelly-growth) over a shared
  candidate universe, Jaccard-similarity-weighted MC selection replacing
  strict top-N, twice-daily (morning + afternoon) cadence sharing one daily
  budget, cross-game/cross-league via a new independence-assumed module (no
  correlation.py/parlay.py edits) · next: stage 1 commit path
  (`strategies/ledger.py`, `data/ledger/entries/{date}.jsonl` append,
  `run_job.sh` two-slot cron wiring — owner approves crontab lines)

- 2026-06-10 · created · brief drafted from roadmap-v3 migration · next: stage 0 policy spec v1 for D6
