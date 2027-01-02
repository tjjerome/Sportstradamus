# Parlay Audit

Audit of the correlated-parlay pricing path: `find_correlation`
(`prediction/correlation.py`) and `beam_search_parlays` (`prediction/parlay.py`).
Read-only analysis; remediation is dispositioned in §4, not landed here. This doc is
the canonical home for parlay-engine audit findings and their dispositions; lane
briefs point here rather than restating. Older findings that remediation has since
closed live in git history, not in this body.

---

## 1. `find_correlation`

### 1.1 Joint-probability formula

`find_correlation` builds two pairwise matrices and hands them to
`beam_search_parlays`; it computes no final joint probability itself.

**Pairwise EV matrix** (`_build_correlation_matrices`, `prediction/correlation.py`):

```
EV[i, j] = Φ₂(Φ⁻¹(p_i), Φ⁻¹(p_j); C[i,j]) * boosts[i] * M[i,j] * boosts[j]
```

`Φ₂` is the Gaussian copula's chance that both legs hit (`joint.pair_joint`: the
independent product plus the bivariate normal density integrated over the correlation), so
the grid is the two-leg case of the final price and a probability, bounded by the rarer
leg. `p` is each leg's lead chance: the EV stamp's `Fit Prob`, and the model's `Win Prob`
for a leg the fit did not price (such a leg is outside the pool, §2.3, so the model's
chance only scales the `Corr Mult` of its display partners). `Corr Mult` is that pair
chance over the independent product `p_i p_j`: how many times likelier the pair is than
two unlinked legs. The grid carries no payout factor: a Flex-only payout list pays 0 at
two picks, which would zero it. It only ranks candidates inside the beam; final pricing is
the copula over the whole leg set (§2.2).

**Final pricing** (`parlay_payout_prob`, `prediction/joint.py`) is a Gaussian copula:
`Φ_n(Φ⁻¹(p); Σ)` via `scipy.stats.multivariate_normal.cdf` — called with **default
tolerances**. At d = 5–6 with tight Σ the integrator is numerically noisy; a 1–2% CDF
error is a 3–6% EV error at flex payouts. Disposition: pass explicit `abseps`/`releps`
or route d ≥ 5 through the push-MC path — parked with the beam fix (parlay-dependence
stage 3).

**Correlation estimator verdict.** In every league the Σ entries are the pair model's: one
league-wide latent correlation per scope, role pair and market pair, fitted by the copula's
own likelihood on settled pairs at posted lines, each level held toward zero by its own
spread ([handoffs/pair-correlation.md](handoffs/pair-correlation.md) §4). On posted pairs it
beats both no correlation and the per-team tables it replaced, which sat behind no
correlation on game dates they had not seen ([handoffs/profit-engine.md](handoffs/profit-engine.md)
§5.3). Σ is assembled pair-by-pair with no global PSD projection — §2.2 covers the repair in
place.

**Cross-game legs are independent** (block-diagonal Σ; `correlation.py` processes one
game at a time). Verdict: **accepted** for player-only slips — same-day cross-game
player dependence is weak and R3 builds on within-game groups. It becomes wrong for
mixed player×game-line slips; that case is owned by the `dfs-products` lane
(game-line combo brief B3/B5, `docs/archive/researcher_gamelines_stage0.md`).

### 1.2 Same-player guard

The boost zero-out uses substring matching (`n1 in n2 or n2 in n1`) and the enforcing
dedup lives in the beam search (`leg_players` set), not in `C` — two legs on the same
player still get a nonzero correlation entry. Fragile on suffixed names ("Mike
Williams" vs "Mike Williams Jr."). Disposition: move to ID/exact-match guarding —
minor correctness, parked into parlay-dependence stage 3.

### 1.3 Banned-combos usage

`banned_combos.json` holds per-platform `[same-direction, opposite-direction]` pair
payout multipliers keyed by position-market pair, and `0.0` is a hard ban: every Sleeper
entry carries one, and Underdog's NFL, NHL and MLB sections carry a few. A banned pair
zeroes the parlay's product boost, so the `boost <= _MIN_PRODUCT_BOOST` gate in
`_parlay_admissible` (`prediction/parlay.py`) drops it from the beam search. prophecize
publishes the modifiers it priced with to `current_pair_modifiers.parquet`, so the
dashboard slip prices the same pairs and refuses to lock a banned one.

Cap rule: no Underdog value in the committed file exceeds 1.0. Underdog pays the table
entry × the picks' own multipliers × a per-game modifier `m ≤ 1`, and quotes opposite
sides and negatively associated pairs at exactly 1.0
([underdog_api.md §6.8](underdog_api.md#68-entry-slip-pricing)), so a value above 1.0 is
a bonus the app does not pay. `tests/test_parlay_modifiers.py` holds the committed file
to the cap and to one key a pair.

A direction nobody has quoted is `null`: neither 1.0, which is a quote, nor the `0.0` ban.
320 of Underdog's directions are null. 315 of them held a 2024 bonus above 1.0 that the cap
rule had turned into 1.0; the other five were typed 1.0 beside a tax. Pricing reads null as 1.0
(`helpers.config.UNKNOWN_DIRECTION_MODIFIER`), and the reconciler solves it from the first quote
that isolates it, a quote of 1.0 included. Pricing it at the typical quoted modifier of its
league, relation and direction was tried and predicts worse: the three such directions the app
was later read on (2026-09-10) all paid 1.0 and the typical modifier misses them by 0.123 on
average, and on the 35 pair types first typed on three later 2024 dates, capped the same way, it
misses by 0.134. No pair on record is taxed both ways (321 of 324 are taxed one way, 3 neither).

The runtime overlay of captured quotes holds only the directions it quoted, null in the other
slot, and is merged on top one direction at a time.

The map is hand-documented and drifts. Disposition: corrections come from real app
quotes through the Modifiers reconciler (dfs-products brief §3 and §4); the sub-1
values and bans still waiting on an owner quote are listed under I5a-3 in
[honest-receipts.md §6](handoffs/honest-receipts.md).

---

## 2. `beam_search_parlays`

### 2.1 Beam width and configurability

`_BEAM_WIDTH = 1000` is a named module constant (`prediction/parlay.py`) with no
CLI/kwarg surface; tuning requires a source edit. `max_bet_size` is implicit in the
payout-curve length.

The beam carries inadmissible sets like any other (one team only, boost product
outside the band): admissibility is checked on the finished size, not while a set
grows. A size therefore builds no entry when its beam holds no admissible set, which
happens when the highest-ranked legs pay far from 1.0: their sets run over
`_MAX_BOOST_UNDERDOG` or under `_MIN_PRODUCT_BOOST`. On synthetic 80-leg games every
game built its 2- and 3-leg entries. The six-leg size came up empty in 4 games of 30
with 70 % even picks, in 6 of 30 with one real NBA slate's multipliers (0.39 to 1.42)
on every leg, and in 29 of 30 once boosted legs filled that pool. Disposition: open —
not measured on a real slate. Reading the first admissible sets from every extension
of the previous beam, not only from the 1,000 carried forward, recovered 3, 2 and 2 of
those games.

### 2.2 Per-step scoring and PSD handling

Per-step ranking is the geometric mean of the pair grid (§1.1 defect), with no floor.
At each size the first `_EXACT_PRICED_PER_SIZE` admissible sets of the beam are priced
by the copula at the fitted chances, and the `_KEPT_PER_SIZE` worth most become rows;
each kept row is priced once more at the model's own chances for `Model EV`.

Non-PSD Σ submatrices are always repaired, never dropped: `psd_or_none`
(`prediction/joint.py`) projects any submatrix whose smallest eigenvalue is below
`_PSD_EIG_TOLERANCE` to the nearest PSD matrix with `_nearest_psd` (eigenvalue clip,
unit diagonal restored). Residual: eigenvalue clipping distorts tight high-ρ
submatrices and the distortion is unmeasured — disposition: report repair-distortion
stats as a read-only rider on the production calibration re-run (hygiene-closeout
stage 2).

Pushes and multi-tier (flex) payouts route through a 50K-draw Monte-Carlo classifier
(`expected_payout_with_pushes` in `prediction/payouts.py`, reached through
`parlay_payout_prob`) — 3-way lose/push/win cuts at `norm.ppf` boundaries. Sound.
The Ladders research brief generalizes exactly this classifier to 4-way ordinal rungs
and finds 50K IID draws borderline for rare-deep-tail payout EV, prescribing a Sobol'
pool with common random numbers (`docs/archive/researcher_ladders_stage0.md`); if that
lands for ladders, the same upgrade applies here.

### 2.3 Constraints enforced

Strictly-increasing leg index; same-player dedup (exact + substring); beam width;
both-teams rule; boost band; PSD repair. No value floor applies anywhere: the pool, the
beam and the kept rows are all chosen by rank, so a game whose every leg sits under
break-even still builds entries.

The pool is the game's legs the fit priced, highest `EV` first, one side of a line,
under the per-player, per-team and per-game caps (`select_bet_offers`,
`prediction/correlation.py`). A ranked pool always fills to its cap, and the search's
cost grows with it: at the caps a game costs about 2.3 s, 4.2 s at most (154 saved
game and app pairs, 2026-12-17 to 12-20).

The thresholds are named module-level constants: `_BEAM_WIDTH`, `_MIN_PRODUCT_BOOST`,
`_EXACT_PRICED_PER_SIZE` and `_KEPT_PER_SIZE` in `prediction/parlay.py`;
`_MAX_OFFERS_PER_PLAYER`, `_MAX_OFFERS_PER_TEAM`, `_MAX_OFFERS_PER_GAME`,
`_MAX_BOOST_UNDERDOG` and `_MAX_BOOST_OTHER` in `prediction/correlation.py`;
`_PSD_EIG_TOLERANCE` and `_PUSH_PROB_FLOOR` in `prediction/joint.py`;
`_PUSH_MC_SAMPLES` in `prediction/payouts.py`.

### 2.4 Payout source

Payout curves load from `data/config/underdog_payouts.json` via `payout_curve_for`
(`prediction/payouts.py`) with contest variants (power / flex; pooled default). Search
and display read the same curve.

The Underdog table holds the live terms the owner confirmed in the app in October 2026:
Power for 2–8 picks and the Flex tiers Underdog offers (numbers and capture:
[underdog_api.md §6.8](underdog_api.md#68-entry-slip-pricing)). The pooled variant
prices each size on the schedule an entry of even-money picks beats at the lower
per-pick hit rate, which is Power at 2–3 picks and Flex at 4–6, and a Flex tier with
`k` losses multiplies only the `n − k` largest pick multipliers. The table runs to
8 picks; the engine builds entries of at most 6 (`UNDERDOG_FLEX_CAP` in
`prediction/payouts.py`).

The tables are still **static config**: the app can change payouts mid-season and
nothing detects it, so the per-season re-verify stays hygiene-closeout stage 3's
recurring check. Sleeper's constants (`data/config/sleeper_payouts.json`) belong to
sleeper-parity. Pointers only — no new item here.

### 2.5 Output ranking and dedup

A game's rows are the search's kept set: at most `_KEPT_PER_SIZE` entries a size,
ranked by `EV`, the value of a unit staked at the fitted chances. `Model EV` beside it
is the same pricing at the model's own chances. `find_correlation` hands on every row
the search returns, the board run orders the slate's entries by `EV`, and there is no
family clustering. Overlap-aware selection remains a consumer concern.

At the Flex sizes, and for any set with a push leg, the value is a Monte-Carlo estimate
(§2.2) drawn from one fixed seed (`PRICING_SEED`), so a set prices the same on every
run; the other sets' `mvn.cdf` takes its quasi-random points from the same seed. One
Monte-Carlo estimate carries 1 to 1.5 % sampling noise; on a synthetic game the priced
sets of a size spread 4–12 % in value, and the noise changed up to one of the three
entries kept.

### 2.6 Parlay-path Kelly sizing

`Rec Bet` is 0.0 on every row: an entry gets no stake until the entries' money record
supports one
([profit-engine.md §5.3](handoffs/profit-engine.md)). Nothing sizes or filters a parlay
by Kelly; the units score that did is deleted (git history holds
`src/deprecated/parlay_search_orphans.py`). Pick'em entries are staked by
`strategies/kelly.py::fractional_kelly_stake` (called from
`underdog_pickem._row_to_entry`).

---

## 3. Empirical calibration

Open: `src/sportstradamus/scripts/audit_parlay_calibration.py` runs end-to-end on the
day-partitioned `data/runtime/parlay_hist/` (production writes it; the dev box carries
a copy); it recovers each parlay's payout from its stored `Boost`, which already
includes the payout base. The honest-receipts lane's R2 checked the engine against
898,592 resolved production parlays: the selected set realizes 0.08 of priced, and the
pricer is sound while the admitted legs read above their hit rates
([honest-receipts §7](handoffs/honest-receipts.md#7-records-not-tasks),
[`archive/researcher_parlay_engine.md`](archive/researcher_parlay_engine.md)). The script
has two customers: the standing re-run vehicle is **hygiene-closeout stage 2**
(owner-assisted, on the parlay history `scripts/sync_from_prod.sh` brings over), and its
populated artifacts double as the **incumbent baseline** parlay-dependence stage 4 must beat.
One rider on that re-run: report PSD-repair distortion stats (§2.2) alongside the
reliability deciles. Keep the script's `PAYOUT_FLOOR` / `PAYOUT_CEIL` in step with
`PAYOUT_CLIP_LO` / `PAYOUT_CLIP_HI` in `prediction/payouts.py`, or the inverse
`EV → joint_p` recovery silently drifts.

---

## 4. Dispositions

**Overall verdict.** The engine core is right: Σ comes from each league's pair model (§1.1); the
analytical-MVN / push-MC pricing split is correct; PSD
repair is on; payout curves are variant-aware config; every offer row is priced at its
own line (alt lines included — `model_prob` evaluates the CDF per-row, and the
`(Player, Market)` dedup is archive-write-only, not a scoring-path collapse). The real
exposure is operational, not mathematical: on production outcomes the selected parlays
realize **0.08 of their priced probability** (§3); and the credibility weighting
**shrinks toward zero** against the product's own edge (§1.1, already sentenced by R3). The copula-on-PIT rebuild (parlay-dependence
lane, gated on D3) remains the right structural upgrade — nothing in this audit
justifies unparking it early.

| Weakness | Verdict | Actionable now? | Recorded where |
|---|---|---|---|
| MVN cdf default tolerances at d=5–6 (§1.1) | real, cheap | parked behind D3 | here + parlay-dependence §6 stage-3 scope |
| Beam heuristic unbounded (§1.1) | fixed: the pair grid is the copula's pair chance | done | here |
| Beam can hold no admissible set at a size (§2.1) | seen at the larger sizes on synthetic games | open — measure on a real slate | here |
| Cross-game ρ=0 (§1.1) | accepted for player-only slips | mixed-slip case → dfs-products | here + dfs-products brief |
| PSD-repair distortion (§2.2) | drop-bias fixed; distortion unmeasured | YES — read-only rider on production re-run | hygiene-closeout stage 2 + here |
| Payout staleness (§2.4) | Underdog table at the owner-confirmed live terms (October 2026); still static config | recurring per-season re-verify | hygiene stage 3 + sleeper-parity stage 0 |
| Substring same-player guard (§1.2) | minor correctness | parked | here + parlay-dependence stage-3 scope |
| Shrink-to-zero credibility (§1.1) | superseded by R3 hierarchical Fisher-z EB | resolved-by-design pending D3 | R3 brief / model track §6.11 |
| Production calibration (§3) | R2 ran it (0.08 of priced); script = re-run vehicle + D3 stage-4 baseline | YES (owner-assisted) | hygiene-closeout stage 2 + here |
| banned_combos drift (§1.3) | hand-documented; Underdog values capped at 1.0; `0.0` bans enforced in beam search + live slip | ongoing — owner quotes via the Modifiers reconciler | here + dfs-products §3/§4 |
| ρ not line-stratified | tail-dependence question | no new item — R3 t-branch test gates it | R3 brief |
