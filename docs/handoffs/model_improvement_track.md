# Model Improvement Track

> Status: ACTIVE — live-alignment P1 + standing breadth harvest (Ship-75 feeds D3)
>
> **The single home of record for the model improvement track** — the lead lane of
> [`sportstradamus_roadmap_v3.md`](../sportstradamus_roadmap_v3.md). Every workstream, lever,
> per-league path, validation recipe, and session rule for making the market models profitable —
> live alignment, the standing breadth harvest, the MLB/NHL post-GO grind, family escalation,
> and ladder/tail calibration — lives here, through the D3/D5 decisions.
>
> Consolidated 2026-06-12 from four docs, now archived: `operation_ship_75.md`,
> `operation_ship_90.md`, `feature_improvement_plan.md`, `handoffs/model-track.md`
> (see [`../archive/`](../archive/); pre-consolidation text recoverable via
> `git show 4577d926:docs/operation_ship_75.md` (devel) and
> `git show a54d37bb:docs/operation_ship_75.md` (model-research, whose operating-loop
> refinements are folded in below)). Reworked 2026-07-07 to the profit-first workstream layout
> (owner reframing; of its four supporting briefs only the copula one was archived, as
> [`researcher_copula_stage0.md`](../archive/researcher_copula_stage0.md)). Research briefs are
> cited by name: a brief given with an `archive/` path is archived, and a bare `researcher_*` name
> was a `/tmp` working file that was never archived and no longer exists — the text citing it
> carries its verdict.
> Three companions stay canonical and are **not** restated
> here: [`../ship_gate.md`](../ship_gate.md) (gate thresholds — owner-only),
> [`../operation_ship_references.md`](../operation_ship_references.md) (research verdicts,
> citations, commit refs), and the roadmap (program index, other lanes, deferred
> register).

## 1. Mission & money logic

**Make the served models money: beat the DFS apps (Underdog, Sleeper) and books mispriced
against consensus, live, with calibrated full predictive distributions.** This is the lead lane:
calibrated distributions are the input every decision engine consumes, and Gate-4 PIT-KS
calibration *is* alt-line pricing accuracy — the alt-line/Ladders/Rivals surfaces where the
profit concentrates. The six offline ship gates (g1–g6 in
[`training/gate_rows.py`](../../src/sportstradamus/training/gate_rows.py)) certify
**deployable**; the live Gate-2 soak certifies **profitable**; the live evidence says the
deployable→profitable gap — selection, sizing, benchmark alignment — is now the binding
constraint (§3.3, §6.10). Breadth stays instrumented (targets below) because breadth is the
number of +EV opportunities per slate and the D3/D5 gate input — but it is an input, not the
goal. Work is ordered by payoff-to-effort per the §6 workstream table; individual levers are
expected to fail, and every workstream carries pre-written escalation branches.

**What model work is aimed at.** Lower error at posted lines has not moved the money, so above
the priced-population floor a change is judged by the information weight its rows carry beyond
the app's own price, and by its play's return. The profit-engine lane's brief holds that
scoreboard, the keep rule and the four steps that order the work (use the books raw, translate
a book's price to another line, price what no book quotes, model the app's price):
[`profit-engine.md`](profit-engine.md) §5.2 and §7. The six gates and Brier stay the test for
serving a price.

Breadth targets (D3/D5 inputs; MLB and NHL have none — see below):

| League | Ship-75 target | Ship-90 target |
|---|---|---|
| NBA | ≥ 16 / 21 | ≥ 19 / 21 |
| WNBA | ≥ 14 / 18 | ≥ 17 / 18 |
| NFL | ≥ 15 / 20 | ≥ 18 / 20 |

A cell counts toward the numerator once it is `shipped ∈ {"devel", "main"}` in
[`stat_meta.json`](../../src/sportstradamus/data/config/stat_meta.json) — the production server
tracks `devel`, so a Gate-1-clearing cell in its Gate-2 soak (the 30-day graduation window) is
already live and already counts. Mantra: *don't let perfect be the enemy of good.* The gate
certifies **deployable**; the Kelly sizer and the live soak certify **profitable**. MLB and NHL
ship cells (D1/D2 went GO on 2026-07-09) but have no breadth target: the activation packets never
locked one ([`mlb-nhl-activation.md`](../archive/mlb-nhl-activation.md)), so setting one is the
owner's call.

**Failure is not an option at the operation level.** Individual *levers* are allowed to fail —
when one doesn't move a cell, scrap that path and take the next. The plan is built so every
league has more independent levers than it has cells to flip, and the failure branches are
written down in advance (§6, §8).

### 1.1 The lens — beat the DFS apps; the sharp book is an asset, not an adversary

Read this before anything about a "gate." It is the lens for the whole operation and the
correction that had to be repeated most often during the gate audits.

**We are beating the DFS pick'em apps (Underdog, PrizePicks, Sleeper), not the sportsbooks.**
The apps price slates of over/under and alt-line picks that players combine into parlays. We win
by handing the parlay builder **more accurate, better-calibrated probabilities than the app's
implied prices** — across the standard line and the whole alt-line ladder.

**The sharp sportsbook consensus is an asset we blend into, never a wall to beat.** It is a
weighted, closing, de-vigged consensus — by construction it sits very close to the true
probability, so beating it *standalone* is genuinely hard and is **not the goal**. `fused_loc`
blends our model with that sharp line (the ensemble that actually prices our offers) precisely so
we inherit its sharpness and add whatever marginal signal the model carries.

**Calibration is the product.** The parlay builder needs well-shaped full predictive
distributions to price alt-lines and to assemble correlated legs without compounding mispricing.
That is why Gate 4 (PIT-KS calibration) is the real quality bar — and why fixing
under-dispersion is central to the plan (§6, §7).

**Gate 1 is a no-regression guardrail, not a "beat the book" demand.** It is a *non-inferiority*
test: it certifies that blending our model into the sharp line does not make the ensemble *worse*
than the line alone. A tie passes — that is the entire point. It follows that:

- A cell that fails Gate 1 is one where the current model is **regressing the blend** — adding
  noise, not signal (typically a small-sample, under-calibrated cell). The fix is a better model
  (calibration, real signal via features), or leaning harder on the book in the blend. It is
  **never** evidence that "the market is too efficient to win," and **never** a reason to loosen
  a gate.
- A sharp book can never be a wall. The worst case is a cell where the model adds nothing and we
  ride the book line (a tie) — and even then the calibration work (g4) still matters, because the
  parlay builder still needs a well-shaped distribution around that line.

## 2. Read first (in order)

| Fact | Canonical home |
|---|---|
| Gate thresholds g1–g6, Gate-2, S1–S3, tighten/loosen | [`../ship_gate.md`](../ship_gate.md) |
| Gate-2 live-soak thresholds (n, book-BSS, precision) — owner-only | [`graduation.py`](../../src/sportstradamus/training/graduation.py) |
| Release surface per cell | `stat_meta.json` `shipped` (git carries flip history) |
| Per-cell gate numbers | `data/training/model_stats.csv` (mirror of the parquet) |
| Sweep board (per-cell best corner + gate slacks) | `data/research/strategy_research_board.csv` |
| Live telemetry / recorded picks / graduation | `data/runtime/*.parquet` + `sportstradamus ship graduation` |
| Served-offer snapshots the dashboard reads | `data/runtime/{current_offers,history}.parquet` |
| Product-payout rules (Ladders, multipliers) | the decision lanes (`strategies/`, `books/`), **not** this track |
| Lever stack, stages, per-league routing, session rules | **this doc** |
| Research verdicts, citations, commit refs | [`../operation_ship_references.md`](../operation_ship_references.md) |
| Program index, other lanes, decision gates D1–D7, deferred register | [`../sportstradamus_roadmap_v3.md`](../sportstradamus_roadmap_v3.md) |
| Ship mechanics how-to, package map | [`../MODEL_LIFECYCLE.md`](../MODEL_LIFECYCLE.md) §1–§5; [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §Package Map |
| Session law (gates, hard rules, boundaries) | `AGENTS.md` |

## 3. Verify before you trust

Numbers drift on every ship and every `meditate`. Per-cell standings are **never** restated as
prose anywhere in this doc; derive them:

```bash
# Concurrency guard — a running sweep OWNS stat_meta.json; never meditate or edit it under one
# (bracket one letter of each pattern so pgrep's own command line doesn't self-match)
pgrep -af "[m]editate|ship [s]weep" || echo "no sweep/train running — safe to edit stat_meta"

# What production tracks
git fetch origin && git log --oneline origin/devel -5

# Shipped counts per league (withheld / devel / main)
python3 -c "import json,collections; m=json.load(open('src/sportstradamus/data/config/stat_meta.json')); [print(l, dict(collections.Counter(c['shipped'] for c in v.values()))) for l,v in m.items()]"

# Board rollup — cells with a passing corner per league (offline headroom)
python3 -c "
import pandas as pd
b = pd.read_csv('src/sportstradamus/data/research/strategy_research_board.csv')
best = b.sort_values('slack').groupby(['league','market']).tail(1)
print(best.assign(pass_=best.ships).groupby('league').agg(passing=('ships','sum'), cells=('market','nunique')))"

# Per-cell gate numbers (g1–g6, pit_ks slack, ship) — rewritten by every meditate
ls -la src/sportstradamus/data/training/model_stats.csv   # stale ⇒ re-run meditate before trusting

# Lifecycle per (league, market): not-shipped / in-test / graduated / demoted
sportstradamus ship graduation

# Recorded live picks (Bet populated) per league — the era-aware WS-1 spine (§6.10)
python3 -c "
import pandas as pd
h = pd.read_parquet('src/sportstradamus/data/runtime/history.parquet')
p = h[h['Bet'].notna() & h['Actual'].notna() & h['Line'].notna()]
print('recorded picks per league:', dict(p.groupby('League').size()))"

# Ladder / alt-line accrual (seeded 15.5M rows by the 2026-07 backfill; must keep growing)
python3 -c "
import duckdb
con = duckdb.connect('archive/archive.duckdb', read_only=True)
print('ladder rows:', con.execute('select count(*) from ladder').fetchone()[0])
print(con.execute('select league, count(*) from ladder group by league').fetchall())"

# Feature-importance hygiene (cells per league, stale rows, active features per cell)
python3 -c "
import pandas as pd, collections
fi = pd.read_csv('src/sportstradamus/data/training/feature_importances.csv', index_col=0)
print(dict(collections.Counter(c.split('_')[0] for c in fi.columns)))
print('stale Player Player rows:', sum(i.startswith('Player Player ') for i in fi.index))
nz = (fi > fi.max().max()*0.001).sum(); print('active features per cell (median):', int(nz.median()))"

# Training-cache column counts per league (one cell each)
python3 -c "
import pandas as pd
for f in ['NBA_PTS','NFL_attempts','MLB_hits','WNBA_PTS']:
    try: print(f, len(pd.read_parquet(f'src/sportstradamus/data/training_data/{f}.parquet').columns))
    except FileNotFoundError: print(f, 'no cache')"

# Archive odds coverage per league (movement-feature / regen feasibility)
python3 -c "
import duckdb
con = duckdb.connect('archive/archive.duckdb', read_only=True)
print(con.execute('select league, min(game_date), max(game_date), count(*) from odds group by league').fetchall())"
```

Column dictionary for `model_stats.csv` / `.parquet`: `docs/ship_gate.md`.

### Volatile product assumptions

This track prices stats, not app products — but three product-surface facts feed the money
lens (§1.1) and go stale silently, so verify them at the start of any WS-1/WS-4 session:

- **App coverage** — which apps/markets are actually served today (`current_offers` platform
  split); a market we model but nobody serves earns nothing.
- **Sleeper multipliers / Underdog boosts** — the payout curves live in the decision lanes
  (`books/`, `strategies/`); a multiplier change moves EV without any model change.
- **Ladder / alt-line accrual** — the `ladder` archive table must keep filling (the §3 probe).
  Seeded to 15.5M rungs across all five leagues by the 2026-07 historical backfill; live accrual
  adds only primary-market rungs (the `*_alternate` keys are backfill-only by design —
  `ALT_MARKET_KEYS` in `scripts/backfill_historical_odds.py`, deliberately not in `stat_map`), so
  a live-side alternate fetch is a future cost decision. The right tail those rows price is
  Gate-4's job (§6.11).

### 3.1 The gates are trustworthy (audits closed)

Every gate was independently audited; several were measuring artifacts and were fixed. A cell
that fails a gate today is failing on real model quality, not a scorer bug:

| Audit | Verdict | Status today |
|---|---|---|
| G4 IQR ratio (orig) | Sharpness-vs-calibration category error + decode/EV artifacts | **Retired** — replaced by PIT-KS; survives as report-only `g4_iqr_ratio` |
| G5 equal-mass ECE | Positively biased at finite N (false-fails up to 44% of calibrated NFL-N cells) | **Fixed** — Monte-Carlo null-bias offset; gate reads `g5_ece_debiased` |
| G2/G3 bias gates | ZINB/ZAGamma stored base-distribution μ vs zero-inclusive mean, overstating by `1/(1−π)` | **Fixed** — `zero_inflated_mean`; gates score the fused `Blended_EV` |
| G1 strict-superiority | Over-specified ("at least as good as the book") | **Reframed** — non-inferiority `ci_hi < 0.005`; strict superiority survives as reported `g1_has_edge` |
| G1 selection-gate proposal | Precision-on-value-picks gate = multiplicity trap (0/6 NFL cells survive Bonferroni) | **KEEP g1 as-is.** Standing rule: never gate on a model-conditioned statistic |
| G1 −0.0 rounding | Sign-bit preserved; genuinely-negative CI bound in (−5e-5, 0) false-failed | **Fixed** — `np.signbit` |

### 3.2 The book we grade against is real (archive repair, permanent infrastructure)

The archived per-book `ev` for the passing/count families was a legacy klepto-era seed (every
book = consensus median ⇒ `p_book ≡ 0.5`), not a real price. Real two-sided historical prices
were re-fetched (Odds API, `backfill_historical_odds.py`) and injected rebuild-equivalently
(`inject_backfilled_odds.py`); every g1 verdict now grades against an honest book. The repair
also confirmed how sharp the asset is: honest continuous NFL volume lines sit at the median
(`p_book ≈ 0.5`, `brier_book ≈ 0.25` by construction) — per §1.1 that makes them good blend
ingredients, not walls. NFL is the hard league because its small samples (≈300–1000 rows/cell)
make the *don't-regress-the-blend* bar harder to clear — not because any market is unwinnable.

The **same repair ran for MLB and NHL before they shipped** (§6.7, WS-2): their klepto-era seed
rows were purged and the missing history re-bought from the Odds API (2.39M credits, 2026-07-09/10
— [`mlb-nhl-activation.md`](../archive/mlb-nhl-activation.md) §10), so their g1 verdicts also
grade against an honest book.

**Two defects the I6d brief found (2026-10-27).** The honest book above holds for natively written
rows only. The WS1 shape-free migration (`377972ce`, 06-28) decoded every older row's stored `ev`
under the 06-28 family, cv and gate, and its round-trip check passes for any shape, so every 00:00
row and the 06-02 NFL backfill's 01:00 rows carry a wrong `under_prob` (the right value is still
recoverable from `ev`; NBA's current matrices hold no native row). Separately, the prop writer
priced a book's doubled same-side quote at exactly .5 (williamhill_us MLB home runs, betrivers NHL
goals). The repair is a training-time re-read, not an archive edit (§8.2 #0f). The MLB replication
sized the home-run case on the 2026 block
(`~/backups/sportstradamus/2026-10-21-live-gap-2/research/information_audit_reads/mlb_rep/VERDICT.md`):
35,366 of williamhill_us's 71,189 2026 home-run rows carry the placeholder (`under_prob` .500, `ev`
.698 at line 0.5; 40–58 % of its rows each month), its priced rows' `ev` runs 0.82–1.46 from July,
and the block's price slope flattens to 0.40 (2025: 1.19), so about half of the 2026 home-run props
read .26–.46 where the over rate is .14–.16; serving-side consequences are unread. The owner's rule
(2026-11-11): the training read drops williamhill_us's exact-.500 home-run rows at line 0.5 observed
before the writer fix (`036db647`, 2026-10-27) and keeps its priced rows, since a true .500 at 0.5
cannot happen for a home run; a model-build lane task, due before the 2027 MLB retrain. betrivers'
NHL goals rows carry the same bug and need their own read.

### 3.3 Diagnosis — two-sided: offline shape and live alignment

Diagnose from both ends now. The offline board says where predictive **shape** is still wrong;
the era-aware live read says whether the shape that ships actually **makes money** — and the two
no longer agree.

**Offline (board).** The dominant offline symptom is still Gate-4 under-calibration, and the
residual no-pass cohort has a known structure: the ZINB count cells over-cover at the NegBin
variance≥mean floor and the shape-bound SkewNormal cells rail their skew head — the §6.6 family
escalation, research-done (§3.4) and unbuilt. Regenerate the cohort from the §3 board rollup;
never cite fixed counts as current. The 2026-06-03 full-board re-score that launched the
calibration ladder (every test CSV through `compute_gates`, the production path) is preserved as
the **founding snapshot** — evidence of the shape of the problem, not a live census:

| Primary failure (2026-06-03 snapshot) | Count | Routed to |
|---|---|---|
| Gate 4 only (g1/g2/g3/g5 all pass) | 24 | calibration (§6.1) / normalization (§6.2) |
| Gate 4 + marginal Gate 1 (`ci_hi` 0.007–0.018) | 6 (all NFL) | calibration → features (§6.3) / blend (§6.5) |
| Gate 4 + Gate 2/3 (bias) | 3 | mean rung then scale rung (§6.1) |
| Multi-gate (g1+g3+g4) | 2 (NFL passing-first-downs, qb-yards) | hardest; features + per-position (§6.6) |
| Gate 1 only / Gate 1+5 (edge) | 2 (WNBA STL; NBA PF) | features (§6.3) |
| Pass now, un-promoted | 3 (WNBA BLK, FG3M, TOV) | promoted since — free-passer sweep is §6.0 |

**Live (era-aware) — the benchmarks disagree (WS-1, §6.10).** Reading recent windows rather than
the 5-month aggregate (which mixes model generations) surfaces a conflict the offline gates can't
see: recent recorded picks (~last 30 days, WNBA, n≈492 resolved) hit **~64% against the app
lines**, and even the cells the live soak **demoted** (PTS/REB) hit ~67%, with pick calibration
monotone and slightly **under**-confident — yet the live Gate-2 soak, which keys on **sharp-book
BSS** rather than app-line profit, demoted five WNBA cells at scale. Older mixed-era aggregates
show the opposite tail: weak-edge adverse selection (bottom deciles ~37% vs ~50% predicted). So
three benchmarks — app-line hit rate (the money), book-BSS (the graduation criterion), and CLV —
point different ways, and reconciling them is WS-1's job. Two hard constraints on that work:
Gate-2's thresholds are **owner-only** (findings become a decision packet, never a session edit),
and live rows carry a `Model Version` stamp only since 2026-07-09 (`3672285d`), so older rows'
eras are approximated by the per-cell calibration fingerprint (§6.10 step 1).

The two modeling **heads still fail in opposite offline directions** (Czado-Gneiting-Held 2009) —
there is no single "widen everything" fix:

- **Continuous (SkewNormal)** — *under-dispersed* (PIT U-shaped, central-50 below nominal:
  shipped cells sat at ≈0.44–0.46, withheld ones as low as 0.23–0.38 in the snapshot). Needs
  widening.
- **Count (ZINB / NegBin / ZAGamma)** — *over-covers* (PIT inverted-U, central-50 above
  nominal). Needs narrowing — and the negative-binomial conditional variance is bounded below by
  its mean, so a near-equidispersed-or-tighter truth is *forced* too wide: the deepest count
  cells need a both-directions family (§6.6), a structural ceiling post-hoc cannot clear.

**Root cause and what remains.** The original sin — SkewNormal received no dispersion
calibration at all (two hardcoded exclusions) — **is fixed**: the pipeline now fits a joint
`(c, skew_cal)` scale/skew against PIT-KS for SkewNormal and applies it on the served path
(§6.1 Rung B). What remains is the *residual* under-dispersion a scalar can't reach: every
SkewNormal cell starts on the raw GBDT scale — leaf-averaged, dynamic-range-compressed
(refs [3][4][30]) — and on moderate/severe cells the miss is *shape* or *location*, not pure
scale. The count families get `dispersion_cal` too, but the original objective was CRPS, not
PIT-KS (re-targeted in §6.1).

**Which axis fixes a given cell is not assumed — the honest search adjudicates (§6).** The
headroom is real: on Gate-4-only cells the g1 margins are comfortable (snapshot: NBA AST `ci_hi`
−0.028, WNBA DREB −0.064) — the blend already ties-or-beats the book on a proper score; only
the predictive shape that prices alt-lines is too tight. The mirror-image risk: over-widening
pushes probabilities toward 0.5 and can *reduce* Brier skill (g1) and shift ECE (g5) — so every
width fix is fit to a calibration target and guard-railed on g1/g5 (§6.1 go/no-go).

### 3.4 Lever verdicts — what is dead, what is alive

| Lever | Verdict | Evidence |
|---|---|---|
| Strategy sweep + confirm engine (`model_strategy/sweep.py` + `model_strategy/confirm.py`) | **Alive, registry-driven, identity-bound** — `sportstradamus ship sweep --confirm` ranks exact signed base corners by min-gate slack (a priced cell by its shrunk priced contrast, rule PR-1 in `docs/ship_gate.md`) under a budgeted conditional-TPE study, scored holdout-blind; confirm runs each cell's nominees (top-K + seeds + incumbent) blind at full HPO on the board's cross-fit half, refits only the cell's pick canonically with its ranked booster (`meditate --params-from`), exact-checks model/CSV/model_stats and reads the test half once; a failure restores the prior cell and ends its walk. Deterministic ranks the board, blind full HPO ranks the nominees, the test half decides once (§6); generic selector and serving validation landed. Final gate audit is recorded in §6 | §6 + R4 brief |
| Forceable distribution family (`dist` via `stat_meta.json`) | **Alive** — `_resolve_dist` reads the cell's `dist` as authoritative input (SkewNormal / ZINB / NegBin); makes family a one-line sweep axis, no code edit per cell. The data-driven mean≥2 / zero-rate rule is now only the fallback | `[[dist_selection_forceable_via_stat_meta]]` |
| Centered-target normalization (`centered_additive_mean10`) | **Alive & shipping** — out-calibrates `ratio_meanyr` on Gate 4 for several cells the scalar width fix can't reach (run the §3 shipped-counts block; several cells carry it in `stat_meta.json` today). The old P1 "dead" call judged it as a *mean-compression* fix under the pre-PIT-KS gate — superseded | refs §3 + sweep board |
| Calibrated HP-selection search-gate (Lever-1, `--hpo-selection calibrated`) | **Alive, rebuilt as v3** — raw CV loss objective + OOF PIT-KS as a TPE feasibility constraint, 1-SE final pick (§6.1 Lever 1); ship-deciding knobs persist per-cell so cron re-fits reproduce them | `[[calibration_hp_selection_lever]]` |
| `init_score` warm-start baseline | **Dead** — byte-identical to plain NegBin | refs §3 |
| ZTNB-hurdle likelihood | **Refuted** — incompatible with the derived-π decode; would regress the shipped hurdle markets | refs §6 |
| T5 multiplicative factorization (volume × efficiency) | **Killed** — Goodman variance-of-products gives +27% predictive-variance inflation on the priced cell | refs §9 |
| Family build — count wall + shape-bound | **Both families BUILT + wired end-to-end** (§6.6): Double Poisson (`DPO`) in the count sweep (`ZINB ∪ NegBin ∪ DPO`, 16 corners/cell) and centered-SN behind the `sn_param` axis (SkewNormal 24 corners/cell); full-cohort screen routes 15 DP-mandatory / 8 hurdle / 18 plain-NB of 41 count cells. The pilots have reported and both families ship; derive which cells from `stat_meta.json` (`dist: DPO`; `sn_param: centered` on a SkewNormal cell). SHASH stays unbuilt (§6.6 build order, step 3) | R1/R2 briefs; §6.6 |
| HurdleZINB (per-cell `zinb_mode`) | **Alive & shipped** — the hurdle engages only where a cell pins `zinb_mode: hurdle` on `dist: ZINB` (`use_hurdle` in `pipeline.train_market`); the field is inert on a NegBin or DPO cell. Derive the cell list from `stat_meta.json` | refs §4 |
| Post-hoc mean correction (`roe_mean` / `isotonic_mean`) | **Alive & shipped** — `MEAN_STAGE` in [`posthoc.py`](../../src/sportstradamus/training/posthoc.py); use skeptically (§6.1 Rung A). **Killed for the NFL star lean as built**: it is fit on outcome-trimmed validation rows, so it deepens that lean (+0.037 → +0.069 in simulation); re-test only after lever T | refs §8; [nfl-ship15-recovery.md §11](nfl-ship15-recovery.md) |
| Outcome-blind matrix trim (lever T: the `Result` quantile band and `_balance_over_under` removed from `training/data.py:trim_matrix`) | **Landed 2026-10-18: NFL, NBA and NHL rebuilt and retrained once each on the outcome-blind trim and sent the same day; WNBA and MLB carry it at their 2027 preseason rebuilds** — the band had deleted unquoted star games above the 95th percentile (truncation bias). Paired top-tier served gap on shared test rows: NFL +0.034 → +0.004, NBA +0.017 → −0.016, NHL −0.041 → −0.033; book-less cells' top-tier means moved 8–33 %, quoted cells ±2 %; eight cells pulled on fresh gates. Verdicts, pulls and the pre-registered acceptance in the NFL brief | [nfl-ship15-recovery.md §11](nfl-ship15-recovery.md); brief `~/backups/sportstradamus/2026-10-16-under-lean/part2/researcher_star_lean.md` |
| Post-hoc probability recalibration | **The level-and-slope maps are removed** (`prob_recal_platt`, `prob_recal_book_citl`, 2027-01-02, §6.1 Rung A′). `prob_recal_isotonic` stays: nine cells carry it, five of them served. It is fitted on the same rows and its worth on posted lines is unmeasured | `profit-engine.md` §7 |
| Post-hoc scale/dispersion (joint `(c, skew_cal)` vs PIT-KS) | **Shipped** — route 1a-hybrid; Levi closed-form σ-scaling is a dead end (diverges 5–7000× on skewed cells) | §6.1 Rung B |
| Player-level features (expanding-mean, EB-shrunk, opp-defense) | **Alive, unbuilt — narrowed** (§6.3 M-1). Pilots WNBA STL + NBA PF; NFL volume cells are **not** feature-starved (485 candidate cols) — their negative BSS is target-shape, not features, so NFL runs 1–2 falsification pilots only, routing the rest to §6.6/§6.1 | `[[nfl_volume_cells_feature_mature]]` |
| Per-position model split (NFL, T11) | **Alive, on the table** — a live lever now, not held for Ship-90 | refs §9 |
| TabPFN / tabular foundation model | **Deferred backlog** — potential prior-data-fit alternative to per-cell GBDT; not run in X1 (2026-10-30: no CatBoost signal to justify it, the learner-class row below), not scheduled; parked until the family and live-alignment lanes resolve | roadmap deferred register |
| Shaped-book leg in the served blend (WS2) | **Split verdict** — GO as a **book-only fallback** leg (shipped, WS1/WS3/WS4 kept), NO-GO **inside the served blend** (co-fit drives the shape weight to the floor; worsens g4). Never re-add to the blend without new evidence | `[[ws2_settling_split_verdict]]`, `[[book_skew_shape_borrow_refuted]]` |
| Whole-CDF isotonic-PIT recal on count cells (Rung-C-on-count) | **Dead** — the monotone CDF map degrades low-mean count cells; Rung C ships on continuous cells only (PA), count residual routes to §6.6 | `[[rung_c_whole_cdf_recal]]` |
| Context-conditioned book `cv` scale law | **Refuted** — 0% OOS book-PIT-KS gain (45/45; slope fits to 0). Book CDF is mis-shaped but decoupled from the served gate at `w≈0.90` ⇒ standalone book rebuild NO-GO | `[[book_distribution_audit_nogo]]`; refs |
| Pooling-half blend rebuild (BLP + decoupled location/shape) | **Refuted (this cohort)** — decoupled (A) ill-posed, BLP (B) a wash (OOS ΔKS≈0); at `w≈0.90` nothing for the wrapper to repair; over-wide cells are family/shape-bound → §6.6. Re-probe per cohort; design in §6.5 | `[[pooling_half_blp_nogo]]`; refs |
| Selection-aware trust layer (R1, `prediction/trust.py`, post-argmax `Trust Prob`) | **Dead — KILL 2026-10-04** — the pre-registered ablation fires: dropping served p costs no out-of-sample log-loss (logistic +0.00038 nats, p = .07; GBM p = .75), so the layer's honest probability is market-anchored, i.e. the model-free engine the owner ruled out; Tier B 0 of 12 after Holm. The selection fix routes to model information (I6, honest-receipts lane §6); the standing monitor is Receipts' "edge captured" column (λ_sel) | [`archive/researcher_trust_layer.md`](../archive/researcher_trust_layer.md) |
| Train/serve skew and tail-calibration repairs as the selected-tail fix (R3) | **Dead as a gap lever (2026-10-04); alive as correctness** — post-fix recommended legs read 12.5 pp above their hit rate; calibration-chain and quote skews together are worth ≤ 0.7 pp, price-blind or distance-conditional recalibration ≤ 1.2 pp; 89 % is selection on model–market disagreement where the served mean carries little at-market information. The lever is model information: serve-time feature log + parity monitor, the version-age test, as-of training inputs, NFL information research ([honest-receipts.md](honest-receipts.md) §6, I6a–I6g). The instrument is the tail scorecard (`sportstradamus report tail-scorecard`), a diagnostic and never a gate | [`archive/researcher_train_serve_skew.md`](../archive/researcher_train_serve_skew.md) |
| Book-leg levelling (I6d step 1) | **Adopted (owner 2026-10-27) and built: a provenance-keyed re-read at training read time** — a producer class per archived book-row (same-observation ladder row, or the WS1 writer's deploy boundary), the ladder price for the .5 rows, and per-block re-decode, keep or demote of migrated rows under a frozen prices-only test (\|mean diff\| ≤ .01, MAD ≤ .03); the archive stays raw; re-inject and one retrain per league. **Killed with it:** a per-cell, per-era logit shift on the book leg (outcome-fitted, and it cannot undo a gate floor or a .5 point mass), the 23:00 close as the training book leg (post-decision), repairing archive rows in place (`merge_archives` keeps `MAX(under_prob)`), dropping the migrated era on its own (NBA keeps no authentic row), re-buying the quotes (~26k credits against ~1k). A per-cell book-CITL column ships report-only | [`archive/researcher_i6d_book_leg_levelling.md`](../archive/researcher_i6d_book_leg_levelling.md); §8.2 #0f |
| Lead-time-conditional blend weight or temperature (live-gap-2 item 3.2) | **Dead — KILL 2026-10-29** — early NFL picks win no less (recommended gap +.109 first scored 24 h+ out against +.121 on game day, difference −.012 [−.068, +.026]; same prop, line and version Brier difference −.0006 [−.0018, +.0009]); the book improves toward kickoff by only .0006–.0013 Brier and stays calibrated; the Brier-optimal pull toward the model is larger early (λ* .32 against .16) but both sit far below the served 1, so a per-lead weight gains 3.5 × 10⁻⁵ Brier in-sample and nothing walk-forward (±6 × 10⁻⁵), and weighing the book less early (λ = 1.25) worsens Brier .003–.004; training's book read is already a median 24 h before kickoff, so the fitted w is an early-book weight. Killed with it: T(lead), an earlier-cutoff refit, WS-1's time-decay discount. Alive: the level of w at every lead (I6d), a report-only λ* read beside M3 (11-24, §8.2 #0f), first-scoring probabilities in history (owner's call). Re-open only on post-I6d versions with those columns: same-version Δλ lower bound above .38 by game date over 8+ Sundays and 8,000 pairs, then a walk-forward Brier gain ≥ 5 × 10⁻⁴; not before January 2027 | [`archive/researcher_lead_time_blend.md`](../archive/researcher_lead_time_blend.md) |
| DFS-line centre anchor on posted main-line legs (live-gap-2 §5 item 5, lever L4) | **Dead — KILL 2026-10-29** — a learned pull of the fused centre toward the DFS line is the market-anchored layer #0d forbids (model-free in disguise); with NBA's at-market encompassing β −.11 [−.29, +.11] it fits to near-full strength, which is abstention by another name, and a mean anchor on a right-skewed family leans Under (the even-money line is a median). Alive in its place after the 10-29 briefs: an offline realized-money replay that must prove representative against the live record before any release gate reads it (owner 2026-10-30; live-gap-2 §5 item 5) and L2 as a league-level report-only column; L3 `w_ne` is dead (next rows). Reopen only if the owner reverses the 10-04 rule and a cell's market-median β lower bound clears .40 | [`archive/researcher_market_centre_anchor.md`](../archive/researcher_market_centre_anchor.md) |
| Importance weighting of the pooled test set toward the live posting distribution (lever L5) | **Dead — KILL 2026-10-29** — the miss sits in P(hit \| q, line type) at the same features, a concept shift that reweighting P(x) cannot move; the weights would be extreme (277 near-even sportsbook rows among 7,375 NBA October test rows). Replaced by L2, which conditions on information known at forecast time (line type and price band) | same brief |
| Near-even blend weight `w_ne` and a pick'em shrink λ_DFS / T_pickem (live-gap-2 L3, Part 5 item 2); the per-cell L2 screen | **Dead — KILL 2026-10-29** — `w_ne` fails its pre-registered acceptance in both test-set generations (near-even Brier improves in 0 of 3, then 1 of 3 leagues; the NBA tail gap closes .030 / .044 against the .04 bar) and on the levelled matrices the fitted weight is abstention (216 → 5 NBA legs); λ_DFS removes 320 of 320 NBA + NFL pick'em-only recommended legs (the #0d class) and is a no-op in NHL; the per-cell L2 screen ranks the losing cells no better than chance (ρ −.47 in its own convention, τ = 0 at 1.83): no offline statistic ranks them, so L2 survives only as a league-level gap-form column. The gates themselves hold: debiased ECE ≤ .024 on every served cell; the loss is confined to the recommended slice at market lines, where the model is over-confident (optimizer's curse), and the gates' confident bins are 78–93 % the pipeline's own or book-agreeing lines against 80–98 % market lines live | [`archive/researcher_gates_vs_pickem_profit.md`](../archive/researcher_gates_vs_pickem_profit.md) |
| Learner-class swap, projection-pool widening, restart (owner's question 10-29) | **Dead — KILL 2026-10-29; X1 KILL (owner 2026-11-11) and X3 ACCEPT live / shots and assists, goals killed under the hurdle design (2026-10-30, post-I6f read 2026-11-06; shots and assists carry the knob since 2026-11-11); X2 closed (owner 2026-11-11) after look 1's kill by construction** — the ceiling is information, not the learner: an oracle on each player's true mean would hit .601 NBA / .612 WNBA / .549 NFL at the line and ≈ .500 in NHL and MLB (shots and blocked shots excepted), and the model captures 0–7 % of that room; same-data pool members sit inside the book's price, a context-gated stacker is the killed trust layer, projections have no point-in-time archive; a restart re-buys nothing (the learner surface is ~0.9k lines; the archive since 2023 and the live ledger cannot be re-bought). X1, the learner-and-information audit on five cells (NBA AST / PRA / FG3M, NFL receptions, NHL shots; CatBoost and market-residual arms against the incumbent; accept = incremental R² lower bound ≥ the incumbent's point + .005 and β lower bound > 0 and above the incumbent's, in ≥ 2 of 3 NBA cells; kill = every arm interval covers the incumbent's point; `~/backups/sportstradamus/2026-10-21-live-gap-2/research/model_class_reads/x1/VERDICT.md`): no arm reaches the accept condition in any cell — CatBoost's point incremental R² sits above the incumbent's in all five cells by ≤ .009 inside intervals that overlap almost entirely, every incremental R² is ≤ .018 and every arm's lower bound ≤ .001, and the residual arm adds nothing anywhere; the literal kill rule is blocked only by NBA FG3M's residual-arm β interval [−.29, +.27] sitting entirely below the incumbent's .435 (worse, not better), so the verdict is NEITHER as written and KILL under a one-sided reading (no interval sits above the incumbent); the owner took the one-sided reading (2026-11-11): KILL, no learner lane, and TabPFN / TabM were not run (they waited on a CatBoost signal). X3, the NHL book leg from sportsbook rungs (`book_leg: "rung"` in `stat_meta.json`, inert until a cell carries it; bar and per-cell table in `~/backups/sportstradamus/2026-10-21-live-gap-2/research/model_class_reads/x3/VERDICT.md`): the live replay ACCEPTS — rung − served Brier −0.0033 [−0.0059, −0.0009] on 727 re-legged NHL even-pick legs over 22 dates since 2026-10-05, the gain on Under legs (−0.0059 [−0.0097, −0.0025]; Overs flat) because the served decode leans Under .455–.47 where the rungs sit at .50; the offline fused arm per cell, on the post-I6f read of 2026-11-06 (the kept read): shots ACCEPT (−0.0005 [−0.0008, −0.0002] on 681 qualified rows, no gate flip; live −0.0056), assists ACCEPT (−0.0020 [−0.0034, −0.0006] on 1,073 rows, no gate flip; live −0.0054 [−0.0097, −0.0012]; open on the pre-I6f read), points OPEN (upper bound +0.0001 on 1,301 qualified rows, under the 1,500-row kill floor; rerun about late November), goals KILL (+0.0022 [+0.0005, +0.0036] on 2,597 rows: the hurdle branch solves the rung into a gate at r = 1/cv against a model gate fit at R ≈ 100 with the book's pull on the mean removed — "one rung is one equation" chose the wrong half for that cell; the VERDICT names untested alternatives), blocked / hits / both fantasy cells untestable (no sportsbook rung at any qualified line), shotsAgainst / sogBS / timeOnIce excluded (no DFS ladder). The owner flipped the two cells, NHL shots and assists (`book_leg: "rung"`, 2026-11-11, `35d4fd60`); every other cell keeps the decode (code from push III, 2026-11-06). Carried as open items, not verdicts: every sportsbook ladder in the live window is a single rung (alternate markets exist only in close-layer backfills), so in production the leg is the mean exact-line price across the books whose main line equals the offered line and the interpolation path never fires; and the reader caps nothing on a book's latest poll before the decision (median 19 min old, up to 20 h), a staleness question no read has taken (X2's `fresh` arm would have; X2 is closed). X2, the paper test of the books' raw-rung lean ≥ .55 at the posted line (model-free, so the owner's and report-only; `admin books-lean`, push III): look 1 (2026-11-01, 6,604 picks over 18 dates) kills on every stratum but Sleeper/other, by construction — the pre-registered population is every settled leg at any multiplier, and on it the lean's side is the discounted side on 100 % of shaded Underdog rungs (median payout 1.464, break-even .683, above the .65 lean cap) while the books lean on 14 of 1,964 even rungs; the read says the apps' shade covers the books' lean, not whether the even line lags, so the owner closed X2 on X3's live evidence (2026-11-11; on even-pick legs alone the books lean about 14 times in 19 days, a population that never reaches the 1,000-leg floor): look 1 stands as that finding, there is no look 2, and `admin books-lean` was deleted on 2026-12-01 (git history holds it). `Market Prob` is a decode, not a price: on 597 legs where it leans ≥ .05 while the raw rungs sit within .03 of even its side hits .516, so every "market agrees" read uses the raw rungs at the pick'em line | [`archive/researcher_model_class_and_edge.md`](../archive/researcher_model_class_and_edge.md) |
| Game-day information the pipeline does not read (availability, weather, officials, market movement, other platforms; owner's question 10-29) | **No breakthrough (2026-10-29): one grade-B input, accepted at point-in-time 2026-10-30; the rest hygiene or dead** — NBA/WNBA availability is priced at decision time (beyond-price −.001 logit, SE .022; the r12 tail replay −2.4..+2.8 pp with ±5 intervals) → hygiene, not edge; NFL injury report / inactives, NHL goalie GSAx and scratches, NBA/WNBA stored movement and dispersion KILLED (≤ 1 pp per SD or within 1 SE of 0); predict-the-close KILLED as a breakthrough (backfill paths are two stale points, so their slope is regression to the mean a coin matches; live net slopes −.018..+.10; NHL-only CLV monitor); the pre-decision fade (31.6 % of recommended legs, hit .493 against .568 when the price moved our way) is #0e's price-path face and a market-observable selection rule (#0d), so a diagnostic only. NFL game wind (passing Overs −12.5 pp against the book price at ≥ 15 mph vs calm in 2024–25 and −14.6 pp on the 2022–23 holdout, receiving −5.6, on game-time actuals) passed its point-in-time forecast pre-test 2026-10-30 — ACCEPT; the collector and the decision-time feature are a new lane (§6.6 D-4). The MLB umpire / park-weather replication on 2026 is a KILL (§6.6 D-5). Forward capture of what the polls already see is live from push II (81c1ed33, 2026-11-06; §6.4 item 3; §6.10 T2a / T2b) and since 2026-11-11 rides every prophecize run, stamped with the run's Scored At: Underdog line states, match and per-line entry counts, MLB and NHL lineups; the NBA lineups join it after the owner's go (2026-11-11, #0h item 8), which also approved weather (NFL, MLB) and every league's injuries (from ESPN) as the next collectors | [`archive/researcher_information_audit.md`](../archive/researcher_information_audit.md) |
| Over-probability temperature at alternate lines (live-gap-2 Part C; NFL attempts' T at its cap of 10, completions 5.84) | **Adopted 2026-11-22: reference-anchored at serving and in the replay, no training change** — T and the PROB_STAGE post-hoc are fit at each validation row's own line, where a model with no skill at the market line pushes T high, and they used to act at every rung, flattening alternate lines toward .5. Now an offer whose line differs from its authentic sportsbook quote line is priced off that line's served probability by the model's own logit gap (`helpers/distributions.anchor_to_reference`); P at the quote line, and on rows with no authentic quote, is unchanged (a DFS main line never anchors, owner 10-04). Same pickles, `ship priced` P2 dBrier ×10⁻⁴ on the test half: NFL candidate −162 [−183, −131] and control −158 (attempts −599, completions −429), dev NFL −239, NBA −33 [−47, −21], NHL −2.9 [−3.7, −2.1], MLB −0.2 ns, WNBA −28 (17 dates, NEUTRAL); P1 0 by construction; no cell KILL. **Killed with it** (cross-fit by ISO week; each gains at the rungs but worsens NFL P1 by +6 to +47): T = 1, one T fit on many thresholds or on real rungs, T capped at 1.5 or 2, a P-only two-regime map; a distance-dependent T and a fitted lean removal kill NFL receptions on P1 (the lean removal also NHL and MLB). **Open** (research-first): a shape fix (Rung C or a shape temperature) for cells whose rungs want T > 1 (NHL hits, fantasy points); whether the 1.83 legs the anchor creates where the DFS line sits off the sportsbook line win; retiring `prob_recal_isotonic` and NBA PRA's Platt map, each on its own read; whether `TEMPERATURE_BOUNDS` should stay | [`archive/researcher_temperature_rungs.md`](../archive/researcher_temperature_rungs.md) |

## 4. Locked decisions

- 2026-06-10 — the model track stays the lead lane; other lanes never preempt it.
- 2026-06-10 — gate definitions and thresholds are owner-only; a gate change never counts as a
  lever (§8).
- Standing — ship incrementally: a Gate-1-clearing cell goes to `shipped: "devel"` and counts;
  don't hold ships for batches.
- Standing — new external data is free sources only; all five leagues get equal feature-effort
  budget (refinement for NBA/WNBA/NFL, foundation parity for MLB/NHL).
- 2026-07-07 — mission reframed profit-first: beat the DFS apps and mispriced books **live** with
  calibrated distributions; calibration is the product; breadth is a D3/D5 input, not the goal.
  Live alignment (§6.10, WS-1) is Priority 1.
- 2026-07-07 — MLB and NHL activation is folded into this track (WS-2, §6.7/§6.9); no MLB/NHL
  cell ships before its owner gate (D1/D2 — [`mlb-nhl-activation.md`](../archive/mlb-nhl-activation.md)).
- 2026-07-07 — a Fable **Stage 0** cleans the sweep/confirm engine and builds structure (corner
  registry + family axis, resume/queue, version stamping, new-family scaffold, this doc rework)
  before any Sonnet grunt work; the execution queue after it is Sonnet-sized.
- 2026-07-07 — research for this rework was done by Fable and folded in before the doc edits;
  standing research-first still binds every distribution-family / dispersion build (§7, §8.2).

**Conflict order:** command output > `AGENTS.md` / `CONTRIBUTING.md` > this doc > roadmap v3.
If command output contradicts prose here, the output wins — fix the doc in place (minor) or stop
and ask (material).

## 5. Module footprint & canonical paths

Breadth / family / calibration work: `sportstradamus.training` (pipeline, scorecard, report,
calibration, `model_strategy/sweep.py` + `model_strategy/confirm.py`), `sportstradamus.stats`
(feature columns), `data/config/stat_meta.json`, `tests/golden/`.
Prediction-side edits only via §7.3.

WS-1 (live alignment, §6.10) footprint: `strategies/kelly.py` (selection-aware sizing),
`strategies/profit_sim.py` (replay harness — validate before any code change),
`data/runtime/*.parquet` (**read-only** — the dashboard's snapshots), and
`training/graduation.py`. The **Gate-2 thresholds in `graduation.py` are owner-only** — WS-1
produces decision packets against them, never session edits.

## 6. Stage plan

### The four axes and the sweep + confirm engine

A served predictive is built in four independently-swappable stages,
`normalization → model/loss → blend → calibration`
(`target_normalization ⊥ {dist_training_loss, variance_reg} ⊥ {blending_loss_fn, fused_loc/BLP, book-recovery} ⊥ {posthoc, dispersion_cal, skew_cal}`):

| Axis | Values | Executable today | Unbuilt |
|---|---|---|---|
| **Normalization** (retrain) | `ratio_meanyr`, `centered_additive_mean10`, `centered_additive_eb_meanyr_k10`, `ratio_projvol` | 3 of 4 carry a Gate-4 SkewNormal decode (`predictive.decode_sn_loc_scale`; EB off the dumped `GlobalMean`) | `ratio_projvol` refuted → §6.9 count offset (§6.2) |
| **Model/loss** (retrain) | dist-loss `nll`/`crps`; variance / soft-cal regularizer; calibration-constrained HP selection; σ-head stabilization | dist-loss via `--dist-training-loss`; HP selection via `--hpo-selection calibrated`; stabilization via `--stabilization MAD\|L2` (§6.1) | in-training PIT regularizer / decoupled-σ fit (§6.5) |
| **Blend** (retrain weight + research-gated structure) | blend-loss `nll`/`crps`; `fused_loc` pool; book recovery; BLP wrapper; p_book noise | blend-loss via `--blending-loss-fn` (`fit_model_weight_crps` built); current `fused_loc` pool | density-LOP fix, power de-vig, book recovery, p_book noise, free post-hoc `w`-refit (§6.5); **BLP + decoupled blend probed NO-GO** (§3.4, §10 2026-06-26) |
| **Calibration** (auto-fit, not searched) | location (`roe_mean`/`isotonic_mean`); scale+shape (`dispersion_cal` + joint `skew_cal`; count PIT-KS retarget); full-CDF (isotonic-PIT / IDR) | location + scale+shape shipped; count PIT-KS retarget via `--count-dispersion-objective pit_ks` (§6.1 Rung B′); whole-CDF isotonic-PIT recal shipped on **continuous** cells (§6.1 Rung C — PA ships, `[[rung_c_whole_cdf_recal]]`) | Rung-C-on-**count** dead (`[[rung_c_whole_cdf_recal]]`); IDR variant unbuilt |

**The sweep + confirm engine.** One entry point on devel:
`sportstradamus ship sweep` (`training/model_strategy/sweep.py`, with
`training/model_strategy/confirm.py` for the ship half). It replaces the retired
`model_strategy_driver.py` / `model-research`-branch split — everything is on devel now.

- Board mode (omit `--market`) enumerates every registered `StrategySpec` whose exact-cell
  enrollment, cached-matrix schema, distribution-class applicability, and
  `deterministic_train`/`score` capabilities admit the cell. Base distribution families and structural heads use the same registry contract; there
  is no NFL-yard special branch. Results upsert into
  `data/research/strategy_research_board.csv` after each cell, and `--include-shipped` still routes
  live cells to supersession rather than fresh ship.
- Every row carries the exact strategy slug/family and generic `structural_strategy` selector,
  canonical spec signature, implementation/artifact-schema versions, status and cell, sorted
  compact `controls_json`, cached-matrix SHA, corner fingerprint, and structural split fingerprint
  where declared. The corner fingerprint SHA binds
  `{strategy signature, family, exact controls, matrix SHA}`. The spec signature covers the
  artifact contract only — `axes`, `cli_flags`, and the `persist` map are excluded
  (`registry._UNSIGNED_SPEC_FIELDS`), because they describe what the sweep may try next rather
  than how a trained artifact was produced, and corner membership already rejects an artifact
  whose controls left the pool. Widening a search axis therefore leaves every stored signature and
  fingerprint alone; a `implementation_version` or `artifact_schema_version` bump rotates them, and
  that rotation is the signal to retrain. The split fingerprint is a separate
  exact identity from the structural artifact's validation audit; it is deliberately **not** folded
  into the pre-training corner fingerprint. `--resume` admits prior rows **per row** — a budgeted
  search never enumerates a whole cell — rejecting any with stale specs, controls, matrix/schema
  identity, a missing/unexpected structural split contract, or an `eval_split` that is not the
  cross-fit marker. It does not independently derive a future structural split; full-HPO confirm
  separately exact-compares that split across board, pickle, CSV, and `model_stats`.
- Per cell the sweep is **one budgeted conditional-TPE study** over every applicable spec's
  registered controls: `family` is a categorical, each family's axes are suggested under it as
  namespaced `family__axis` parameters, and `TPESampler(multivariate=True, group=True)` is the only
  Optuna 3.5 configuration that models that conditionality rather than falling back to independent
  sampling. `MAX_TRIALS_PER_CELL = 48` against a ~312-corner declared grid, so the enqueued
  incumbent and seed corners matter as much as the sampler. A per-cell journal file makes the study
  itself resumable. Each corner trains one
  `meditate --deterministic --bypass-withholding --holdout-blind` into a sandbox
  (`research/models/deterministic/` + `data/test_sets/deterministic/`) so a trial never clobbers a
  production market. `--deterministic` pins RNGs + fast fixed HPs.
- Each corner is scored **holdout-blind**: `--holdout-blind` drops the ship gate's rows from the run
  entirely and cross-fits the calibration head out-of-fold, player-disjoint, over the validation
  frame, so selection never adapts against the rows the ship decision uses. The ranker calls
  `gate_rows.gate_row` on the dump, the same code production ships on (no test re-fit; that oversold
  the screen and was removed in `4d80f603`). Rows carry `eval_split = crossfit_validation`; the
  older holdout-scored rows carry `<NA>` and are inert to both the resume cache and confirm's
  nomination lane. The objective is negative **min-gate slack**: one scalar, positive iff
  the corner ships, larger with more headroom across all six gates — "ships, with margin," not
  Gate 4 alone.
- Structural methods are searchable (`b41e277a`). They derive role support from validation row
  counts, so a `--holdout-blind` run pins the two-part grouping once across every calibration fold
  (`pin_two_part_grouping`) rather than score folds that disagree about whether the method fell
  back, and `MANDATORY_SWEEP_CORNERS` (`model_strategy/specs.py`) seeds the NFL receiving-yards
  two-part and rushing-yards affine corners.
- `--confirm` requires the selected spec to expose `confirm`, `full_hpo`, `score`, and `serve`; a
  research-only family such as Mixture cannot slip through. It rejects noncanonical controls or
  stale corner/matrix/split identity. Each undecided nominee then trains at full HPO in a research
  sandbox (`meditate --holdout-blind --artifact-output`, every control as a flag, `stat_meta.json`
  untouched) and is scored by the board's own scorer on the cross-fit validation half; a g4-only
  miss earns one blind rerun under `hpo_selection: calibrated`, which ranks in its place. A
  withheld cell's pick is the blind six-gate passer with the most slack; on a live cell a
  contender must also pass S1–S3 against the incumbent recipe's own blind run. Only the pick is
  persisted (a structural method persists as its `posthoc` slug) and refit canonically with
  `--params-from <its sandbox pickle>`, so the booster that ships is the one that ranked; the
  pickle, test CSV, and `model_stats.parquet` identities are exact-compared before the official
  scorecard verdict, read once. An all-six-gate pass keeps `withheld → devel` (a live cell also
  needs S1–S3 on the test half and the promote prompt); any failure auto-reverts the cell's
  config and artifacts and ends its walk, so no second nominee is read on the test half. Each
  blind row and the one test row land in the nominee ledger with their `eval_split`
  (`crossfit_validation` / `test`); the board's discounts, P(ship) table and timing estimate read
  the blind rows only. Known limits are in `confirm.py`'s module docstring. `--yes` runs it
  unattended.

**Registered-corner reproducibility rule.** Every swept control, including
`dist_training_loss`, either persists in `stat_meta.json` or is forwarded explicitly to full HPO.
The old ranks-only exception and top-K workaround were deleted by S4. A board leader is eligible
for confirm only when its registered exact corner can be reproduced and identity-checked
end-to-end.

**Generic selector and artifact identity.** A structural method is a `posthoc` value
(`posthoc.STRUCTURAL_STAGE`), so the cell's `posthoc` field is its selector and the
`structural_strategy` identity is derived from it; `51e95a6e` retired the separate
`--structural-strategy` flag. The pickle stores `model_strategy`. CSV identity is constant in
`ModelStrategy`, `StructuralStrategy`, `StrategySignature`, `StrategyImplementationVersion`,
`StrategyArtifactSchemaVersion`, `StrategyStatus`, `StrategyLeague`, `StrategyMarket`,
`StrategyControlsJSON`, `StrategyCornerFingerprint`, `StrategyMatrixHash`, and
`StrategySplitFingerprint`. `model_stats` repeats the contract as `strategy_slug`,
`structural_strategy`, `strategy_signature`, `strategy_implementation_version`,
`artifact_schema_version`, `strategy_status`, `strategy_controls_json`,
`strategy_corner_fingerprint`, `strategy_matrix_hash`, and `strategy_split_fingerprint` beside
its normal `league`/`market`. The scorecard rejects malformed or adapter-inconsistent CSV identity.
Serving validates active status, `serve` capability, exact cell, distribution class and canonical
controls, the pickle's actual distribution and `expected_columns`, plus corner/matrix/split
identity; a structural adapter dispatches only from that validated selector. Identity-absent
base-family legacy artifacts remain compatible, but a legacy structural blob without generic
identity fails closed. A cell that fails any of those checks is skipped with a warning and serves
nothing, rather than raising — an unservable pickle is a known state, not a crash, so it warns
without the traceback `model.serve.score_league`'s per-market bulkhead logs for a real failure. The
signed recipe is also checked against every independently persisted
runtime field (distribution, normalization/normalized semantics, SN parameterization, ZINB mode,
and fixed posthoc settings). Live supersession requires the fresh candidate-bound `model_stats`
row before S1/S2/S3, and S2/S3 pair exact shared events by Player + UTC Date + Line + Result
rather than row number; missing, mismatched, or ambiguous identities hold the incumbent.

**Deterministic ranks, real-HPO ships — the law.** A `ships=True` board row is a candidate flag,
never a ship; the val→test discount tips knife-edge cells both ways, so the full-HPO confirm is
mandatory and a deterministic score is never shipped.

**Shipped cell with a better corner → supersede, not auto-ship.** `--include-shipped` routes a
shipped cell through the higher §7.1 bar (S1+S2+S3), never the fresh-ship flip.

**Nothing is deferred. Every withheld cell and every lever is a live candidate.** The old
`deferred-90` / lever-cap tags are retired — they were per-axis verdicts under a single
normalization, and the honest sweep showed such cells ship under a *different* corner. A cell
leaves the board **only** on matrix-wide exhaustion (§8) or the operator's documented denominator
call.

**Stage-0 hardened the engine (owner requirement — the sweep was a bottleneck run by hand).**
Landed: the declarative `StrategySpec` registry in `model_strategy/specs.py` /
`model_strategy/registry.py` (base families and cell-scoped structural heads, capabilities,
controls, persistence, selector, required columns, and artifact paths); exact cached-matrix schema
and streamed-SHA scoping; signature/matrix/split-aware resumable board runs; `--dry-run` scope
preview; and **model-version stamping**
(`model_version = yyyymmdd.norm-slug.sha8`, train→serve→history→dashboard — the §6.10
era-attribution spine).
Family is a swept registry strategy today. Still deferred: the confirm **queue manifest** (ETA +
outcome journal; per-cell logs in `research/logs/confirm/` cover today's need) and automatic
archive **snapshot copy** per confirm run (a manual `cp` + `SPORTSTRADAMUS_ARCHIVE_DB` is the
current recipe).
**Research-gate still binds** a family/dispersion-mechanism value
(`research-analyst` brief first, §8.2); a plain knob (normalization slug, loss choice) does not.
And **wiring an axis-value ≠ it sweeps** — a value can sit in the grid yet not sweep until its
machinery exists (`blending_loss_fn` carried `crps` before `fit_model_weight_crps` was built).

### The operating loop — three manual residues on top of the engine

`--confirm` automates the blind full-HPO ranking → persist and refit the pick → keep-on-all-six-gates / auto-revert loop. Three judgment
calls the automation cannot fully encode still need an operator:

1. **Near-miss walks.** Confirm the reproducible top-K (2–3), including corners that *fail* the
   deterministic gate by ≤3% of threshold (`min_gate_slack ≥ −0.03`): the val→test discount tips
   knife-edge cells in *either* direction (a board passer can fail HPO; a board near-miss can
   clear it), and the board's top row isn't always the one that survives HPO (NBA DREB — `eb`
   topped the board, `mean10` is what shipped). List exhausted ⇒ route the cell to the calibration
   ladder (§6.1) and record the axis attempt (§8).

2. **Calibrated-first `hpo_selection` policy (a confirm-time axis the board cannot see).** The
   deterministic study fixes one HP set, so it never runs the search `--hpo-selection calibrated`
   gates on blended OOF PIT-KS (§6.1 Lever 1); the selection policy is orthogonal to the board's
   normalization pick and decided only here. **Confirm every SkewNormal candidate under
   `calibrated` first** — it picks the sharpest trial that *clears* Gate-4, so it weakly dominates
   `loss` on g4 at a small g1-sharpness cost; a clean six-gate pass ships with
   `hpo_selection: "calibrated"`
   persisted in `stat_meta.json` so the plain cron reproduces the calibrated trial instead of
   retraining to the sharper, g4-failing one. **If calibrated does not ship** (its wider σ tips g1,
   or no trial clears g4 and the logged fallback fires), **re-confirm under the default `loss`**
   and ship that if it clears, leaving `hpo_selection` unset so the cell rides the production
   default. Neither clears ⇒ route to §6.1 Rung C / §6.6. (Worked example — the PA/PR/DREB
   re-confirm: PR shipped *only* under calibrated, g4 0.0516 → 0.0423, and carries the persisted
   field; PA was a calibrated no-op — fallback fired, g4 ≈ 0.058 either way — and DREB a 0.0508
   near-miss, both held.) The loss→calibrated direction is now automated in the walk: a nominee
   whose blind run misses on g4 alone is rerun blind once under `calibrated`, the retry ranks in
   its place, and a chosen retry persists the pin with its recipe (`confirm_runs.measure_blind`);
   the calibrated-*first* doctrine above stays manual — automating it would double every SkewNormal
   nominee's cost. The weekly
   `meditate` never retries; it trains each cell once with the persisted knob. **The Experiment-2
   sunset path is dead:** the calibrated-everywhere default flip was killed by its pre-registered
   criteria (§6.1 Lever 1 — 1/4 failing cells improved, MLB g1 breach), so the retry machinery
   and this two-attempt doctrine stay. What changed instead: v3 is now the implementation behind
   every `calibrated` pin (v2's hinge is deleted), and its SkewNormal measure scores the
   book-blended predictive on both the OOF and validation frames, so low-`model_weight` pins
   are safe to retry into.

3. **Supersede shipped cells (S1+S2+S3).** `--include-shipped` routes a shipped cell through the
   higher §7.1 bar — a shipped cell may have a better corner than the scale-only default it
   settled for, but a strategy swap on a live cell needs the incumbent-supersede evidence, not the
   fresh-ship flip.

Exploration runs always use `meditate --deterministic` (sandboxed writes) with `--market`
scoping; full-league retrains are expensive — don't run one to answer a one-cell question. Every
target cell that is withheld needs `--bypass-withholding` or the run silently skips it.

### Workstream priority (payoff-to-effort — the order work is pulled)

Work is pulled by payoff-to-effort, not section number. The stage subsections below hold the
mechanics; this table is the priority overlay.

| WS | Name | Payoff/Effort | Home |
|---|---|---|---|
| WS-1 | **Live alignment** (era-aware profitability, benchmark reconciliation, selection/sizing) | Highest / M | §6.10 |
| WS-0 | Standing breadth harvest (monthly registry sweep + confirm, free-passer, near-miss walks) | High / Low | §6.0 |
| WS-2 | MLB + NHL post-GO grind | High / M | §6.7 |
| WS-3 | Family escalation — count wall (Double Poisson) + shape-bound (centered-SN / SHASH) | High / High | §6.6 |
| WS-4 | Ladder/tail + D3 (Rivals retired) | High / Low-M | §6.11 |
| WS-5 | Targeted features (M-1), narrowed | Med / M-High | §6.3 |

WS-1 is Priority 1 (§4, 2026-07-07). Breadth (WS-0/WS-3) stays a standing harvest feeding D3/D5;
it is an input, not the goal (§1).

### §6.0 WS-0 — Standing breadth harvest & bookkeeping (automated, high-payoff, low-effort)

The breadth engine, run on a cadence rather than a campaign. **Cadence:** a registry-driven
`sportstradamus ship sweep --confirm` monthly and after any lever or data change, plus the
free-passer sweep below; NFL candidates first (the binding league, §6.9). **Scope guard:** a
running sweep OWNS `stat_meta.json` — never `meditate` or hand-edit it while one runs (the §3
concurrency probe). **Counts:** always re-derive from the §3 board-rollup and shipped-counts
blocks; this section never restates them. Ships flow through the deterministic-ranks / real-HPO-
ships law and the devel rule (AGENTS.md "Boundaries").

Entry: none — this recurs.

1. **Free-passer re-score sweep (standing, monthly).** The Gate-4 redefinition was applied as
   demotions only; cells the old gate killed but the new gate passes were never auto-promoted
   (the 2026-06 sweep found three WNBA cells, since promoted). After any lever or data change
   and at least monthly, `sportstradamus ship config` reports `ship == True` rows still
   `shipped: "withheld"` (`graduation.free_passer_cells`, report-only on both branches, so the
   monthly `gate status` stage logs them as `FREE-PASSER` lines); re-confirm each on the official
   scorecard and flip it by hand. The flip stays manual: if the official scorecard disagrees with
   a sweep pass, that disagreement is a scorer bug to chase before anything else ships.
   *Acceptance:* no `ship == True ∧ withheld` rows older than a month.
2. **Hole #0b decision packet — Gate-4 baseline hysteresis (owner call, prepare don't flip).**
   A fresh re-score fails several `devel` cells by a hair (a finite-sample KS statistic is a
   step function at the hard 0.05 cutoff). Options: (a) asymmetric hysteresis band — demote a
   baselined cell only at `pit_ks ≥ 0.055` (first-ship stays strict 0.05), pinned by a golden
   test and reconciled with the monthly auto-demote; (b) ship the §6.1 scale fit first (moves
   salvageable cliff cells to comfortable margin), re-score, accept the genuine demotions.
   **Recommendation: (b) first** — it needs no gate-policy change; revisit (a) only if
   demote/promote churn persists across two monthly cycles. Prepare the packet (cells, slacks,
   churn count); the owner flips.
3. **Stale-importances purge (QW-2/C-4, DONE).** The 155 all-zero `Player Player *_asof` residue
   rows (a fixed double-prefix bug) are gone from both `feature_importances.csv` and
   `feature_correlations.csv`, and `tests/golden/test_feature_importances_hygiene.py` pins their
   absence (skips where the gitignored CSVs are absent). The server purge is a full
   `see_features()` rebuild ([`training/shap.py`](../../src/sportstradamus/training/shap.py)) once
   every cell is pickled; on a partial local model set a `see_features()` rebuild would clobber
   the other cells' history, so a targeted drop of the residue rows is the local equivalent
   (`compute_market_importance`'s outer-join would otherwise re-accumulate them — only an explicit
   drop or full rebuild clears them). *Acceptance met:* §3 hygiene block reports 0 stale rows.
4. **Train/live parity harness (BUILT — `tests/golden/test_train_live_feature_parity.py`).**
   `get_training_matrix` and the live serving path share `get_stats`; the only per-gameday
   divergence is `_game_context`'s `date < today` branch (historical reads the gamelog row,
   upcoming reads `upcoming_games` + `archive.get_moneyline`/`get_total`). Training ends with
   `replace([inf,-inf],0)`, and serving's `match_offers` does the same since live-gap-2 week 1 (the
   book fallback's frame still only fills NaN). The harness drives the real
   `StatsNBA.get_stats` twice on one synthetic frozen gameday — flipping only that branch (real
   today vs a frozen `today == D`) — and asserts identical column sets, identical values on the
   `get_stat_columns` shared surface, no inf on the shared surface, and matching
   `Home`/`Moneyline`/`Total`. Synthetic logs + stubbed archive + pre-seeded comps + injected
   depth keep it a fast (~3.5 s) network-free golden test; those stubs are branch-independent
   shared state so they cannot mask the divergence. **Every later feature batch extends it**
   (the in-file parity-surface extension point) — per §7.2 step 2, a new per-gameday feature
   that does not extend this gate does not ship.
The two one-time items that used to live here are resolved: the strategy engine is on devel (no
more branch asymmetry), and the NFL g1×dispersion question is answered — NFL volume cells are
feature-mature, their negative BSS is target-shape not dispersion, so they route to §6.6/§6.1
(`[[nfl_volume_cells_feature_mature]]`), not to a scale-fit side-effect.

### §6.1 Stage 1 — Calibration axis: the post-hoc ladder (location → scale+shape → full-CDF)

Post-hoc transforms on the served predictive, free or near-free (fit on validation, applied to
the disjoint test split). Close to exhausted as a *breadth* lever alone — it fixes
width/shape/location, never signal — but it is the cheapest move on every too-narrow cell and
the prerequisite measurement for hole #4.

Entry: cell fails g4 (either direction) or g2/g3.

- **Rung A — location (`roe_mean` / `isotonic_mean`, shipped).** Affine ROE / isotonic
  `MEAN_STAGE` correctors, selected per cell via `posthoc` in `stat_meta.json`. Targets g2/g3
  bias failures. At NFL count means use affine ROE only (isotonic tails overfit at low base
  rates, ref [48]). **Operator note — skeptical:** post-hoc correction of the *predicted mean*
  edits the central tendency the model is supposed to learn; prefer fixing location at the
  source (normalization §6.2, features §6.3), carry mean correction as last resort, and ship a
  mean-corrected cell only if it also holds the g1 BSS guardrail and survives the val→test
  discount.
- **Rung A′ — a level, or a level and a slope, on the served probability
  (`prob_recal_book_citl`, `prob_recal_platt`): removed 2027-01-02.** The temperature is fitted
  first and already sets the slope, so the map's two numbers were fitted again on the same few
  hundred validation rows and did not repeat from one retrain to the next. The price a bettor
  acts on is no worse without it (`profit-engine.md` §7). The removal is void if the
  temperature is ever shrunk toward 1 by a penalty: the map would then be doing its work.
- **Rung B — scale + shape (joint `(c, skew_cal)`, shipped).** Per-cell scale `c` fit so the
  served predictive PIT is Uniform, inside
  [`dispersion.step_calibrate_dispersion`](../../src/sportstradamus/training/dispersion.py) with
  objective `gate_shape.randomized_pit_ks`, applied via
  [`model_prob.dispersion_calibrate`](../../src/sportstradamus/model/model_prob.py). The
  additive skew `skew_cal` on the served SkewNormal `alpha` is fit *jointly* with `c` against
  the same PIT-KS — additive not multiplicative because the direct parameterization has a
  Fisher-information singularity at `alpha = 0` (Hallin & Ley 2014), so `alpha × k` injects no
  skew; joint strictly dominates sequential on the binding under-skew cells. Fit in
  centered-skewness space (clamp `|s| ≤ 8`, `DISPERSION_SKEW_BOUNDS`, widened from ±3 on
  2026-08-26), warm-started from the scale-only `c` at each of s ∈ {−1.5, 0, 1.5, 3, 6}
  (`_DISPERSION_SKEW_STARTS`), ship at val
  `pit_ks < 0.040` (val→test discount +0.008–0.010). Fit, dump, and gate all act on the *served*
  (model × book) predictive, re-encoded to normalized space so the scorecard decode recovers it
  byte-for-byte. *λ-shrinkage refinement — NULL (`researcher_lever1_v3` R5, Exp-4
  replay over 79 cells):* cross-fit λ-shrinking the fitted `(c, s)` toward `(1, 0)` missed its
  ship bar (median held-out KS −0.0001 vs the −0.0005 bar; worst degrade +0.0058 vs the 0.002
  cap; CvM-fit arm no better). The replay also measured the unshrunk fit itself as net-neutral
  at median (+0.0002 held-out) — it pays only where real miscalibration exists (WNBA FGA
  0.065→0.028) and taxes slightly elsewhere, which is exactly what the
  `_DISPERSION_SKEW_MIN_GAIN` hard gate protects: keep the gate, no λ machinery.
- **Rung B′ — re-target the count objective (built; stays an opt-in per-cell pin — R4/Exp-3
  settled the default 2026-08-24; lane record:
  [count_dispersion_flip.md](../archive/count_dispersion_flip.md)).**
  The count-branch `dispersion_cal` minimizes CRPS while the gate scores PIT-KS, so re-targeting
  the fit at the gate's own statistic is the obvious move; minimizing CRPS does not guarantee a
  calibrated PIT. Built as
  [`dispersion.dispersion_pit_ks_loss`](../../src/sportstradamus/training/dispersion.py) (mirrors
  `_dispersion_crps_loss`, swaps the objective for `gate_shape.randomized_pit_ks`), selected by
  `meditate --count-dispersion-objective pit_ks`; default `crps` keeps production. **Exp-3
  verdict — default flip NOT adopted:** directionally right, an order of magnitude too small to
  matter. A 44-cell offline replay (6 seeded half-splits, base shape recovered by dividing out
  each dump's shipped `dispersion_cal`, entry gated on reproducing the recorded `g4_pit_ks`) puts
  `pit_ks − crps` at a median −0.0001 with **zero threshold flips either way**, and the sign is
  not stable across families (ZINB −0.0002, DPO +0.0001); the 98 paired cross-fit board corners
  agree on direction (82/98 better, p = 4.7e-12, median −0.0017) but convert 9 extra `g4_pass`
  into a single net `ship`. Structural note worth keeping: a failing cell never ships, so a
  confirm never persists a pin for it — the default's blast radius (9 unpinned ZINB cells) and
  the failing cohort are the same set by construction, which is why 26 of the 30 over-wide count
  rows read `crps`. **§8.2 open-Q #9(b) closes NO-RISK:** the PIT-KS objective's missing sharpness
  brake left `g6_pass` identical on all 98 paired corners and moved `g1_brier_diff_ci_hi` a median
  0.0000. The cohort's real wall is elsewhere — the cells the lever helps most (NBA TOV −0.067,
  NHL goalsAgainst −0.022) fail Gate 1, and the Gate-4-only cells do not respond.
- **Rung C — full CDF (isotonic-PIT / IDR, BUILT & shipped on continuous cells; dead on count) —
  the recommended fix for the mixed-direction SkewNormal cohort.** Shipped: WNBA PA rides the
  whole-CDF isotonic-PIT recal; on count cells the monotone map degrades the low-mean lattice, so
  count is a confirmed dead end there (`[[rung_c_whole_cdf_recal]]`) and its residual routes to
  §6.6. The scalar `(c, s)` is the bottom of
  an expressiveness ladder: a monotone spline on the PIT (Kuleshov 2018) or isotonic
  distributional regression (Henzi, Ziegel & Gneiting 2021) recalibrates the *whole* predictive
  CDF — the entire alt-line ladder — not just the single-line over-probability
  `prob_recal_isotonic` fixes. It acts on `Z = F(Y|X)` (randomized PIT for counts) so it ports
  to both heads unchanged. Prefer isotonic/IDR over conformal *calibration* on the count lattice
  — conformal yields discontinuous randomized CDFs (Marx 2022), bad for pricing a ladder.
  (Conformal *predictive distributions* are separately deferred — roadmap v3 §8.)
  **Why it is re-ranked above the family rebuilds (§6.6) for the g4-failing SkewNormal cells:**
  those cells are not uniformly under-dispersed — they are *mixed-direction shape*
  miscalibration. On the live numbers WNBA
  `fantasy-points` is grossly *over*-wide (central-50 0.91, central-80 0.99 vs nominal 0.50/0.80)
  while NFL `attempts`/`carries` are *under*-wide (central-50 ≈ 0.27/0.34); a single scale `c`
  moves every quantile together and structurally cannot fix a peaked-and-heavy-tailed cell. Rung
  C is the minimum-DOF post-hoc object with the freedom to, without retraining or touching μ.
  Dheur & Ben Taieb 2023 (arXiv:2306.02738, the largest controlled study) finds post-hoc
  recalibration attains the best probabilistic calibration — but only the *whole-CDF* rung
  realizes that, not the scalar one. Caveat: a PIT-spline overfits as readily as `skew_cal`;
  apply the same val→test discount + clamp. It recalibrates *probability*, so it cannot rescue a
  signal deficit — the under-wide-AND-mislocated NFL cells need §6.3 features in parallel.
  **Extension kill (`researcher_lever1_v3` R7):** μ-conditional and
  higher-DOF post-hoc are refuted as defaults — the μ-conditional dispersion defect is real
  (tercile `c*` 1.082/1.031/0.923 vs a 1.04/1.01/1.00 null; lattice artifact ruled out) but the
  one-parameter μ-power fix does not transfer (median held-out −0.0001 KS, wins 13/30). No
  mean-bucketed isotonic, no IDR-on-μ, no Rung C beyond SkewNormal. Per-cell exceptions only:
  NFL receiving yards (−0.0099) and NBA FGA (−0.0036). Revisit only if the *served* fit moves to
  the OOF frame (n≈5000+, the one path that changes the variance regime). Sequential
  `(c, s)` → Rung C is likewise null: the WNBA FGA half-split pilot scored −0.0001 held-out KS
  vs recal-only (kill bar −0.005) even though the joint fit finds a large defect
  (c ≈ 0.75, s ≈ 2.9) — the isotonic map alone absorbs it, so CDF_STAGE's `(c, s)` bypass
  stands as designed.

**Training-time calibration levers (Lever 1 selection + Lever 4 stabilization, built, opt-in).**
The post-hoc rungs above polish a *fixed* trained σ-head; these two change which head you get,
upstream of the polish. Both default to current production.

- **Lever 1 — calibration-constrained HP *search* (`--hpo-selection calibrated`; SkewNormal +
  count cells; v3 2026-08-23).** Why full HPO often *fails* g4 where the deliberately under-fit
  deterministic run passes: μ and σ share one LightGBMLSS boosting process and one HP set, so the
  standard knobs move sharpness and calibration *together*; full HPO walks to the CRPS minimum
  (the sharpest σ surface), not the calibrated one, while the under-fit run's near-constant σ ≈
  the marginal residual SD is homoscedastically calibrated "for free." The fix is the *selection
  mechanism*, not the loss — v3 (brief `researcher_lever1_v3`): the Optuna objective is
  the **raw CV loss** and each trial's served PIT-KS — measured **out-of-fold** from the fold
  boosters `model.cv` already trains (`calibrated_search.predict_cv_oof_params`; explicit contiguous
  folds; no per-trial refit; ~4.7× the validation rows ⇒ 2.16× tighter KS) — reaches the sampler
  as a **feasibility constraint** (`TPESampler(constraints_func=…)`, optuna 4.9.0, Deb rule).
  This retires the v2 `CRPS + 10·max(0, KS − τ)` hinge, which was lexicographic whenever
  feasibility was scarce (9/31 real searches had <5% feasible trials — the study degenerated to a
  pure PIT-KS minimizer). Final pick: lowest CV loss under the 1-SE effective threshold
  `τ_eff = max(τ, min_KS + 0.2606/√n)` — the old zero-feasible fallback (bare min-KS, the most
  winner's-cursed of ~300 noisy draws) is retired (Gneiting-Balabdaoui-Raftery 2007 "sharpness
  subject to calibration"; ESL §7.10 one-SE rule). Built across
  [`hyperparams.run_hyper_opt(calibration_penalty=…)`](../../src/sportstradamus/training/hyperparams.py)
  and the per-trial evaluator
  [`calibrated_search.build_calibration_penalty`](../../src/sportstradamus/training/calibrated_search.py). The measure
  fits the gate's joint `(c, s)` (the v2 c-only closure's `s = 0` blindfold was worth 0.03–0.04
  KS on the NFL SN cells), and the SkewNormal statistic is the **max over two book-blended
  frames** — the OOF pool and the validation split, the latter predicted refit-free by averaging
  the fold boosters' raw margins (`calibrated_search.predict_cv_ensemble_params`;
  `calibrated_search._blend_oof_skewnormal` mirrors `_fuse_skewnormal` on both). Both legs are mandatory,
  not optional fidelity, and each was forced by a live failure mode Exp-2 exposed on MLB hits
  allowed (model_weight ≈ 0.12): a **model-only** measure Goodharts on book-dominated cells (the
  static ladder's ≤0.004 blend gap on *fixed* artifacts inverted under search pressure — 280
  trials walked the served g4 from 0.021 to 0.153 while the measure kept improving), and a
  **blended but OOF-only** measure passes era-fragile trials (train-era recal-fixable, but the
  validation-era serve fit demanded c=1.80/s=−2.82 which collapsed to g4 0.104 on test — the R2
  era caveat realized, escalated to its pre-registered two-frame form). The count branch stays
  model-only OOF (its risk cohort is all SN); post-hoc threading stays NOT built. Cost ≈ the
  plain `loss` path (the +33% refit is gone; the validation leg is invisible at ~8 s/trial); a
  `calibrated` pin on a hurdle or Mixture cell is inert and now warns.

  **Exp-2 verdict (6 cells × 3 arms, frozen-matrix, 60-min wall each): default flip KILLED by
  its pre-registered criteria** — g4 improved on 1 of 4 failing cells (≥3 required), 1 flip to
  pass (≥2 required), and the MLB arm breached g1. v3 stays an **opt-in per-cell pin**, but it
  *replaces v2 as the implementation behind that pin* (the hinge is deleted) and it is the better
  opt-in where the model dominates: WNBA MIN ships under the final two-frame v3 (g4 0.0609 loss
  / 0.0542 v2 fail / 0.0464 v3 **ship**, +5 trials over loss), and both controls (NBA PTS, NHL
  points) held `ship` with equal-or-better trial counts. On MLB hits allowed the final measure
  is safe at low model_weight: g4 0.0371 vs the v2 incumbent's 0.0390 (the interim measures'
  0.104–0.153 catastrophes eliminated), with g1 +0.0024 — inside the ±0.003 replicate band the
  `loss` arm also sat in, so the pin no longer risks poisoning on retrain. NBA PF was flat
  across all three arms (~0.07 — over-wide NegBin, so not a selection defect; R4 later showed it
  is not a dispersion-objective defect either, its paired board delta being exactly 0.0000, which
  leaves PF's plateau unexplained by any width lever). Side finding: v2's refit cost capped
  real searches at ~10–30 trials/hour, the historical reason the lever under-performed.

  **Scale-bound vs shape-bound — what the search-gate can and cannot fix.** A g4-failing SkewNormal
  cell is one of two kinds, separated by the PIT central-coverage triple already in the gate row:
  *scale-bound* — cov50/cov80 *below* nominal (uniformly too narrow); the wide-σ trial exists but
  CRPS-selection never sampled it, so the search-gate rescues it (DREB: g4 0.0651 → 0.0508, the
  near-miss the gate should now close). *shape-bound* — cov50/cov80 *near* nominal yet KS still fails
  because the PIT defect *wanders* (a lumpy histogram no scalar σ can move); the family cannot
  represent the cell's shape at any σ, the logged fallback fires, and the search-gate is a no-op (PA:
  cov50 0.493 / cov80 0.813, g4 0.0581 — the calibrated arm widened σ +34% *and* raised book-skill and
  still failed). Shape-bound cells route to §6.6 **manual per-cell** family escalation
  (centered-parametrization SN → SHASH/JSU → skew-t), not to any HP knob. Diagnose with cov50/cov80
  before spending a real-HPO confirm; the scale-bound vs shape-bound *mix* across the live g4-failing
  SN cohort decides search-gate-vs-§6.6 ROI and is the cheap next read (open-Q #9).
- **Lever 4 — per-parameter gradient stabilization (`--stabilization MAD|L2`).** The only in-API
  σ-vs-μ-asymmetric knob: LightGBMLSS stabilizes each distributional parameter's gradient/Hessian
  independently, and `MAD`/`L2` damp the σ-head's large/outlier gradients (the over-fit mechanism
  Lever 1 selects around). Blunt — it also calms μ — so it is a per-cell A/B long-shot, tried only
  after Lever 1; do not promote it to a swept axis unless it ever wins (brief open-Q3, YAGNI).
  True σ-decoupling (separate σ learning rate, two-stage fit, natural gradient) is out of
  LightGBMLSS's API and statistically dominated by joint MLE — that is the deferred §6.5 research
  build, not this knob.

**Acceptance (per cell, on validation, before ship):** `pit_ks` below `max(0.05, 1.358/√n)`
**and** g1 Brier-skill drop ≤ 0.01 **and** g5 ECE < 0.075. Any served calibration object
(scale, skew, Rung-C map) must be written to the test-CSV dump (`step_persist_artifacts`) and
applied identically at inference — pickle key + legacy fallback + byte-identical round-trip test
(§7.3).

**If it fails:** widening flips g4 but breaks g1/g5, or `pit_ks` won't move because the
mislocation is mean/skew not scale → route bias-direction cells (g2/g3) through Rung A; route
cells trading g4 for g1 to features (§6.3 — signal, not width); residual *shape* the SkewNormal
can't reach by `(c, s)` → normalization (§6.2) and blend (§6.5); family rebuild (§6.6) only on
matrix-wide exhaustion. Do not pre-tag cells dead.

### §6.2 Stage 2 — Normalization axis (reference)

Entry: cell on the board.

The normalization axis of the sweep engine above. Normalization is **often decisive over
calibration**: the
honest sweep ships moderate/severe cells under `centered_additive_mean10` that no scalar width
fix reaches — a centered/rate target reshapes the residual so the predictive is calibratable at
all. The EB / hierarchical-shrinkage strategy (`centered_additive_eb_meanyr_k10`) is built and
decode-tested. Training loss `nll` vs `crps` per cell: min-CRPS is more robust to
misspecification, max-likelihood slightly more efficient under correct specification
(Gebetsberger 2018) — keep the per-cell winner, which persists per cell as `dist_training_loss`
in `stat_meta.json` (the registered-corner reproducibility rule above).

**`ratio_projvol` — built, swept, REFUTED as a SkewNormal target normalization.**
The ratio form trained on `y / projected-volume` and decoded `rate × projected-volume` to model
*efficiency × opportunity*. Swept on 40 eligible NBA/WNBA + NFL cells: **ships 0/40**, −5 to −16
`min_gate_slack` worse than the incumbent on every cell the incumbent ships. The root cause is **not**
the linear dispersion decode (`scale × volume`) the symptom first suggested — a learned `volume^p`
minimises global PIT-KS at p≈1.0, and a principled compound-variance scale (√-law + usage-uncertainty)
still leaves the volume-stratified PIT-KS-max ≥ 0.111 (NBA PTS) / 0.148 (WNBA PTS) / 0.342 (NFL
rushing-yards). The binding defect is the **high-skew, partially-zero-inflated low-volume tail the
ratio target manufactures** (low-quartile actual skew +0.99 / +1.30 / +2.90; `outcome ≤ 0.5` up to 33%
for low-carry RBs) that the SkewNormal family cannot shape (research
`researcher_projvol_dispersion`). Normalization axis recorded **tried-and-refuted** for
`ratio_projvol` on the swept cells (§8). The efficiency × opportunity *idea* survives only as the
count-branch **`log(volume)` NB/Tweedie offset** (§6.9) — `log(volume)` GLM offset with variance tied
to the mean and a delta-method / Monte-Carlo decode back to totals scale, **not** a width patch on the
SkewNormal decode. The `proj_*` volume features it divided by are sound (proj-MIN corr 0.79 with
realized minutes); ignoring their projection uncertainty under-states dispersion ~20–40% (fold the
volume *distribution*, not its mean, into any future opportunity head).

The confirm-selection economics (only confirm what can change served state; skip a shipped cell
already on its board-best config; match the complete signed registered identity) are the engine's
`--confirm` semantics — see the sweep+confirm spec atop §6.

**Acceptance:** per the operating loop above — official all-six-gate pass on the full-HPO confirm
(withheld) or S1–S3 (incumbent). **If it fails:** the cell records the normalization axis as tried
(§8) and routes to features (§6.3) or blend (§6.5).

### §6.3 WS-5 — Targeted features (narrowed): quick wins + the pre-registered build

Entry: §6.0 parity harness green; WS-1 underway. Targets the cells that need *signal*, not width:
**WNBA STL and NBA PF are the primary pilots.** The NFL g1+g4 volume five are **feature-mature**
(485 candidate columns already carry game-script, interactions, multi-window recency), so their
negative BSS is target-shape not missing features (`[[nfl_volume_cells_feature_mature]]`); NFL
therefore gets **1–2 falsification pilots only**, and the rest of the volume cohort routes to
§6.6/§6.1. Gate-4 under-dispersion belongs to §6.1/§6.2, and feature work complements, never
replaces it.

All items follow the §7.2 validation protocol (leakage test → parity → regen → deterministic
A/B → real-HPO confirm) and the batching policy (features land per-league in batches — one regen
per league per batch, never one feature at a time; regen costs hours per league board). The
inert-revert rule applies to every item: SHAP importance < 0.001 ⇒ inert ⇒ revert; never carry
dead columns.

1. **QW-1 — spread, opponent implied total, game total, blowout flag (all leagues).** Game
   script conditions volume markets; the model sees only own-team `Moneyline`/`Total`. Zero new
   data: [`moneylines.py`](../../src/sportstradamus/moneylines.py) stores archive `Totals` as
   the implied team total (`(game_total + team_spread)/2`), so `Spread = Total(team) − Total(opp)`
   and `GameTotal = Total(team) + Total(opp)` come from two `archive.get_total()` calls,
   leakage-safe via the existing `at=target_at` mechanism. Implement in `_game_context` —
   **both** branches (historical gamelog + upcoming archive lookups); `Blowout = |Spread| >
   threshold` with the threshold a named per-league module-level constant (build-time operator
   decision, no magic numbers); register columns in the `Common` bucket of
   [`feature_filter.json`](../../src/sportstradamus/data/config/feature_filter.json).
2. **QW-4 — NFL schedule context.** `Weekday` (game-date day-of-week) is emitted from the
   schedule ([`nfl.py`](../../src/sportstradamus/stats/nfl.py)). `PrimeTime` + the short-week
   rest differential were built alongside it but **reverted 2026-06-20** (dead — zero importance,
   their `gametime`/`own rest`/`opp rest` inputs never backfilled; see the §10 ledger).
3. **QW-5 / A-1 — harvest more from the existing comp pool (NBA/WNBA/NFL/NHL).** The pool
   already computes pairs + distances (`_comp_pairs`, cached); emitting more aggregates is
   near-free. In `apply_comp_features` / `nonmlb_comp_features` (`stats/comp_features.py`) add:
   distance-weighted comp **std**, comp **trend** (weighted mean of comps' `growth`), opponent-conditional comp mean on
   the **raw scale** (today only the z-score is emitted), recency weighting of comp outcomes in
   the opponent merge. Evidence: `comps z` is a stable top-15 feature at ~10% importance —
   informative and under-harvested.
4. **M-1 / B-3 — the pre-registered player-level build (highest confidence; NFL first).**
   `MeanYr_expanding_shifted` = `groupby(player_id).expanding().mean().shift(1)`, plus a
   `× opponent` variant and EB / James-Stein shrinkage where expanding is sparse (shrinkage
   strength cross-validated, landed as a named constant — do not invent a value); plus
   opponent-defense × player interaction columns (`profile_market`) and the blowout flag from
   QW-1. Mirrored exactly in training and `get_stats` (strict `<` date filter); extend
   [`test_meanyr_mean10_leakage.py`](../../tests/test_meanyr_mean10_leakage.py) before any ship.
   Pre-registered targets: NFL volume five, WNBA STL, NBA PF.

WNBA lands every shared-base item in the same PR as NBA (shared `base.py` machinery; EB-shrunk
variants preferred at half the games). **Acceptance:** per §7.2 step 5. **If it fails:** a
feature that doesn't carry g1 for an NFL cell escalates to the per-position split (§6.6); a cell
the model still can't improve leans harder on the book in the blend — rides the sharp line and
ships if calibration holds; never "unwinnable."

### §6.4 Deferred feature backlog (batch 2 + the feature-count ablation)

Deferred behind WS-1/WS-3/WS-5 — this is the standing reference list of feature levers not yet
pulled, each reusing WS-5's regen + parity infrastructure. Pull one only when a cell's routing
(§6.9) points here and the higher-payoff workstreams are underway.

Entry: Stage-3 batch confirmed (its regen + parity infrastructure is reused).

External QB-props review intake (2026-08-27, cross-checked against house evidence): four
items admitted to this backlog — (a) stabilization-based per-feature EB weights, the
Tango/Carleton n/(n+M) phantom-observation form with M re-derived from our own split-half
data (house EB uses one global k on the normalization baseline only), paired with
reliability-as-feature (feed n/(n+M) into the σ head so thin-sample players widen honestly);
(b) completed / attempted air-yards totals for NFL QBs (aDOT already carries air yards per
attempt; the totals are absent and free from nflfastR fields) — NFL falsification-pilot
scoping applies; (c) rookie/zero-sample priors from draft capital as location *and* variance
inflator, with the KNN comp pool extended to pool distribution shape, not just level;
(d) per-parameter σ/ν regularization — filed under §8.2 #9(c). Rejected from the same
review: component decomposition (house smoke-test refuted it for yards — dependence-driven
booms), Johnson SU as a LightGBMLSS default (not in the pinned 0.6.1), and ZINB-by-default
(matches the house plain-NB verdict already).

1. **M-2 / B-2 — EWMA recency family (all leagues).** `Avg1/3/5` are high-variance tail
   snapshots; exponentially-weighted mean/std at 2–3 half-lives adds a continuous recency axis
   to the family that already dominates SHAP. In `_rolling_features` (leakage-safe by
   construction). Expect some EWMA columns to displace `Avg3/Avg5` — fine.
2. **M-3 / B-4 — schedule-derived fatigue.** B2B, 3-in-4, opponent-rest differential,
   travel/timezone — zero-scrape derivables from schedules already fetched + one new static
   stadium lat/lon/dome table under `src/sportstradamus/data/`. Order: NBA/WNBA/NHL first
   (schedule density), then NFL/MLB. The stadium table now has a tested consumer, NFL game wind
   (§6.6 D-4): it must carry neutral and international sites and the per-game status of
   retractable roofs.
3. **M-4 / D-3 — NBA/WNBA starter flag.** nba_api boxscores carry `START_POSITION`
   historically, but it is an actual, not a point-in-time fact: starters are confirmed only
   ~0–60 min before tip and the daily-lineups history keeps the final state (stamps −46 to
   +163 min from tip), so a backfilled flag leaks for any leg scored before confirmation and
   for training's noon-UTC read (2026-10-29 audit). Build it from forward capture of the
   Expected / Confirmed lineup states (§6.10 T2a) or restrict it to decisions inside the
   confirmation window (the official injury-report PDFs are out: owner 2026-11-11, §8.2 #0h item 8); emit starter flag + "starters missing" count.
   Both leagues in one PR. Expect hygiene, not edge: availability is priced at decision time
   (§3.4).
4. **M-5 / A-2 — comp-weight re-optimization with the stability gate.** Idle tooling exists:
   [`comp_feature_stability.py`](../../src/sportstradamus/scripts/comp_feature_stability.py)
   (YoY keep/transform/drop),
   [`evaluate_comp_features.py`](../../src/sportstradamus/scripts/evaluate_comp_features.py)
   (greedy add/remove),
   [`optimize_comp_weights.py`](../../src/sportstradamus/scripts/optimize_comp_weights.py)
   (differential evolution on Spearman). Run stability → evaluate → optimize per league; extend
   the optimizer to co-optimize K (currently min 5 / max 15–20) and the distance-kernel exponent
   (`1/(1+d)`). Spearman is in-sample to the comp objective — the arbiter is the §7.2
   deterministic A/B. Revert = restore prior `playerCompStats.json` (versioned).
5. **M-8 — the NFL small-n ablation (pre-registered; settles "too many features?").** 2–3
   small-n NFL cells from the g1-blocked volume five: full candidate set vs per-cell top-K
   |SHAP| (K ∈ {50, 100}) vs family-pruned, under `meditate --deterministic` at fixed HP, scored
   on the honest val→test gate row. **Decision rule, registered now:** adopt per-cell top-K only
   if it beats full on g1 `ci_lo` across the tested cells **and** survives a real-HPO confirm;
   otherwise record the verdict here and close the axis. Context: the no-filter rewire stands —
   70–92% near-zero-SHAP features is the expected signature of a healthy wide-candidate GBDT;
   the measured cost is wall-time, the small-n variance cost is a hypothesis. **Do not re-add
   global pre-train filtering.** The durable answer is addition discipline (the inert-revert
   rule), not subtraction; `feature_correlations.csv` feeds a redundancy audit — collapse
   |ρ| > 0.98 pairs only where one column is derived from the other by construction, and only
   through the standard A/B.

### §6.5 Stage 5 — Structural width fixes: blend rebuild (CLOSED this cohort — research-gated to reopen)

Entry: a cell where §6.1–§6.3 left the served predictive miscalibrated. **Structure changes here
alter the dispersion mechanism → `research-analyst` brief first (§8.2).**

**Status — both halves probed NO-GO for the current SkewNormal cohort; the blend is not the lever
at `w≈0.90`.** That NO-GO is **g4-scoped** (over-wide cells at `w≈0.90`); the g1-bound cohort is a
different failure and is covered by the `crps_1se` verdict below. The full narrative and citations
live in the references doc (Ship-75 sweep-era verdicts) and memory; the durable conclusions:

- **`crps_1se` blending slug — BUILT (research verdict, g1-bound cohort;
  [researcher_blend_weight_slug.md](../archive/researcher_blend_weight_slug.md)).** For cells that
  fail only g1 against a sharp book (NFL passing yards archetype: ci_hi 0.0060 vs 0.0050, g2–g6
  pass), the failure is CI width, not accuracy — `ci_hi(λ) ≈ λ²E[Δ²] − 2λE[Δ(y−½)] + 1.96λ·sd/√m`,
  zero at the book. The slug shrinks the fitted CRPS blend weight to the smallest grid value within
  one player-clustered paired-bootstrap SE of the argmin (forecast-combination-puzzle shrinkage):
  no-edge cells ride the book line, edge cells keep their weight (measured λ_1SE: passing yards
  0.02, completions 0.03, WNBA PTS 0.44, NBA MIN 0.65). Floor-weight caveat (2026-08-27 brief):
  the SkewNormal blend is precision-weighted, so a `w = 0.05` corner is *not* "95% book" — the
  served probability retained ~46% of the standalone model's departure from the book before
  `_BLEND_MODEL_SCALE_FLOOR` landed, and the floor caps (not removes) that seizure; read
  `model_weight` as a pool weight, never a probability-space share. `brier_line` and any ci_hi-minimizing
  objective are KILLED — assay-sensitivity leak, and Brier-at-line picks the same λ as CRPS anyway.
  A `crps_1se` ship buys coverage, not edge: `kelly_shrinkage = clip(BSS,0,1)` sizes it near zero —
  keep that valve. Cluster-count sensitivity makes NFL systematically more book-lean than NBA (by
  design). Gate note from the same brief: the ship gate reads `g1_brier_diff_ci_hi` (date-clustered, never narrower than the row bootstrap);
  the player-clustered `g1_clustered_ci_hi` is reported-only, and board-crossfit vs production-test
  g1 disagree by ~0.003 on the same cell (open question below).

- **Built + committed:** power (logarithmic) de-vig (favourite-longshot bias on asymmetric /
  anytime-TD lines, Clarke-Kovalchik-Ingram 2017) and the count-tail regularizer `_sanitize_book_ev`
  (caps `|μ_book − μ̂| ≤ K·SD` as p→1).
- **Fitting half (book-shape rebuild) — REFUTED.** The shape-borrow book-skew mechanism was built,
  A/B-refuted and reverted (marginal residual skew over-states the book's *conditional* skew;
  worsens g4/g2 even at w=0.9) — production books stay symmetric until the WS1 ladder accrues
  (`[[book_skew_shape_borrow_refuted]]`). A standalone book rebuild is decoupled from the served
  gate at `w≈0.90` and a context-conditioned `cv` scale law is 0% OOS (`[[book_distribution_audit_nogo]]`).
- **Pooling half (BLP + decoupled location/shape) — REFUTED this cohort** across two probes
  including an operator weight-challenge (low weights explored, 0/9 OOS gate wins) —
  `[[pooling_half_blp_nogo]]`. At `w≈0.90` the served predictive is already the model's and
  near-calibrated, so the beta wrapper has no decalibration to repair; over-wide cells are
  family/shape-bound → §6.6.
- The five `fused_loc` immaturities (parameter-blend ≠ density pool; symmetric book; linear-shrink
  skew; sharpen-only pool; no `p_book` noise) are documented in the references doc.
- **Pool operator (count location: geometric → arithmetic, or → precision-weighted) — KILLED
  cohort-wide.** The count branch's log opinion pool is the exact density-level LOP for a count
  family and is *not* mean-preserving (`μ_pool = μ_model·ρ^(1−w)`), which is the whole of NFL tds'
  Gate-6 deficit. Swapping it to arithmetic moves the served CITL *away* from 1.0 on 19 of 29 pooled
  count cells and costs NHL hits its `ship`; precision-weighting is strictly worse than the
  incumbent. The extra shrinkage is doing real calibration work wherever the model over-predicts.
  The location-vs-width and Gate-6-vs-Gate-4 distinctions are genuine — §6.5 had never probed
  location — but they do not rescue an operator change; they only mean nobody had measured it.
  **The corrector's stage order is the lever, and it lives in §6.1, not here**
  ([mean_corrector_stage_order.md](../archive/mean_corrector_stage_order.md),
  [researcher_count_blend_location.md](../archive/researcher_count_blend_location.md)).

**Reopen only for a genuinely over-wide cohort at `w<0.9`** (post-§6.6, or an NHL/MLB cohort),
re-probing per cohort — never generalize the NO-GO. **If reopened, the design is settled:** fit
`(w, α, β)` by **CRPS (+ a PIT-KS hinge), never PIT-KS** (PIT-KS overfits location for the decoupled
variant and generates the `[[deterministic_ab_g4_oversell]]` for the BLP); bounds `α,β∈[0.5,3]`;
**ship guard = the raw linear pool `α=β=1` must sit inside the CI** (the fitted beta must strictly
beat the un-warped mix OOS, else collapse to `α=β=1`, which must itself beat the scalar blend); XOR
with §6.1 Rung C per cell (both are monotone CDF maps — stacking double-fits the held-out PIT). Do
**not** substitute a raw *linear* pool (disagreement-driven widening degrades the KS/ECE gates —
Gneiting & Ranjan 2013), and **co-fit** the book-shape choice with the BLP / learned `w` on one
held-out objective (Ranjan & Gneiting 2010 Thm 1 — never sequence the two halves).

**Model/loss adjunct (research-gated, deferred behind §6.1 Lever 1 + Rung C).** The training-time
variance / soft-calibration regularizer (MMD-to-uniform-PIT, Chung 2021; `CRPS + λ·CumKL(PIT‖U)`,
Utpala & Rai 2020) is untried, not refuted — but Dheur 2023 finds in-training regularization does
not beat *post-hoc* on calibration itself, so the free moves (Lever-1 selection, whole-CDF Rung C)
come first. It is the genuine escalation only for a cell needing a properly-curved σ surface no
first-order CRPS trial can produce (LightGBMLSS's CRPS path sets the Hessian to 1).

**Acceptance:** `pit_ks` below threshold with g1 BSS drop ≤ 0.01 and g5 < 0.075, on validation,
before ship; an inference-path round-trip test for every new served object (§7.3). **If it fails:**
signal-starved → features (§6.3); genuine heavy tail → family (§6.6).

### §6.6 WS-3 — Family escalation: count wall + shape-bound (DPO and centered-SN both ship; shape-bound kickoff brief: [shape_bound_triage.md](shape_bound_triage.md))

Entry: a cell whose cheaper axes are recorded-tried (§8), or a whole cohort the sweep leaves at
the family ceiling. **This is the main funded build.** The two research questions are answered —
briefs `researcher_count_family` (R1) and `researcher_continuous_family` (R2) —
so this section carries the *verdicts*, not options. Each family is built against the Stage-0
distribution scaffold, then **swept via the registry over its residual cohort** (a family is a
grid axis, not a manual per-cell edit); pilots first, then registry entry → board run. Standing
research-gate still binds each new family (§8.2) — the R1/R2 briefs discharge it for the two
below; a third family needs its own.

**Build status — both families are landed code; the remaining work is verdicts.** The generic
registry carries SkewNormal, Mixture, ZINB, NegBin, and DPO base strategies (count cells sweep
8+4+4 corners; SkewNormal cells 24 via the `sn_param` axis),
`meditate --dist [auto|DPO|NegBin|ZINB|SkewNormal]` + `--sn-param [auto|direct|centered]`,
the exact-normalized **Double Poisson** (`double_poisson.py` + a torch-free numpy serve kernel;
the inverse-CDF `sample()` is mandatory — LightGBMLSS predict draws samples even for
`pred_type="parameters"`), the **centered-SN class** (`skew_normal_centered.py`; as-built γ1
response `0.99·tanh`, not R2's 0.9952 — at that rail the α radicand is ~4e-5, float32
cancellation exploded hessians and killed boosting in ~4 rounds; stabilization defaults L2 for
the same reason), DPO wiring end-to-end (pipeline / scorecard `DP_MU`/`DP_PHI` contract /
model_prob + persist `Model Phi` / analysis / dashboard deep-dive; `fit_dpo_weight` lives in
`training/calibration.py`), `sn_param` persisted per-cell (pickle + stat_meta + serve-side seed
read with a call-site pin — the offset_mode drift class), cross-family confirm, and live-path
integration tests for both families. Family-scoped integration checks passed at that milestone;
this section makes no claim about the campaign's still-pending authoritative repository-wide
final gates. The **full-cohort screen** (`sportstradamus admin count-family-screen --all-count`,
41 cells) routes **15 DP-mandatory (zero-deflated) / 8 hurdle-NB / 18 plain-NB** — the DP cohort is
far larger than the 3 pilots. *Resume gotcha retired:* `--resume` admits prior rows per row against
the current spec signature, controls, matrix SHA, structural split contract, and cross-fit
`eval_split` marker, so a family/axis or input change invalidates exactly the affected rows rather
than the cell; confirm, not resume, exact-compares the resulting split value. *Cohort-filter gotcha
retired:* `--dist-class` now filters **families**, not cells, and family admission is read from the
cell's own target (integer lattice, mean ≤ 50) rather than its meta `dist` — so integer-count cells
wearing `SkewNormal` meta (NFL receptions/targets/carries, NBA FGA, NHL sogBS) are searched by the
count families directly, with no pre-sweep `dist` flip. A count winner persists
`target_normalization=none` via `fixed_persist`.
Refs:
`[[ws3_phase0_count_screen_verdict]]`, `[[deterministic_ab_g4_oversell]]`,
`[[data_dir_under_package]]`, `[[breadth75_campaign]]`.

**Continuous — centered-parametrization SkewNormal (R2 verdict; ~2 sessions, zero serving delta).**
The headline diagnosis: the trained α-head is **frozen at ~0 on every SkewNormal cell** — raw
`SN_Alpha ≈ 0` after subtracting `skew_cal`, which **railed at the then-±3 clamp on 9–12/12
corners** of the yards/fantasy family (clamp widened to ±8 on 2026-08-26 per the §8.2 #0a
routing protocol — railed + g4-only cells re-confirm under the wider cap first). That is the α=0 Fisher-information singularity (Arellano-Valle & Azzalini
2008; Hallin & Ley 2014) live in production; the centered parametrization is the designed fix. New
distribution class with a closed-form (mean, sd, γ1)→(ξ, ω, α) map, γ1 response `0.99·tanh`
(as-built; see Build status for the 0.9952 float32 deviation),
centered seed, per-cell `sn_param` knob; `predict_dist` re-emits direct `loc/scale/alpha` so
`model_prob`/`fused_loc`/`get_ev`/scorecard are untouched (§7.3 "training-only" — byte-identical
round-trip test only). Build order: **(0) re-baseline the 5 decode-drift `model_stats` rows first**
(NFL receptions/targets, WNBA DREB/PA, NBA DREB — g4≈0.46–0.50 are decode-drift artifacts, not
model failures); (1) centered-SN + **pilots WNBA PA and NFL receiving-yards** (receptions rerouted to the
count board via the meta-dist input — see the second engine gotcha above; expect PA KS 0.088→0.03–
0.05); (2) riders on NBA FGA + NFL receiving/rushing-yards (retrains only); (3) **SHASH gated on
pilot evidence** (3–4 sessions, hand-rolled on the `skew_normal.py` pattern, n≳1000 cells) —
unbuilt; the two cells once routed to it, the WNBA DREB kurtosis class (+10.4 z) and NFL targets
(pure kurtosis), now ship on `DPO` and centered SN respectively, so SHASH takes only what the
§8.2 #0a routing protocol sends it (StudentT piloted NO-GO 2026-08-26). **skew-t deferred
indefinitely** (density embeds t-CDF; torch lacks `betainc`; SHASH δ<1 covers the regime). **Kill
(per cell, after calibrated-HPO confirm):** val PIT-KS gain <15% vs incumbent, or γ1(x) degenerate,
or g1 BSS drop >0.01 / g5 ≥0.075 = no-ship; 0/2 pilots ⇒ cohort → SHASH. Stacking: centered-SN
supersedes `skew_cal`'s role but the joint (c, s) stays as residual polisher; never carry a Rung-C
blob across a family swap; per cell max = parametric (c,s) **or** one monotone CDF map, never both
(enforced in `dispersion.step_calibrate_dispersion`).

**Count — exact-normalized Double Poisson (R1 verdict; ~3 build sessions + 1 pilot).** A repo-local
custom LightGBMLSS distribution mirroring `skew_normal.py` (torch `Distribution` + ~70-line
`DistributionClass`; autograd supplies grad/hess; no lightgbmlss fork). Natively **mean-parametrized**
(µ trees move only the mean — the property whose absence broke joint-ZINB) with **both dispersion
directions unbounded**; verified in-venv (normalizer = 1.000000, finite gradients, V/M 0.36–1.45 at
target means; the µ-vs-true-mean gap neutralized by exact-series mean decode + Newton inversion).
**Key finding — ZINB is a confirmed misroute on all 20 count cells:** `_data_driven_dist` escalates
on raw zero-rate >0.02 but measured zeros ≈ NB-implied on every cell (four are zero-*deflated*), and
**plain-NB — a one-line stat_meta `dist` edit — has never been tried on any of the 20.** That is the
cheapest lever in the cohort, now a registry family axis. **Per-cell screen (pre-build):** a
non-asymptotic zero test under the NB null → route {no-modification → plain-NB; inflation → hurdle;
**deflation → DP mandatory** (gates can't subtract zeros)}; escalation bar = Dunn–Smyth RQR variance
<0.70 + Poisson-GBM-tracks-top-decile-while-NB-compresses; then fit {plain-NB, hurdle-NB}×{crps,
pit_ks} + the DP arm on honest val→test PIT, cheapest passing corner wins, DP must beat the best NB
corner without g1/g5 regression. **Pilot verdicts (dates: §10):** WNBA TOV = **first DPO ship** — all 4 DPO corners board-pass
(best slack +0.122) while every NB-family corner dies g4; full-HPO confirm 5/5 → devel (BSS
+0.042, dispersion_cal 1.014 — the φ head fits dispersion natively, nothing left to calibrate).
NBA PF = all-16-corner kill: DPO posts best-in-family coverage (0.663 vs hurdle 0.769 / plain-NB
0.692, target 0.50) but closes only 15–39% of the central-50 gap and loses PIT-KS to hurdle
(0.083 vs 0.066); with g5 co-failing, PF's binding constraint is not family — routes §6.1/§6.2.
NHL points (low-mean 0.5 stress) shipped 5/5 (BSS +0.012, pit_ks 0.0153 vs the 0.083 NB floor —
low-mean ceiling thesis validated). The pre-registered kill rule is dead; DPO stays in
`_CLASS_FAMILIES`. Lesson: screen labels are weak per-cell predictors — the ship came from the
plain-NB *control* while the DP-mandatory pilot killed; the sweep decides, not the screen.
**W1 count boards (NBA, NHL, MLB — dates: §10):** NBA 6 cells → 0 board ships (FTM's lone
passing corner, hurdle +0.02, reverted at full-HPO confirm on g4 alone; TOV −0.300 kill); BLST +
OREB shipped via direct full-HPO re-earn. NHL 6 cells → 3/3 confirms shipped: blocked (DPO,
BSS +0.024), powerPlayPoints (hurdle-ZINB, BSS +0.449), shots (DPO, BSS +0.012); goalsAgainst
and faceOffWins killed. MLB 9 cells → 8/8 confirms shipped (doubles/hits/runs/singles/walks/
hits+runs+rbi DPO; rbi/total-bases NegBin); home runs + stolen bases all-corner kills. W2
reroute shipped NHL sogBS (DPO); W5 direct re-earns shipped NHL assists, MLB batter strikeouts,
NBA STL (all DPO). WNBA count board deferred — league already over target. Family tally across
the campaign: **DPO 14 ships, NegBin 2, hurdle-ZINB 1, joint-ZINB 0**.
Runner-up mean-parametrized CMP and rejected GenPoisson/Gamma-count/Tweedie rationale is in the R1
brief.

**Past families — model-class escalation (all §8.2-gated, pilot evidence first).** LightGBMLSS
binds four ways: a pre-committed closed-form family per cell; weak per-row gradient to the
scale/shape heads (why g4 is the graveyard gate); Fisher pathologies at singular points (the α=0
saga); one loss and round schedule shared by all heads. When a cell exhausts families, go
nonparametric on the axis serving actually needs: (1) **ordinal threshold stack** for counts — K
binary `P(X≥k)` LightGBMs + isotonic de-crossing = a family-free conditional PMF; serve only
needs `P(X > line)` at half-integer lines, and blend/push/mean/sims all work off the PMF; first
pilot on the count residual (PF-class cells). (2) **Mixture head** for continuous — check the
pinned lightgbmlss for Mixture support *before* any SHASH packet; a 2-component normal covers
heavy tails + skew + bimodality (blowout/benching regimes no single-mode family represents) and
likely supersedes the SHASH ask. (3) **Comp-weighted empirical PMF** as the cheap diagnostic: the
KNN player-comp machinery already exists — if the comp-empirical distribution *also* fails
coverage, the cell's problem is conditioning, not family; stop escalating families and route
§6.2/§6.3. NGBoost skipped (natural gradients fix an optimization disease we already stabilized);
global multi-task pooling across cells is the horizon item, not this push.

**Machinery simplification track (owner-adopted; no-regression rule — nothing lands mid-sweep).**
S1 *evidence-gated*: drop the dominated joint-ZINB sweep axis once the W1 boards confirm it never
wins a cell (ZINB grid 8→4 corners; the mode stays supported for pinned cells). Evidence through
the NBA + NHL boards: 132 joint corners on the board, 0 shipping, best slack −0.166 — MLB/WNBA
boards are the last word before landing. S2 DONE
(2026-12-01): `count_family_screen.py` and its admin command deleted (verdict delivered; labels
proved weak per-cell predictors). S3 *guard*: a knob-contract golden asserting stat_meta knob ↔ pickle
filedict ↔ serve-side seed parity — the offset_mode / sn_param drift class, caught by hand twice.
S4 **BUILT** (2026-07-19, commit 8c33d1f5): `dist_training_loss` persists per cell (stat_meta
field + meditate per-cell knob resolution); every swept axis now ships, so the ranks-only-corner
concept and its confirm/sweep machinery are deleted. Unblocks NHL saves (+0.011) and MLB pitches
thrown (+0.052), both previously skipped twice. S5 *post-campaign*: consolidate the per-family serve branches
(~6 files; DPO needed 9 sites) into one dispatch table in `helpers/distributions` behind the
existing parity goldens — family #7 becomes one registry entry plus its torch class. The
torch/numpy dual kernels stay as designed (serve-graph isolation).

**NFL popular-market re-baseline (record).** All four NFL popular markets once earned isolated
full-HPO artifacts with independent heldout six-gate passes (2026-07-20), superseding the old
“efficient-book kill” for passing yards and TDs and the Mixture-first route for the yardage
cells. It changed no `shipped` state: the passing-yards pass was superseded on 2026-08-27 (§10)
and the other three ship on later confirm recipes (§6.9). The record, which
`CONFIRM_EVIDENCE_CORNERS` cites for its passing-TDs corner, is
[archived](../archive/nfl_popular_market_rebaseline_2026-07-20.md).

**Research rationale.** Proper scoring keeps selection tied to the served distribution, while
calibration is pursued without discarding sharpness and randomized PIT handles discrete TD
outcomes ([Gneiting & Raftery 2007](https://doi.org/10.1198/016214506000001437), [Gneiting,
Balabdaoui & Raftery 2007](https://doi.org/10.1111/j.1467-9868.2007.00587.x), [Brockwell
2007](https://doi.org/10.1016/j.spl.2007.02.008)). Isotonic/PIT recalibration and the receiving
two-part maps follow the recalibration literature, with fold-held fitting used to avoid
in-sample calibration claims ([Ranjan & Gneiting
2010](https://doi.org/10.1111/j.1467-9868.2009.00726.x), [Henzi, Ziegel & Gneiting
2021](https://doi.org/10.1111/rssb.12450)). Forecast combination motivates the constrained
book/model pools but does not replace the repository gates ([Bates & Granger
1969](https://doi.org/10.1057/jors.1969.103), [Gneiting & Ranjan
2013](https://doi.org/10.1214/13-EJS823)). The decisive acceptance evidence remains the untouched
six-gate heldout, not a favorable validation screen.

**Structured integer follow-on — research-only, owner-blocked.** An exact pure kernel now exists
in `src/sportstradamus/helpers/integer_distribution.py`, with goldens in
`tests/golden/test_distributions.py`: it owns integer endpoints `F(y−1), F(y)`, seeded
randomized PIT, and mutually exclusive whole-/half-line `(under, push, over)` settlement. It is
deliberately **not production-wired** into training, scorecard, or serving. The owner must first
select one book/score contract: the recommended push-void conditional binary comparison with a
separately evaluated push, or a full three-category book/score contract. Until that selection,
there is **NO model pilot, heldout-outcome access, registry enrollment, `shipped` flip, or live
mutation**.

The two research-only preregistrations, `researcher_structured_count_transfer_20260720` and
`researcher_cross_sport_groupcdf_20260720`, permit only these conditional next slugs:

- NBA FGA: `nba-fga-role3-integer-affine-groupcdf-v1`, only after a fresh signature-checked base
  control remains g4-bound under exact integer parity.
- NFL carries: `carries-qb-rb-integer-affine-groupcdf-bookpool-v1`, only if its simpler registered
  full-HPO control fails; a control ship stops the first-ship branch.
- NFL receptions: `receptions-role-position-integer-two-part-groupcdf-fixedlinear-v1`, only as an
  incumbent S1/S2/S3 supersession experiment.

Applicability/support and a registered slug are not enrollment, and none of these three is a
production or live-state action in this campaign.

**Generic role registry (training infra landed).** The receiving role×position two-part corner
(`receiving-role-position-two-part-groupcdf-fixedlinear-v3`) is no longer NFL-locked. Its role
columns live in `training/role_specs.py` — one `RoleSpec` per continuous cell across NFL/NBA/WNBA/NHL
(MLB excluded), each a small market-appropriate pick (basketball `PACE × PCT_* × rate`; NFL
target/carry share × yards-per; NHL `Corsi × TimeShare × Shot60`); composites sum their components.
Positions are **league-wide** (one roster per league, mirroring `Stats.positions`); the context
builder tiers only the codes a market actually fields, so a QB-only cell tiers just QB and receiving
just WR/RB/TE — NFL receiving stays byte-identical. The corner enrolls via `role_registry_gated`
applicability, so the board sweep can now search the method on all 43 continuous cells; nothing
ships without the six gates. Serving (`model_prob`) resolves each cell's role spec with
`role_spec_for(league, market)` and fails loud only on a cell with no registered spec or a
non-SkewNormal one, so a non-NFL ship needs no serve-side change. The two structural heads share
one engine in `training/group_conditional_cdf/` (`fit_two_part_groupcdf` /
`fit_affine_groupcdf`); the pickle carries the fit under
`structural_calibration`.

**Small-sample / hierarchical layer (the NFL wall), cheapest-first.** Partial pooling dominates at
n ≈ 300–1000/group (Gelman & Hill 2007). (a) **EB-shrink the distributional parameters** per player
toward a per-position mean, cross-validated — stays in the LightGBMLSS stack. (b) **TabPFN v2
head-to-head** on the small-n cells (Hollmann 2025; ≤~10k rows), recalibrated through the PIT gate —
try before the full hierarchical build; GBDTs stay the backbone. (c) **Hierarchical-Bayes** only if
(a)+(b) fall short.

**Per-position model split (T11, NFL)** where eligible-position marginals diverge materially
(rushing-yards QB ~19 vs RB ~37); selective, min-row guard + pooled fallback. **Monotone priors**
(`monotone_priors.json`) for NFL small-n volume cells — only priors with mechanical meaning.

**Research-brief-flagged feature items — settled by the 2026-10-29 information audit**
([`archive/researcher_information_audit.md`](../archive/researcher_information_audit.md); the §8.2
research-first trigger is discharged for C-3, L-3, D-4 and D-5). **C-3** line-movement &
book-disagreement: NBA/WNBA KILLED (−.056 logit (.095) / −.021 (.375); calibration flat across
dispersion); NHL research only (era mismatch: backfill paths are two stale points, full paths only
from 2026-07); the NFL few-book overconfidence of the consensus (calibration slope .40 / .48 / .69 /
.96 at 1–2 / 3–4 / 5–7 / 8+ books) routes to the I6d book leg. **B-5** missing-value semantics (both
`fillna(0)` sites, one PR — parity rule) is not an information source and stays open. **L-3**
injuries/inactives + usage vacuum: NBA/WNBA hygiene, not edge (priced at decision time; the leakage
boundary is in §6.4 item 3; WNBA forward-only from May 2027); NFL KILLED. **D-4** weather: NFL game
wind is the one grade-B input, and it passed the one-day point-in-time pre-test 2026-10-30
(`~/backups/sportstradamus/2026-10-21-live-gap-2/research/wind_pit_reads/VERDICT.md`: Open-Meteo
forecasts at the outdoor 2022–25 games, residuals built as the audit's r09b / r09c with only `wind`
changed; one-sided, windy = forecast ≥ 15 mph averaged over the kickoff hour and the next three)
against the pre-registered bar of passing ≤ −6 pp and passing + receiving ≤ −3 pp at p < .05 (kill
at > −3 pp or p > .20): the short-lead arm pooled 2022–25 reads passing −14.2 pp (Welch p .034, 23
windy / 744 calm games), passing + receiving −7.7 pp (p .005) and dose-response ρ −.084 (p .010);
the day-1 arm 2024–25, the decision-time-honest read for picks placed the day before, reads −21.7 pp
(p .003) and −9.3 pp (p .007) and clears the bar on its own. The build is a new lane, not
live-gap-2: a 2–3 day build (the M-3 stadium table, for which `wind_pit_reads/stadiums.csv` spells
the 31 outdoor / open sites as nflverse 2022–25 does while the 2026 rows rename seven — Highmark
Stadium, EverBank Stadium, Huntington Bank Field, Northwest Stadium, Tottenham Hotspur Stadium,
Estadio Banorte, Maracana Stadium; a `weather` collector snapshot per prophecize run; the feature
carries the continuous forecast wind as of strictly before the decision, not a ≥ 15 mph flag,
because the 4-hour grid mean selects stronger systems than nflverse's single reading and the
dose-response holds on both arms; dome → 0, missing → NaN) and the NFL rebuild. Live acceptance Nov
2026–Jan 2027 needs no code (both APIs return the as-of forecast afterwards): passing and receiving
Unders at ≥ 15 mph ≥ .546 with a game-clustered 90 % lower bound > .50 after ≥ 10 windy games and a
residual against Underdog's close ≤ −3 pp; kill at ≤ .50 or > −1 pp. Plan on half the measured
effect and 15–20 games a season. Open-Meteo confirmed 2026-11-11 that the
owner's use fits its free tier (no licence under the call cap), and the owner approved the
collector that day for every outdoor and retractable-roof NFL and MLB venue: every prophecize
run, forecasts at least four days out, and the archives for training (§8.2 #0h item 8). MLB
weather is priced, and the 2026 replication kills the wind-out term
(`~/backups/sportstradamus/2026-10-21-live-gap-2/research/information_audit_reads/mlb_rep/VERDICT.md`:
home runs +0.48 pp per 5 mph out at date-clustered p .349 on 21,335 props / 138 dates, against
2025's +.64 pp, z 2.0; temperature was n.s. in 2025 and reads +0.87 pp per 10 °F at p .029 in 2026
on game-time actuals with no pre-registered bar, so any temperature read needs its own bar on an
unseen season); indoor leagues n/a. **D-5** referee/umpire: the MLB umpire strikeout tendency (grade
C on 2024: batter K +.68 pp per SD, z 2.1; pitcher K +0.044 (0.032) logit per SD = +1.10 pp at p =
.5, z 1.4, n.s.) fails its 2026 replication — pitcher K −1.08 pp per SD at clustered p .254 on 3,259
props / 143 dates — so with both pre-registered terms above p = .20 the verdict is KILL: no umpire /
park-weather feature build for the 2027 MLB cells; referees elsewhere parked.

### §6.7 WS-2 — MLB + NHL post-GO grind

Entry: D1 and D2 are GO (2026-07-09, roadmap v3 §7), so both leagues train and ship through the
normal gates; the per-league activation detail stays in
[`mlb-nhl-activation.md`](../archive/mlb-nhl-activation.md).

**Reality (re-derive counts from §3).** Both leagues are live and `--confirm` holds no league back
(the activation guard was removed in 5.1), so their withheld cells walk the §6 operating loop like
any other. Their book-honesty
repair is done (§3.2), so a g1 failure there grades against a real book, bar the .5-priced rows
of §8.2 #0f.

MLB/NHL are also not "efficient cells with nothing to learn" — they are starved of inputs (raw
`stat_types`: MLB 13, NHL 14, vs NBA 138; ~100–120 matrix columns vs ~460–480). Closing that
input gap is the parity build:

1. **L-1 / D-1 — MLB statcast breadth (the MLB parity centerpiece, XL).**
   Barrel%, exit velocity, xBA/xwOBA, hard-hit%, whiff%, chase%, pitcher
   arsenal/usage/velocity — free, historical, event-dated, so point-in-time aggregates are
   leakage-clean by construction. The plumbing exists: the `sportstradamus fetch savant`
   collector and `StatsMLB`'s `_join_fp_player_features` / `_join_fp_team_features` hooks. What
   is left is data: the endpoint catalog ships empty and the join schema (`_SAVANT_PLAYER_KEY_COL`
   and its kin in `stats/mlb.py`) is unpinned, so the hooks return nothing and MLB features stay
   gamelog-only until both are pinned from a real capture
   ([`baseballsavant.md`](../baseballsavant.md)); then extend `stat_types`.
2. **QW-3 / C-1 — MLB batting order reaches the matrix (S).** Today it cannot: the gamelog
   stores `battingOrder` and `starting batter` per row, but `_join_defense_and_parks` overwrites
   `Player depth` with `Player position` for MLB before `get_stats` returns, so no MLB model
   carries batting order. The lever adds batting order as its own column (keeping the position
   flag).
   Document the skew: training sees the realized same-day lineup, live sees announced-or-mode.
3. **A-3 / L-2 — time-gated MLB comps (depends on L-1).** The one documented open comp leakage.
   Every other league's `_compute_comps` bounds its pool by `target_game_date`; `StatsMLB` has no
   override and reads the Savant affinity CSVs `StatsMLB.load` loads
   (`affinity_pitchersBySHV_matchScores.csv`, `affinity_hittersByHittingProfile_matchScores.csv`),
   which are current-state only, so `Stats._ensure_comps` hands every training gameday the same
   today-state pool. The fix needs historical baseballsavant exports. Build MLB comp profiles from as-of statcast aggregates, add an
   MLB block to `playerCompStats.json`, retire the affinity CSVs to cold-start fallback; extend
   the comp week-gating tests.
4. **M-9 / D-2 — NHL foundation: goalie quality + xG breadth (greenfield).** The scraping
   already exists (dobbersports predicted goalies → `upcoming_games`, `opponent goalie` per
   gamelog row, MoneyPuck CSVs pulled); the gap is **joining** opponent-goalie SV/GSAx features
   into the matrix and widening skater/team `stat_types` with MoneyPuck xG aggregates. Validate
   NHL comps (machinery + `playerCompStats.json[NHL]` exist). **Greenfield rule: start lean** —
   there is no incumbent baseline, the first scorecard IS the baseline; do not import NFL-width
   column counts without SHAP evidence. **Goalie half deprioritized (2026-10-29 audit):**
   opposing-goalie GSAx is worth at most 0.7 pp per SD against the model and −0.4 pp (SE 0.3)
   beyond the decision price even with the actual-starter leak, the NHL API publishes no projected
   starter, and vacated time on ice from scratches reads ≈ 0; the xG half is untested.

Anti-drift guard: foundation leagues have slower feedback while refinement leagues confirm fast —
hold the equal-effort budget (§4) so effort does not silently flow to wherever feedback is
quickest.

### §6.8 Stage 8 — D5 → the Ship-90 rung

Entry: §1 Ship-75 targets met on a fresh scorecard (run the §3 block — never prose).

Ship-90 is the same operation at a higher bar (NBA ≥ 19/21, WNBA ≥ 17/18, NFL ≥ 18/20) — the
lever stack does not change; the remaining cells are by construction the ones that resisted the
most axes. The session's job at this stage is the **D5 decision packet** for the owner
(roadmap v3 §7); the owner flips the rung. The packet contains:

1. **Standings + resistance map.** Per-league fresh scorecard; for every still-withheld cell,
   the axes tried and verdicts (§8 records) — the Ship-90 queue is ordered by what is *left*
   per cell, mostly §6.5/§6.6 structural items by then.
2. **Gate-tightening proposal (owner-only).** Candidates: G2/G3 z-bound 0.5 → 0.3; G5 ECE
   0.075 → 0.05. Decide tighten-early (forces some Ship-75 graduates back into queue) vs
   tighten-late. **Before proposing any tightening, run the profit-sim**
   (`strategies/profit_sim.py`, the dashboard Receipts surface's simulator, over resolved
   history): are profitable cells currently locked out that tightening would lock out harder?
   Never tighten on aesthetics.
3. **Live-drift readiness.** By D5 the Gate-2 soak archive should hold months of live per-cell
   metrics (`data/runtime/live_metrics_per_market.parquet`, 7d/30d windows) — report whether
   drift/regime detection (e.g., league-wide 3PA trends) is signal-worthy yet.
4. **Branch-ladder question.** Ship-75 ships per-cell from research → devel via a worktree branch. If
   Ship-90's tightened gates need a more disciplined staging pipeline, the `devel-foundation`
   buffer branch is the named option — owner decides.
5. **Inference-cost check.** Per-cell calibration objects accrete (pickle keys: `temperature`,
   `dispersion_cal`, `skew_cal`, Rung-C maps, BLP coefficients…); measure `prophecize` load
   time before the rung adds more.

Out of scope at any rung: changing the LightGBMLSS framework upstream; adding new leagues
(MLB/NHL have their own activation lane); replacing the GBDT base learner wholesale (until the
full §6 ladder is exhausted on every cell — not the case while zero cells are matrix-exhausted).

### §6.9 Per-league routing

Read routing from **both** the offline board (§3 board rollup — where predictive shape is wrong)
and the live lifecycle (`sportstradamus ship graduation` — what actually earns), not counts alone.
Per-cell gate numbers and current candidates: `model_stats.csv` + the sweep board; live
graduation/demotion: `sportstradamus ship graduation`. A demotion is a §6.10 (WS-1) input, not
automatically a routing verdict — the benchmarks disagree (§3.3), so a book-BSS demotion is
reconciled there before it reorders a queue.
What follows is the durable routing — which lever classes plausibly flip which cell classes — not a
snapshot.

#### NBA — comfortable

- **Calibration (§6.1) / sweep (§6.2)** on the Gate-4-only cells (snapshot examples: DREB,
  FG3A, FGM, FTM, STL, TOV; AST shipped via the centered normalization, MIN and RA via the
  scale fit).
- **Rung A then Rung B (§6.1)** on the g2-bias + g4 cells (FGA, fantasy-points-prizepicks).
- **Features (§6.3)** on PF (g1+g5 — the one genuinely hard NBA cell; also a D-5 referee
  candidate, last). The §6.6 DPO pilot confirmed family is not PF's constraint.
- **Free re-earns:** BLST + OREB hold `ship=True` all-six-gate rows while `shipped: withheld` —
  a fresh confirm re-earns the flip; queued in the breadth waves (`[[breadth75_campaign]]`).
- Verdict: five of the seven calibration-class cells clear the target; FGA/FP/PF are backups,
  not load-bearing.

#### WNBA — achievable

- **Free promotes** banked (§6.0 sweep — BLK, FG3M, TOV shipped 2026-06).
- **Calibration (§6.1) / normalization (§6.2)** on the Gate-4-only cells (snapshot: AST, BLST,
  DREB, FTM, OREB, PTS, RA, REB, fantasy-points-prizepicks); cells the calibration axis can't
  reach route to `centered_additive_mean10` in the sweep — current candidate status is the sweep
  board, never an in-sample floor.
- **Features (§6.3)** on STL (g1 edge). Small-n caveats: half NBA's games — EB-shrunk feature
  variants preferred, affine ROE over isotonic (§7.4.9).
- **Live-demotion cross-ref (§6.10, WS-1):** the live soak demoted PTS/REB/PA/PR/FGA on 30-day
  book-BSS, yet recent recorded picks on the *app line* hit ~64–67% including the demoted cells —
  the benchmark disagreement (§3.3). Do **not** re-route a demoted WNBA cell to a family/feature
  build on the demotion alone; WS-1 reconciles book-BSS vs app-line profit first (owner packet).
- **Count-family (§6.6 Double Poisson) / centered-SN** on the shape-bound residual (BLST/FTM/TOV
  count; DREB/PA shape) once the family lands — WNBA sits at 14/18 (target met; MIN shipped via
  the cdf_recal mechanism, 2026-08-28).
- Verdict: six of the eight realistic calibration/normalization cells.

#### NFL — the binding league, with a real failure mode

- **Popular-market status:** passing TDs, rushing yards and receiving yards ship (`devel`);
  passing yards stays withheld, and its lane is [nfl-ship15-recovery.md](nfl-ship15-recovery.md)
  §5. Re-derive release state from §3; the 2026-07-20 re-baseline
  ([archived](../archive/nfl_popular_market_rebaseline_2026-07-20.md)) is a record, not the
  current state.
- **Board/confirm seam:** the generic `StrategySpec` registry, exact controls/corner/matrix/split
  identity, confirm artifact parity, and scorecard validation are implemented without NFL-yard
  branches in board/confirm. Serving dispatch begins only from the centrally validated selector.
  The final focused regression suites passed 431 tests, and real deterministic registry smokes
  returned receiving/rushing SHIP 6/6 with exact model/CSV identity and unchanged protected
  production hashes. The authoritative-run status and remaining unrelated runtime invariant are
  recorded once in §6. The NFL cells now ship through this seam's normal confirm walk (§10); an
  isolated pass outside it stays evidence, never enrollment or a live-state change.
- **Residual ladder:** apply §6.1 calibration → §6.2 normalization → §6.6 family/structural head →
  §6.5 blend only to still-failing cells. The broad §6.3 raw-feature build remains demoted for the
  audited volume cohort; use only pre-registered targeted interactions or the QB/RB/role structure
  supported by clean validation. Never infer enrollment from conditional OOF, deterministic
  screening, or a quarantined full-HPO artifact; normal board/confirm and lifecycle controls remain
  binding even after an isolated heldout pass.
- **Book state (audited): the big-7 book is real; the blockers are code-side.** The July archive
  repair already re-priced attempts/completions/passing-yards etc. — their brier_book ≈ 0.250 is
  a sharp book the model honestly loses to, not a coin flip. The Odds API has zero NFL prop
  history before 2023-05-03 and post-cutoff refetch resolves to different entity names, so
  further paid backfill is a dead end (probe-verified). Honest-g1 blockers, all code-side:
  (a) **bookless cells** (qb-yards, qb-tds, yards, targets, sacks-taken, passing-first-downs,
  rushing-tds, receiving-tds): the 2026-09-29 owner decision superseded the coin-flip ruling —
  Gate 1 scores sportsbook quotes only, a DFS-only cohort is the `pickem` class, and a cell
  with no sportsbook rows is book-less (Gate 1 blank ⇒ pass, gates 2–6 decide);
  (b) synthetic and `pickem` rows never enter Gate 1 (`gate_probability._priced_rows` scores
  `QuoteAuthenticity == authentic` only); (c) **tds ev-clamp bug — FIXED**:
  the population zi (0.777) refutes every quoted-star tds price (selection: books quote likely
  scorers), so `get_ev` clamped and confer persisted ev = 5×line on all 20,840 rows since
  2026-06. Fix: the moneylines parser stores a NULL ev + shape-free quote for gate-refuted
  prices (`_event_player_props`; both live confer and vigil route through it; the DFS
  clamp semantics stay pinned); the poisoned evs are NULLed in the archive (quotes kept) and
  the tds matrix purged pending regen; (d) count-cell book decode round-trips ev→odds through
  drifting cv/zi — the matrix build should read the WS-1 `under_prob` column directly (true for
  native rows only: a migrated row's `under_prob` carries the 06-28 decode, §8.2 #0f). Seed-row
  cleanup applied + matrices swapped from `staging_nfl_book_repair/` (`[[breadth75_campaign]]`).
- **At-market information (R3, honest-receipts lane).** Within cell, the NFL models carry no
  information beyond the market: logistic encompassing b_model is .03 (.04) offline, ≈ 0 at every
  distance from the booster's training cutoff, and −.03 (.16) live. g1 passes every NFL volume cell
  and cannot see it. Part of the live deficit is serve-path feature parity (worst: completions,
  receptions, interceptions, qb yards); the rest is absent information. The matchup leak and
  booster staleness are ruled out. NFL information work is accepted on fixed-effect encompassing at
  the decision-time reference plus the tail scorecard, after the parity repair and after the count
  quote is levelled ([honest-receipts.md](honest-receipts.md) §6, I6e then I6d).
- For any cell the model can't improve: lean harder on the book in the blend — rides the sharp
  line, ships if calibration holds. No cell is shelved (§8); never loosen a gate.

#### MLB / NHL — live; the foundation build continues

Feature foundations are §6.7; D1/D2 are GO, so both leagues ship through the normal gates. Feature
targets: MLB hitter volume markets (batting order), Ks later (umpire); NHL goalie SV + skater
shots/points.
Book-less MLB cells (pitches-thrown, both fantasy) have no sportsbook rows, so Gate 1 is blank
⇒ pass (owner decision 2026-09-29; DFS-only cohorts are `pickem`); the continuous/centered-SN
board is still their ship path, on gates 2–6. MLB count matrices
are the fattest in the system (55–65k rows); sample size is not MLB's blocker.

### §6.10 WS-1 — Live alignment (Priority 1)

The highest-payoff workstream: the offline gates certify **deployable**, but the live evidence
says the deployable→profitable gap — selection, sizing, and *which benchmark you optimize* — is
now the binding constraint (§3.3). Read live from recent windows, reconcile the benchmarks, and
fix selection/sizing in the replay harness before any code change.

Entry: recorded-pick history exists (the §3 recorded-picks probe). **Footprint (§5):**
`strategies/kelly.py`, `strategies/profit_sim.py`, `data/runtime/*.parquet` (read-only). The
**Gate-2 thresholds in `graduation.py` are owner-only** — WS-1's benchmark findings become a
decision packet, never a session edit.

1. **Era-aware profitability read.** Never aggregate the whole history (it mixes model
   generations). Segment by model era and read recent windows. Era attribution comes from the
   model-version stamp (`model_version = yyyymmdd.norm-slug.sha8`, set at train time by
   `model_pickle._model_version` and written onto every scored offer as `Model Version`, so it reaches
   `history.parquet`). Rows from before the stamp (2026-07-09) carry none: approximate their era
   with the per-cell **calibration fingerprint** `(Dist, CV, Temperature, Disp Cal, Step)` +
   `stat_meta.json` git flip dates (the one-shot command that wrote them to
   `history_eras.parquet` was removed in 5.1: nothing read the file).
2. **Benchmark reconciliation (the core finding → owner packet).** Three benchmarks disagree
   (§3.3): app-line hit rate (the money), sharp-book BSS (the graduation criterion), CLV. The five
   demoted WNBA cells hit ~67% on app lines while the book-BSS soak demoted them. **Autopsy each
   demotion** — is Gate-2's book-BSS criterion mis-aligned with app-line profit? — and **re-check
   weak-edge adverse selection** on the *recorded-pick* era (older mixed-era aggregates showed
   bottom-decile ~37% vs ~50% predicted). The output is an owner decision packet against the
   owner-only Gate-2 thresholds, never a session flip.
3. **Selection/sizing fixes, replay-validated first.** Validate every change in
   `strategies/profit_sim.py` (replay over resolved history) **before** touching code: an EV
   threshold by decile, selection-aware shrinkage in `strategies/kelly.py`, a CLV / time-decay
   discount. Ship the config change through `/tidy` + a worktree branch fast-forwarded to `devel`.

**Where this stands (honest-receipts lane).** Step 1's era-aware read is `realized.py`: posted
sides at the platform payout, split by Model Version. Of step 3's candidates, shrink-to-book and the
selection-aware trust layer are both killed (§3.4). What remains of the selected-tail gap is
selection on disagreement, not sizing (§8.2 #0e), so judge any further change on the tail scorecard
and the Receipts recommended cohort, at like version ages. Post-decision line movement does not cause
the live gap (2026-10-29 audit; 1,182 recommended 1.83 legs since 10-09: platform −0.34 pp [−0.50,
−0.21], books −0.14 [−0.44, +0.08], 84–99 % of legs unmoved); the pre-decision fade (−1.01 pp, a third
of legs, hit .493 against .568 when the price had moved our way) is #0e's price-path face and stays a
report-only diagnostic. Two pre-registered WS-1 monitors wait on the forward capture of §6.4 item 3:
**T2a**, the news guard — recommended legs whose game saw an Underdog suspension or a teammate's move
to Out / Doubtful within 3 h before the decision, against the rest; read at ≥ 300 flagged legs (about
2027-01-15); accept a hit difference ≤ −4 pp with a 90 % date-clustered interval below 0, which yields
an abstention proposal for the owner, not a session change; re-read at 600, kill if not accepted —
and **T2b**, popularity: outcome ~ logit of Underdog's implied p + lobby `entry_count` z,
date-clustered, ≥ 5,000 legs; accept |coefficient| ≥ 2 pp per SD at p < .01 with the same sign in
both halves; expected to fail.

**Kill:** replay too confounded to adjudicate → a pre-registered **live A/B via the sim-bettor
ledger** (roadmap D6). A serving-side *mechanism* implicated (not just sizing) → `research-analyst`
brief first (§8.2 — live serving-distribution changes are research-gated).

### §6.11 WS-4 — Ladder / tail calibration + D3

The product-EV surface where calibration pays off directly: alt-line ladders and the right tail.
Copula research is **done** (R3 brief
[`researcher_copula_stage0.md`](../archive/researcher_copula_stage0.md)).

- **Rivals — retired 2026-09-10.** Underdog dropped the product (owner; Ladders replaced it), so
  the `P(A−B>k)` difference-pricer once homed in `dfs-products` stage 1 is moot; this track keeps
  the tail/ladder read below.
- **Ladder / tail read (query, not build).** The `ladder` table holds **15.5M historical rungs
  across all five leagues**: MLB 7.0M (18 markets, 4 alt-enriched: hits / total bases / home runs
  / pitcher strikeouts), NBA 4.2M (PTS/REB/AST/FG3M alternates, 2024-10→2026-06), NHL 3.5M (7
  markets, 2023-10→2026-06), NFL 523k (yardage + receptions alternates, two seasons), WNBA 314k.
  MLB/NHL additionally carry a **close-layer dual snapshot** (`observed_at` 23:00,
  beside the 01:00 feature layer; training reads it for games starting at or after 00:00 UTC under
  the start-minus-1-h quote rule, 2026-11-20) over their core windows — open→close movement and
  CLV are computable per slot (C-3's raw material; the feature build stays §8.2-gated). The
  standing tail read on `g4_tail_pit_ks` + central50/80 is runnable at scale, and the
  §6.5-deferred ladder-lift re-test (book-CDF fit on real rungs, previously blocked on an empty
  ladder table) is unblocked.
- **Selected-tail read (honest-receipts R3).** The recommended-leg overstatement is not a
  tail-shape or rung-decode defect: 75 % of the gap sits at |z| < 0.5, and `Market Prob` decoded
  from the consensus agrees with real sportsbook rungs (MAD 2.4 pp; log-loss difference +0.003
  [−0.003, +0.009]). The one calibration item with a measurable effect was the `0.01·(T−1)²`
  penalty in `_brier_temperature_loss`, which the temperature fit no longer carries: replayed
  over all 78 served cells it flips no gate verdict, and it lowers the recommended-leg gap on
  the tail scorecard by about 3 pp at a log-loss cost on the alternate rungs of four NFL cells.
  Each cell picks it up at its next `meditate`; the retrain check and the reversal rule are in
  [researcher_temperature_ridge.md](../archive/researcher_temperature_ridge.md) §5.
- **Parlay dependence (copula) — R3 verdict.** Gaussian copula default; **t-copula only as a
  tested branch** (adopt iff pooled exceedance-Spearman clears a simulated Gaussian null in both
  tails AND pooled pseudo-MLE with one ν per league gives ΔAIC≥10, ν̂≤15 — never per-pair ν). EB
  shrinkage is **two-level hierarchical in Fisher-z** (team → pair-type mean → 0), not the
  incumbent's shrink-thin-pairs-toward-zero (a bias against the lane's own edge). Reuse
  `correlate.py` (`residualize_gamelog`, the cache, matmul Spearman, `2·sin(πρ_S/6)` remap,
  `_nearest_psd`). **Census script** `census_parlay_pairs.py` (read-only Sonnet task over the
  `{LEAGUE}_corr.parquet` caches); **kill rule: a league is viable iff ≥15 fit-eligible pair-types
  reach N≥300.** PIT source = re-score holdout rows through the production pickle + serving decode
  (randomized PIT for discrete/hurdle), same-game grouped by (Player, Date). **Stage acceptance:**
  (1) per-cell randomized-PIT KS p≥0.01 to enter, ≥90% of shipped cells p≥0.05, >30% failing ⇒
  kill; (2) OOS joint log-lik ≥+0.01 nats/pair vs independence (block-bootstrap CI>0) AND >0 vs
  incumbent; (3) decile joint-reliability gap ↓≥20% vs incumbent, parlay Brier not worse.
- **D3 packet:** all three inputs exist — breadth (at least two leagues at target; re-derive from
  §3), the stage-0 copula brief, and sleeper-parity (stages 0–4 merged to devel 2026-07-14,
  `b9f8a95e`) — so starting [`parlay-dependence.md`](parlay-dependence.md) is the owner's D3 call
  (roadmap v3 §7).

## 7. Working rules

### §7.1 The bar — six gates, lifecycle, supersession

Full thresholds, rationale, and the tighten/loosen procedure live in
[`../ship_gate.md`](../ship_gate.md) (canonical; owner-only). Convenience snapshot of the six
first-ship gates:

| # | Gate | Statistic | Threshold |
|---|---|---|---|
| 1 | Brier vs book (non-inferiority) | date-clustered paired-bootstrap 95% CI of `(p_model−y)² − (p_book−y)²` | `ci_hi < 0.005` |
| 2 | Star σ-match | `\|mean(Blended_EV) − mean(Result)\| / std` on top-mean decile | `z < 0.5` |
| 3 | Bench σ-match | same on bottom-mean quartile | `z < 0.5` |
| 4 | **PIT-KS calibration** | `KS(randomized-PIT, Uniform)` of the predictive CDF | `pit_ks < max(0.05, 1.358/√n)` |
| 5 | Equal-mass debiased ECE | 10 equal-mass `p_model` bins | `ece < 0.075` |
| 6 | **Anti-shrinkage** (all cells; OR of 3 one-sided legs) | (a) recent-form `Σ Blended_EV / Σ Mean10` stable top-MeanYr, anchored on `corr(Mean10,Result)` w/ 0.58/0.52 hysteresis; (b) CITL-under `Σ Blended_EV / Σ Result` same stars, every cell; (c) over `Σ Blended_EV / Σ Result` bottom-MeanYr, count/ZINB, guarded `mean(Result)≥1` | recent `star_hi ≥ star_ref − 0.03` (`star_ref` measured per league); CITL `citl_hi ≥ 0.97`; over `over_lo ≤ 1.03` |

Gate 4 is the load-bearing one: `pit_ks = sup|F_model − F_true|` **is** the worst-case alt-line
mispricing, and the randomized PIT (Brockwell 2007) is exactly Uniform under calibration for
count *and* continuous families, so one threshold spans both. Report-only companions name the
*direction* a KS scalar can't: `central50_coverage` / `central80_coverage` (below nominal ⇒
predictive too narrow), `g4_tail_pit_ks` (alt-over wobble), `g1_has_edge`, `betting_active`, and
the retired IQR ratio survives as `g4_iqr_ratio`. Advisory diagnostics worth adding (report-only,
never a gate): Anderson-Darling PIT (tail-weighted), conditional/stratified PIT-KS (by
mean-decile / blowout / position / home-away), the non-randomized PIT for the count head, and a
CRPS reliability decomposition (Arnold et al. 2024).

**Lifecycle.** Six offline gates (Gate 1) certify a first ship → `shipped: "withheld" → "devel"`
(one-line `stat_meta.json` edit; production tracks devel) → live Gate-2 soak over the 30-day
graduation window → `sportstradamus ship graduation` classifies {not-shipped, in-test, graduated,
demoted} → the monthly
`gate status` stage of `reflect` promotes graduates to `main` via PR. Demotions flow back the same way — but a
Gate-2 **demotion is a §6.10 (WS-1) input, not automatically a routing verdict**: the soak keys on
sharp-book BSS while the money is the app line, and the two disagree (§3.3), so reconcile a
demotion in WS-1 before it reorders a queue. The Gate-2 thresholds in `graduation.py` are
**owner-only** — a reconciliation becomes a decision packet, never a session edit.

**Supersession (Tier 1).** A *baselined* (already-shipped) cell never re-ships on a fresh 6/6 —
the candidate must beat the incumbent via `supersede.supersede_verdict(baseline, candidate)`:
**S1** candidate clears the 6 gates standalone, **S2** paired Brier CI lower-bound > 0, **S3**
paired Kelly-Sharpe Memmel-z > min. All three → SUPERSEDE (swap the strategy in
`stat_meta.json`); any fail → HOLD. The S2/S3 asymmetry is deliberate — it stops strategy-churn
on noise. First-ships use Tier-0 absolute gates only. CLI:
`sportstradamus ship scorecard --baseline … --candidate …` (both sides full-HPO,
row-aligned test dumps). That bar now holds only tier-U cells: a cell with 20 game dates of
priced validation rows picks its recipe, first ship or supersession, by rule PR-1 (gates as
eligibility, a shrunk priced contrast with the incumbent or the book, a margin, a test-half harm
guard; [`../ship_gate.md`](../ship_gate.md), "Recipe choice on priced rows"). The blend-weight
floor is retired with it.

### §7.2 Feature validation protocol (every §6.3/§6.4/§6.7 item)

1. **Leakage test first.** Extend
   [`test_meanyr_mean10_leakage.py`](../../tests/test_meanyr_mean10_leakage.py): temporal
   features assert strict `<` date visibility; as-of/external features assert the training value
   is reconstructable from data observable at `game_time − TRAINING_LOOKBACK`.
2. **Train/live parity test per batch** (the §6.0.4 harness). Paired surfaces change in one PR —
   the two fill sites, any new context column's historical + upcoming branches.
3. **Regen + deterministic A/B.** Two verified facts of `training/matrix.py` and `training/artifacts.py` force the ordering:
   `--deterministic` **never rebuilds the matrix** (cache-only load; parquet write skipped), and
   a **plain `meditate` publishes production artifacts** (only `--deterministic` redirects to
   the sandbox). So a new feature is invisible until the cache parquet is rebuilt, and the
   rebuild must never go through a plain run mid-experiment. Recipe per cell: (i) preserve
   baselines *before* the code change — copy the cache parquet aside, run a baseline
   deterministic train; (ii) land the feature edit, training + live mirror together; (iii)
   rebuild the cache **directly** — delete the parquet, call `get_training_matrix` +
   `trim_matrix` and write it yourself (worked example below); (iv) run the candidate
   deterministic train with flags identical to the baseline; (v) compare the two sandbox CSVs
   with the scorecard CLI (writes a sandbox scorecard CSV, never `model_stats.parquet`).
4. **Inert-revert rule:** SHAP importance < 0.001 ⇒ inert ⇒ revert. Never carry dead columns.
5. **Ship path.** Deterministic A/B improvement ⇒ full-HPO `meditate` ⇒ official 6-gate
   scorecard; incumbents additionally need `supersede_verdict()`. Never ship on in-sample
   screens.
6. **Batching.** One regen per league per batch, never one feature at a time (regen costs hours
   per league board). Quality gates before any push.
7. **Cache-append inertness (highest structural risk).** New columns are NaN over cached rows →
   pruned → silently inert. Control: mandatory per-cell parquet delete + full regen per batch;
   golden test that a sentinel new column survives `_prune_uninformative_features` after regen.
   Verify regen feasibility per league first (the 850-day window must be resolvable from the
   archive — §3 archive block) before deleting any cache.

**Worked example — QW-1 on NFL `carries`, end-to-end.** Read the cell's `dist` and
`target_normalization` from `stat_meta.json` and pass the slug explicitly so baseline and
candidate match production config — identical flags on both runs. A count family trains on
`none` whatever the flag says, so `carries` (`DPO`, a count family) dumps under
`deterministic/none/`. Withheld cells need `--bypass-withholding`; without it meditate only
refreshes the cell's matrix, prunes any pickle and skips the fit:

```bash
# 0. baseline insurance + baseline deterministic run (BEFORE any code change)
cp src/sportstradamus/data/training_data/NFL_carries.parquet /tmp/NFL_carries.cache.bak
sportstradamus meditate --league NFL --market carries --deterministic \
    --bypass-withholding --target-normalization none
cp src/sportstradamus/data/test_sets/deterministic/none/NFL_carries.csv \
    /tmp/NFL_carries.baseline.csv

# 1. implement the feature in BOTH paths (historical + upcoming branches),
#    extend the leakage test, run quality gates.

# 2. rebuild the cache with the new columns (direct — NOT via plain meditate)
rm src/sportstradamus/data/training_data/NFL_carries.parquet
poetry run python - <<'EOF'
from sportstradamus.stats import StatsNFL
from sportstradamus.training.data import trim_matrix
from sportstradamus.training.lineage import MATRIX_TRIM_SEED
from sportstradamus.training.matrix import _MATRIX_TRIM_FLOOR
s = StatsNFL(); s.load(); s.update()   # update(): gamelog must be current
M = trim_matrix(s.get_training_matrix("carries"), _MATRIX_TRIM_FLOOR, seed=MATRIX_TRIM_SEED)
M.to_parquet("src/sportstradamus/data/training_data/NFL_carries.parquet",
             compression="zstd", index=True)
EOF

# 3. candidate deterministic run (identical flags) + scorecard comparison
sportstradamus meditate --league NFL --market carries --deterministic \
    --bypass-withholding --target-normalization none
sportstradamus ship scorecard \
    --baseline /tmp/NFL_carries.baseline.csv \
    --candidate src/sportstradamus/data/test_sets/deterministic/none/NFL_carries.csv

# 4. decide: gate-row improvement => real-HPO confirm (§7.2 step 5);
#    SHAP < 0.001 or regression => restore /tmp/NFL_carries.cache.bak, revert edit.
```

Executor notes: the deterministic CSV subdir is the normalization slug
(`{target_normalization}{_hurdle?}`, plus `__{slug}` for a structural method); the parquet snippet
applies `_step_persist_matrix`'s trim (same floor, seed and compression) but not its clipped-quote
reconcile (`_reconcile_clipped_neutral_quotes`); `update()` requires league-API access — run after
the daily jobs or accept a slightly stale gamelog on both sides (fine: the A/B only needs both
sides identical).

### §7.3 Inference-path compatibility checklist (per change type)

Every change lands its inference-side mirror **in the same PR, before promotion**. Gate 1 lets a
change into the test window; this checklist makes the window safe.

| Change type | Inference-side work | Precedent |
|---|---|---|
| Training-only (loss change, monotone constraint, per-parameter Optuna, reweighting) | None — output schema unchanged | Stage B1 ZTNB attempt |
| New target / baseline strategy | Inverse decode via `baselines.get_target_normalization(slug).decode_loc/decode_scale` (serve: `baselines.decode_model_params`, which `model_prob.decode_skewnormal` calls); matching `*_Ratio` feature in `get_stats`; `target_normalization` + `offset_meta` keys round-trip | P1 `centered_additive_*` |
| New distribution head (SHASH, CMP, MZINB, PGBM, MEGB, gbex) | (a) decode block in `model_prob.py`; (b) `get_ev` / `get_odds` / `fused_loc` / `set_model_start_values` accept the new `dist`; (c) `dist` in `build_filedict` + legacy fallback; (d) live-path test mirroring [`test_zinb_hurdle_live_path.py`](../../tests/integration/test_zinb_hurdle_live_path.py) | P2.B HurdleZINB |
| Post-hoc calibration object (Rung-C map, CQR, `bias_correction`) | Pickle as a new key; load in `model_prob`, apply after decode (before/after `fused_loc` per what's calibrated); byte-identical round-trip test | `temperature` field |
| Removing a post-hoc map | The slug stays registered (`posthoc.RETIRED_SLUGS`) until no served pickle is signed with it, or serving refuses the pickle; every reader of a dump's `P` prices one written under the map again (`tail_pricing.served_over`). Both go once `stat_meta.json` says `none` for those cells and each has retrained since: a retrain signs its pickle with the slug it finds there | the level-and-slope map, 2027-01-02 |
| New player-level feature | Column in BOTH `get_training_matrix` and `get_stats`, computed identically, leakage-safe; same dtype/index; `feature_filter.json` registration | `MeanYr` / `Mean10` / `*_Ratio` |
| Multi-head factorization | N pickles/market, Monte-Carlo combine, multi-output blend — **largest inference-side change in plan**; T5 is killed, so only relevant if a future factorization survives a brief | none in-repo |
| Different model class (CatBoost, MEGB, GPBoost, TabPFN) | New `is_*` flag; `model_prob` + `prediction/__init__.py` load-path branch; determinism gate extended; adapt if no LSS `predict(pred_type="parameters")` API | P2.B `is_hurdle` |

**Hard ship gate:** any change requiring inference-side work must have a passing live-path
integration test under `tests/integration/` before promotion.

**Pickle-schema discipline:** every new field needs (1) a reader site in `model_prob.py`, (2) a
legacy default fallback (`filedict.get("new_key", default)`), (3) a round-trip test asserting
byte-identical predictions. Fields written by `build_filedict` as of the consolidation:
`model`, `step`, `stats`, `metrics`, `diagnostics`, `params`, `distribution`, `cv`, `std`,
`temperature`, `dispersion_cal`, `weight`, `r_book`, `hist_gate`, `shape_ceiling`, `normalized`,
`offset_meta`, `target_strategy`, `zinb_mode`, `is_hurdle`, `expected_columns` — verify against
the code before relying on the list.

### §7.4 Cross-league caveats (read before any cross-league A/B)

1. NFL sample sizes are an order of magnitude smaller than NBA (~17 vs ~82
   games/player/season); re-derive EB shrinkage `K = σ²_within / σ²_between` per league.
   Quantitative g1 form (§8.2 #0c): the admissible book-disagreement radius is
   `δ√n/1.96` — 0.046 at NFL n≈325 vs 0.114 at NBA n≈2000 — so a g1 lever validated on
   one league may be measuring nothing on the other.
2. NFL stats are position-locked (`Player position` categorical; per-position scoping shipped) —
   cross-player models per market may not transfer.
3. WNBA shares NBA's structure at half the games/season; verify EB K. WNBA has no `FGM` or
   `FG3A` markets.
4. The scorecard harness is league-agnostic; file paths are league-specific
   (`data/training_data/{LEAGUE}_{market}.parquet`,
   `data/test_sets/deterministic/{strategy}/{LEAGUE}_{market}.csv`).
5. The determinism gate covers NBA only (NBA_FGA + NBA_FG3M) — add parallel WNBA + NFL
   assertions before any cross-league change, else the verdict is noise.
6. Low-mean NFL markets (interceptions ~0.5): asymptotic Vuong degrades badly; trust only
   Wilson-Einbeck's non-asymptotic zero-inflation test.
7. Track-parallelism across leagues is fine; the shared resource is the read-only scorecard
   harness.
8. Low-mean conditional-dispersion diagnostics need the Dunn–Smyth RQR, not Pearson, at mean
   ≲ 0.11 (they diverge badly there); bootstrap the RQR variance.
9. Post-hoc bias correctors at NFL count means must be affine ROE, not isotonic/per-decile
   (low-base-rate overfit, ref [48]); reserve isotonic for higher-mean NBA/WNBA count cells.
10. Information reads do not transfer across leagues or calendar windows. The honest-receipts
    live window is mostly MLB September plus 11 NFL game-days, with no NBA cell, and MLB's offline
    information itself falls in September. Estimate with cell fixed effects, an intercept,
    model-only probabilities and the decision-time market reference; a pooled or through-origin
    estimate credits cross-cell levels ([honest-receipts.md](honest-receipts.md) §7).
11. Weather matters only for outdoor and open-roof NFL games: MLB weather is priced into its lines
    and NBA/WNBA/NHL are indoor. The WNBA has no injury-report archive. NFL yardage props price
    near .5, so "beyond the price" ≈ "beyond the line" there. Sportsbook line paths before
    2026-07 are two stale points (about 7 p.m. the evening before and 6 p.m. Central on game day),
    so any movement or predict-the-close feature mixes eras. `statsapi` schedule calls cap at one
    year (2026-10-29 audit).

### §7.5 Ship & session mechanics

- **Ship to devel = one-line `stat_meta.json` edit** (`shipped: "withheld" → "devel"`) the human
  commits; `sportstradamus ship config --branch devel` validates + summarizes. Promotion to
  `main` is the monthly `gate status` stage's PR. Never train or ship on `main`; production tracks
  `devel`.
- **Devel rule** (AGENTS.md "Boundaries"): work on a branch in a worktree, fast-forward `devel`
  after the gates pass; a push deploys. Dev-only scaffolding (`zinb-routing-diagnostics`,
  `icc-diagnostics`, statsmodels, /tmp harnesses) never ships.
- **`/tidy`** runs on the session's Python diff before any push / PR / review.
- **A running sweep OWNS `stat_meta.json`.** `sportstradamus ship sweep --confirm` persists and
  reverts per-cell strategy fields live; never `meditate`, hand-edit `stat_meta.json`, or start a
  second sweep while one runs. Check the §3 concurrency probe (`pgrep`) before any training or
  config edit — a concurrent write races the confirm's revert and can strand a cell mid-flip.

## 8. Escalation & stop conditions

### §8.1 Failure protocol & matrix exhaustion

- **Per-lever:** every §6 stage carries a go/no-go and an if-it-fails branch. When a lever's
  go/no-go fails on a cell, record it (lever-attempt +1, with the axis named) and take the
  branch. Do not grind a dead lever.
- **Per-cell:** push every cell until it ships or has actually failed across the **whole
  matrix** — all four axes (normalization × model/loss × blend × calibration) **plus** the
  family and hierarchical tracks. Four failed calibration/feature levers is *not* an exit: the
  cell moves to the next axis with a one-line note naming the axes tried. The only ways off the
  board are genuine matrix-wide exhaustion (true of **zero** cells today) or the operator's
  explicit, documented denominator call. The heaviest tail-head rebuilds (spliced/Pareto,
  MZINB) are deferred long-shots (roadmap v3 §8), tried only after the cheaper §6.6 moves.
- **Operation-level: failure is not an option.** §6.9 shows NBA and WNBA clear on §6.0+§6.1
  alone, with backups; NFL's escalation ladder is deep enough to reach 15, and the terminal
  fallback (ride the book line, calibrated) ships.
- **Never loosen a gate to hit breadth.** Gate constants are effect-size floors (vig-scale),
  not breadth knobs. Standing rule: any search over bet-definition knobs must be
  multiplicity-corrected before it informs a ship, and never gate on a model-conditioned
  statistic.
- **Grind detector:** two consecutive sessions with no acceptance criterion moving is a hard
  stop — escalate to the owner; a cell that resists an axis moves to the next axis, never gets
  re-ground.
- **Park & pivot:** if blocked (e.g., NFL Gate-2 soak needs live games that won't exist until
  September), append a §10 ledger line with the reason, set `BLOCKED (on: …)` in the status
  line, flip the roadmap v3 §4 row, and point the owner at the swimlane index.

### §8.2 Research holes & research-first triggers

**Dispatch `research-analyst` before** (AGENTS.md "Research first"; the research-gate hook
enforces the file-level cases): any §6.6 family/distribution change; any §6.5 blend-structure
change or training-time dispersion regularizer; §6.6 hierarchical/TabPFN escalation; **any §6.10
(WS-1) change to a live serving distribution or its dispersion — not the sizing/selection config,
which is a plain knob**; any hole below before betting the plan on it. Plain knobs (normalization
slug, loss choice, Kelly/selection config) need no brief. **Features need none either** (owner
2026-11-12: "The model build should have full authority to change model features to give the trees
the best performance possible using the data we've collected."): any feature in any cell may be
added, dropped, transformed, re-encoded, constrained or pruned for held-out performance, with
[gbdt_feature_engineering.md](../gbdt_feature_engineering.md) as the standing brief. That covers the
§6.6 feature items (C-3, B-5, L-3, D-4); a killed verdict closes an edge claim, not a feature. The
grant leaves the families, dispersion, blend, book leg, serving rules, gate thresholds, `shipped`
flips and the learner where they are. If the hook stops a feature edit, the waiver line cites the
guide and this grant. The four 2026-07-07 rework briefs —
`researcher_count_family` (R1), `researcher_continuous_family` (R2),
[`researcher_copula_stage0.md`](../archive/researcher_copula_stage0.md) and
`researcher_sweep_ux_versioning` — discharged the gate for WS-3's two families, the copula, and the
sweep/versioning build. To proceed without a brief on a hook-gated edit, write a one-line
justification to `.claude/.state/research_waiver`.

**Open holes:**

- **#0e — The temperature pulls toward one half, and blocks and carries sit below it.** A
  temperature above 1 moves every chance toward 0.5, so a market whose Over lands well under half
  the time gains a lean to the Over. On live offers the model's own read of NFL carries is 3.2
  points high [0.6, 5.9] and the fitted price 2.3 [0.1, 4.6]; the removed map hid 1.8 points of
  the first and 0.1 of the second. The fix is a temperature centred on the market's own rate, or
  a width fitted to need none; neither is built.
- **#0d — Selection-aware trust layer (R1): KILLED 2026-10-04; confirmatory re-run pre-registered for
  mid-November.** [`archive/researcher_trust_layer.md`](../archive/researcher_trust_layer.md): market
  observables available at decision time carry all of served p's out-of-sample information on posted legs,
  so no probability consumer may anchor on a learned layer (it would be model-free in disguise). Rules that
  survive the kill for any probability consumer: abstain is the no-fit default (below 2,000 legs and 5 dates
  per league: no recommendation, Kelly 0 — never full trust; `strategies/kelly.py::resolve_shrinkage`
  granted `clip(live_bss)` on 1–19 legs until it was archived on 2026-11-26, when pick'em and the ledger
  came to read the fitted number); treat a retrain as a regime change (the model's
  information share decays from 0.47–0.61 in a version's first days to 0.05–0.14 a week or two later,
  exploratory); keep the phantom gate and never persist phantom rows. Reopen trigger: the re-run (frozen
  `r1/prereg.py`, same 12-test Holm family, on the I2 decision-time columns, with an lp × version-age term
  and fallback reported separately) passes the K2 ablation AND live λ_sel's trailing-30-day CI lower bound
  clears 0. Cross-league caveat: the R1 window is 93% MLB and NFL had 5 fitted days; pooled cross-league
  transfer failed (NFL W1/W2, WNBA W2); NBA abstains until ≥ 2,000 legs over ≥ 5 dates. The owner's
  2026-10-30 reading of the rule: live realized money is too slow a signal to iterate against (every
  fix meets a new sample), so a probability consumer may be gated on realized money only through an
  offline replay that has proven representative of the live record; the live record then validates
  the replay, not each change (live-gap-2 §5 item 5).

- **#0e — At-market information is the selected-tail lever (R3); the version-age test is
  pre-registered.** [`archive/researcher_train_serve_skew.md`](../archive/researcher_train_serve_skew.md):
  89 % of the recommended-leg overstatement is selection on model–market disagreement where the
  served mean knows little beyond the market, and no serving layer can take it (#0d). Open:
  (i) why MLB legs are far more honest in a version's first four days (+5.6 pp against +13.5 pp;
  not level drift, booster or gamelog staleness, or the comp snapshot) — the paired same-leg test
  on NBA and NHL from late October (I6g) decides between a 3–4-day retrain cadence and KILL, and no
  cadence change lands before it; (ii) NFL at-market information (I6d), accepted only on
  fixed-effect encompassing at the decision-time reference plus the tail scorecard; (iii) the
  September drop in MLB information, first cross-league read October–November. Guards: promote
  the tail scorecard into a sweep objective only after at least four weekly runs agree with live
  per cell (rank correlation of the selected gap, at like version ages); it is never a gate.
  Reopen rules from R3's hand-back: re-test price-blind tail recalibration once the scorecard
  holds twice today's 1,615 selected rows; the booster-window KILL reopens if NBA or NHL shows
  information decaying with distance from the training cutoff. Build order and the not-to-build
  list: [honest-receipts.md](honest-receipts.md) §6. The selected-tail instrument landed 2026-10-18 as monitor columns, never a gate
  (honest-receipts §6 E: sidecar parquet, live half, `tail_state` against the 0.05 edge floor).
  Measured at the market median (2026-10-29, sportsbook rows within .06 of even, standalone encompassing
  β with date-block 90 % intervals): NBA −.11 [−.29, +.11], NFL +.14 before 2026 / −.19 Jan–Sep 2026 /
  +.33 October, NHL +.67 [+.39, +.94]; a typical recommended leg (claimed .615) breaks even at 1.83
  only with β ≳ .40, so offline only NHL shows it and its live legs still hit .545. Open: (iv) why NHL
  has information at the median and NBA none (features, market depth or stat shape); (v) whether the
  platform's choice between even money and a priced lean selects against the model (NFL near-even β
  +.46 on priced-only lines against +.18 on posted-1.83 lines; needs Boost-derived payouts before
  October). The serving form of (ii) for quoted legs is `w_ne`, a second blend weight on near-even
  quotes (fused near-even β NBA +.36 [+.08, +.62], NHL +.96), research first (§3.4).

- **#0f — The historical book leg (I6d step 1, 2026-10-27): two defects, one adopted repair.**
  [`archive/researcher_i6d_book_leg_levelling.md`](../archive/researcher_i6d_book_leg_levelling.md):
  live-gap-2's H3 level error is the WS1 migration's decode shape (§3.2) plus a writer bug that
  priced a doubled same-side quote at .5 (fixed going forward). On the NFL count test sets all
  offline skill sits on migrated rows (tds BSS +.168 migrated against −.037 native); the .5 rows
  carry most of MLB home runs' (+.256 → about +.017) and NHL goals' (+.044 → about +.002). Expect
  the re-read (§3.4) to move BSS on the affected cells toward −.05…+.05 and w toward the book,
  with Gate 1 mostly still passing (non-inferiority lets a fused probability ride a level book),
  so I6d's encompassing test and the tail scorecard, not Gate 1, decide what skill remains. Rules
  adopted with it: the decode bars above are frozen before the harness runs and never retuned
  after an outcome read; a quoted cell pushed under the 10-cluster blend floor is withheld rather
  than passing a blank Gate 1 (book-less cells keep the blank pass). The deciding read, taken
  once before any retrain: H3's L_off over the seven NFL count cells ≤ .03 with the
  offline-minus-live CI covering 0, and \|book CITL\| ≤ .03 per served cell with named
  exceptions reported, not failed. Open: decoding the live-poll epochs (NBA's 00:00 and
  pre-cutover rows; March 2026 is mixed); why NFL interceptions and passing tds decode only
  under a continuous family although configured ZINB; the NFL carries and rushing yards 00:00
  rows no family recovers; the one-sided longshot devig residual (+.01 to +.04 on home runs,
  stolen bases, anytime goal and TD); a genuine offset on NFL carries, attempts and completions
  (book lean or population); book weights fit on stored `ev`, refit after the re-read. Built
  2026-10-28: `helpers/book_levelling.py` levels the training read, `scripts/fit_book_decode.py`
  writes `data/config/book_decode.json` under the frozen
  [`i6d-decode-preregistration.md`](i6d-decode-preregistration.md), and Gate 1 fails a book-thin
  cell (`g1_book_thin`); the table is fit (2,259 blocks; the M0 checks pass) and the matrices are
  re-injected. The deciding read (2026-10-28) passes the NFL level (L_off .018, live .019) and the
  NHL band, and fails \|book CITL\| ≤ .03 on NBA PR, NBA REB and MLB doubles; the diagnosis traces
  all three to the book's own level against outcomes, not to the levelling
  ([live-gap-2.md](live-gap-2.md) §5). Owner (2026-10-28 evening): option (2), retrain NFL, NBA and
  NHL with the three fails as post-hoc exceptions. NFL retrained and sent 10-29: 15 of 16 served
  cells pass (tds BSS .128 to .012 and w .82 to .06, passing tds .159 to .031, receptions .041 to
  .006, as expected); interceptions fails Gate 1 (BSS .216 to .043 on 158 authentic rows) and is
  held. NBA retrained and sent 10-29: 8 of 14 served cells pass; AST, BLK, BLST, FG3M, REB and STL
  fail Gate 1 as their re-decoded book leg levels (BSS .13–.15 to ±.02), as expected. NHL 11 of 11
  (no NHL block is re-decoded). The lead-time brief ([`archive/researcher_lead_time_blend.md`](../archive/researcher_lead_time_blend.md))
  adds the post-retrain expectation and a read: quoted-leg Brier should improve (−.006 to −.010 by
  the common-λ proxy) and the recommended cohort shrink by a third to two thirds, not the tail's gap
  close; λ* of served `Win Prob` against `Market Prob` on post-I6d versions (lead under 24 h,
  game-cluster bootstrap, NFL as is, NHL without goals) reads Tue 11-24: an interval covering 1
  closes the level question, an upper bound below 1 opens a blend-level brief, never a lead schedule.

- **#0g — Instrument hazards in the live reads (2026-10-28/29).** (1) A hurdle cell's served book
  leg is a per-version constant wherever the book's P(under .5) sits below the cell's fixed `zi`:
  the price-to-mean decode (`get_ev`, capped at `SN_MAX_MEAN_FACTOR` × line) clamps every realistic
  price, and the clamped mean decodes back to the same probability. NHL goals served P(under .5) =
  .875 on 99 % of 2,540 quoted legs since 09-15 and MLB home runs .903 on all 487, so those blends
  used no book, and every live read against `Market Prob` on them (Gate 2's book BSS, I6g, the tail
  scorecard's live gap, M1 rule (iii)) compared the model to a strawman; the matrix `Odds` and
  `Close Market Prob` (the archive under-prob at kickoff) stand. The X3 rung leg (`book_leg: "rung"`, push III 2026-11-06) is that fix's serving half — a
  hurdle cell's 0.5 line priced from the rungs' P(0) solved into a per-row book gate — and it lost
  offline on goals (+0.0022 Brier, §3.4), so the two untested alternatives in the X3 VERDICT stand
  and the strawman reads on goals and home runs continue until one is built (live-gap-2 §7). (2) `Close Market Prob` and `Market Prob` sit .069 RMS apart even at lead 0:
  never pair them in a lead or CLV comparison. (3) The archive stores in-play polls (3.6 % of NFL
  rows with a known kickoff were observed 1–3 h after it; the props poll does not skip started
  events) and rows without `Commence` take a 20:00 UTC stand-in kickoff in `clv.py`, after the 17:00
  UTC Sunday starts, so some NFL closes are in-play. (4) The NFL serving chain lost to the book on
  its two game days with `Standalone Prob` (+.0092 [+.0019, +.0159]) with attempts at the
  temperature cap of 10; re-read after the I6d send. (5) An offline tail pooled across line types
  reads calibrated because the pipeline's own lines dominate it: a row no sportsbook quoted carries
  `max(Avg10, 0.5)` priced at .5 (4,745 of the 4,876 unposted October 2026 NBA matrix rows; none
  carries a sportsbook quote), and there the model is graded against its own average, while on the
  same posted player-games the standalone tail misses by −.130 at sportsbook lines and −.146 at
  pick'em lines. Split every tail read by `QuoteAuthenticity` × price band; even the market-median
  tail reads 4–7.5 pp above live (the grading line: the same NBA player-games miss −.090 at the noon
  line and −.162 at Underdog's, which sits +.27 above it on average; and in-period calibration, the
  calibrators fitted on validation rows hash-interleaved with the test rows). Brief:
  [`archive/researcher_market_centre_anchor.md`](../archive/researcher_market_centre_anchor.md).

- **#0h — Information audit (2026-10-29): the open questions.**
  [`archive/researcher_information_audit.md`](../archive/researcher_information_audit.md). (1) NFL
  wind survives the point-in-time forecast pre-test (ACCEPT 2026-10-30, §6.6 D-4); open in its place
  is the collector lane under (8). (2) Does Underdog shade its lines for wind (the live acceptance
  reads the residual against its close)? (3) The NBA/WNBA starter flag's as-of problem (§6.4 item
  3; push II's forward captures accrue the as-of states). (4) The NHL line-movement era mismatch (two-point backfill paths before 2026-07). (5) NFL
  few-book overconfidence of the consensus (#0f). (6) The MLB umpire / weather replication on 2026:
  KILL (2026-10-30, §6.6 D-5). (7) Referee crews untested (official.nba.com assignments; nflverse
  officials). (8) Licensing, settled 2026-11-11: Open-Meteo confirmed the owner's use fits its free tier (no
  licence under the call cap), and the owner gave the go to collect for every league under the
  sources' personal-use terms (NBA.com, stats.nba.com, statsapi; NBA.com's §9(iv) bars use "in
  connection with any gambling activity (including legal gambling activity)", the clause the
  nba-api training reads already sit under): the NBA lineups join the per-run
  capture, and weather (NFL, MLB) and every league's injuries are the next collectors. The
  owner dropped the official NBA injury-report PDF the same day: ESPN carries every league's
  injuries, so no PDF parser. (9) The cross-league notes of §7.4 item 11. From the same day's sibling briefs: the gates'
  calibration population (Gate 5 and the temperature are fit and scored on 40–61 % synthetic-line
  rows; the confident bins are 78–93 % own or agreeing lines against 80–98 % market lines live), the
  learner-class question (X1: KILL, the owner's one-sided reading 2026-11-11; §3.4) and the books'
  raw-rung lean at the pick'em line as a model-free paper test (X2, the owner's; look 1 2026-11-01
  killed by construction, closed 2026-11-11; §3.4).

- **#0a — Mixture serve build: KILLED as scoped (2026-08-25 brief), hole superseded.**
  [`researcher_mixture_serve.md`](../archive/researcher_mixture_serve.md):
  the three motivating cells resolved without it (passing tds shipped; NBA FGA has shipping DPO
  corners; NFL passing yards fails g1 on 100% of corners — a shape lever cannot manufacture g1
  edge). Decisive safety find: Mixture is `zero_adjusted_continuous` but publishes no gate in
  decode/scorecard/persist/serve, so it would serve `E[Y|Y>0]` — measured +14–21% mean inflation
  on NFL receiving/rushing yards that g2/g3/g6 cannot detect. Mixture stays `_RESEARCH`; reopen
  only on the brief's pre-registered 4-condition trigger (evaluable by the WS-0 monthly sweep).
  Continuous escalation for a genuinely g4-bound cell: **StudentT LSS head piloted and refuted
  (2026-08-26, `docs/archive/researcher_studentt_head.md`)** for the gated right-skewed cohort —
  the t-likelihood is a redescending M-estimator whose `loc` head fits a robust centre, not
  `E[Y]` (−25% served mean on receiving yards), and on every cell where a family lever could
  ship it is dominated by widening `DISPERSION_SKEW_BOUNDS` to ±8 (landed 2026-08-26;
  SkewNormal spec v2, structural v3). The brief's 4-step routing protocol governs the cohort:
  railed `skew_cal` + g4-only → the widened cap; not railed → §6.1/§6.2 axes; still bound +
  near-symmetric + un-gated → StudentT permissible as research (empirically also g1-walled);
  still bound + `zi > 0.05` right-skewed → skew-t/SHASH (SHASH is not blocked by torch's
  missing `betainc`). Full 13-item build list preserved in the brief if ever reopened.
  Hardening backlog from the same brief: fail-fast on a `stat_meta` `dist` with no serve
  capability (`dist:"Mixture"` today crashes confer/vigil/matrix-regen at ~8 book-leg
  sites), and `baselines.serve_offset_mode` is True only for SkewNormal (offset-drift class for
  any future non-SN continuous family).

- **#0c — Gate 1 is a disagreement-radius test; the served-P degeneracy class.** Two
  linked facts from the passing-yards campaign (`docs/archive/researcher_passing_g1.md`):
  (i) since `d_i = (p_m−p_b)(p_m+p_b−2y)` and `|p_m+p_b−2y| ≈ 1` near 0.5, the gate admits
  at most `rms|p_model − p_book| ≲ δ√n/1.96` even for a perfectly calibrated model —
  n=325 buys 0.046, n=2000 buys 0.114; a cell can be *more right* than the book and still
  fail unless its Brier skill covers the disagreement. (ii) The precision pool could serve
  saturated P (0/1) when the GBDT σ collapsed below the book's — fixed structurally by
  `_BLEND_MODEL_SCALE_FLOOR` (0.8× book scale), but `frac(P<0.01 or P>0.99)` is still not
  a reported `model_stats` column and would surface any recurrence across the 7/23 SN cells
  that showed it. Open follow-ups: the reporting column; the board→confirm g1 gap's
  named mechanism (a Platt intercept transfers the fit-split over-rate across a val/holdout
  over-rate gap) closed 2027-01-02 with the map's removal (§6.1 Rung A′); and the seed-lane
  veto found by the 2026-08-28 repro test — `_nominees` returns empty when every board corner's
  *discounted* slack is ≤ 0, before the seed/incumbent lane attaches, so once
  `ledger_gate_discounts` crosses `_MIN_LEDGER_ROWS` a low-slack cell can never re-nominate
  even a seed whose own current-signature ledger row says ship=True. Deliberate wall-clock
  trade per the docstring, but the seed lane's rationale ("independent full-HPO evidence the
  board cannot see") argues it should survive the early return; owner call before any edit. The continuous-hurdle lane is
  closed for this cell class: P(Result=0)=0.128% — no zero atom, no g1 channel.
- **#0b — Gate-4 baseline hysteresis** (highest priority; owner call). §6.0.2 carries the
  decision packet and the recommendation (ship the scale fit first; hysteresis only if churn
  persists). It gates trust in the ship-incrementally premise.
- **#6 — the block-bootstrap / clustered-g1 backlog.** Test-set CSVs still lack `game_date` on
  combined-stat cells, blocking the player-clustered Gate-1 recheck and a closing-line-value
  gate. The concrete method is CPCV + a player/date embargo (López de Prado 2018) — a
  validation refinement, not a gate change; the one principled selection-style criterion worth
  building.
- **#7 — the MeanYr over-shrinkage root cause** (Gate 6 detects the symptom; this re-ships the
  pulled-back WNBA FGA/PR/PRA). The `ratio_meanyr` 365-day denominator conflates "high historical
  average" with "will regress", so the holdout target teaches a high-volume regression real games
  don't show (6-season causal: a *stable* star produces ~0.99× recent form, not the holdout's
  ~0.83×). The fix is a normalization change — a recency-weighted / decline-aware baseline
  denominator, or a posthoc `isotonic_mean` corrector lifting the stable-star prediction — which
  must clear all six gates, Gate 6 as the regression test. Research-gated (normalization axis).
  PR/PRA may re-ship faster than FGA: part of their flag is real even by the outcome gates
  (`pred/Result` 0.92 / 0.96 vs FGA's 1.00). [research: `researcher_overshrinkage_gate`]
- **#8 — do the *shipping incumbents* fail a volume-stratified PIT-KS-max?** The `ratio_projvol`
  refutation (§6.2) turned on a per-volume-quartile PIT-KS-max the global Gate-4 does not compute.
  `ratio_meanyr` scales width by a per-player *constant* (no per-game volume heteroscedasticity) so
  should be far better stratified — but it is asserted, not measured (the `ratio_meanyr` test-set
  dumps lack the `Player proj … mean` column). If the gate ever adopts a stratified-max, re-dump the
  incumbents with the proj column and verify current ship states first.
  [research: `researcher_projvol_dispersion`]
- **#9 — do the calibration-aware HP levers (§6.1 Lever 1 / Rung B′ / Lever 4) move the served
  set, or only re-rank trials that ship/fail together?** Lever 1 **rebuilt as v3** (§6.1 bullet;
  the earlier per-cell validation `[[calibration_hp_selection_lever]]` was measured through the
  v2 closure, whose model-only `s = 0` frame was 3.5× pessimistic on SN and optimistic on
  counts — one closure, two opposite biases); Rung B′ / Lever 4 built + opt-in. The companion
  HP-*range* hunch is **closed negative**: within-cell capacity sign test 11/30 n.s., failing
  fits skew *under*-fit, prior frozen-matrix null — no range narrowing anywhere. (a) The
  **scale-bound vs shape-bound mix** is now **read** — R2 routed every SN cell by normal-scores z
  of the gate-matched PIT (`researcher_continuous_family`): the shape/kurtosis cohort is
  §6.6-bound (centered-SN / SHASH), the scale-bound residual is the search-gate's. So the cheap
  cov50/cov80 query is no longer the open question — it is answered per cell in R2's routing table;
  what remains is executing the confirms. (b) CLOSED (R4/Exp-3,
  2026-08-24) — Rung B′'s PIT-KS count objective has no sharpness brake past `0.01·log(c)²`, but
  over 98 paired cross-fit corners it left `g6_pass` identical on every one and moved
  `g1_brier_diff_ci_hi` a median 0.0000; no over-tightening to watch. (c) only
  promote `--stabilization` to a swept axis if MAD/L2 ever wins on ≥1 cell (YAGNI; the
  StudentT pilot's MAD-beats-L2-by-15% was on a family that was never built — arguably
  discharges the condition, owner call — and the external QB-props review's per-parameter
  regularization idea, lower LR / higher min_data_in_leaf on the σ/shape heads than μ,
  belongs to this same slot for g4-bound cells). (d) the
  under-wide-AND-mislocated NFL SkewNormal cells (attempts/carries, central-50 ≈ 0.27/0.34) are out
  of reach for any selection/post-hoc width fix — that defect is signal/family, not width; confirm
  via §6.3 features and/or the §6.9 `log(volume)` offset before spending a calibration lever on
  them. (e) **hurdle cells bypass Optuna entirely** (`step_select_hyperparams` short-circuits),
  so no `hpo_selection` — v3 included — reaches a hurdle cell (the §3.4 HurdleZINB row says which
  cells engage the path; a `calibrated` pin there warns as inert); whether the hurdle path needs
  its own calibrated search is open.
  [research: `researcher_calibration_hp`, `researcher_hpo_objective`, `researcher_lever1_v3`]
- **#10 — the benchmark disagreement (WS-1, §6.10, highest live priority).** App-line hit rate,
  sharp-book BSS, and CLV point different ways: recent WNBA picks hit ~64% (demoted cells ~67%)
  on the app line while the book-BSS soak demoted five cells. Root cause unknown — is Gate-2's
  book-BSS criterion mis-aligned with app-line profit, or is the app-line hit rate selection-biased
  (only the picks we bet resolve)? WS-1 autopsies it into an owner packet; the Gate-2 thresholds
  are owner-only (#12).
- **#12 — Gate-2 criteria are owner-only (standing constraint, not a hole to close).** WS-1 may
  find the live-soak demotion criterion misaligned with app-line profit; the finding is a decision
  packet against `graduation.py`, never a session edit (§4, 2026-06-10).

- **#13 — Outcome-selected training and test rows (the matrix trim): lever T landed
  2026-10-18.** Until then `training/data.py:trim_matrix` kept a new unquoted row
  only inside the matrix's 5–95 % `Result` band (quoted rows exempt), so stars' big games left
  both the training and the test rows: truncation bias that no gate or post-hoc corrector can see, because they grade
  against the trimmed outcomes. 43 served cells across five leagues are capped (NFL 14, NBA 13,
  NHL 9, WNBA 5, MLB 2); the program-wide under-dispersion may be partly manufactured by it (test
  with g4 PIT on quoted against unquoted rows). Lever T's verdicts, acceptance and kill triggers:
  [nfl-ship15-recovery.md §11](nfl-ship15-recovery.md); NFL, NBA and NHL were rebuilt on it
  2026-10-18, WNBA and MLB follow at their 2027 preseason rebuilds (§7.4). Read §3.1 with a caveat
  for those two leagues' unquoted-heavy cells until then.

**Resolved (one-liners; detail in [`../operation_ship_references.md`](../operation_ship_references.md)):**
post-hoc scale moves PIT-KS without breaking g1/g5, but only under the right normalization and
with a cell-specific val→test discount; the SkewNormal dispersion-cal exclusion was an a-priori
skip, not a tested negative; the count branch needed the PIT-KS re-target (coverage was the
wrong objective); the severe-coverage cells were a decode artifact + plain under-dispersion, not
a new-tail-head problem — they ship under the centered normalization; the in-sample 2-parameter
screen oversells the honest val→test gate (nothing ships on an in-sample floor); normalization
is a first-class ship axis, often decisive; the variance regularizer is untried, not refuted; the
ZINB hurdle-hyperinflation π-cap was considered and parked — `decode_predictive_mean` returns the
base NB mean `r·p/(1−p)` with the gate `π` separate, so the model-EV winsorize already bounds the
decoded mean and a high gate cannot hide an inflated μ; the failure mode is not observed live (owner call);
the NFL g1×dispersion question (old hole #4) is answered — the volume five are feature-mature, their
negative BSS is target-shape not dispersion, so a scale fit does not pull g1 under threshold and they
route to §6.2 normalization + §6.6 family (`[[nfl_volume_cells_feature_mature]]`).

**STOP and ask the owner when:**

- gate-constant or test-tolerance changes (always);
- smoke regression;
- gates red at session start through no fault of yours;
- anything touching cron, credentials, or paid APIs;
- the §8.1 grind detector fires.

**DISPATCH a subagent when:**

- `research-analyst` (Opus-backed) — for the §8.2 triggers above;

## 9. Session definition of done

- `scripts/check.sh --full` clean (incl. scorecard / gate tests and the integration suite).
  The determinism gate
  ([`test_determinism_gate.py`](../../tests/integration/test_determinism_gate.py)) must stay
  green; extend it to WNBA + NFL before any cross-league lever ship (§7.4.5). Cross-league
  testing policy: smoke (1–2 markets/league) before full verification; a smoke regression is a
  hard stop.
- `/tidy` run on the session's Python diff.
- Counts re-derived from the §3 blocks (shipped-counts + board rollup +
  `sportstradamus ship graduation`), never carried forward as prose — a ledger line that cites a
  count cites the command that produced it.
- One ledger line appended to §10; status line updated if a stage boundary was crossed.
- Work on a branch in a worktree; fast-forward `devel` after the gates pass (AGENTS.md "Boundaries").
- Durable non-obvious lesson? Offer a memory capture.

## 10. Ledger (append-only, newest first, cap ~15 — older lines live in git)

- 2026-11-14 · **Part B (feature audit) push 1: the replay's `posted` scope; the feature grant in
  §8.2.** Dumps priced at the posted rungs by their own pickle read 3.9 / 3.5 / 2.5 pp (NBA / NFL /
  NHL) optimistic on the served held-out dumps, all cross-version (`live_same_version` 0); the
  tolerance waits on a same-version forward read ([ship_gate.md](../ship_gate.md)).
- 2026-11-11 · **Owner decisions on the implementation lane's asks: X1 KILL, X2 closed, NHL shots
  and assists on the rung book leg; the forward captures ride prophecize.** X1 takes the one-sided
  reading (no learner lane) and X2 closes on X3's live evidence with look 1 as its finding (§3.4);
  `book_leg: "rung"` on NHL shots and assists (`35d4fd60`); williamhill_us's 2026 home-run
  placeholders drop at training read, a model-build task before the 2027 MLB retrain (§3.2); the
  per-line Underdog entry counts and the MLB / NHL lineups join the per-run capture, every capture
  stamped with its run's Scored At; the NBA lineups follow on the owner's go the
  same day, which also approved weather (NFL, MLB) and every league's injuries from ESPN, the
  official NBA injury-report PDF dropped (§8.2 #0h item 8).
- 2026-11-06 · **Implementation lane built (pushes I–III): replay + L2 report, forward capture,
  X3 inert behind `book_leg`, X2 `admin books-lean`; the replay's read 1 is NOT representative.**
  `report realized-replay` (push I 9250c5e2, 10-31) reads 2.9 / 7.7 / 4.5 pp (NBA / NFL / NHL) more
  optimistic than live and every live recommended hit sits below .5464, so making it read within
  .03 of live is the model-build lane's first job (no release gate reads it); forward capture live
  from push II (81c1ed33); X2 look 1 kills on every stratum by construction (the apps shade where
  the books lean), population the owner's call (§3.4); X3's post-I6f read accepts assists beside
  shots (points open, goals killed), so the owner flips both (§3.4). Hand-off prompt:
  `~/backups/sportstradamus/2026-10-21-live-gap-2/research/MODEL_BUILD_KICKOFF.md`.
- 2026-10-30 · **Implementation lane (live-gap-2 research round): wind pre-test ACCEPT (collector =
  new lane), MLB replication KILL, X1 NEITHER (no build), X3 ACCEPT-live / shots.** Point-in-time
  forecast wind passes its pre-registered bar on both arms (short-lead passing −14.2 pp, p .034;
  day-1 −21.7 pp, p .003; §6.6 D-4); the 2026 umpire and wind-out terms sit at p .254 / .349 (§6.6
  D-5); no learner arm clears the accept bar in any cell (§3.4); the rung book leg beats the served
  decode live (−0.0033 Brier on 727 NHL legs) and offline on shots, goals killed under the hurdle
  design, assists / points open at the 1,500 floor (§3.4). Replay / L2, forward capture, X2 and push
  III pending.
- 2026-10-29 · **Research round 2 on the live gap: the gates are not the fault; learner swap, pool
  widening, restart and every collectable information source KILLED as breakthroughs; NFL wind the
  one grade-B input.** Three briefs (archive: gates vs pick'em profit, model class and edge,
  information audit; §3.4 rows, §6.6 verdicts, §8.2 #0h). The release gate is reframed by the owner
  10-30: an offline realized-money replay must prove representative against the live record first;
  the surviving builds (the replay, league-level L2, X1–X3, the wind pre-test, forward capture, the
  MLB replication) move to a separate implementation lane.
- 2026-10-03 · **NFL ship-15 campaign closed — 19/20 at ship, passing yards withheld.** Seven
  fresh-lane confirms at `--min-model-weight 0.2`: targets, yards, qb yards, sacks taken (the
  incumbent recipe, g5 0.0696), qb tds (SkewNormal → ZINB hurdle), completions (w 0.68, g1 ci_hi
  0.0041), fantasy points underdog. Ten cells are book-less under the `pickem` class. Passing
  yards passes 6/6 only at w 0.05 → reverted on the floor; its model-heavy corner misses g1 at
  ci_hi 0.0059; next lever = FantasyPoints features (owner). Flips uncommitted, the owner's diff.
  Every verdict is stale since the 2026-10-08 game-line re-read moved all 20 NFL matrix hashes.
  Brief [nfl-ship15-recovery.md](nfl-ship15-recovery.md); report
  `~/backups/sportstradamus/2026-09-19-nfl-fp-bump/report_ship15.md`.
- 2026-09-28 · **Matrix re-trim erosion fixed (`ae52fe12`); floor-20k NFL models synced to
  prod.** `trim_matrix` applies the Result band, the line clip and the push drop to appended rows
  only (`new_rows` from `_step_load_matrix`); re-trimming the caches with no new games now
  returns them unchanged (was −859 fantasy prizepicks, −273 receptions, −17 NBA PTS a pass; the
  floor-bounded balancing is untouched). `sync_to_prod.sh` carried the 20 NFL pickles, the
  serving artifacts and the re-pulled FP history. Open landmine: `targets` is withheld but a
  volume dependency — the next plain `meditate` would prune the pickle the WR/TE serve path
  loads. Same day, the integration gate's one red since 09-17 (WNBA PA centered SN, mean
  8.46 < 10) traced to `set_model_start_values` seeding `STDYr = 0` rows at log(1e-6), which
  blew the scale head up over the rounds (6.5 → 62); zero-history rows now borrow the batch
  median (memory `integration_gate_red_wnba_centered_sn`), gate fully green. Details
  `docs/handoffs/nfl-ship15-recovery.md` §6.
- 2026-09-27 · **NFL trim floor 15,000 → 20,000, six WR/RB/TE cells rebuilt + retrained — ship
  11/20 → 12/20.** `matrix._MATRIX_TRIM_FLOOR`; the balancing had cut a fifth of those cells'
  unquoted rows (targets 14,548 → 18,915 rows, the other five to 19.7–19.9k, so the floor still
  binds them). Receiving yards passes 6/6 (g1 −0.0002 [−0.0024, +0.0020], g4 0.707) and is back
  to `devel` (34fbdcb4); receptions BSS .0032 → .0078; targets / yards / fantasy
  underdog still fail Gate 1 on 131 / 73 / 131 authentic rows. Side finding: every persist
  re-trims the cache and the Result-band / push steps ignore the floor (fantasy prizepicks
  19,953 → 18,699 on the retrain's re-persist with no new games). Details
  `docs/handoffs/nfl-ship15-recovery.md` §3 / §6.
- 2026-09-26 · **NFL FantasyPoints Tier 1 bump, honest retrain — ship 11/20 → 11/20, mean BSS
  .052 → .058, 0 of 47 new columns inert, no supersession; recovery lane opened.** All 20 NFL
  matrices rebuilt cold on the gamelog-keyed population (6eac660c) with the 47 new recipe outputs
  (c2 35 min, c3 2 h 29, c5 6 h 45, retrain 1 h 51). A first retrain on 2026-09-25 read 8/20 and
  was NOT honest: `parse_pbp` resolved names through the roster-limited id map, so every departed
  player carried all-zero pbp stats (30.6% of gamelog rows, the TARGETS of passing first downs and
  sacks taken); fixed 4c8b4a91, gamelog recomputed, matrices rebuilt again. Honest board: in
  fantasy prizepicks (g2) and receptions (g1 ci_hi .0027); out passing yards (g4 .0705/.0649) and
  sacks taken (g4 .0654/.0652); passing first downs back; completions g1 by .0001. Yards family:
  rushing SHIPS (BSS −.008→+.005), passing g4-only, receiving g4-only (whole KS in the over-tail),
  yards/qb yards g1 on 73/29 authentic rows (combo lines absent 2024–25). Every scorecard HOLD.
  Report `~/backups/sportstradamus/2026-09-19-nfl-fp-bump/report.md`; ≥15/20 plan
  `docs/handoffs/nfl-ship15-recovery.md`. Nothing synced to prod; owner decides keep vs rollback.
- 2026-09-01 · **NFL passing yards SHIPS 6/6 again — general lever, unaided sweep.** The
  post-leak retrain failed g1 by a hair (ci_hi 0.0050): served P leaned +0.0265 over the book
  (calibration-in-the-large) and the lean alone carried the point estimate; every outcome-fitted
  corrector learns the fold's over-rate. New `PROB_STAGE` slug `prob_recal_book_citl` (§6.1
  Rung A′: slope 1, intercept anchored to the book's mean over-prob, outcomes unseen) in every
  family's pool; passing-yards mandatory seed dropped; Optuna journals keyed on the axis grid.
  Bare withheld entry + `ship sweep --confirm`: sampler drew the slug, board +0.116 vs +0.084
  best `none`; first nominee confirms g1 +0.0004 [−0.0005, +0.0015], g5 0.003, w 0.05, BSS
  −0.002, b −0.097. Recipe `centered_additive_eb_meanyr_k10`/nll/direct/crps_1se. NFL 20/20.
- 2026-08-28 (2) · **WNBA MIN SHIPS 6/6 — WNBA 14/18, breadth-75 met in all five leagues.**
  Recipe: `ratio_meanyr`/nll/direct/`cdf_recal_isotonic`/blending nll (confirm g4 0.045, g2 0.106).
  General levers, brief `researcher_frontier_dl_span`: ledger discounts became flat
  q75-rank/q50-veto quantiles with a 3-cell floor (per-(family,n) g4 OLS deleted, 2.6× worse LOCO);
  board gained `veto_slack`; frontier enqueue + patience exemption; stable fingerprint sort (L5);
  ledger-decided corners dropped at lane selection (L4); exact-tie shaping slot preference (L2);
  top-2-base cdf probes, budget-exempt (L1′). Root cause: slack binds on mean/skill gates on 97%
  of top rows, so it cannot rank the Gate-4 mechanism (shaping vs PIT-neutral confirm-g4 pass
  80.6% vs 51.7%, p=3e-5). Repro test: round 1 failed (PIT-neutral lane, coin-flip slot loss —
  the evidence for L4/L5), round 2 rediscovered the cdf mechanism as lane leader and reconfirmed
  first-walk under the test-start ledger snapshot (held-out rows re-appended, NFL precedent).
- 2026-08-28 · **Yards-trio reproducibility test PASSES — all three cells re-discovered and
  re-confirmed 6/6 from reverted stat_meta + wiped Optuna journals.** Rushing ships nominee 3
  (`cdf_recal_isotonic`/centered/crps), receiving nominee 3 (`prob_recal_isotonic`/centered/crps),
  passing nominee 1 first try (`ratio_meanyr`/crps/direct/`crps_1se`/posthoc none — the campaign
  seed with one blending axis moved). Walk-written configs committed; served pickles are the fresh
  full-HPO artifacts. Side-finding: the first passing walk was vetoed by mid-test ledger-discount
  activation (see §8.2 #0c) and re-run under the test-start ledger snapshot.
- 2026-08-27 (2) · **NFL passing yards SHIPS 6/6 — NFL 20/20, yards campaign complete.**
  The lever was structural, not statistical: `fused_loc`'s SkewNormal precision pool now
  floors the model scale at 0.8× book scale (`29139a7a`), killing the degenerate-P seizure
  that carried 98% of the cell's g1 mass. Seed recipe confirms with posthoc *none*: g1 mean
  −0.0026, ci_hi 0.0044, BSS +0.012 at w=0.31. `prob_recal_platt_cv` built but pulled from
  the axis pool (both live corners under-ran plain platt — static-screen non-transfer,
  `proxy_goodhart_under_search` again). Controls under the floor: NBA MIN +0.100, NBA fp
  prizepicks +0.045, NFL receptions +0.016, zero gate losses. SkewNormal spec → v3.
- 2026-08-27 (1) · **Passing-yards 2026-07-20 full-HPO pass SUPERSEDED.** Fresh full-HPO
  meditate of the recorded §6.8 recipe under current code (post-fusion corrector, joint
  `(c,s)`, ±8 skew cap, fresh data): g1 mean +0.0104, CI [+0.0010, +0.0213] at the w=0.05
  floor — kill, with g2–g6 all passing. Pickle pruned, stat_meta reverted to withheld. The
  cell's g1 wall analysis + lever ranking: `docs/archive/researcher_passing_g1.md` (Phase B =
  `prob_recal_platt_cv` build).
- 2026-08-26 (2) · **NFL receiving yards SHIPS 6/6** (first nominee, board slack +0.084;
  g4 pit_ks 0.0415, g1 ci_hi 0.0004, BSS +0.023 at w=0.9) on the ±8 dispersion skew cap
  (`5beb11f2`; routing protocol §8.2 #0a). Rushing yards + interceptions shipped the day
  prior; NFL 19/20, passing yards the sole withheld cell.
