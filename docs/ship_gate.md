# Ship gate — current thresholds (quick reference)

At-a-glance reference for the model that promotes a `(league, market)` cell research
→ `devel` → `main`. Keep this updated whenever a threshold changes; it is the
human-readable mirror of the code.

**Top priority:** get a baseline *set* for as many markets in every league as the gate
allows. The breadth aspiration is **≥ 75% of each league's markets** (NBA ≥ 16/21,
WNBA ≥ 14/18, NFL ≥ 15/20). The binding constraint is **model quality**, not the gate:
**75% is a model-improvement target, not a reason to loosen the gate.**

This doc describes the *thresholds*, not the *standings* — any cell count written into
prose goes stale the next `meditate`. For where each league actually stands, read the
ground truth:

- **Shipped count (the numerator):** the `shipped` field in
  [`stat_meta.json`](../src/sportstradamus/data/config/stat_meta.json) —
  `"devel"` / `"main"` ship; `"withheld"` does not.
- **The track that ships against these gates:**
  [`handoffs/model_improvement_track.md`](handoffs/model_improvement_track.md) (standings are
  never prose — its §3 ground-truth commands).
- **Per-cell gate pass/fail:** a fresh `sportstradamus ship scorecard`
  sweep (`model_stats.parquet` can lag a gate redefinition).

**Source of truth (code):** `gate_row()` in
[src/sportstradamus/training/gate_rows.py](../src/sportstradamus/training/gate_rows.py),
`apply_thresholds()` and the thresholds in `gate_thresholds.py`, and the `_gate*` helpers
with their constants in `gate_probability.py`, `gate_mean.py` and `gate_shape.py` beside it.

_Last updated: 2027-01-02._

---

## The 2×2 lifecycle

A cell moves through two **edges** (set-a-baseline vs supersede an incumbent), each
with an **offline** check at research→devel and a **live** check at devel→main.

|  | research → devel (offline) | devel → main (live) |
|---|---|---|
| **Set first baseline** | The **6 gates** below | **Live Gate 2:** ≥ 200 settled offers in 30 days, live book BSS ≥ 0, neither side's live precision below 0.50 |
| **Supersede incumbent** | **S1** pass all 6 + **S2** paired Brier CI + **S3** paired Sharpe (backdated Kelly sim) | No separate live rule |

Realized money is not a live threshold today: no model is promoted, demoted or withheld on
realized ROI (owner rule, 2026-10-04). The owner has since decided a money test for `main`
alone (2026-11-25); the rule here stands until the profit-engine lane builds that test
([handoffs/profit-engine.md](handoffs/profit-engine.md) §5.5), and `devel` is never gated on
money. A served cell that fails a gate on a later retrain
is flagged, not withheld: `meditate`'s post-run table and `sportstradamus ship config --branch
devel` list it (`training.graduation.served_cells_failing_ship`), and the cull is the
owner's. For `main`, `reflect`'s monthly `gate status` stage regenerates `stat_meta.json` from live
graduation (`training.graduation`) and opens a PR for a human to merge.

---

## research → devel, set baseline: the 6 gates (strict)

Computed by `gate_row()` + `apply_thresholds()` on the test-set CSVs dumped by
`meditate`. A cell **ships** iff all six pass. Star = top-mean **decile**; bench =
bottom-mean **quartile** (pooled coarser on purpose — low-volume players generalize
more than stars). Gate 6 **applies to every cell** and is the **OR of three one-sided
anti-shrinkage legs** (recent-form, CITL-under, count over — below): the cell fails Gate 6
if any leg fires. Only the recent-form leg is anchor-scoped (`corr(Mean10, Result)` with a
hysteresis deadband); the CITL-under leg runs on every cell.

The outcome label `y` in Gates 1 and 5 is `training/labels.over_label`: 1 when `Result` is over
`Line`, 0 when under, ½ at a push, which is how the model's own probability counts a tie.

| # | Gate | Formula | Threshold | Constant |
|---|------|---------|-----------|----------|
| 1 | **Brier vs book, date-clustered paired bootstrap (non-inferiority)** | `d_i = (p_model_i − y_i)² − (p_book_i − y_i)²`; 95% percentile CI of `mean(d)` resampling whole game dates (2000 resamples, seeded): one slate's rows share game-level shocks (totals, pace, weather), so a row bootstrap reads too narrow where dates are few. Over very few dates the date bootstrap collapses instead, so the row bootstrap's interval decides whenever its upper bound is higher; scored on sportsbook-priced rows (`QuoteAuthenticity == authentic`) | `ci_hi < 0.005` — 95% confident the fused ensemble's Brier is at most δ worse than the book's (a tight tie or a win passes; mild-worse-beyond-δ and underpowered-wide-CI fail) | `GATE1_NONINF_MARGIN = 0.005` |
| 2 | **Star σ-match** | `z = |mean(EV) − mean(Result)| / std(Result)` on the top-mean decile | `z < 0.5` — bias under half the segment's spread | `GATE2_STAR_Z_MAX = 0.5` |
| 3 | **Bench σ-match** | Same on the bottom-mean quartile | `z < 0.5` | `GATE3_BENCH_Z_MAX = 0.5` |
| 4 | **PIT-KS calibration** | `pit_ks = KS(randomized-PIT, Uniform)` of the predictive CDF (seeded draws, averaged) | `pit_ks < max(δ, 1.358/√n)`, `δ = 0.05` — whole-CDF mispricing under the larger of the vig-scale effect floor and the cell's KS α=0.05 noise floor | `_GATE4_PIT_KS_DELTA = 0.05` |
| 5 | **Equal-mass ECE** | 10 equal-mass `p_model` bins; `ece = Σ (n_b/N)·|mean(p_model) − mean(y)|` | `ece < 0.075` | `GATE5_ECE_MAX = 0.075` |
| 6 | **Anti-shrinkage (3 OR-ed legs)** | Fails if ANY leg fires; each is a player-clustered bootstrap one-sided CI on *stable* (`\|Mean10/MeanYr−1\| ≤ 0.12`) segments. **(a) recent-form** `Σ Blended_EV / Σ Mean10` on the top-MeanYr quartile (UB `star_hi`), anchored on `corr(Mean10, Result)` with a `0.58/0.52` hysteresis deadband. **(b) CITL-under** `Σ Blended_EV / Σ Result` on the same stars (UB `citl_hi`), every cell. **(c) over** `Σ Blended_EV / Σ Result` on the bottom-MeanYr quartile (LB `over_lo`), count/ZINB only, guarded by `mean(Result) ≥ 1` | recent-form `star_hi ≥ star_ref − 0.03` (`star_ref`: the league's own, measured, below); CITL `citl_hi ≥ 1 − 0.03`; over `over_lo ≤ 1 + 0.03` | `star_reference(league)`, `_GATE6_STAR_ALLOWANCE = 0.03`, `GATE6_MARGIN = 0.03`, `GATE6_FIRE_ON = 0.58`, `_GATE6_KEEP_ON = 0.52`, `_GATE6_OVER_MIN_MEAN = 1.0` |

**Denominators are σ, not σ/√N.** Gates 2/3 use the segment's **standard deviation**
(not the standard error of the mean). With ~2000 rows per cell, σ/√N collapses to
near-zero on low-variance bench segments and the gate fires on a negligible bias;
σ keeps the yardstick at "what a typical event in the segment looks like" regardless
of N.

**Gate 6 catches a stable-star regression toward the global mean the other five can miss.**
The first case was the `ratio_meanyr` cohort: those cells divide the target by a 365-day
MeanYr that conflates "high historical average" with "will regress", so the holdout itself
teaches a high-volume regression real games don't show. The model fits that holdout
faithfully — top-decile `mean(pred)/mean(Result) ≈ 1.0` — so every outcome-scored gate
passes (a relative-bias rework of Gates 2/3 is equally blind: the holdout's own stable stars
are suppressed). But the blind spot is general: Gate 2's bias `z` divides by the outcome σ,
so on a high-variance stat a real proportional star shrinkage launders into a tiny `z` and
passes (the shipped NBA fantasy-points case — stable stars served at `0.88×` recent form,
Gate-2 `z = 0.22`). Three one-sided legs, OR-ed, cover the failure from different angles:

1. **Recent-form** (the original leg): scores the *stable* top-MeanYr prediction against the
   players' **recent form** (`Mean10`) — the one yardstick the `ratio_meanyr` holdout
   corruption does not suppress (the held-out `Result` is itself suppressed, so a leg scored
   against the outcome is structurally blind to that class). Fails when a stable star is
   projected materially below what his league's stable stars keep of their form in the next
   game. Each report measures that share on the league's training matrices
   (`gate_mean.star_reference`: `Σ Result / Σ Mean10` on the same segment, averaged over the
   markets whose `corr(Mean10, Result)` clears 0.58, or 0.52 where none does), less the 0.03 of shrinkage the owner
   allows (2026-06-21); the NFL is held to the share itself. On 2027-01-02 the references read
   NBA 0.947, WNBA 0.950, NFL 0.936, NHL 0.972, MLB 0.946. Anchored on `corr(Mean10, Result)`,
   because where recent form doesn't predict the outcome (minutes, bursty counts) predicting
   below it is correct regression, not shrinkage. The anchor uses a **`0.58/0.52` hysteresis
   deadband** — a fresh cell is judged at `0.58`, a cell whose leg fired last run keeps being
   judged down to `0.52` — so a cell whose `corr` straddles the boundary can't flip ship state on
   a retrain wobble.
2. **CITL-under** (calibration-in-the-large, every cell): scores the same stable stars'
   `Σ Blended_EV / Σ Result` against the realized outcome, failing when the served prediction
   sits materially below it (`citl_hi < 1 − 0.03`). This is the σ-denominator-free counterpart
   to Gate 2 — it catches the proportional under-prediction the outcome confirms (NBA
   fantasy-points) regardless of variance, and it runs without the anchor because the outcome
   is always a valid yardstick.
3. **Over** (count/ZINB bench): scores `Σ Blended_EV / Σ Result` on the stable *bottom*-MeanYr
   quartile, failing when low-volume players are over-predicted (`over_lo > 1 + 0.03`). Guarded
   by `mean(Result) ≥ 1` so it can't fire on degenerate rare counts where the ratio is
   discreteness, not a defect.

The recent-form and CITL legs are star-side (mean-regression deflates the stars, where recent
form is also the cleanest yardstick); the over leg is the only bench-side check and is scoped to
count families. Live symptom that motivated the original leg: served WNBA FGA projecting a stable
13.4-shooter at 10.1 (Win-Prob pinned at the 0.90 clamp). [research: summarized in the
[Gate 6 design record](archive/superpowers/specs/2026-06-21-gate6-outcome-directional-legs-design.md);
the two `/tmp` briefs it cites were never committed]

**Gate 1 is non-inferiority, not superiority.** Intent #3 is "the deployed ensemble
is *at least as good as* the book," so a statistical **tie passes** — we do not demand
the model *provably beat* the book offline. The ship test is `ci_hi < δ` with
`δ = GATE1_NONINF_MARGIN = 0.005` (≈ 2% of the ≈0.25 book Brier ≈ one SE of these
estimates): the largest ensemble-vs-book Brier degradation we still call a tie. This
is a **tie tolerance, not a degradation allowance** — it admits genuine ties and wins,
still rejects provably-worse and mild-worse-beyond-δ cells, and the "don't loosen the
gate to chase the 75% breadth target" rule is unchanged (δ was set to the tie scale,
not to manufacture ships; more breadth comes from model work, not a looser δ).

Whether it is then **+EV to bet** the cell — and how much — is *not* the gate's job:
that is owned downstream by the EV calc, the Kelly sizer (`kelly_shrinkage =
clip(brier_skill_score, 0, 1)`, so a tie cell is sized to ~0 until it earns edge), and
the 30-day live Gate-2 window (settled count, live book BSS, side precision). The gate
certifies **deployable** (calibrated + uncompressed + tie-or-better); the sizer sets the
stake from measured skill, and live Gate 2 checks that skill against the book on settled
offers. That split is what makes shipping a tie safe.

**Gate 4 is whole-CDF calibration (PIT-KS), not IQR spread.** `pit_ks =
sup|F_model − F_true|` over the predictive CDF *is* the worst-case alt-line probability
mispricing: an alt line at quantile `q` is +EV exactly to the degree `F_model(q)`
matches the truth there, so the KS supremum bounds how wrong any alt line can be. The
PIT is **randomized** (each integer's probability jump spread by `V ~ U(0,1)`) so it is
exactly Uniform under calibration for count *and* continuous families — one threshold
spans both; the non-randomized mid-PIT is lattice-inflated on low counts and would fail
calibrated count cells on discreteness alone. The threshold is `max(δ, 1.358/√n)`:
`δ = 0.05` is the effect-size floor (worst-case mispricing at most ≈ the house vig, the
scale below which the model's own error is smaller than the edge it hunts), and
`1.358/√n` is the cell's KS α=0.05 critical value (never fail a cell below the
miscalibration its sample size can resolve). The old `IQR(EV)/IQR(Result)` compression
proxy was retired here — it conflated between- vs within-player spread and was
fiat-blind on count cells (`IQR(Result) = 0` ⇒ ratio 1.0 by definition); it rides along
as the reported `g4_iqr_ratio`.

**Reported, not gated** (legibility columns on `model_stats.parquet`; never in the
`ship` AND):

- `g1_has_edge` — the old strict-superiority test (`ci_hi < 0`). True ⇔ the cell
  *provably* beats the book, distinct from merely tying it. Lets dashboards/sizing see
  which passers carry a real offline edge.
- `betting_active = ship AND kelly_shrinkage > 0` — the deployable-and-staking subset.
  Breadth has two honest readings: **deployable** (`ship`) and **betting-active**.
- `g1_brier_diff_ci_hi_standalone` — the same paired-Brier upper bound on the
  *pre-blend* model probabilities (`P_standalone`), so each cell shows whether the
  standalone model or the book drives the fused pass. Populated on the next `meditate`
  (the column is dumped by the training pipeline).
- `g4_tail_pit_ks` — the Gate-4 KS restricted to the over-tail (`u ≥ 0.80` of the same
  randomized PIT), the worst-case **alt-OVER** mispricing where boosted parlay legs
  live. It is a sub-supremum of `pit_ks` (so always ≤ it): it localizes *where* the
  deviation sits. The whole-CDF `pit_ks` is a sup that **nets compensating directional
  errors** — a cell can pass Gate 4 while over-pricing the alt-over tail and
  under-pricing the standard line that cancel globally (NFL `receiving-tds`: −4% at
  Over 0.5, +2% at Over 1.5, `pit_ks ≈ 0.04` but `g4_tail_pit_ks ≈ 0.037`, i.e. ~90% of
  its deviation is in the over-tail). It is **not** a gate — the deep tail is too
  sample-starved per cell to threshold without gaming the cutoff — but it flags the
  alt-over wobblers for the fix-queue.
- `central50_coverage`, `central80_coverage` — central predictive-interval coverage of
  the per-row distribution; names the *direction* a KS scalar cannot. Coverage
  materially below nominal (0.50 / 0.80) ⇒ the predictive is too narrow / mislocated
  (under-dispersed); above ⇒ too wide. A cell can win Gate 1 (binary over/under Brier)
  while its predictive is badly shaped — e.g. NFL `receptions` passes g1 yet reads
  `central50_coverage ≈ 0.24` — so these are the route to fixing the NFL SkewNormal
  cells *on merit* rather than loosening a gate.
- `g4_iqr_ratio` (+ `_oracle`) — the retired `IQR(EV)/IQR(Result)` compression proxy,
  kept for back-comparison only; superseded as the Gate-4 statistic by `pit_ks`.
- `book_citl_offline`, `book_citl_native` / `_redecoded` / `_ladder`, `book_share_*` — the
  book's calibration-in-the-large on the test half's sportsbook rows (mean book P(over) −
  outcome, a push as ½), pooled and split by the quote's I6d levelling class (`QuoteSource`
  `book_direct`, `book_redecoded`, `book_ladder_repaired`). A book off the outcome level
  inflates the offline skill measured against it (live-gap-2 H3).

**Auto-pass / fail conventions for blank metrics:**

- **Gate 1 blank** (no book `Odds` in the dump, or no sportsbook-priced row): **auto-pass**
  — no book to beat, model wins by default. A pick'em-only cohort (`"pickem"`:
  Underdog/PrizePicks/Sleeper/… with no sportsbook on the line) is a real line priced at the
  platform's even payout, not book evidence: such rows never enter Gate 1 or the blend fit,
  so a DFS-only cell is book-less and ships on gates 2–6 at weight 1.0 (owner decision
  2026-09-29).
- **Gate 1 book-thin** (`g1_book_thin`: sportsbook-priced rows, `QuoteAuthenticity ==
  "authentic"`, spanning fewer than `calibration.ONE_SE_MIN_CLUSTERS` distinct players, dates
  for team markets): **fail**. So thin a book cannot score Gate 1, and the blend-weight fit
  falls to weight 1.0 on the same floor, so a pass would grant full trust with no book
  evidence. I6d's levelling can thin a quoted cell's book that way (owner, 2026-10-27).
- **Gate 5 blank** (no `P` or no `Line`): **fail** — the cell couldn't compute
  calibration; that's a model artifact, not a free pass. Gate 5 only needs `P` +
  `Line`, NOT `Odds`, so unpriced-but-lined markets still get a real ECE.
- **Gate 4 blank** (no per-row distribution params in the dump ⇒ no `pit_ks`): **fail**
  — no credit for absent calibration evidence. The PIT statistic resolves the old
  `IQR(Result) = 0` degeneracy that made sparse "tds"-style markets undefined under the
  retired IQR gate (randomized-PIT is well-defined on count cells), so that Step 0.4
  blank-pass workaround is closed.
- **Gates 2/3 blank**: fail (couldn't compute).
- **Gate 6 blank** (every leg untestable: recent form below the anchor / no matrix of the league
  where form tracks results to measure its reference on / too few stable stars / over-leg guard or non-count family):
  **auto-pass** — "not applicable", the only blank-is-pass besides Gate 1. Each of the three legs
  auto-passes independently when it can't test; Gate 6 fails only when a leg fires on a positive
  signal.

**Oracle columns.** Gates 1–5 each emit a sibling "oracle" value computed under the
oracle (`pred = Result`; over-prob `= y`, the outcome label, so ½ on a push row):
- Gate 1 oracle `mean = −book Brier` (and CI sits below 0), exposing the book's own
  Brier so the achievable headroom is visible.
- Gate 2/3 oracle `z = 0`.
- Gate 4 oracle `ratio = 1.0`.
- Gate 5 oracle `ece = 0`.
- Gate 6 has **no oracle** — its reference is the external causal floor, not the row's
  own (artifact-suppressed) outcome.

The σ / IQR_true denominators equal the model row, so the oracle row sizes each
gate's natural threshold.

**The gates score the bulk, not the recommended tail.** Gate 1 runs where the model and the book
mostly agree (mean |model − market| .050 on its rows, against .120 on the legs the 5 %-edge rule
recommends), so a cell can pass all six and still overstate its recommended legs. The held-out tail
also pools line types: a row no sportsbook quoted carries the pipeline's own `max(Avg10, 0.5)` line
priced at .5, where the model's tail is calibrated against its own average, while at sportsbook and
pick'em lines it is 13–15 pp over-confident (October 2026 NBA;
[handoffs/live-gap-2.md](handoffs/live-gap-2.md) §5 item 5), so read any tail by `QuoteAuthenticity`
and price band, never pooled.
`sportstradamus report tail-scorecard` replays the 5 %-edge rule on the held-out test rows
at the DFS rungs the archive held and reports that selected-tail gap. It is a training-time
diagnostic and an acceptance input for model-information work
([handoffs/honest-receipts.md](handoffs/honest-receipts.md) §6). It is never a gate, and nothing in
it demotes or withholds a cell.

**The gates score training-matrix features, not served ones.** Every gate reads the held-out test
set, whose rows carry the features the training matrix built. `sportstradamus report feature-parity`
compares what serving fed each model (the serve-time feature log) with the matrix row for the same
player and game, feature by feature and by the model's own probability, and flags a cell whose
difference has a root mean square above one percentage point. It is a dev-side diagnostic like the
tail scorecard: never a gate, and nothing in it demotes or withholds a cell.

### The realized replay and the L2 column (report only)

`sportstradamus report realized-replay` reads offline recommended legs against the live record's
recommended even-pick legs, per cell and league (`data/training/realized_replay.parquet`;
`gap = read − hit`, the sign of `live_gap_per_cell.parquet`; `gap_delta` = offline gap − live gap).
A `--league` run replaces its own leagues' rows in the parquet and keeps the rest.

Its `posted` scope is the one the tolerance reads. Each dump row is priced at the Underdog and
Sleeper rungs the archive ladder held for it, by the dump's own pickle (`--models-dir`); only the
rungs a prop still held at its last poll count, because a rung the app had moved off was gone from
the board, and its line had usually moved toward the model (keeping such rungs doubled NFL legs and
lifted their hit from .537 to .583 on 2026-11-13); the board's record build and the 5 %-edge rule (`finalize_records`, then
`realized.settled_offers`) pick the legs; the recommended legs paying 1.80 to 1.90 inside the live
window are read against the live legs on the same player-dates. `live_same_version` is the share of
those live legs the dump's own pickle read. A held-out dump always predates its version's serving,
so against live it reads two model versions and its `gap_delta` mixes the replay's skew with version
drift (share 0); a forward dump, a version scoring the dates it served, reads like for like and
reproduced live within .013 per league in the live-gap-2 lane's forward read (2026-11-13).
The tolerance is `gap_delta` within .03 on `posted` league rows with at least 100 live legs
(`LIVE_MIN_LEGS`) and a same-version share of 1. A release gate may read this file only once that
tolerance is met and the cell order matches live (owner 2026-10-30,
[handoffs/live-gap-2.md](handoffs/live-gap-2.md) §5 item 5); today it is a report.

The `cell`, `league` and `l2` scopes are the first replay, kept until L2's pre-registered read below
ends: the 5 %-edge rule (`realized.recommended`) over each cell's held-out rows dated
before `--offline-before` at market lines — pick'em rows and sportsbook rows within .06 of even, never
a synthetic or EV-derived line, and never a pick'em row the live board itself drops (the
unquoted-disagreement gate) — at the 1.83 even pick.

The `l2` rows are the league-level gap form the market-centre brief froze: near-even sportsbook rows
plus pick'em rows of cells whose test over-rate sits in [.40, .60], the recommended tail, floors of
300 rows over 20 dates and 100 live legs, `implied_live_hit_lb = live_read − gap_hi` (the live
claimed mean plus the one-sided 90 % lower bound of `hit − read`) and
`l2_flag = implied_live_hit_lb > 1/1.83`. Its
pre-registered read: over six league-windows (two 30-day windows each for NBA, NFL, NHL, run with
`--live-start`/`--live-end`) the flag agrees with live's side of .5464 in ≥ 5 of 6 and the gaps sit
within .03 in ≥ 4 of 6; killed at ≤ 3 of 6 or misses > .05 in ≥ 3 of 6. Never a gate.

### The priced-row verdict (`ship priced`)

`sportstradamus ship priced` (`scripts/priced_score.py`) judges a candidate against a baseline on
the priced population (CLAUDE.md, "Judging model changes"). P1 is each cell's dump rows whose
`QuoteAuthenticity` is `pickem` or `authentic`, at their own `Line`; P2 is the Underdog and Sleeper
rungs a prop still held at its last poll, the `posted` scope's selection above. Each arm reads its
own served probability and mean (its dumps re-served through its own pickles, `--*-models`). Per
row, candidate minus baseline, negative better: `p1_dmse` (squared error of the served mean, in % of
the row's cell's baseline MSE, so cells pool), `p1_dbrier` and `p2_dbrier` (Brier at the line,
×10⁻⁴, pushes dropped), and `toward_book` (information only). Intervals: 95 %, 500 resamples of
whole game dates. A league's primary statistic is `p2_dbrier` when its rungs span 20 game dates,
else `p1_dmse`; each cell reads its league's primary on its own rows. KEEP: the primary's interval
lies wholly below zero and no other statistic's wholly above. KILL: any statistic's lies wholly
above. NEUTRAL otherwise, and always when the primary spans fewer than 20 dates; a statistic over
fewer than 20 dates is reported and never judged (a date bootstrap that thin runs narrow). A
value both arms serve alike to float rounding (rtol 1e-12) is no change, so a probability-only
candidate (a posthoc map switched off) reads `p1_dmse` exactly 0 rather than an interval of noise.
`--baseline-book` judges against the sportsbook (P = 1 − `Odds`, mean `Book_EV`, authentic rows)
for cells production serves at the consensus. Beside each interval, the bootstrap's standard error
(`se`) and `deff_player`: the design effect of the change's clustering by player across dates,
from the one-way ICC of player-date means (a date's rungs are already drawn together). Both are
information; rule PR-1 below reads them. Beside `--out`, `<stem>.by_quote_class.csv` reads each
cell apart by quote class, `authentic` or `not authentic` (a P1 row by its own class, a P2 rung by
its prop's), with the main table's statistics and seed; it never changes a verdict. A refit
pickle (below) scores no row dated on or before its `refit_through`.

The arms. Candidate and control are refit at the same cut with the served parameters
(`meditate --params-from`, `--frozen-matrix-dir` on the matrix pinned before the cut,
`--artifact-output`), the control on the matrix before the change, so refit noise cancels; both
score the same rows. A forward window starts the day after the served version's matrix build; a
league whose window spans fewer than 20 dates is judged on the held-out test half, the forward
rows as a check. A bar read on the window that selected a candidate is optimistic: success is
claimed on later dates only. The live-gap-2 lane sends by league on KEEP
([handoffs/live-gap-2.md](handoffs/live-gap-2.md) §5).

### The rung book leg (`book_leg: "rung"`, X3)

A cell whose `stat_meta.json` entry carries `book_leg: "rung"` prices its book leg from the
sportsbooks' raw ladder rungs at the offered line (`model/book_quotes.py:apply_rung_book_leg`,
read by `Archive.get_ladder_rungs`, each sportsbook's latest poll, the DFS boards excluded) instead
of the decoded composite EV: `Market EV` is the rungs' mean over-probability (exact rung, else a
logit interpolation between the bracketing rungs, at least two sportsbooks), `Market Projection`
the mean that decodes back to it, and a hurdle count cell (ZINB with a historical gate) solves the
rung's P(0) into a per-row `Book Gate` on its 0.5 line only, the base mean staying the model's own.
Rows no two books price keep the decode. Where the leg applied the record reads
`Quote Source == "book_rung"`, authentic, with `Quote Books` the count and `Quote Line` the offered
line. Accepted per cell by the X3 read (`docs/archive/researcher_model_class_and_edge.md`; the
per-cell NHL verdicts in [handoffs/live-gap-2.md](handoffs/live-gap-2.md) §5 item 5); the owner
flips the knob. Default `"quote"` is the decode every other cell runs.

### The book pull (`book_pull`, Wave 4.1)

A cell whose pickle carries `book_pull` b serves P′ = b·M + (1 − b)·P on rows with an authentic
sportsbook quote, after temperature, the probability-stage post-hoc and the reference anchor
(`helpers/distributions.apply_book_pull`): b is the share of the way from the model's price to
the book's. M is the sportsbook's over-probability at the row's line: serving's `Market EV`; in
training the test row's book price, so the dump's `P`, the gates and `ship priced` score what
serves; in the replay (`scripts/tail_pricing.serve`) 1 − `Odds` at a dump row's own line and the
decode of `Book_EV` at a rung. b = 0 serves the model unchanged, b = 1 the book; every other row
keeps P. Training pulls the test half only: the validation side, where
temperature, the post-hoc and the blend weight are fit and from which a canonical run's
`brier_skill_score` and `kelly_shrinkage` come, stays unpulled. Structural (two-part, affine)
candidates are never pulled. `meditate` copies the cell's `stat_meta.json` `book_pull`
(absent: no pull) into the pickle, and serving and the replay read only the pickle, so a knob
reaches production with the league's next send.

The knob comes from the league's book-pull read on the arm it sends
([archive/researcher_book_pull_rejudge.md](archive/researcher_book_pull_rejudge.md), "4.1
pre-registration" and "Serving a KEEP"): b = 1 − λ\*, where λ\* = Σ(y − M)(P − M) / Σ(P − M)²
is the model's closed-form weight on the arm's held-out authentic rows, clipped to [0, 1], one
value per league, judged by `ship priced`'s rule with the pull applied (NFL's 11-22 read: λ\* .86,
b .14; NBA's 11-23 read: λ\* .17, b .83). A KEEP sets the knob on the read's cells except any that
reads KILL; a send without a read clears it. Rung-leg cells and NHL goals take none: the replay
does not rebuild their live book leg.

### Refit through the newest rows (`refit: "all"`, Wave 5)

A cell whose `stat_meta.json` carries `refit: "all"` serves booster(s) refit on every matrix row
(`training/refit.py`). Once the canonical run is done, the distributional model refits through the
70 % fit's own recipe, target and round count, and a plain-anchored cell's mean anchor refits at
its early-stopped round count; there is no new search and no new early stopping. Every layer
carries over from the 70 % fit: the decode, the blend weight, the dispersion and post-hoc stages,
the temperature and `book_pull`. The six gates, the `model_stats` gate columns, the test-set dump
and SHAP keep describing that fit, since a refit's prediction on a held-out row is in-sample. The
pickle records `refit_through` (the newest game date the refit trained on), `refit_rows`,
`refit_rounds` and `sibling_booster_sha256`; `model_stats` reports the first three. The knob sits
outside the strategy identity, as `book_pull` does. Hurdle cells, affine-expert strategies and
holdout-blind runs refuse it; the hidden `meditate --refit` flag overrides it in a sandbox.

Offline, a refit pickle scores no row dated on or before its `refit_through`
(`scripts/tail_pricing.out_of_sample`: `ship priced`, the replay's `posted` scope,
`tail_scorecard`, `report feature-parity`). A refit is therefore judged on rows after its cut
only: arms refit at a cut and read the forward window, or a pseudo-forward window at an earlier
cut, never their own test half. For the same reason every sweep trial and confirm run is
knob-off (`model_strategy.registry.meditate_command` passes `--refit none`): the trials are
holdout-blind, and a confirm's harm guard reads its canonical refit's test half, which a refit
would have trained on. A knob cell's kept pick therefore serves its 70 % fit until its next
knob-on retrain (the weekly `meditate` or a send retrain).

### The books'-lean paper test (X2, closed)

A model-free paper rule on settled legs: where the sportsbooks' rungs at the posted line, as of the
leg's scoring, lean .55–.65 to a side, take that side at the payout the app posted for it.
Pre-registered in `docs/archive/researcher_model_class_and_edge.md` (X2); never a serving rule.
Closed by the owner on 2026-11-11 after look 1, which killed by construction (the apps' shade
covers the books' lean): [handoffs/live-gap-2.md](handoffs/live-gap-2.md) §5 item 5. Its command,
`admin books-lean`, was deleted on 2026-12-01; git history holds it.

### The money table and the EV fit (`report play-replay`, report only)

`reflect` writes two tables every night. `data/runtime/play_record.parquet` scores each named
pick rule ("play") per league and pick kind in money over the trailing 90 days;
`data/runtime/live_fit.parquet` holds the weights the settled posted picks put on the app's fair
price, the sportsbooks' same-line price and the model's probability, which price each offer's
`EV`. `sportstradamus report play-replay` scores the plays over any window of a history; with
`--walk-forward` it prices each game date's `EV` from fits on earlier dates and prints the fit's
own checks. Neither table gates a cell: the weights are the model lane's scoreboard, and the
money table becomes the input of `main`'s money test when that is built. Design, evidence and
the keep rule that reads them: [handoffs/profit-engine.md](handoffs/profit-engine.md) §5.

---

## research → devel, supersede an incumbent: S1 + S2 + S3 (Phase 3)

A cell with priced validation rows picks its recipe by rule PR-1 (next section); the rest keep
this bar. A challenger replaces an established baseline only if **all three** hold. Computed by
`supersede_verdict()` on two row-aligned test-set CSVs via
`sportstradamus ship scorecard --baseline ... --candidate ...`.

| # | Gate | Rule |
|---|------|------|
| S1 | **Pass all 6** | The challenger clears every set-baseline gate above. |
| S2 | **Paired Brier CI** | `d_i = brier_current_i − brier_new_i` per shared event; 95% CI of `mean(d)` must have `ci_lo > 0` (CI excludes 0 in the new model's favor). The CI is a row bootstrap, not date-clustered, so it is narrower than Gate 1's. |
| S3 | **Paired Sharpe (backdated)** | Run the dashboard's Kelly-sized profit-sim (`strategies/profit_sim.py`) on the shared events for each model; the Memmel z of `sharpe_new − sharpe_current` must exceed 1.645 (one-sided 5%). |

The confirm walk applies the same rule twice. Blind, it ranks a live cell's nominees against the
incumbent recipe's own full-HPO run on the cross-fit validation half; the chosen nominee's
canonical refit then meets the served incumbent's test set once, and that verdict decides the
swap.

### Recipe choice on priced rows (rule PR-1)

`ship sweep` and its confirm walk choose a priced cell's recipe on the rows we price
(`training/model_strategy/priced_select.py`; pre-registered in the live-gap-2 lane brief
`researcher_priced_recipe_selection.md`). The gates decide eligibility only.

- **Tier**, fixed from the incumbent's blind validation dump before any contrast: `P2` when its
  posted Underdog/Sleeper rungs span 20 game dates, else `P1` when its `pickem` and `authentic`
  rows do, else `U`, which keeps S1 + S2 + S3 above. A withheld cell meets the book on its
  authentic rows (`ship priced --baseline-book`) and counts no rungs; under 20 dates it is tier U,
  printed "not judged against the book". The incumbent trains first in every sweep, beyond the
  trial budget, because every contrast reads its dump.
- **Ranking**: `ship priced`'s `p1_dmse`, candidate minus incumbent on the blind dumps, in every
  priced tier. A blind dump's P is out of fold while its pickle holds the whole-fit calibration,
  so the selection half cannot be re-served at a rung; `p2_dbrier` is read on the test half only.
  The standard error `s` is the date-bootstrap SE × √`deff_player`, and the estimate is shrunk to
  `d̂·τ₀²/(τ₀² + s²)` with τ₀ = 1.0 % of the incumbent's MSE (`p1_dmse`) or 10 ×10⁻⁴
  (`p2_dbrier`).
- **Eligibility**: a blind 6/6 (S1) and a served mean at most twice the matrix's largest `Result`.
  Each sweep prints the best priced corner eligibility excluded and the gate that excluded it. TPE
  minimizes the shrunk contrast, an excluded corner is infeasible, and slack only orders compute.
- **Pick**: the eligible nominee with the lowest shrunk contrast switches only below `−0.5·s`.
  Nominees within `0.25·s` of it tie; fewer axis changes from the stat_meta recipe win, then
  higher slack. Otherwise the incumbent stays.
- **Confirmation**, the pick's one test-half read: S1, and a harm guard that reverts when the
  tier's primary (`p2_dbrier` on P2, `p1_dmse` on P1) reads above `+1·s`, or its or `p1_dmse`'s
  interval lies wholly above zero over 20 dates. A refit whose blend weight moved more than .15
  from its nominee's must instead read below zero. S2 and S3 print and never hold a priced pick;
  a tier-P2 refit whose rungs cannot be replayed reverts.
- **Record**: each pick's selection and test-half reads, with both blend weights, go to
  `research/priced_picks.csv`; the selection-to-test slope and the τ₀ re-estimate
  (DerSimonian–Laird, by hand after a league sweep, for the next sweep only) are read off it.
- **No weight floor.** A book-riding candidate wins only where the book itself prices better on
  the priced rows, which CLAUDE.md says to keep ("agreement with the line is information").
- **Book pull.** Both sides run at the cell's stat_meta `book_pull`. The pull moves P, never the
  mean, so the ranking is unaffected; the test-half P2 guard reads at the served pull.

The league verdict and the send stay with `ship priced` on the assembled league candidate.

---

## Serving control — default-deny via stat_meta `shipped` field

`data/config/stat_meta.json` is the **canonical, hand-curated** per-cell
record. Every cell carries `{"dist", "shipped", "target_normalization",
"posthoc"}` plus optional knobs, where `shipped` is one of `"withheld"` /
`"devel"` / `"main"`:

- `"withheld"` — `prophecize` prices the cell's offers at the book consensus
  instead of its model; an offer no sportsbook quotes (fantasy points, for one) leaves
  the board. `meditate` prunes its pickle (a volume denominator in `VOLUME_STATS` keeps
  its pickle for the league's projections).
- `"devel"` — the production-tracking branch (`devel`) trains + ships
  the cell, and live Gate 2 scores it over a rolling 30-day window.
- `"main"` — the cell also passed Gate-2 graduation; it's locked in on
  `main`.

This is **default-deny**: only cells the human explicitly promotes
(`shipped` ≠ `"withheld"`) serve. Promoting a Gate-1 passer is a
one-line edit (`"withheld"` → `"devel"`). A live Gate-2 verdict (`demoted`
in `ship graduation`) never removes a cell from `devel`: it only holds the
cell's promotion to `main` until the cell passes (owner, 2026-10-21).
Demotion from `devel` is equally manual: a
served cell whose weekly retrain fails the fresh gates is **warned about**
(meditate's SHIP-GATE WARNINGS table; `ship config --branch devel` repeats
it) but keeps serving until the human flips it back to `"withheld"` (next
meditate prunes the pickle) or runs `ship config --branch devel --prune`.
Meditate's table also lists a served cell whose temperature fit sits at its
upper bound, even when every gate passes: the bound flattens the price toward
.5 at the sportsbook quote line and at every line of a prop with no sportsbook
quote, which no gate scores and a posted-rung read (`ship priced`) shows. An
alternate line of a quoted prop keeps the model's own shape around the quote
line's price (`helpers/distributions.anchor_to_reference`). `ship config` does
not repeat this flag.
`sportstradamus ship config --branch main` mutates `stat_meta.json` monthly
(`reflect`'s `gate status` stage, due the 1st, runs `scripts/gate_status_update.sh`) to
promote graduated cells `"devel"` → `"main"` and demote the rest back to `"devel"`; the
script opens a PR a human merges.
`ship config --branch devel` only validates the current state
and prints a summary — devel promotions are direct edits.

**Classifier:** `training.graduation.classify_lifecycle` applies the live
rule in the table below after one offline precondition: a missing or
negative Gate-1 BSS leaves the cell `not-shipped`.

---

## devel → main (live)

| Case | Threshold | Where |
|---|---|---|
| **No incumbent in main** | ≥ 200 settled offers in the 30-day graduation window (the offers Receipts counts, `realized.settled_offers`: posted, and a prop whose line moved only at the lines it last held), live `book_bss ≥ 0`, and neither side's live precision below `MIN_PRECISION_SIDE` (0.50). No realized-money threshold: models are never promoted, demoted or withheld on realized ROI (owner rule, 2026-10-04); `profit_sim_yield` / `profit_sim_kelly_yield` in `data/runtime/live_metrics_per_market.parquet` are display-only | `nightly.py` writes the parquet; `training.graduation.classify_lifecycle` reads `n_settled`, `gate2_book_bss` and the side precisions |
| **Incumbent in main** | No separate rule: nothing compares a challenger with the incumbent on live data, and live ROI is never a threshold | — |

Live precision and both profit sims count the model's own bets: each player row at the
side the model read at a half or more, where the platform sold it (`nightly._bettable`).
Where the board named an offer at its other side, which the fit valued higher, history still
holds the model's (`realized.on_model_sides` at the write; the board's is in `Board Bet`); a
lone side the model reads under a half is on the row because it is the one sold, and is no
bet of the model's. A game line's row names one outcome of
several and counts as posted. `predicted_over_rate` counts a row naming another side as the
model's call for its own. Also, `Market Prob` is the bet side's
book probability on either side, so no Under inversion is applied.

A cell with no row in `live_metrics_per_market.parquet`, or fewer than 200 settled
offers in the window, stays `in-test`.

Plus, when changing the deterministic-mode pipeline: the determinism gate must be
green for every league with cached parquets
(`tests/integration/test_determinism_gate.py`).

---

## The training stats table (`data/training/model_stats.parquet` + `.csv` mirror)

Single source of truth for per-cell training diagnostics. Written by
`training/report.py:report()` at the end of each league pass of a `meditate`
run as **one wide row per `(league, market)` cell**; consumed by:

* The Streamlit dashboard (`dashboard/surfaces/lab_training.py`) — tab views
  by metric family with `lifecycle_state` joined in from
  `training/graduation.py:lifecycle_table()`.
* The dashboard's slip rail (`dashboard/components/slip_builder.py:slip_shrinkage`)
  — the lowest `kelly_shrinkage` among a slip's cells is its stake's trust weight.
* `training.graduation.read_gate1` → `ship graduation` /
  `ship config` for Gate 1 ↔ Gate 2 promotion logic.

`model_stats.csv` is a literal mirror written next to the parquet so the
same numbers are browseable from VSCode without a parquet viewer; the
parquet is authoritative on disagreement and is the only file readers
consult.

### Column groups

One row per cell, about 130 columns.

| Group | Columns | Owner |
|---|---|---|
| Identity | `league`, `market`, `distribution`, `shipped` | `meditate` + `stat_meta.json` |
| Sample | `n_validation`, `historical_zero_rate` | `meditate` + scorecard |
| Scoring | `brier_book`, `brier_model`, `brier_skill_score` (↑), `log_loss_book`, `log_loss_model`, `nll` | `meditate` |
| ECE | `ece_equal_mass`, `ece_null_bias`, `ece_debiased` (↓): the gate layer's `g5_ece`, `g5_ece_null_bias` and `g5_ece_debiased` under the table's own names (`training.report.GATE_TWIN_COLUMNS`) | `training.gate_rows.compute_gates` |
| Discrimination | `roc_auc` (↑), `accuracy` (↑), `precision_over` (↑), `precision_under` (↑), `prediction_std` | `meditate` |
| Over rates | `predicted_over_rate`, `empirical_over_rate`, `over_pct_ev_gt` (↑), `over_pct_ev_lt` (↓) | `meditate` |
| EV / line | `model_ev`, `mean_line`, `result_mean`, `mean_ev_diff` (↑), `median_ev_diff` (↑), `frac_ev_gt_line` | `meditate` |
| Plain baseline (report-only) | `plain_mse_ratio` (a plain LightGBM squared-error fit's test MSE over the model's own mean's; below 1 the plain fit wins), `plain_mse_ratio_priced` (the same on `pickem` / `authentic` rows), `plain_rounds`; the dump's `Plain` column holds its mean (`training/plain_baseline.py`) | `meditate` |
| Refit (report-only) | `refit_through`, `refit_rows`, `refit_rounds`: blank unless the cell's `refit: "all"` served booster(s) refit on every matrix row (`training/refit.py`); every other column describes the 70 % fit either way | `meditate` |
| Kelly | `kelly_shrinkage` (↑), `model_weight`, `n_authentic_validation` (sportsbook-priced validation rows; `pickem` DFS-only rows excluded), `n_blend_fit_clusters` (rows and distinct clusters behind the weight fit; below the cluster floor `model_weight` is 1.0 and the skill / Kelly columns are NaN) | `meditate` |
| Book level (report-only) | `book_citl_offline` (mean book P(over) − outcome on the test half's sportsbook rows), `book_citl_native` / `_redecoded` / `_ladder` and `book_share_*` (the same, split by the quote's I6d levelling class) | `meditate` |
| Shape | `model_shape`, `empirical_shape`, `shape_ratio`, `marginal_shape`, `dispersion_cal` | `meditate` |
| Ship gates | `g1_brier_diff_mean` (↓), `g1_brier_diff_ci_lo/hi` (repeated as `g1_ci_lo/hi`), `g1_brier_diff_mean_oracle` (+ oracle CI, repeated as `g1_ci_lo/hi_oracle`), `g2_star_z` (↓), `g3_bench_z` (↓), `g4_pit_ks`/`g4_pit_ks_max` (↓; `g4_iqr_ratio` reported), `g5_ece_debiased` (↓), `g6_star_ci_hi`/`g6_star_ref`, `g6_citl_ci_hi`, `g6_over_ci_lo` (all cells), `g1_book_thin`, `g1_pass`…`g6_pass`, `ship` | `training.gate_rows.compute_gates` |
| HP | `hp_rounds`, `hp_leaves`, `hp_lr`, `hp_min_child`, `hp_l1`, `hp_l2` | `meditate` |
| Calibration | `cv`, `std` (from `stat_calibration.json`); `temperature` (the over-probability temperature; at its cap meditate's ship-gate warnings list the cell even when every gate passes) | `meditate` |

### Reading the parquet

- `brier_skill_score > 0` ⇔ model beats book on Brier;
  `kelly_shrinkage = clip(brier_skill_score, 0, 1)` — the value the slip
  rail's stake reads (`slip_shrinkage`).
- `over_pct_ev_gt` high & `over_pct_ev_lt` low ⇒ EV-positive picks
  actually win more.
- `shape_ratio` ≈ 1.0 ⇒ well-calibrated dispersion;
  `dispersion_cal = 1.0` ⇒ no fix needed; `< 1.0` ⇒ model over-dispersed.
- `model_weight` near 0 ⇒ bookmaker dominates; near 1 ⇒ model dominates.
- `ship == True` ⇔ all six offline gates pass on the most recent
  test-set CSV; see `docs/ship_gate.md` for the threshold rationale.
- `g1_book_thin == True` ⇒ the cell's sportsbook rows span fewer than 10 players
  (dates for team markets), so Gate 1 fails instead of passing as book-less.
- A push is half an Over in training's label (`training/labels.over_label`):
  the Brier, ECE, `empirical_over_rate` and Gate 1 / Gate 5 columns score it as
  ½, while `log_loss_*`, `roc_auc`, `accuracy` and `precision_*` use settled
  rows only. The ECE and gate columns follow the rule for every cell at once;
  the columns copied from a model file follow it as that cell retrains.

### Standalone A/B-test harness

Tests a model update without touching production:

```bash
sportstradamus ship scorecard \
    --baseline data/test_sets/NBA_PTS.csv \
    --candidate /tmp/NBA_PTS_centered.csv
```

The CLI never writes `model_stats.parquet` — that file is owned by
`training.report.report()`. In `--scorecard-out` mode the CLI writes a
sandbox CSV (defaults to `/tmp/scorecard.csv`) so A/B runs can't clobber
production data.

## How to tighten / loosen later

- **Too many cells fail Gate 4** → raise `_GATE4_PIT_KS_DELTA` toward the next
  effect-size tier (0.06–0.075) or loosen Gate 5 (raise `GATE5_ECE_MAX` to 0.10–0.15).
  G4 is the binding constraint at the strict bar (most NBA/WNBA skill-stat cells fail it
  on under-dispersion); G2/G3 are gentle by default under σ-norm. Do **not** tune δ to a
  cell's own KS to manufacture a pass — δ is the worst-case-mispricing-we-call-a-tie, a
  vig-scale tolerance, not a knob to hit a breadth target.
- **Quality too low** → tighten G4 (lower `_GATE4_PIT_KS_DELTA` toward `1.358/√n`, the
  pure-noise floor) or G2/G3 (`< 0.3`).
- **NFL low-N false KILLs on Gate 1** — *resolved* by the non-inferiority margin. The
  95% CI is naturally wide on cells with < 1000 events, so under the old strict
  `ci_hi < 0` a real-tie thin-N cell would straddle 0 and KILL. `ci_hi < 0.005` admits
  the genuine ties (e.g. NFL `passing-yards`, `ci_hi ≈ 0.002`) while still failing a
  wide CI that reaches past δ. This is a principled tie tolerance, **not** an N-aware
  floor that would silently widen with small N — degradation past δ still fails at any N.
