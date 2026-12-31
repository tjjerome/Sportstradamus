# In-repo research brief: revising the EV fit (responsiveness, shared weights, fitted book mean, long odds)

**Erratum (lane, 2026-11-28).** §3 and §5 read M1's NFL modified-payout result, −8.75 [−13.98, −5.97], as a loss to be explained. It is a gain: the figure is the EV fit's log loss with the fitted average as input less its log loss with the plain mean. **Outcome of §2 (lane, 2026-11-28).** The Sleeper deviation failed its own rule at every strength of the grid, so the built fit keeps Sleeper apart ([handoffs/profit-engine.md](../handoffs/profit-engine.md) §5.1).

**Questions.** Q1, how the EV fit (`live_fit.py`) should follow a model that gets better; Q2, whether to share its weights across pick kinds; Q3, how to take one fitted sportsbook consensus that is also the board's consensus line; Q4, how to treat long-odds legs; Q5, which tests and kill lines the revision should carry. **Written** 2026-11-28.

**Scope.** Read-only.
- **My reads.** The lane's walk-forward leg files, `research/ev_fit/lens_study_legs.parquet` and `shared_weights_legs.parquet` (138,403 posted legs on 38 game dates, 2026-10-19 to 11-25), and the M1 consensus fits, `research/m1/ladder_fits_*.pkl`. My scripts and outputs are in `/tmp/researcher_ev_fit_revision_work/` (d1 to d5).
- **The lane's grid.** The lane has also run its registered Stage 1 grid: `research/ev_fit/revision_grid.out`, `revision_grid_followup.out` and `revision_grid_f3.out`.
- **The built state.** The worktree's *uncommitted* `live_fit.py` holds the result: weights shared across kinds plus one 14-day `w_model` correction per league, with a prior of 1,000 legs. f3 reproduces it to 5e-16. This brief judges that built state.
- **Intervals.** 95 %, resampling whole game dates.

**Terms.**
- *Share of a step:* the fitted weight's move divided by the true weight's move, after the model's true weight jumps.
- *Served legs:* legs that carry the model term rather than book fallback.
- *Lift:* the fit's value of a leg minus the app's price × payout. *Realized lift* is paid minus that same price × payout.
- *Per 10,000:* log-loss gain × 10⁴; positive is better.
- *Harness reads* (the lane's grid; outcomes redrawn on the real legs): **R1**, the share of a 0.2 → 0.8 jump in `w_model` shown k days later, counted from the true 0.2 so the prior's steady pull counts against it ("nights" adds a league-night shock); **R1u**, R1 at 14 days when only half the markets jump, read on those markets and on the rest; **R2**, the paired log-loss gain against the as-built per-kind control; **R4**, in a world with no edge, legs valued at 1.00 or more per 33 dates and the top 1 %'s claim against its true value; **R5**, the daily step SD of `w_model` and the share of yesterday's top 70 still in today's.

## TL;DR

- **Q1, following a better model: GO WITH CHANGES to what is built.**
  - **The built form is the right one:** a slow shared fit plus a fast correction centred on it. On the lane's harness it shows 0.84 of a jump at 14 days (0.81 with league-night shocks), at −0.12 [−1.09, +0.79] per 10,000 against control. No single fit gets there: the fastest shows 0.74 and costs −1.9 [−3.8, −0.1].
  - **Its price is paid every day,** though no weight drifted in 38 dates (Nyblom tests: 2 of 48 past the 5 % point, where chance gives 2.4). Against the same fit uncorrected:
    - no-edge legs valued ≥ 1.00 go from 0.43 to 4.8 per 33 dates;
    - the top 1 %'s over-claim goes from .013 to .022;
    - the daily step SD of `w_model` goes from .015 to .041;
    - real legs valued ≥ 1.00 go from 76 to 214, and those paid .931 against a claimed 1.017.
  - **One correction per league smears credit.** When half a league's markets improve, it shows .59 of the jump on them and .50 on the rest.
  - **Change:**
    - Key the fast term to *registered* changes that name their cells: a deviation δ on those cells' legs, centred on the old weight, with prior n₁₄/4. That shows 0.67 / 0.80 / 0.89 of a step at 7 / 14 / 28 days.
    - Add a nightly drift monitor as the backstop.
    - If an always-on correction stays, raise its prior to 2,000: 0.76 at 14 days and 0.87 no-edge legs per 33 dates, inside the original AT4 bar of 1.
    - Price the lower bound that `ev_edge` reads with the date-clustered covariance.
    - A term per raw `Model Version` stamp is a trap.
- **Q2, sharing weights across kinds: GO WITH CHANGES.** Share them, but give Sleeper a deviation shrunk toward the shared weights.
  - Complete sharing is +0.2 [−0.3, +0.8] overall but loses on long legs: Sleeper payout ≥ 1.9 by −8.2 [−17.6, +0.1], Underdog modified ≥ 1.9 by −3.1 [−5.6, −0.6].
  - The lane's `platform` fit (Sleeper fitted apart) reads best on cost (+0.29 [0.00, +0.59]) and on picks (paid .982 [.945, 1.018]). But it brings back the per-kind no-edge count: 13.5 per 33 dates against shared's 0.43.
  - The shrunk deviation sits between the two and is untested.
- **Q3, the fitted book mean: GO WITH CHANGES.**
  - One fitted function P_cons(over L | quotes) per league, fitted on the books' own graded quotes and frozen monthly.
  - Two read-outs: the board's line L\* (where P_cons = ½) and the EV fit's book input P_cons(app's line).
  - Fit it sequentially. In class A the EV fit is invariant to a global level-and-slope change of its book input. That is why M1's fitted mean "added nothing" there.
  - Book- and market-specific terms are not covered by that invariance. M1 saw −8.75 [−13.98, −5.97] in NFL modified, so test by league × kind.
  - An outcome-fitted logit slope stands in for power or Shin devigging. Store both raw prices from now on.
- **Q4, long odds.**
  - **The fit already corrects the app's favourite–longshot bias** with the two-parameter linear-in-log-odds form, c + a1·x0. On Sleeper, hit minus the fit's chance stays within ±0.013 in every price band.
  - **Near-even legs are not penalized** for the long legs' record.
  - **Sleeper's long legs are priced at about the app's price** and returned −0.036 [−0.095, +0.017] against it. The bad predictions are the served model's: it claims .53, and they hit .43.
  - **The gap inside the lists has three causes:** selection on noisy lift; Underdog's raised long legs being under-valued (realized +0.047 [+0.013, +0.079] against a claimed +0.005); and complete sharing.
  - NO-GO on a cap. NO-GO on curvature by default (test one odd term for Underdog modified). A long-side deviation is report-only.
- **Q5, tests and kill lines.** The registered harness has the right shape. Fixes:
  - Draw one latent outcome per prop, shared by all its legs. Today each leg draws alone; the real design effect of `w_model` is 1.3 to 3.2.
  - Count no-edge *bounds* that clear, on the clustered covariance.
  - Put intervals on the honesty bands. The built fit's top two bands claim .982 and 1.017 and paid .937 and .931.
  - Run a registered-change spec and the shrunk Sleeper deviation through the same harness.
  - Choosing a half-life from real outcomes alone needs 70 to 280 dates.

## 1. Q1, tracking a changing coefficient

**Verdict: GO WITH CHANGES.** Keep the two-part machinery, aim it at registered changes, and fix the bound's covariance.

**The candidates are one family.**
- **Dynamic logistic regression** with random-walk weights is the reference model, fitted online by Laplace or Kalman-type updates (Fahrmeir 1992). McCormick et al. (2012) implement its drift as a forgetting factor tuned by the posterior predictive.
- **An exponentially discounted likelihood under a fixed prior** is the same thing under other names: stabilized forgetting (Kulhavý & Zarrop 1993), a power prior with a₀ = δ^age on each older day (Ibrahim & Chen 2000), and Smith's (1979) power steady model.
- **A window** is a boxcar kernel.
- **The two-part form** puts a power prior on the older block.

**How forgetting and the prior set the response (linearized; d4).**
a_j is the weight on data j days old, n_j the served legs that day, n0 the prior in legs, ms the model gap's mean square and deff the design effect.

    share(k) = Σ_{j≤k} a_j n_j / (Σ_{j≤90} a_j n_j + n0)
    SD(ŵ)² = deff · Σ_j a_j² n_j / ((Σ_j a_j n_j + n0)² · ¼ · ms)
    two-part, fast part centred on the slow fit:  share ≈ s_slow(k) + (1 − s_slow(k)) · N_k/(N_k + n_f)

The kernel decides how much of the data falls after the change. The prior sets the floor of the denominator. The first line reproduces `weights_room.out`: NBA Sleeper class C shows 0.68 of a true weight against 0.683 predicted.

The inputs, for shared weights by league × class:
- served legs per calendar day: NBA A/B/C 272/132/597, NHL 427/100/455, NFL 62/58/162;
- RMS model gap: 0.17 to 0.60 logit;
- deff of `w_model`: NBA A 3.17, NBA C 2.23, NHL A 2.52, NHL C 1.72, NFL C 1.79, the rest 0.6 to 1.3.

| Setting (full 90-day window) | Share at 14 d: NBA C / NHL C / NFL C | SD of `w_model`, same strata | Board picks' over-claim from weight noise (d5) |
|---|---|---|---|
| Equal 90 d, prior 4,000 | .15 / .14 / .12 | .036 / .054 / .043 | +.003 |
| Half-life 14 d, prior 1,000 | .47 / .46 / .38 | .053 / .081 / .063 | +.006 |
| Two-part: slow + fast half-life 7 d, n_f 250 | .73 / .72 / .66 | .078 / .120 / .104 | +.012 |
| Window 14 d, prior 250 | .97 / .96 / .90 | .095 / .145 / .126 | +.016 |
| Registered change, n_τ = n₁₄/4 | .80 / .80 / .80 | .087 / .135 / .125 for about 14 days after a change, base values otherwise | base value outside earning periods |

**On the lane's harness** (pooled over served legs; the built correction and its neighbours, all on the shared fit):

| Fit | R1 at 7 / 14 / 28 d (nights, 14 d) | R1u: jumped / rest | R2 vs control | R4: no-edge legs ≥ 1.00 per 33 d | R5 step SD | Real legs ≥ 1.00: n, says, paid |
|---|---|---|---|---|---|---|
| no correction | −.02 / .07 / .24 (.06) | .03 / −.01 | +0.23 [−0.33, +0.79] | 0.43 | .015 | 76, 1.015, .908 |
| 14 d correction, prior 2,000 | .34 / .76 / .79 (.74) | .54 / .45 | −0.06 [−0.99, +0.82] | 0.87 | .037 | 190, 1.017, .938 |
| **14 d correction, prior 1,000 (built)** | .38 / .84 / .85 (.81) | .59 / .50 | −0.12 [−1.09, +0.79] | 4.8 | .041 | 214, 1.017, .931 |
| 14 d correction, prior 500 | .40 / .88 / .89 (.86) | .62 / .52 | −0.17 [−1.16, +0.79] | 13.0 | .044 | 229, 1.017, .924 |
| fastest single fit (14 d window, prior 500) | .29 / .74 / .73 (.72) | — | −1.91 [−3.80, −0.12] | 45.6 | .070 | — |

What the two views agree on:
1. **Under equal weights over 90 days, the window sets the speed, not the prior.** The share at 14 days is about 0.13 to 0.15 in NBA and NHL classes A and C, whatever n0 is.
2. **The level problem fixes itself as the window fills** (from 2027-01-03). At a prior of 4,000 the steady share is .93 / .91 / .78 in NBA C, NHL C and NFL C. Do not cut the prior to fix it.
3. **A single fit cannot buy 0.8 at 14 days cheaply.**
   - Analytically, it costs 2.3 to 2.6 times the weight's SD in NBA and NHL classes A and C. NFL C needs 2.9 times; NFL A tops out at 0.78 with an SD of 0.27.
   - On the harness, the fastest single fit pays a real log-loss cost and shows 46 no-edge legs per 33 dates.
4. **The two-part form buys 0.8 at no measurable log-loss cost.** Its noise shows up at the top of the list and in the no-edge counts:
   - the board picks' over-claim goes from +.003 to +.012 (d5);
   - the harness's top-1 % over-claim goes from .013 to .022.
   - Both views put the added over-claim near +.01.
5. **One correction per league cannot tell which markets improved** (R1u). Per-market deviations kept on at all times barely help. Added to the 14-day correction, they move R1u to .64–.66 / .39–.42 and cost 0.3 to 0.6 per 10,000.

**Is the fast term chasing noise?**
- Under a correctly specified prior, posterior means do not suffer the optimizer's curse; Bayesian adjustment is Smith & Winkler's (2006) remedy. The curse returns when forgetting outruns the real drift.
- We found no drift. Nyblom's (1989) constancy test, the locally best test against random-walk weights, was run on date-level scores of an unpenalized shared fit over 38 dates (d2). Only NFL class C's `w_model` (L = 0.66) and one level term pass the 5 % point. The critical values, simulated here, are 0.35 / 0.46 / 0.74 at 10 / 5 / 1 %.
- So an always-on correction is insurance against drift not yet seen, and its premium is the daily noise in the table above.

**Recommended form: a registered change, keyed to the cells it names.**

    η = x0 + c_k + a1_k·x0 + w_book·d_book + (w_model + Σ_r δ_r·1[served leg of a cell in C_r, scored on/after t_r])·d_model + w_fb·d_fb
    δ_r ~ N(0, 1/(n_τ·¼·ms)),   n_τ = (served legs of C_r in the trailing 28 days)/8   (= n₁₄/4)
    share after k days = n_k/(n_k + n_τ):   7 d .67, 14 d .80, 28 d .89      (built correction: .38 / .84 / .85)

- **This is West & Harrison's (1986) intervention:** process noise only at known times. It is written as one extra penalized column with the long fit's η as offset, the same way the built correction is fitted.
- **The registry** is a row (league, cells C_r, date t_r, note). The lane writes one when a send changes what a served cell knows (its features, family or training rule), not for a routine retrain.
- **n_τ is the owner's dial.**
  - n₁₄/9 gives .82 / .90 / .95.
  - n₁₄/2 gives .50 / .67 / .80, the reading of "prove it for two weeks".
  - n₁₄ gives .33 / .50 / .67.
- **Retirement.** Fold δ_r into w after 60 days and drop the column. Within the 90-day window, the pre-change legs keep w and δ_r apart.
- **Expected on the harness:** about .8 at 14 days on the named cells and about 0 on the rest (R1u), with R4 and R5 at the uncorrected fit's values outside earning periods. §5 confirms or kills this.
- **The monitor.** `_penalized_fit` already computes date-level scores. Each night, compute Nyblom's L = Σ_t S_t²/(D·Σ_t s_t²) on each shared weight, where S_t is the running sum of centred scores. Above 0.74, flag the stratum for a human to register a change or switch on the league correction for 28 days.
- **If an always-on correction is kept** (no registry discipline, or the owner prefers it), use a prior of 2,000, not 1,000. On the harness that cuts the no-edge count to a fifth (0.87 against 4.8 per 33 dates) and the response from 0.84 to 0.76 at 14 days.

**The two-part form is sound only if the fast prior is centred on the slow weights.** The built correction is: it fits on the long fit's η as offset, with a zero-centred shift.
- **Centred on zero, a short memory also shrinks harder.** A one-part half-life of 7 days at n0 = 1,000 shows .72 to .85 of a steady weight in NBA and NHL classes A and C, against .96 to .99 for the two-part form. That is why 14- and 30-day half-lives scored below equal weights in the original brief.
- **The covariance is the gap.** `score` builds the bound from `cov`: the long fit's inverse Hessian plus the correction's inverse-Hessian variance on the `w_model` diagonal.
  - Both pieces are model-based, and the cross term is dropped.
  - The design effect of `w_model` is 1.3 to 3.2, and NBA C's fallback weight reaches 4.1. The correction rests on 14 dates.
  - So the bound is too narrow by about 1.1 to 1.8 times in SD.
  - The "+EV" mark is gone (430628a4), but `ev_edge` still trades on `lower_bound_clears`. Use the date-clustered sandwich for both pieces.

**`Model Version` as the trigger is a trap; registered material changes are useful.**
- The 49 served cells changed version a median of once (at most five times) in 38 dates.
- The changes came in batches: 50 new stamps on 10-19/20, 37 on 10-27 to 30, 7 on 11-14/15 and 34 on 11-22 to 24.
- Stamps also change for non-informational reasons: routine retrains, and implementation bumps that re-sign every pickle.
- A deviation per stamp is therefore a permanently fast fit, and a deviation per cell-version is too thin to identify.
- Once a candidate version's replay exists (lane doc §7), centre δ_r's prior on that paired replay estimate, shrunk, instead of on 0.

**Test.** In the harness, the registered-change spec in the R1u world must show:
- ≥ .75 at 14 days on the named cells in NBA and NHL (≥ .6 in NFL);
- ≤ .10 on the rest;
- R4 and R5 at the uncorrected fit's values outside earning periods.

Live, the kill lines are RK1 and RK4 (§5). An always-on fast term earns its place only if the monitor flags drift in two or more strata, or the correction beats none on R2 with a lower bound above 0.

## 2. Q2, sharing weights across pick kinds

**Verdict: GO WITH CHANGES.** Keep the built sharing of the three weights within league × class, and add a Sleeper deviation shrunk toward the shared weights.

**Evidence.**
- **Complete sharing against per-kind** (d3, prior 4,000, paired, per 10,000):

  | Legs | Shared less per-kind |
  |---|---|
  | All | +0.2 [−0.3, +0.8] |
  | Underdog even | +2.1 [−0.1, +4.3] |
  | Underdog modified, payout < 1.9 | +0.6 [+0.0, +1.2] |
  | Sleeper, payout < 1.9 | −0.3 [−1.4, +0.9] |
  | **Sleeper, payout ≥ 1.9** | **−8.2 [−17.6, +0.1]** |
  | **Underdog modified, payout ≥ 1.9** | **−3.1 [−5.6, −0.6]** |

  Sharing moves Sleeper's long-leg lift from −0.003 to +0.004, against a realized −0.036. On those legs the shared fit falls below the app's own price: −12.0 [−22.5, −1.1], against −3.8 [−12.2, +5.1] per kind.
- **The lane's f3** (no correction on either fit), `platform` against `shared`:

  | Read | `platform` (Underdog kinds share, Sleeper apart) | `shared` |
  |---|---|---|
  | R2 vs control | +0.29 [0.00, +0.59] | +0.23 [−0.33, +0.79] |
  | Picks paid | .982 [.945, 1.018] | .963 [.924, 1.003] |
  | R4, no-edge legs per 33 dates | 13.5 | 0.43 |

  The per-kind control has 14.3, so Sleeper's own weights carry the no-edge noise.
- **Why Sleeper.** Its weights differ where its prices are keyed to the market.
  - In NBA class A, Sleeper's book weight is −0.05 and its fallback weight −0.44; Underdog's book weights are 0.23 to 0.43.
  - In NHL, Sleeper's book weight (0.57) is close to Underdog modified's (0.54).
  - A shrunk deviation allows both patterns.

**Recommended form.**

    η = x0 + c_k + a1_k·x0 + Σ_{j∈{book, model, fb}} (w_j + 1[kind = Sleeper]·δ_j)·d_j
    δ_j ~ N(0, 1/(n_δ·¼·ms_j,Sleeper))

- n_δ = 0 is `platform`, and n_δ → ∞ is `shared`.
- With two platforms, the between-platform variance cannot be estimated from the data. Gelman (2006, via Polson & Scott) advises an informative scale when groups are few.
- So set n_δ on a short grid: {1,000; 2,000; 4,000; 8,000}. Choose the largest n_δ (the most sharing) that passes RT1b on long legs and keeps R4 at or under 1 per 33 dates. Revisit by marginal likelihood after about 120 dates.

**Test.** Run the n_δ grid in the f3 harness. Read R2 overall, by league × kind and on the long legs, plus R4 and the picks.

## 3. Q3, one fitted sportsbook consensus

**Verdict: GO WITH CHANGES.** A sequential fit: one function, two read-outs, no per-book weights by default.

**What M1's own fits say** (`ladder_fits_*.pkl`, monthly walk-forward):
- **The level c is −0.04 to −0.14 logit.** The books' devigged Over runs 1 to 3.5 points high near even, the overs preference of totals markets (Paul & Weinbach 2005). It is stable month to month: NBA went from −0.10 to −0.115 over 11 months.
- **The overall slope a is 1.02 to 1.10.**
- **The side slopes κ** are 0.94 to 1.02 two-sided and 1.00 to 1.06 one-sided.
- **Book × side levels** have an SD of 0.07 to 0.14 (largest 0.45).
- **Book log-weights** have an SD of 0.37 to 0.58. M1's read credits most of the gain to the level: 17 / 27 / 23 of 25 / 32 / 28 per 10,000.

This matches the literature:
- A plain mean of probabilities is a linear pool, which is miscalibrated even when every input is calibrated (Ranjan & Gneiting 2010).
- A logit pool with a fitted level and slope is the standard remedy (Genest & Zidek 1986; Satopää et al. 2014). A slope above 1 is the mild extremizing Baron et al. (2014) explain.
- Estimated combination weights lose to equal weights unless samples are very large (Smith & Wallis 2009; Claeskens et al. 2016).

**Devigging.**
- For two-way markets, additive and Shin devigging coincide. The power method beats proportional normalization and matches or beats Shin (Clarke, Kovalchik & Ingram 2017). Štrumbelj (2014) is reported to favour Shin over normalization; only secondary summaries were read.
- The archive keeps only a two-sided quote's proportional price, so history cannot be re-devigged.
- That costs little. At a 5 % overround the power method's logit is 1.08 to 1.11 times the proportional logit; at a .20 price, proportional gives .200, additive/Shin .185 and power .176.
- The outcome-fitted slopes a·κ on two-sided quotes are 1.04 (NBA), 0.98 (NFL) and 1.12 (NHL), so the data already choose the correction.
- Store both raw prices from now on, so power and Shin can be tested.

**One-sided quotes keep their own slope and book levels.** The flat 6.52 % devig misses a lone side's margin by an amount that differs by book.

**Staleness is about the quote's age at scoring.** M1 found nothing for age within a prop's quotes. But the original brief found the book weight earned 0.52 (SE .15) on quotes 20 minutes old or less, against 0.12 (SE .31) at 45 to 90 minutes. Test it in the EV fit (below).

**A distribution or a per-line pool? A logistic-in-line distribution, which nests the per-line pool.** Each quote q has book b, side type s, line L_q and devigged z_q = logit p_q. It is moved to any line L by the market's outcome-free ladder slope β_m, from the original brief's Q5:

    ℓ_q(L) = κ_s·z_q + δ_{b,s} + β_m·(L_q − L)
    P_cons(over L) = expit( (c + c_m) + (a + a_m) · Σ_q ω_q ℓ_q(L) / Σ_q ω_q ),   ω_q = 1[age_q ≤ 90 min]
    board line:  L* = [ Σω(κz + δ + β_m L_q)/Σω + (c + c_m)/(a + a_m) ] / β_m          (P_cons(L*) = ½)
    EV input:    logit P_cons(L_app) − x0      (class A; class B once M2 earns it)

- **At L = L_q the shift term vanishes,** so class A is the per-line logit pool.
- **The model's own shape is not used for translation.** It misses held-out rungs by two to four times the book slope's error (0.047 to 0.088 logit against 0.023).
- **NHL has no ladders, so there is no β_m.** L\* falls back to interpolating between the books' quoted lines.

**Identifiability: fit sequentially.**
- In class A the EV fit has its own level c and slope a1. Replace logit(book) by α + β·logit(book): c absorbs w_book·α, a1 absorbs (1 − 1/β)·w_book·x0, and w_book rescales. So a *global* level-and-slope correction of the consensus is invisible to the EV fit. M1 measured −0.25 [−1.40, +1.02] per 10,000 on 45,085 class-A legs.
- **The limit.** Book × side and market terms change the input leg by leg, so they can move the EV fit. M1 saw −8.75 [−13.98, −5.97] in NFL modified. RT1's league × kind clause is the guard.
- **A joint fit** would identify the two levels only weakly, through classes B and C, and would make the board's line depend on DFS outcomes.
- **So:** fit the consensus on the books' own graded quotes (every prop they post, about a year), freeze it monthly, and let the EV fit keep its own level, which carries the app's posting selection.
- **Second-stage standard errors** ignore first-stage error (Murphy & Topel 1985). That is negligible here, because stage one rests on far more rows.

**What "the same fit" means concretely.**
- One parameter table per league (c, a, κ_s, δ_{b,s}, c_m, a_m, β_m) and one function.
- Both read-outs are stamped by the same scoring run. `Book Prob` becomes P_cons(L_app) on the bet side, and `Consensus Line` becomes L\*.
- Keep the plain mean in its own column for audit.

Flag to the owner:
1. **L\* is the fair median, not where books post.** Removing the over-shading moves it below the posted main line by |c + c_m|/((a + a_m)·β_m), roughly half a point on NBA points. Show a "fair line" beside the posted line for a while.
2. **Lens rules that read "book lean" shift by the same level** and need re-baselining.
3. **The cleanest estimator is M1's "bias + market" variant.**

**Tests.**
1. Walk-forward log loss of P_cons against the plain mean on posted prop-lines. M1's 25 to 32 per 10,000 should recur.
2. The realized Over rate at L\*, under the monthly frozen fit, is .50 ± .01 (date-resampled).
3. Paired EV-fit log loss with P_cons as the book input:
   - lower bound ≥ −1 per 10,000 overall;
   - no league × kind with an upper bound < 0. NFL modified must be explained or fixed first.
4. A freshness split in the EV fit: w_book·d_book·1[age ≤ 30 min] + w_book,stale·d_book·1[30 < age ≤ 90]. Keep it if the paired gain's lower bound is above 0.

## 4. Q4, long-odds legs

**The fit already corrects the app's favourite–longshot bias.**
- **The form.** c + (1 + a1)·x0 is exactly the two-parameter linear-in-log-odds weighting function, logit w(p) = log δ + γ·logit p (Gonzalez & Wu 1999). Snowberg & Wolfers (2010) find that misperception account behind the bias.
- **Sleeper.** The app's price is biased: hit minus fair is −0.015 at fair .40 to .45 and +0.037 above .70. After the fit, hit minus the fitted chance is −0.013 to +0.011, and every interval covers 0 (d1).
- **Sleeper's overround is flat:** 1.123 to 1.131 at every payout, with an SD within a band of 0.002 to 0.010. So proportional devigging matches Sleeper's own rule, and the payout structure is not the cause.
- **Underdog modified's overround varies** (1.11 to 1.20), and its residuals are U-shaped: the fit under-claims at both ends.
  - Below payout 1.5: realized +0.027 [+0.021, +0.033] against a claimed +0.014.
  - At 2.0 to 2.2: realized +0.073 [+0.017, +0.127] against +0.005.
- **Verdict: NO-GO on curvature by default.** Test one odd term per kind, a2·x0·|x0|, with a prior worth 4,000 legs, on paired far-band log loss. It is a fit term judged by log loss, not the "favourite-or-longshot tilt" selection rule the audit closed.

**Near-even legs are not penalized for the long legs' record.**
- The slope barely acts near x0 = 0, and c is similar across bands (`price_bands.out`, part 1b).
- On Sleeper payouts of 1.65 to 1.85, the fit claims a lift of .000 to .004 and the legs realized .001 to .017.
- A weight per band did make Underdog modified's near legs worse (−1.2 [−2.0, −0.3]). But each band weight carried the full 4,000-leg prior on a fraction of the legs, so that test shrank harder than the shared fit.

**A cap or saturating model gap: NO-GO.** On served legs, realized lift grows with disagreement at least as fast as the claim. In the top third of disagreement:

| Kind | Claimed | Realized |
|---|---|---|
| Underdog even | +0.007 | +0.042 [+0.006, +0.073] |
| Underdog modified | +0.014 | +0.038 [+0.022, +0.055] |
| Sleeper | +0.010 | +0.013 [−0.009, +0.034] |

The original brief's clip at ±0.25 or ±0.5 logit was neutral (+0.14 / +0.10). For a cap to pay, the top decile of |gap| would have to realize below its claim, with the interval clear of 0, in two or more leagues.

**Sleeper's long legs (payout ≥ 1.9, 1,817 legs): what the evidence shows (d1, d2).**
1. **The fit hardly lifts them.** Most have a fair chance of .43 to .46, and the fit sits at the app's price (claimed lift −0.001 to −0.005). They returned −0.036 [−0.095, +0.017] against the app. The lens result, "said .886, returned −14.7 %" (paid .853 [.796, .905]), is honest within noise.
2. **The bad predictions are the served model's.** It claims .53 where these legs hit .43, a 10-point over-claim. The fit gives Sleeper's model term about 0 in NBA (0.06 in class A, −0.05 in C).
3. **The side rule selects for error.** To take a long side, the model must claim more than .5 against a fair .43 to .46. These are forced disagreements of at least 4 to 7 points, 8 to 10 on average, against a market-keyed price.
4. **Lists select on noisy lift.** The top-lift third realized −0.055 [−0.117, +0.007]; its lift came mostly from the model term (+0.023 logit). The low-lift third realized +0.032.
5. **The other half of the gap is Underdog's.** Raised long legs (4,090) realized +0.047 [+0.013, +0.079] against a claimed +0.005. One weight cannot carry opposite signs, and complete sharing makes Sleeper's side worse.

**A long-side deviation of `w_model`: GO WITH CHANGES, report-only at first.**

    (w_model + 1[the model's side is the long side]·δ_long,p)·d_model,  p ∈ {Sleeper, Underdog};  δ ~ N(0, 1/(4,000·¼·ms))

- Use one δ per platform, pooled over leagues and classes.
- There are about 45 Sleeper and 90 Underdog served long legs a date, so δ shows about half (Sleeper) to two-thirds (Underdog) of a true difference after 90 days. This is a research project.
- Log δ nightly, and price with it only once its interval clears 0 over at least 60 dates.
- Kill it if the paired long-leg log loss is below 0 after 60 dates.

## 5. Q5, tests, kill lines, and flaws in the harness as run

**Revision tests, before shipping.** The original brief's AT1 to AT6 and K1 to K5 stay in force.

| # | Test | Threshold |
|---|---|---|
| RT1 | Cost: paired walk-forward log loss, candidate less the uncorrected shared fit, all priced legs | lower bound ≥ −1.0 per 10,000; no league × kind with upper bound < 0 |
| RT1b | Long legs (payout ≥ 1.9), Sleeper and Underdog modified apart | point ≥ −3 per 10,000 (complete sharing: −8.2, −3.1) |
| RT2 | Response: harness with prop-level draws and a full 90-day history, R1u world | named cells ≥ .75 at 14 d (NBA, NHL), ≥ .6 (NFL); other cells ≤ .10 |
| RT3 | Top honesty, no-edge world | top 1 % says − true ≤ .015 outside earning periods (uncorrected .013), ≤ .025 inside (built .022) |
| RT4 | No edge, harness | legs valued ≥ 1.00: ≤ 1 per 33 d outside earning periods; bounds clearing (`ev_edge`) on the clustered covariance: ≤ 1 per 33 d (the original AT4) |
| RT5 | Stability (reported) | top 70 kept ≥ .85 (built .896, uncorrected .912) |

Also run the original AT3 (each honesty band within .02, or its interval covers the claim) on the built and candidate fits, with date-resampled intervals.

**Kill lines.** Read live, nightly, from 28 new scored dates.
- **RK1.** A registered change whose δ_r interval lies wholly below 0 at 28 days is flagged for rollback. δ_r keeps pricing it meanwhile.
- **RK2 (coarse).** If board picks inside earning periods show paid − says with an upper bound < 0 over at least 600 picks, double n_τ for later changes. Real outcomes catch only gross over-claim; RT3 is the precise check.
- **RK3.** If the shrunk fit loses to `platform` on long legs with an upper bound < 0, set n_δ to 0.
- **RK4.** A Nyblom alarm (L > 0.74) on any shared weight goes to the owner, who registers a change or switches on the league correction for 28 days.

**Flaws in the harness as run.**
- **Each leg draws its outcome alone** (`U_R1` and `U_NULL` hold one uniform per leg).
  - In reality the same prop on two apps, and its alternate rungs, share one stat, and a game shares shocks. The `nights` shock (tau 0.164) covers the second but not the first.
  - Fix: draw one latent quantile U per (player, market, date). A leg is Over at its line iff U < its true P(over), so outcomes are identical across apps at a line and comonotone across rungs. Keep the night shock.
  - Check that the harness's `w_model` design effect matches the real 1.3 to 3.2.
  - The mean response is unaffected. Its spread (R1 nights SD ≈ .07) and the no-edge counts are understated.
- **R1 counts from the true before-weight.** That is the owner's "credit", but it mixes speed and level; the reported `r1_steady` separates them. On today's 52-date window it overstates the prior's pull. Recycle whole dates to a full 90-day history.
- **R2 cannot rank close candidates.**
  - The uncorrected and built fits differ by 0.35 per 10,000 (6.21 against 5.86), inside intervals of about ±1.
  - The paired SE was about 0.97 per 10,000 at 38 dates for a large change of prior. With no drift, memory settings differ by about 1 to 2 per 10,000 (½·Var(ŵ)·¼·ms per weight).
  - Detecting 2 / 1.5 / 1 points at 80 % power needs about 70 / 125 / 280 dates.
  - Use R2 as non-inferiority only, as the lane does. The monitor answers "is there drift?" much sooner.
- **R3 prints no intervals.**
  - The built fit's .97 to 1.00 band (864 legs) claims .982 and paid .937. Its ≥ 1.00 band (214 legs) claims 1.017 and paid .931.
  - On a rough reckoning (about 0.9 per leg at payouts near 1.8) those gaps are 1.3 to 1.4 standard errors. Apply the original AT3 with date-resampled intervals.
- **R4 counts point EV, not the bound.** `ev_edge` trades on the bound, so count clearing bounds too, on the clustered covariance.
- **Selection.** The three registered sets hold about 330 specs. Choosing by pretend-world reads (R1, R1u, R4, R5) subject to R2 non-inferiority, with each set registered before its read, is the right defence against selection over-fit (Cawley & Talbot 2010). Keep it, and register the RT thresholds before the next read.
- **Stage order.** Stage 2 barely moves Stage 1, by the invariance in §3. Run Stage 3 on the chosen structure, because complete sharing causes part of the long-odds loss.

## 6. Reality checks

- **The prize is small, and this is engineering, not research.**
  - The registered δ, the Sleeper δ and the consensus table are each tens of lines in code that already fits extra penalized columns on an offset; the built correction is one.
  - They buy faster or better-placed credit, not new information.
  - The fit is worth about +6 per 10,000 overall, and the board's picks paid .962 to .982 across the candidates (control .967, i.e. −3.3 % [−7.4, +0.7]).
  - Only the long-side deviation is a research project.
- **The regime will change under us.** Leg rates are November's: NFL loses volume after the season, and NBA and NHL move toward playoffs. The 90-day window fills on 2027-01-03, which by itself lifts the steady share.
- **Which world we are in is not yet known.** The harness simulates one true weight per league × class.
  - Improvements that are market-specific (R1u) favour the registry.
  - Slow drift everywhere favours the always-on correction.
  - The monitor and the registry's δ reads will show which.
- **The linearized frontier is an approximation.** It reproduces `weights_room.out` and agrees with the harness on the size of the over-claim step. NFL's design effects (8 to 16 dates) are rough.
- **The registry needs discipline.** An unregistered improvement is learned at base speed (.07 at 14 days on the harness). The monitor, or a 2,000-prior correction, is the backstop.
- **The Q4 numbers are thin.** They rest on 1,817 Sleeper and 4,090 Underdog long legs, read through many cuts, so treat edges at the 5 % level as provisional.

## 7. Not settled, and what would settle it

1. **Whether weights drift between registered changes.** The nightly monitor, over at least 120 dates.
2. **Whether a registry can be kept.** Two or three registered sends, checking that δ_r's reads land on the named cells.
3. **Whether Sleeper's long side carries anti-information.** The report-only δ_long, over at least 60 dates.
4. **Underdog modified's U-shaped residuals.** An x0·|x0| term on the far bands; if it fails, a raised-side indicator.
5. **Power or Shin devigging.** Untestable until the raw two-sided prices are stored.
6. **The NHL consensus line.** NHL has no ladders, so there is no β_m. A nominal slope from adjacent quoted lines may serve.
7. **Centring δ_r on a replay estimate.** It needs the candidate-version replay, which is not built.
8. **The bound's covariance.** Re-run AT4 and RT4 after switching to the clustered sandwich.

## 8. Sources opened

**Level** says how much of each source was read: *record*, the DOI or metadata record only; *abstract*, the abstract page; *full*, the full text. Claims taken from a source go no further than that level.

| Source | Identifier | Level | Used for |
|---|---|---|---|
| McCormick, Raftery, Madigan & Burd (2012). Dynamic logistic regression and dynamic model averaging for binary classification. *Biometrics* 68(1):23–30 | DOI 10.1111/j.1541-0420.2011.01645.x | abstract | state-space logistic; online-tuned forgetting |
| Kulhavý & Zarrop (1993). On a general concept of forgetting. *Int. J. Control* 58(4) | DOI 10.1080/00207179308923034 | record | stabilized forgetting |
| Smith, J. Q. (1979). A generalization of the Bayesian steady forecasting model. *JRSS-B* 41(3) | DOI 10.1111/j.2517-6161.1979.tb01092.x | abstract | power steady model |
| Ibrahim & Chen (2000). Power prior distributions for regression models. *Statistical Science* 15(1) | DOI 10.1214/ss/1009212673 | record | power prior = discounting older data |
| Fahrmeir (1992). Posterior mode estimation by extended Kalman filtering for multivariate dynamic GLMs. *JASA* 87 | DOI 10.1080/01621459.1992.10475232 | record | fitting dynamic logistic models |
| West & Harrison (1986). Monitoring and adaptation in Bayesian forecasting models. *JASA* 81(395):741–750 | DOI 10.1080/01621459.1986.10478331 | abstract | intervention at known changes; monitoring |
| Nyblom (1989). Testing for the constancy of parameters over time. *JASA* 84 | DOI 10.1080/01621459.1989.10478759 | record | drift test (critical values simulated here) |
| Smith & Winkler (2006). The optimizer's curse. *Management Science* 52(3):311–322 | DOI 10.1287/mnsc.1050.0451 | abstract | selection on noise; Bayesian remedy |
| Cawley & Talbot (2010). On over-fitting in model selection and subsequent selection bias. *JMLR* 11:2079–2107 | jmlr.org/papers/v11/cawley10a | abstract | selection across a large grid |
| Polson & Scott. On the half-Cauchy prior for a global scale parameter | arXiv:1104.4937 | full | secondary source for Gelman (2006), *Bayesian Analysis* 1(3):515–534, DOI 10.1214/06-BA117A (not opened) |
| Smith & Wallis (2009). A simple explanation of the forecast combination puzzle. *OBES* 71(3):331–355 | DOI 10.1111/j.1468-0084.2008.00541.x | abstract | equal vs estimated weights |
| Claeskens, Magnus, Vasnev & Wang (2016). The forecast combination puzzle: a simple theoretical explanation. *IJF* 32(3):754–762 | DOI 10.1016/j.ijforecast.2015.12.005 | abstract | same |
| Yao, Vehtari, Simpson & Gelman (2018). Using stacking to average Bayesian predictive distributions. *Bayesian Analysis* 13(3) | DOI 10.1214/17-BA1091, arXiv:1704.02030 | full | stacking; small-sample instability |
| Satopää et al. (2014). Combining multiple probability predictions using a simple logit model. *IJF* 30(2):344–356 | DOI 10.1016/j.ijforecast.2013.09.009 | abstract | logit pooling |
| Ranjan & Gneiting (2010). Combining probability forecasts. *JRSS-B* 72(1):71–91 | DOI 10.1111/j.1467-9868.2009.00726.x | abstract | linear pools need recalibration |
| Baron, Mellers, Tetlock, Stone & Ungar (2014). Two reasons to make aggregated probability forecasts more extreme. *Decision Analysis* 11(2):133–145 | DOI 10.1287/deca.2014.0293 | abstract | extremizing slope |
| Genest & Zidek (1986). Combining probability distributions: a critique and an annotated bibliography. *Statistical Science* 1(1) | DOI 10.1214/ss/1177013825 | record | logarithmic pooling |
| Clarke, Kovalchik & Ingram (2017). Adjusting bookmaker's odds to allow for overround. *Am. J. Sports Science* 5(6):45–49 | DOI 10.11648/j.ajss.20170506.12 | abstract | devig methods, two-way markets |
| Štrumbelj (2014). On determining probability forecasts from betting odds. *IJF* 30(4) | DOI 10.1016/j.ijforecast.2014.02.008 | record (content via secondary summaries) | Shin vs normalization |
| Shin (1993). Measuring the incidence of insider trading in a market for state-contingent claims. *Economic Journal* 103 | DOI 10.2307/2234240 | record | Shin devig |
| Paul & Weinbach (2005). Bettor preferences and market efficiency in football totals markets. *J. Economics and Finance* 29(3):409–415 | DOI 10.1007/BF02761585 | abstract | overs preference |
| Snowberg & Wolfers (2010). Explaining the favorite–longshot bias: is it risk-love or misperceptions? | NBER w15923 (JPE 118(4)) | abstract | misperception account of the bias |
| Gonzalez & Wu (1999). On the shape of the probability weighting function. *Cognitive Psychology* 38:129–166 | DOI 10.1006/cogp.1998.0710 | record | two-parameter weighting function, linear in log odds |
| Murphy & Topel (1985). Estimation and inference in two-step econometric models. *JBES* 3(4):370–379 | RePEc:bes:jnlbes:v:3:y:1985:i:4:p:370-79 | abstract | generated-regressor standard errors |
| In-repo and lane: `docs/archive/researcher_ev_fit.md`; `docs/handoffs/profit-engine.md` §5.1–5.3, §7; `src/sportstradamus/live_fit.py` (worktree, uncommitted); `research/ev_fit/revision_grid.py`, `revision_grid.out`, `revision_grid_followup.out`, `revision_grid_f3.out` and the other `*.out`; `research/m1/*.py`, `ladder_fits_*.pkl` | — | full | baseline estimator, built state, the lane's harness, M1 consensus |
