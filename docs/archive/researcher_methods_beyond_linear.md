# Are the lane's linear fits leaving accuracy on the table? The books' consensus as a distribution, and dependence between players in one game

In-repo research brief (research-analyst subagent, read-only), 2026-11-28. It answers the owner's
question: "It seems like you're using a lot of linear fits. That's fine and may be the best
solution, but get a research agent going to see if there's a more comprehensive statistical method
that we could be using." It covers Problem 1 (the sportsbooks' consensus as a distribution) and
Problem 2 (dependence between players' stats inside one game). Four later requests are folded in:

- re-projecting a leg's distribution given the slip's other legs (Problem 2, §3.3);
- sorting every method into an affine probability map, which the owner rejects, or a structural
  model, which he accepts (§2.1, §3.1);
- structural devig in place of the fitted per-book curve (§2.3);
- the fitted book mean with weights refit on a three-month window (§2.4).

The lane's outputs it cites sit under `~/backups/sportstradamus/2026-11-25-profit-engine/research/`.

---

## 0. How to read this brief

**Terms.**

- **Log loss per 10,000.** The mean log loss of a probability against the outcome, times 10,000,
  given as a difference between two methods on the same rows. Below 0 means the first-named method
  is better. To get a feel for the size: near a 50 % price, a gain of G per 10,000 is what you get
  by removing a probability error whose root-mean-square is about 0.7·√G percentage points. So
  1 → 0.7 points, 4 → 1.4 points, 25 → 3.5 points. This follows because the excess log loss of a
  forecast p against a true chance p* is about (p − p*)² / (2p*(1 − p*)), which is 2(p − p*)² at
  one half.
- **Interval.** A 95 % interval from resampling whole game dates. All rows on a date are drawn
  together, because they share a slate and are not independent.
- **Held out by date, walk-forward.** Fit on earlier dates and score later ones. Walk-forward
  refits each month on data before that month and scores the month.
- **Hold (overround, vig).** Let π = 1 / decimal odds be the quoted chance. On a two-sided quote,
  π_over + π_under = B > 1, and the hold is B − 1. **Devig** means removing the hold to get a fair
  chance.
- **Two-sided quote, lone side.** On a two-sided quote the book posts both sides at the line. On a
  lone side it posts one side only (most alternate-line rungs, many app lines).
- **Proportional devig** (what the archive stores): q = π_over / (π_over + π_under).
- **Power devig**: p = π^k, with k chosen so that the two sides sum to 1. For a two-sided quote this
  is *exactly* logit p = k · logit q (proof in §2.3). k is fixed by the hold: k ≈ 1.07 at
  −110/−110.
- **Odds-ratio devig**: the fair odds are the quoted odds divided by a constant odds ratio. On a
  lone side this is a constant shift in log-odds.
- **Additive devig** subtracts an equal margin from each side. **Shin** devig is a model of insider
  trading; for two outcomes it equals additive.
- **Location shade.** The books' fair 50/50 line sits above the true median, so the Over is priced
  rich. A constant log-odds shift at every line of a market is the same thing as moving that
  market's distribution by a fixed fraction of its spread.
- **Affine probability map** (the owner rejects this form): logit p_new = a + b · logit p_old, or
  p_new = c · p_old, with a, b, c fitted to outcomes and applied to a probability.
- **Structural model** (the owner accepts this): parameters with a named mechanism, read off at the
  line. Examples are a book's hold, a distribution's location or spread, or a dependence parameter
  inside a joint distribution.
- **Linear pool.** A weighted average of probabilities at a line.
- **Quantile average.** Average the books' lines at each probability (for example, average their
  50/50 lines) and keep the shape.
- **Copula.** A joint distribution with given one-leg distributions. In a **Gaussian copula**, legs
  are linked through correlated normal scores, one per leg.
- **Orthant probability.** The chance that several correlated normals all fall on their own side of
  their thresholds. In a Gaussian copula this is the exact chance that every leg hits.
- **Conditional re-projection.** The distribution of one leg's stat given that the other legs hit.
- **Moment-matched (Mendell–Elston) re-projection.** Replace that conditional by a normal with the
  same mean and variance, one leg at a time.
- **Tetrachoric / polychoric correlation.** The latent normal correlation that reproduces the joint
  frequencies of two yes/no (or ordered) outcomes.
- **τ (between-group SD)** measures how much a pair's or team's true dependence departs from the
  role curve. The **shrinkage constant k = σ² / τ²** says that after n games the weight on a group's
  own history is n / (n + k).
- **Placebo.** The same weight fit with book labels shuffled, so any "gain" is the price of fitting
  noise.
- **Persistence correlation.** The correlation between a fitted weight and the same weight fitted on
  the next window that does not overlap it.

**Provenance tags.** **Literature** means what a cited source says. **Measured** means a number
from the lane's outputs (`research/m1/`, `research/pairs/`, `research/entries/`) or from my four
diagnostics (§7). **Judgement** means my own reasoning. Every reference carries a link in §8, and
the Verified column there says how I checked it.

---

## TL;DR

- **Direct answer (item 3).** Where the lane uses linear fits today, it is mostly *not* leaving
  material accuracy on the table. Three specific places do leave some:
  - **Quoted lines (class A).** The per-book level-and-slope curve already behaves like a
    structural devig plus a location shade. Every structural model I fitted lands within about
    1.5 per 10,000 of it. The exception is NBA lone sides at +6.2 [+3.3, +9.5], which a second
    hold parameter closes. After levelling, book weights add 0.3 to 3 per 10,000.
  - **Moving a quote to another line (class B).** The continuous probit slope keeps 100 % of the
    same-line information in NBA, NFL and WNBA. It fails on low counts: MLB keeps −72 % (worse
    than no book at all) and NHL keeps 89 %. A count distribution is the structural fix. The gap is
    about 160 per 10,000 on MLB and 26 on NHL held-out lines.
  - **Joint pricing.** The final slip price is already the exact Gaussian-copula conditional. The
    errors sit in three other places:
    - The beam's ranking factor scores correlated far-line stacks at 0.16–0.45 of their exact
      chance, barely above independence (0.135–0.42).
    - The rank-correlation estimate on low-count legs puts the joint chance of two TD-type legs
      9–23 % too low.
    - Any product of pairwise lifts overstates a far-line stack of three or more legs by +23 to
      +83 %. The engine does not use such a product for its final price.
- **Problem 1 shortlist.**
  1. Recast the book level as three named structural pieces:
     - proportional two-sided devig, with no slope fitted to outcomes (that slope adds about 0);
     - a per-book hold for lone sides (power devig, plus a ladder-scale parameter where NBA needs
       one);
     - a per-market location shade.
  2. Fit book weights by the log score of a linear pool, shrunk toward equal weights and toward the
     league weight. Refit monthly, and either anchor the three-month fit to long-run weights or use
     forgetting with a long half-life.
  3. For low-count class-B translation, use a count distribution (negative binomial) in place of
     the continuous slope.
  4. As a data action, start storing raw two-sided prices so hold can be measured without outcomes.
- **Book weights (the added question).** Books are not equally reliable on raw quotes (mean z²
  4–35 against a placebo of about 1). Most of that is level, which levelling removes. After it,
  NFL and WNBA books look equally reliable (z² 1.2 and 1.0). NHL and MLB do not (6.4 and 9.9), and
  that is where weights pay: −0.6 to −2.9 per 10,000 in NHL and −2.6 to −3.2 in MLB. A 90-day
  window has the same effective sample and the same mean data age as forgetting with a 31-day
  half-life. The lane's reads show 90 days ≈ 365 days ≈ all history, so the shrinkage matters more
  than the window.
- **Problem 2 shortlist.**
  1. Rank beam candidates by the copula's own pairwise joint chance (Φ₂), not by exp(ρV)·p_i·p_j.
  2. Estimate latent correlation for low-count legs from events, using polychoric maximum
     likelihood.
  3. Add conditional re-projection as a display layer from the same copula. A structural
     allocation model (receiver yards = share × team passing yards) is the research follow-up.
  4. Validate dependence with the bivariate copula log density, leaving one season out, and with
     joint-hit calibration at posted lines. This test is about twice as sharp as squared error.
- **Do not build:**
  - per-team or per-pair dependence tables. Beyond the role curve, τ is 0.06–0.09 in NFL, so a
    group's own history gets weight 0.04–0.12 after a full season; in NBA τ is 0.03 or less;
  - t or vine copulas;
  - play-level simulation;
  - beta-transformed pools or extremizing (affine, and worth about 0 here);
  - a time-varying shade (killed except in MLB);
  - option-style nonparametric densities (too few rungs per prop).

---

## 1. Key findings

**Problem 1: the consensus as a distribution**

1. **The lane's per-book curve is a structural devig in log-odds coordinates.** Each fitted term
   has a mechanism:
   - the two-sided per-book slope is the power-devig hold;
   - the lone-side level is an odds-ratio hold;
   - the lone-side slope is a longshot surcharge, or equally a book's ladder being too wide or too
     narrow;
   - the market level is a location shade.

   *Measured* (my split: last fifth of dates held out): the structural form (power devig on both
   quote types, equal mean, per-market shade) less the affine curve-plus-shade is NFL +1.1
   [−1.5, +3.8], WNBA −0.3 [−2.5, +2.2], NHL +1.5 [+0.3, +2.6], NBA +6.2 [+3.3, +9.5] and MLB −0.4
   [−1.2, +0.3]. The NBA gap is all on lone-side lines (−28.2 against −38.9).

   *Literature:* power devig (Clarke, Kovalchik & Ingram 2017, DOI 10.11648/j.ajss.20170506.12);
   odds-ratio devig (Cheung 2015, through the `implied` package vignette); favourite–longshot bias
   (Snowberg & Wolfers 2010, DOI 10.1086/655844; Shin 1992, DOI 10.2307/2234526).
2. **A per-book two-sided devig adds about nothing once the lone sides are devigged and the market
   shade is in.** *Measured:* stored proportional devig plus shade, against power devig plus shade,
   differs by +0.4, +0.4, −0.9, +0.2 and −0.9 per 10,000 (NFL, WNBA, NHL, NBA, MLB). On
   two-sided-only lines, structural ≈ affine in every league (for example NBA −7.4 against −7.9,
   MLB −10.0 against −9.7).
3. **For lone sides, power devig beats odds-ratio and proportional, and additive/Shin is worst.**
   *Measured* (per quote, against stored, ×10⁴):

   | Devig | NHL | NBA | MLB |
   |---|---|---|---|
   | power | −14.4 | −22.7 | −49.2 |
   | odds-ratio | −10.4 | −27.2 | −43.3 |
   | additive | +33.7 | +3.2 | +33.5 |

   In NFL no lone-side correction transfers: power +29.7, additive +93.9. Power less odds-ratio
   inside the full pool is NHL −5.2 [−6.5, −3.8] and MLB −2.3.

   *Literature:* Štrumbelj (2014, DOI 10.1016/j.ijforecast.2014.02.008) found Shin better than
   basic normalisation in three-outcome football markets. That is a different setting: for two
   outcomes Shin collapses to additive.
4. **The location shade is real, structural, and not time-varying.** *Measured* (lane,
   `consensus_dist_*.out`): the share of outcomes above the consensus 50/50 line, less one half
   (×10⁴):

   | | NBA | WNBA | NHL | NFL | MLB |
   |---|---|---|---|---|---|
   | share above, less ½ | −190 [−272, −108] | −300 [−466, −137] | −393 [−473, −312] | −97 [−261, +87] | −1,399 |

   MLB's figure is mostly discreteness (finding 7). An exponentially weighted shade (half-life 30
   or 90 days) helps only in MLB (−1.0 [−1.7, −0.2]). It hurts in NFL (+5.4 [+0.8, +10.9]) and is
   about 0 elsewhere.

   *Literature:* books shade toward the side bettors prefer instead of balancing (Levitt 2004, DOI
   10.1111/j.1468-0297.2004.00207.x). NFL bettors prefer overs (Paul & Weinbach 2002, DOI
   10.1177/1527002502003003003).
5. **There is little information in the books' disagreements.** *Measured:* on two-sided test lines
   with 4 or more books, the mean of 1 book less the mean of 4 is NHL +4.9 [+0.7, +9.1], NBA +4.1
   [+0.7, +7.5] and MLB +3.4 [+0.9, +6.0]; NFL and WNBA are not significant. The mean of 3 less 4
   is +0.4 to +1.5. Between-book SD at a line is 0.034–0.048 log-odds (median).

   *Literature:* n sources whose errors are correlated ρ are worth n/(1 + (n − 1)ρ) independent
   ones (Clemen & Winkler 1985, DOI 10.1287/opre.33.2.427). With highly correlated sources, the
   optimal weights are unstable and equal weights are robust (Winkler & Clemen 1992, DOI
   10.1287/opre.40.3.609).
6. **Book weights pay in NHL and MLB, not in NFL and WNBA once quotes are levelled.**
   *Measured (coordinator and lane):*
   - **Curve-devigged walk-forward:** NHL −0.60 [−0.78, −0.41], NBA −0.30 [−0.47, −0.13], MLB
     −2.62 [−3.15, −2.14].
   - **NHL lone-devig, one weight per book and quote type** (ridge 1, 90 days): −1.99
     [−2.64, −1.28]. Adding a set per market gives −2.87 [−3.64, −2.08]. The placebo costs +0.37.
   - **Window length:** 90 days ≈ 365 days ≈ all history (NHL per-market −2.87 / −2.97 / −2.92;
     NFL about equal).
   - **Persistence of log-weights three months on:** +0.22 NBA, +0.34 NHL, +0.57 MLB.
   - **Through the EV fit**, the lane's fitted average moved log loss by −0.25 [−1.40, +1.02] over
     45,085 class-A legs (profit-engine.md §7, M1 read).

   *Literature:* see §2.4 (Hall & Mitchell 2007; Geweke & Amisano 2011; Smith & Wallis 2009;
   Claeskens et al. 2016; Diebold & Pauly 1990; Diebold & Shin 2019; Raftery, Kárný & Ettler
   2010).
7. **Moving a quote to another line fails for low counts.** *Measured* (lane): the share of the
   same-line quotes' information that a fit from other lines keeps, with the line's own quotes left
   out, is NFL 100.9 %, WNBA 99.7 %, NBA 100.9 %, NHL 89.2 % and MLB −72.0 %. Within one book's
   NBA ladder, interpolation misses a held-out rung by 0.018 logits (`researcher_ev_fit.md`).

   *Judgement:* a continuous location-scale curve cannot carry probability between half-integer
   rungs of a count. The ladder of a count stat is the survival function of a count distribution,
   so that is the structural object to fit (Shmueli et al. 2005, DOI
   10.1111/j.1467-9876.2005.00474.x; McCullagh 1980, DOI 10.1111/j.2517-6161.1980.tb01109.x).

**Problem 2: dependence inside one game**

8. **The engine's final slip price is already the exact conditional re-projection.**
   `multivariate_normal.cdf` on the copula gives the orthant probability, which equals the product
   of exact conditionals in any order, so it is order-free. Conditioning a normal on threshold
   events gives a unified skew-normal law (Arellano-Valle & Azzalini 2006, DOI
   10.1111/j.1467-9469.2006.00503.x). The scipy routine is Genz's algorithm (Genz 1992, DOI
   10.1080/10618600.1992.10477010).
9. **Moment-matched re-projection is within 1 % at ordinary lines but order-dependent at far
   lines.** *Measured:*
   - one conditioning event: error ≤ 0.1 % for ρ ≤ 0.3 and ≤ 1.8 % for ρ = 0.5, rising to 6 % at
     ρ = 0.7 with p = 0.03;
   - NFL stacks of 2–6 legs: ratio to exact 0.994–1.011 at median or higher lines, and 0.944–1.008
     at far lines (p = 0.15).

   *Literature:* Mendell & Elston 1974 (DOI 10.2307/2529616); Trinh & Genz 2015 (DOI
   10.1007/s11222-014-9468-y); Blondell et al. 2021 (DOI 10.3390/a14100296).
10. **Correction factors on probabilities fail as legs are added.** *Measured* (ratio to the exact
    copula chance):
    - **Product of pairwise lifts:** 1.00 for 2 legs by construction; 1.05–1.15 at medians and
      1.23–1.83 at far lines for 3–6 legs; 417× for six legs at ρ = 0.5 and p = 0.2; 0.83–0.93
      for mixed sides.
    - **The beam's factor exp(ρV)·p_i·p_j:** 0.74–0.86 at medians and 0.16–0.45 at far lines.
      Independence alone gives 0.54–0.77 and 0.135–0.42.
11. **Rank correlation of tied count residuals understates the latent link about twofold for
    low-count legs.** *Measured* (simulation, both means 0.35):
    - latent 0.2, 0.4, 0.6 → engine estimate 0.100, 0.204, 0.321;
    - joint P(both ≥ 1) true 0.1007, 0.1234, 0.1512 against the engine's 0.0916, 0.1024, 0.1160
      (−9 %, −17 %, −23 %);
    - tetrachoric maximum likelihood recovers 0.1023, 0.1247, 0.1504;
    - at means of 0.8 the error is −2 to −6 %; at means of 4 there is none.

    *Literature:* Genest & Nešlehová 2007 (DOI 10.2143/AST.37.2.2024077); Olsson 1979 (DOI
    10.1007/BF02296207).
12. **The role (target-share) curve beats tables, and the copula log density is the sharper
    test.** *Measured* (NFL, QB passing yards × receiver yards, leaving one season out, 19,891 pairs
    over 360 dates; the two figures are bivariate log density and squared error):
    - share curve less slot table: −37.6 [−55.9, −22.6] (t −4.5) against −23.3 [−43.4, −3.8]
      (t −2.2);
    - share curve less league constant: −60.8 (t −7.8) against −91.6 (t −6.5);
    - a yards-share curve adds nothing: −1.8 [−10.0, +6.6].

    *Literature:* Gneiting & Raftery 2007 (DOI 10.1198/016214506000001437); Scheuerer & Hamill 2015
    (DOI 10.1175/MWR-D-14-00269.1).
13. **Team or pair identity beyond the role curve is not estimable at our sample sizes.**
    *Measured* (split-half variance components with a group bootstrap):

    | League and group | τ | k (pair-games) | Own-history weight |
    |---|---|---|---|
    | NFL pair | 0.085 [0.000, 0.122] | 137 | 0.11 after 17 games |
    | NFL receiver | 0.088 [0.047, 0.116] | 128 | 0.12 after 17 games |
    | NFL team-season | 0.063 [0.000, 0.095] | 248 | 0.06 after 17 games |
    | NBA pair (beyond scoring share + assist link) | 0.032 [0.000, 0.068] | 1,000 | 0.04 after 41 games |
    | NBA team-season | 0.012 | 6,916 | 0.01 after 41 games |

    This explains why the lane's pair history with k = 8 to 64 hurt (Efron & Morris 1975, DOI
    10.1080/01621459.1975.10479864).
14. **A structural allocation model explains the QB/receiver pattern but overstates it.**
    *Measured:* with receiver yards = Dirichlet share × team passing yards (CV 0.39, α + 1 = 8.39):
    - it predicts receiver–receiver links of about 0 (+0.006 to +0.034; empirical −0.016 to
      +0.001);
    - it predicts QB–receiver links rising with yards share, 0.195 → 0.609 against empirical
      0.170 → 0.465, about 1.3× too strong;
    - with the QB taken out, the partial link between receivers is −0.079 to −0.304 against −0.048
      to −0.169, about 1.6–1.8× too strong.

    It needs an idiosyncratic noise term (Mosimann 1962, DOI 10.1093/biomet/49.1-2.65; Aitchison
    1982, DOI 10.1111/j.2517-6161.1982.tb01195.x).
15. **Precedent for joint pricing by a joint model.**
    - Sportsbooks describe pricing same-game parlays from leg prices plus their own correlation
      model, and bar legs they cannot price (Caesars same-game-parlay guide).
    - Credit baskets price "k of n" events through one-factor copulas by conditioning on the factor
      (Li 2000, DOI 10.3905/jfi.2000.319253; Hull & White 2004, DOI 10.3905/jod.2004.450964).
    - Daily-fantasy optimisers model players jointly (Haugh & Singal 2021, DOI
      10.1287/mnsc.2019.3528; Hunter, Vielma & Zaman 2016, arXiv:1604.01455).
    - A 2026 prediction-market maker prices parlays from one pairwise exponential-family joint
      (Rana et al., arXiv:2603.22596).

    I found no published sportsbook method for same-game parlays.

---

## 2. Problem 1: the books' consensus as a distribution

### 2.1 What the lane's curve is, structurally

The lane fits, per book and quote type, logit p = a + b · logit(stored quote), with a prior (PRIOR
250), plus a market level. Read structurally:

| Fitted term | Structural mechanism | Can it be measured without outcomes? |
|---|---|---|
| Two-sided slope b | Power-devig hold: logit p = k · logit q, k from booksum | Yes, from the raw pair (not stored) |
| Two-sided level a | Books' Over-shade on two-sided quotes (common to books, so per market) | No, needs outcomes |
| Lone-side level a | Odds-ratio hold: a constant log-odds hold on the posted side | Partly: borrow the same book's two-sided booksum at similar prices |
| Lone-side slope b | Longshot surcharge (hold grows away from even) **or** the book's ladder too wide or narrow | Surcharge: yes, from the book's raw pairs; ladder scale: no |
| Market level | Location shade: median offset in units of the spread | No, needs outcomes |

*Judgement (the honest core of the owner's affine-versus-structural question).* For a
location-scale distribution read at a fixed line, a location shift and a spread change *are* an
affine map of the probit or logit at that line. So on two-sided and lone-side quotes for continuous
stats, "structural" and "affine" give the same numbers. My fits confirm this to within 1.5 per
10,000 once the second NBA lone-side parameter is in. The structural form still wins on four
things, but not on accuracy at a quoted line:

- **Consistency across rungs.** One location and one spread move every rung of a prop together. An
  affine probability map can be fit per cell and need not be consistent across a ladder.
- **Discrete stats.** Shifting a count distribution is *not* affine in probability space at
  half-integer lines. This is where the continuous approach fails (finding 7).
- **Constraints.** Hold is at least 0, and a ladder scale is positive.
- **Outside measurement.** Hold can be read from prices alone once raw pairs are stored. That turns
  fitted parameters into measured ones.

### 2.2 Taxonomy (Problem 1)

Class: **A** = affine probability map (owner rejects); **S** = structural (owner accepts). Gains
are log loss per 10,000; below 0 is better.

| # | Method | Class | Assumption it relaxes | Key reference | Expected gain on our numbers | Data: stored? | Python sketch (new dependency?) | Falsification test and kill line, set in advance |
|---|---|---|---|---|---|---|---|---|
| a1 | Proportional devig (stored) | S | none (baseline) | Štrumbelj 2014 | baseline | yes | `q = po/(po+pu)` | n/a |
| a2 | Power devig, k from each quote's booksum | S | hold falls on both sides equally | Clarke et al. 2017 | two-sided about 0 beyond a1 + shade (measured with an outcome-fitted per-book k); per-quote k unknown | **no**, raw pairs not stored | `brentq` on `po**k + pu**k - 1`; then `logit p = k*logit q` (scipy) | per-quote-k devig + shade against proportional + shade on two-sided lines; kill if gain < 0.5 or the interval spans 0 |
| a3 | Power devig, per-book k on lone sides | S | lone side carries the book's whole hold | Clarke et al. 2017 | best one-parameter lone devig; within 1.5 of the curve except NBA (+6.2) | yes (the lone price is recoverable from the flat 6.52 % devig) | `p = s**k_b`, one k per book × quote type, `minimize` | against the curve on lone lines; kill a league if worse by more than 1 with the interval clear of 0 |
| a4 | Odds-ratio devig | S | constant odds-ratio hold | Cheung 2015 (`implied`) | dominated by power in NHL (−5.2) and MLB (−2.3); tie elsewhere | yes | `logit p = logit s - theta_b` | none needed: dominated |
| a5 | Additive / Shin | S | equal margin / insider share | Shin 1992, 1993; Jullien & Salanié 1994 | worst on lone sides (+3 to +94) | yes | `p = s - h` | **KILL** for props |
| a6 | Two-part lone hold: power hold + ladder scale | S | hold varies with price; book's ladder too wide or narrow | Snowberg & Wolfers 2010 (longshot pricing) | closes NBA's +6.2 by construction, since it is the same function as the curve on continuous stats | yes | `p = F((F_b^{-1}(s**k_b) - m)/c_b)` in latent space (scipy) | shared-across-markets version within 1 per 10,000 of per-cell curve on NBA lone sides, else add a market factor |
| a7 | Per-market location shade | S | books' median sits at the true median | Levitt 2004; Paul & Weinbach 2002 | the main ingredient: the lane's "level" takes 17/27/23 of 25/32/28 (NFL/NBA/NHL) | yes + outcomes | one δ per market, penalised Newton (lane `cell_levels`) | time-varying shade: **killed** except MLB (−1.0) |
| a8 | Lane's per-book curve | A | everything above, fit on outcomes | (Platt-type calibration) | yardstick | yes | lane `linear_pool.py` | keep as the yardstick only |
| a9 | Beta-transformed pool / extremizing | A | linear pool too timid | Ranjan & Gneiting 2010; Satopää et al. 2014; Baron et al. 2014 | about 0 (affine after the curves adds about 0; books share information, Satopää et al. 2016) | yes | `beta.cdf(pool, a, b)` | **do not build** |
| b1 | Equal linear pool | S | none | Stock & Watson 2004; Genre et al. 2013 | current; 1 vs 4 books worth +3.4 to +4.9 | yes | mean | n/a |
| b2 | Quantile average | S | mixture widening | Lichtendahl, Grushka-Cockayne & Winkler 2013 | differs from b1 by the square of the between-book spread: under 0.1 (Judgement, §2.4) | yes | average the 50/50 lines, keep the shape | none needed |
| b3 | Weighted linear pool, log-score weights | S | books equally reliable | Hall & Mitchell 2007; Geweke & Amisano 2011 | 0.3–3 after levelling (NHL, MLB); about 0 NFL/WNBA | yes + outcomes | §2.4 | §2.4 |
| b4 | Median / trimmed mean | S | no stale or broken quotes | Stock & Watson 2004 | about 0; a guard against defects | yes | `np.median` | use only as a defect alarm |
| b5 | Information-diversity latent model | S | books see different information | Satopää, Pemantle & Ungar 2016 | small, because books are near-copies | yes | custom MLE | research only |
| c1 | Cumulative-link probit across rungs, market slope, Box-Cox g per market | S | one line per prop | McCullagh 1980; Box & Cox 1964 | keeps 99.7–100.9 % in NFL, NBA, WNBA | yes (ladders) | lane `consensus_dist` | keep for continuous stats |
| c2 | **Count distribution on the ladder** (negative binomial; COM-Poisson if under-dispersed) | S | the stat is continuous | Shmueli et al. 2005 | MLB gap about 160, NHL about 26 on held-out lines | yes | `nbinom.sf` (§2.5) | MLB keeps ≥ 50 % (now −72 %), NHL ≥ 95 % (now 89 %), and no loss over 1 per 10,000 elsewhere; else drop |
| c3 | Per-book ladder interpolation | S | market slope fits every book | lane `researcher_ev_fit.md` | 0.018 logit per rung (NBA) | yes | lane M2 step 1 | in place |
| c4 | Option-style implied density (Breeden–Litzenberger, SVI, maximum entropy, metalog) | S | parametric shape | Breeden & Litzenberger 1978; Gatheral & Jacquier 2014; Buchen & Kelly 1996; Keelin 2016 | none: these need dense strikes, and we have 1 to 5 rungs per prop | yes | `pymetalog` would be **new** | **do not build** |
| d1 | One hierarchical latent model of all quotes and outcomes | S | the pieces are separable | West, Harrison & Migon 1985 (dynamic GLMs) | about the weights' gain plus coherent class B | yes | Stan/PyMC: **new dependency** | research project; revisit after c2 and raw pairs |

### 2.3 Structural devig that reproduces the per-book curve

**Power devig is exactly a slope on logit q.** With p_o = π_o^k, p_u = π_u^k and p_o + p_u = 1:

logit p_o = log(π_o^k / π_u^k) = k · log(π_o / π_u) = k · logit q,

where q = π_o / (π_o + π_u) is the stored proportional devig. So *a per-book two-sided slope is the
power-devig hold*, provided k matches the book's booksum B. At even prices B = 2 · 0.5^(1/k). At
−110/−110 (B = 1.0476) k = 1.072; at B = 1.09, k ≈ 1.14. *Measured:* fitted to outcomes with the
shade in, the per-book two-sided k runs 0.95–1.09 in NBA and up to 1.18 in NHL. A k below 1 cannot
be hold, and 1.18 implies an 11 % hold, too large for a two-sided prop. So part of what the
outcome fit calls "hold" is the books' own dispersion error: their two-sided prices are too extreme
or too timid. Only raw prices can split the two. Once they are stored, k_hold comes from the
booksum, and any remaining outcome-fitted slope is a spread parameter of the books' distribution.
That is structural too.

**Lone sides.** Only one price is seen, so hold must come from the book's hold policy:

- **Power, one parameter per book × quote type.** *Measured* outcome-fitted lone k is 1.08–1.36,
  an implied hold at even of 6–20 % (for example NBA BetOnline 15.9 %, MyBookie 19.5 %,
  DraftKings 9.8 %). It matches the curve in MLB and NHL.
- **NBA needs a second structural parameter.** Use a ladder scale c_b, applied to the book's
  latent distribution and not to the probability. NBA lone sides are mostly alternate rungs that a
  book generates from its own parametric ladder, and a book whose ladder is too wide or narrow
  needs that scale.
- **Shin and additive** are the worst lone-side forms here (a5). Do not use them.

**What stored raw two-sided prices would let you measure without outcomes:**

1. **Per-quote booksum B**, and from it the per-quote power k, odds ratio, Shin z and additive
   margin. These are exact devigs of that quote, not per-book averages.
2. **Each book's hold curve**: how B moves with the price level (the longshot surcharge), with the
   market, and with the rung's distance from the main line.
3. **A lone side's hold borrowed from the same book's two-sided quotes** at similar prices in the
   same market. This replaces the outcome-fitted lone k.
4. **Where the hold sits**: whether a book loads extra margin on the Over at a balanced line. That
   splits a price shade from a line shade.
5. **Staleness**, with each side's observed time: whether hold widens before a line moves.

**Not measurable from prices:** the location shade, the books' dispersion error, and reliability
weights. Those need outcomes.

*Measured caveat:* the archive keeps the devigged over-probability. For lone sides the raw price
can be recovered (the flat 6.52 % devig leaves a two-decimal signature). For two-sided quotes the
booksum is gone.

### 2.4 Combining books: the fitted weighted mean (the owner's added question)

**Literature, by sub-question:**

- **(a) Highly correlated forecasters.** The value of n sources with error correlation ρ is capped
  at n/(1 + (n − 1)ρ) independent ones (Clemen & Winkler 1985). With near-collinear sources the
  estimated optimal weights swing wildly, and equal weights are robust (Winkler & Clemen 1992).
  Shrinking estimated weights toward equal is the standard remedy (Diebold & Pauly 1990, DOI
  10.1016/0169-2070(90)90028-A). The partially-egalitarian LASSO selects forecasters, then shrinks
  the survivors toward equal weights (Diebold & Shin 2019, DOI 10.1016/j.ijforecast.2018.09.006).
  Information diversity: extremizing helps only when forecasters hold different information
  (Satopää, Pemantle & Ungar 2016, DOI 10.1080/01621459.2015.1100621). Books copying one another
  hold little private information.
- **(b) Binary outcomes, little information per window.**
  - The right objective for combining probability forecasts is the log score of the pool. Hall &
    Mitchell (2007, DOI 10.1016/j.ijforecast.2006.08.001) choose weights that minimise the
    Kullback–Leibler distance of the combined density, which is the same as maximising the pool's
    mean log score. *Checked:* this is the correct citation (IJF 23(1):1–13). The companion paper
    is Mitchell & Hall 2005 in the Oxford Bulletin, applied to Bank of England and NIESR inflation
    fan charts.
  - Geweke & Amisano (2011, DOI 10.1016/j.jeconom.2011.02.017) show that optimal log-score pools
    give positive weight to several models even when one dominates, because all are misspecified.
  - The "forecast combination puzzle" is that estimated weights usually lose to equal weights out
    of sample. The term comes from Stock & Watson 2004 (DOI 10.1002/for.928). Smith & Wallis 2009
    (DOI 10.1111/j.1468-0084.2008.00541.x) and Claeskens, Magnus, Vasnev & Wang 2016 (DOI
    10.1016/j.ijforecast.2015.12.005) explain it by the estimation error of the weights. Genre et
    al. 2013 (DOI 10.1016/j.ijforecast.2012.06.004) find little that robustly beats the simple
    average in expert panels.
- **(c) Drifting weights.**
  - Bates & Granger (1969, DOI 10.1057/jors.1969.103) weight forecasts by their recent error
    variances. My recollection is that the paper also offers rolling and discounted variants; I
    could not verify that this session.
  - Forgetting factors are the formal tool: dynamic model averaging with λ ≈ 0.99 (Raftery, Kárný
    & Ettler 2010, DOI 10.1198/tech.2009.08104; Koop & Korobilis 2012, DOI
    10.1111/j.1468-2354.2012.00704.x). So are latent-process weights estimated by filtering (Del
    Negro, Hasegawa & Schorfheide 2016, DOI 10.1016/j.jeconom.2016.02.006; Billio et al. 2013, DOI
    10.1016/j.jeconom.2013.04.009).
- **(d) Hierarchy.** Partial pooling of per-market deviations toward a league weight is empirical
  Bayes shrinkage (Efron & Morris 1975). Timmermann 2006 (DOI 10.1016/S1574-0706(05)01004-9) and
  Wang, Hyndman, Li & Kang 2023 (DOI 10.1016/j.ijforecast.2022.11.005; arXiv:2205.04216) review all
  of the above.

**Regime check (Judgement).** Those results come from macro and expert panels: continuous targets,
a handful of forecasters, short samples. What transfers is the *mechanism*: estimation error
dominates when sources are near-copies. The *magnitudes* do not transfer. We have many binary
outcomes and near-duplicate forecasters.

**How much signal a window holds (Judgement, standard large-sample result).** Fitting p free
weights with no shrinkage costs about p/2 log-likelihood units out of sample, or p/(2n) per line on
n lines. A per-line gain g survives only if n > p/(2g):

| League and weight set | p | g | n needed | Roughly |
|---|---|---|---|---|
| NHL, per market | 84 | 2.9 × 10⁻⁴ | 145,000 lines | 200 days of NHL |
| NHL, book × type | 24 | 2.0 × 10⁻⁴ | 60,000 lines | 80 days |
| NFL, book × type (stored) | 16 | 4.3 × 10⁻⁴ | 18,600 lines | a 13-weeks-of-play window holds about 25,000 |
| NFL, per market | about 80 | | about 93,000 lines | about four seasons |

So per-market weights in NFL and WNBA cannot be estimated from a three-month window without heavy
shrinkage, and the ridge matters more than the window. The lane's reads agree: placebo costs fall
from +2.8 to +0.9 to +0.1 (NFL) as ridge goes 0.1 → 1 → 10, and 90 days ≈ 365 ≈ all.

**The owner's premise, tested.** "If weights add nothing, the method should output even weights."
That is true *in expectation* for an estimator shrunk toward equal weights. It is not true for any
one window: the NHL placebo at ridge 1 spreads its 5–95 % weights from 0.54 to 1.84 with books
equal by construction. So uneven weights prove nothing. Only an out-of-time gain larger than the
placebo's does. On that test the owner is right for NHL and MLB and, after levelling, wrong for NFL
and WNBA:

| League | z² raw | z² after levelling | Placebo | Weights' walk-forward gain |
|---|---|---|---|---|
| NHL | 34.7 | 6.4 | about 1 | −0.6 to −2.9 |
| MLB | 29.4 | 9.9 | about 1 | −2.6 to −3.2 |
| NBA | 22.3 | 2.3 | about 1 | −0.3 |
| NFL | 4.0 | 1.2 | about 1 | about 0 expected after levelling |
| WNBA | 7.5 | 1.0 | about 1 | about 0 expected after levelling |

**Sound default for our case (Judgement, built on the literature above):**

1. **Fit weights after the structural devig and market shade**, so weights carry reliability only,
   not level. On stored quotes, weights absorb bias. The MLB "tilt" read of −13 to −18 per 10,000
   is on quotes the per-book curve has not levelled (I infer this from its size against the
   curve-devigged −2.62).
2. **Objective:** the mean log score of the linear pool, p = Σ w_b p_b / Σ w_b, over the books
   quoting the line.
3. **Parameterisation:** log w_b = a[book, quote type] + d[book, market], with Gaussian penalties
   λ_a Σa²/2 (shrink to equal) and λ_d Σd²/2 (shrink to the league weight).
4. **Choose the penalties** by nested walk-forward: the inner months pick λ, the outer month
   scores. An alternative is empirical Bayes: estimate τ² of the log-weights by the split-half
   covariance across windows (the same estimator as §3.6) and set λ = 1/τ². Always report the
   placebo beside the real gain.
5. **Window:** refit monthly. Count windows in game dates or lines of that league, not calendar
   days; the lane's "13 weeks of play" already does this. Then pick one of two equivalent forms:
   - **(i) The owner's spec.** Fit on the last 13 weeks of play, then shrink in time toward the
     long-run (all-history) weights: log w_used = r · log w_13wk + (1 − r) · log w_longrun. r is
     the measured persistence correlation, about 0.22 NBA, 0.34 NHL, 0.57 MLB. This is the
     empirical-Bayes slope of next window's weight on this window's.
   - **(ii) All history with exponential forgetting** at a half-life of 90–180 days of play.
6. **Per-market deviations d only where they pass**: a paired walk-forward gain over the league
   weights with its interval clear of 0, after Holm correction across that league's markets. MLB
   home runs (−23.0) needs a data-defect check first. One market dominating a gain is the classic
   signature of a broken feed or a mis-sided quote.

**What the three-month window costs and buys (Judgement, arithmetic).** With half-life h days,
exponential forgetting has an effective sample of about 2.885·h days and a mean data age of about
1.443·h days. A flat 90-day window has an effective sample of 90 and a mean age of 45. *Both match
at h ≈ 31 days.* So the three-month window **is** short forgetting. The only differences are that
it drops data at a cliff (13.5 % of a 31-day-half-life weight sits beyond 90 days) and has no
anchor. Against a 90-day half-life (effective sample 260 days, mean age 130), it:

- **buys** reaction to drift about three times faster;
- **costs** about 2.9 times the variance in every weight.

The lane's data show no drift a long window misses: 90 days ≈ 365 ≈ all, and a persistence
correlation of only 0.22–0.57 at three months. So the variance cost is real and the drift benefit
is not visible. Form (i) keeps the owner's three-month refit and pays only the share of its
variance that the persistence correlation says is signal.

**Diagnostics that would falsify the choice (state the kill lines before reading):**

1. **Paired walk-forward against equal weights** on the same lines, with date-resampled intervals.
   *Kill a league's weights* if the interval's upper end is at or above 0.
2. **Placebo** (book labels shuffled within each prop-line, same pipeline). *Kill* if the real
   gain less the placebo cost has an interval including 0.
3. **Persistence** of log-weights between non-overlapping windows. If its interval includes 0, the
   per-window weights are noise: *use the long-run weights only* (r = 0).
4. **Per-market against league:** a paired walk-forward. *Set d = 0* for a league whose per-market
   set does not beat its league set.
5. **Money check (profit-engine.md §5.2):** the gain must survive through the EV fit on the priced
   population. The M1 read found −0.25 [−1.40, +1.02]. If the EV fit's own level absorbs the
   weights' gain again, keep weights as a diagnostic only.

### 2.5 Class B: a distribution from quotes at several lines

*Measured:* the lane's cumulative-link probit with a market ladder slope and a Box-Cox power g per
market (mostly a square-root scale) keeps essentially all of the same-line information in NFL, NBA
and WNBA. M2 steps 1 and 2 are sound there.

The failure is on **low-count** stats (MLB −72 %, NHL 89 %). The reason is that between two
half-integer rungs of a count, the survival function is a step at the integer. A constant probit
slope then spreads probability that is not there. Pushes at integer lines need P(X = L) split out,
which a continuous curve smears.

*Structural fix (Judgement):* treat the ladder as the survival function of a negative binomial
(over-dispersed counts) or COM-Poisson (under-dispersed counts, Shmueli et al. 2005), with the
market's dispersion pooled from earlier dates' ladders, without outcomes, exactly as the lane
builds its slope. One quote pins the mean, and the posted line is read from the same distribution:

```python
from scipy.optimize import brentq
from scipy.stats import nbinom
# phi_m: market dispersion (Var = mu + phi*mu^2), pooled from earlier dates' ladders (no outcomes)
def nb(mu, phi): n = 1 / phi; return nbinom(n, n / (n + mu))
mu = brentq(lambda m: nb(m, phi_m).sf(floor(L1)) - p1, 1e-3, 100)     # quote at x.5 line L1
p_win, p_push = nb(mu, phi_m).sf(L2), nb(mu, phi_m).pmf(L2)          # integer L2 has a push
```

No new dependency is needed. *Kill line:* on the lane's left-out harness (`consensus_dist`
section 3), MLB keeps ≥ 50 % of the same-line information and NHL ≥ 95 %, and NBA, NFL and WNBA
lose no more than 1 per 10,000 against the probit slope. Otherwise drop it. Scope: M2 covers NBA
and NFL today (NHL has no ladders, and MLB waits for 2027). So this belongs to M2's extension and
M3, not to today's M2 build. It also bears on NFL touchdowns and receptions.

### 2.6 One joint model

A full model would carry, per player-game:

- a latent count or location-scale distribution;
- each book's hold, ladder scale and quote noise;
- each market's shade;
- a dynamic level (West, Harrison & Migon 1985);

all fit jointly to every quote and outcome (Stan or PyMC, a new dependency).

*Judgement:* this is a **research project**. Its expected gain over the pieces is roughly the
weights' 0.3–3 plus class-B coherence, and its identifiability risk (book offset against market
shade) is real. Build the pieces first; revisit after c2 and raw pairs.

### 2.7 Problem 1: ranked shortlist, kill lines, and what not to build

1. **Structural recast of the book level** (engineering, small; the lane and
   `p1_structural.py` already hold the pieces):
   - proportional two-sided devig, with no outcome-fitted slope;
   - a per-book × quote-type lone-side power hold, shared across a book's markets;
   - a ladder scale only where it pays (NBA);
   - one location shade per market.

   *Expected:* equal to the curve within ±1.5 per 10,000, with fewer and named parameters.
   *Kill line:* any league with at least 10,000 test lines that is worse than the curve by more
   than 1 per 10,000, with the interval clear of 0. For such a league, keep the curve and record
   which piece is missing.
2. **Book weights done as in §2.4.** *Expected:* 0.3–3 per 10,000 in NHL and MLB, about 0 in NFL
   and WNBA. *Kill lines:* §2.4 diagnostics 1–5.
3. **Count-distribution class-B translation** for low-count markets (§2.5). This is the largest
   accuracy pool. *Kill line:* §2.5.

**Data action now:** store both raw prices of each two-sided quote, with each side's observed
time. After 8–12 weeks, test per-quote overround devig + shade against proportional + shade. Stop
using it if the gain is under 0.5 per 10,000, but keep storing, since it is cheap.

**Do not build:**

- beta-transformed pool or extremizing (affine, about 0);
- a time-varying shade (killed; MLB −1.0 only);
- Shin or additive devig for props (worst);
- option-style implied densities (rungs too sparse);
- metalog (a new dependency, and wrong for counts);
- a full hierarchical quote model *now* (a research project).

---

## 3. Problem 2: dependence between players' stats in one game

### 3.1 What the engine does now, classified

| Piece | What it computes | Class |
|---|---|---|
| Final slip price | `payout * multivariate_normal.cdf(norm.ppf(p), 0, SIG)` (exact orthant) | **S** (exact conditional, order-free) |
| Flex and push path | Monte Carlo of correlated normals mapped through margins | **S** |
| Correlation table | Spearman of residuals (stat − trailing 8-game mean) → 2·sin(πρ_s/6), 300-day lookback | S, but estimated with bias for low counts (finding 11) |
| Beam ranking | geometric mean over pairs of exp(ρ·V)·p_i·p_j·boosts, V = √(p_i(1−p_i)p_j(1−p_j)); only the top 12 sets per size are priced exactly | **A-type correction factor**: the only one left in the engine |

### 3.2 Taxonomy (Problem 2)

| # | Method | Class | Assumption it relaxes | Key reference | Expected effect on our numbers | Data stored? | Python sketch (new dependency?) | Falsification test and kill line |
|---|---|---|---|---|---|---|---|---|
| 1 | Gaussian copula, exact orthant (current) | S | independence | Genz 1992; Li 2000 | exact under the copula | yes | scipy (in place) | n/a |
| 2 | Moment-matched conditional chain | S (approx.) | needs a full orthant | Mendell & Elston 1974; Trinh & Genz 2015; Blondell et al. 2021 | ≤ 1 % at ordinary lines; up to 6 % and order-dependent at far lines | yes | truncated-normal moments (scipy) | use for display and ranking only; kill if the ratio to exact leaves [0.98, 1.02] on replayed boards |
| 3 | Product of pairwise lifts | A | needs a joint | (none: a heuristic) | 1.05–1.83×; unbounded at high ρ | yes | n/a | **reject** |
| 4 | Beam factor exp(ρV)·p_i·p_j | A | needs Φ₂ | (engine heuristic) | 0.16–0.86 of exact | yes | n/a | **replace** (shortlist 1) |
| 5 | Exact pairwise Φ₂ in the beam | S | as 4 | Genz 1992 | ranking matches pricing | yes | Gauss–Legendre ρ-integral or `scipy.special.owens_t` | shortlist 1 |
| 6 | Polychoric / tetrachoric latent correlation | S | ties do not bias ranks | Olsson 1979; Genest & Nešlehová 2007 | joint P +10 to +30 % back on TD-type pairs | yes (gamelogs) | `minimize_scalar` on cell log-likelihood | shortlist 2 |
| 7 | Role (share) curve for ρ | S | one ρ per position pair | lane `nfl_pairs` | beats slot table: −37.6 (log density) | yes | in lane | in place |
| 8 | Structural allocation (Dirichlet / logistic-normal shares × team total) | S | correlation is a free parameter | Mosimann 1962; Aitchison 1982 | explains receiver–receiver ≈ 0; overstates QB–receiver by 1.3× | yes | `numpy.random.dirichlet` + moment fit | research (shortlist 3) |
| 9 | One-factor (common-shock) copula | S | general correlation matrix | Krupskii & Joe 2013; Hull & White 2004 | exact "k of n hits" by 1-D quadrature (Flex) | yes | Gauss–Hermite (numpy) | optional; must match Monte Carlo Flex prices within 1 % |
| 10 | t copula / vine copulas | S | normal tails | Aas et al. 2009 | none measurable (no significant asymmetry at medians) | yes | `pyvinecopulib`: **new** | **do not build** |
| 11 | Multivariate count models (bivariate Poisson, Poisson-lognormal) | S | normal latent | Karlis & Ntzoufras 2003; Aitchison & Ho 1989 | none beyond a copula with count margins; bivariate Poisson allows only positive links | yes | custom | **do not build** |
| 12 | Pair- or team-specific tables; covariance regression; dynamic conditional correlation | S | ρ the same across teams or time | Hoff & Niu 2012; Engle 2002 | not estimable (§3.6) | yes | n/a | **do not build** |
| 13 | Pairwise exponential family on events | S | latent normal | Rana et al. 2026 (arXiv:2603.22596) | tied to specific lines; does not carry across rungs | n/a | n/a | note only |
| 14 | Play-level game simulation | S | everything | (DFS practice) | unknown; large build | partly | large | **do not build now** |

### 3.3 Conditional re-projection: transform the projection, not the probability

The owner's preference is to "transform the projection distribution based on the other legs
selected in the slip than apply a correction factor directly to the probability." A copula is also
acceptable.

**(1) Families that give conditional projections independent of leg order.**

- **Gaussian copula: exact.** Condition the latent normal on the other legs' events
  {Z_j > a_j, j in S}. The remaining leg's latent law is a unified skew-normal (Arellano-Valle &
  Azzalini 2006). Any quantity is a ratio of orthants, and so independent of order:
  - P(leg i hits | S hit) = Φ_{|S|+1}(…)/Φ_{|S|}(…);
  - the conditional count distribution is P(Y_i = y | S) = [orthant at threshold y − orthant at
    y − 1] / P(S);
  - the conditional mean is the sum of those probabilities weighted by y.

  For one conditioning event, E[Z_i | Z_j > a] = ρ·λ(a) and Var = 1 − ρ²·λ(a)(λ(a) − a), with
  λ(a) = φ(a)/(1 − Φ(a)) the inverse Mills ratio. The law is skewed, not normal. *This is what the
  engine already prices.* Only events at lines enter a slip, so a Gaussian copula with **any**
  margins, counts included, prices the slip exactly through p at the line. The family of the margin
  matters only for how ρ is estimated (§3.4).
- **Moment-matched approximations** (Mendell–Elston: replace each conditional by a normal with the
  same mean and variance, leg by leg; Trinh & Genz 2015 condition on pairs). These are order-dependent.
  *Measured:*
  - one event: ≤ 0.1 % error for ρ ≤ 0.3; 0.2–1.8 % at ρ = 0.5; up to 6 % at ρ = 0.7 with a
    3 % leg;
  - NFL stacks: 0.994–1.011 at median or higher lines, 0.944–1.008 at far lines with 4–6 legs.
    Order alone moves the answer by up to 6 %.
- **Structural allocation.** Receiver yards = share × team passing yards, with Dirichlet shares.
  Then E[Y_i | T] = s_i·T. Conditioning on the QB's Over raises T's posterior, and every receiver
  is re-projected in proportion to share. This is exactly the owner's "which receiver benefits".
  It also explains, unlike a free correlation matrix, why two receivers are about uncorrelated: a
  shared team total pulls them together and a shared pie pushes them apart, and the two cancel when
  α + 1 ≈ 1 + 1/c². *Measured:* 8.39 against 7.58.
- **Common shock, one factor.** Each leg's latent = λ_i·G + √(1 − λ_i²)·ε_i. Conditioning on
  events updates the posterior of G (a one-dimensional integral) and re-projects every leg at once,
  independent of order. It gives the full distribution of the *number* of hits by recursion: Hull &
  White 2004 for nth-to-default, which matches Flex payouts directly. One factor cannot give
  receiver–receiver ≈ 0 with QB–receiver > 0 unless a compositional term is added.
- **Regression-style display.** On normal scores, E[z_i | z_j] = ρ_ij·z_j and residual SD
  √(1 − ρ_ij²), mapped back through the margin, with ρ from the role curve. For counts, use the
  conditional probability mass function above.

**(2) Does the conditional form beat a pairwise correlation factor?** Yes, and the gap grows with
legs and with distance from the median. *Measured:*

- **Exact conditional chain** (= orthant): reference.
- **Pairwise lift product:** exact at 2 legs. At 3–6 legs it is 1.05–1.15 at medians, 1.09–1.30
  at p = 0.35 and 1.23–1.83 at p = 0.15. With exchangeable ρ = 0.5, p = 0.2 and 6 legs it is 417×.
  On mixed sides it is 0.83–0.93.
- **Different margin families:** no issue for the copula, which separates margins from dependence.
- **Discrete low-count legs:** the joining device is fine. The bias comes from how ρ is estimated
  (§3.4).

**(3) What must be estimated, and how to validate at posted lines.**

- Estimate ρ as a function of role (target or yards share for NFL; scoring share and assist link
  for NBA). Equivalently, estimate the conditional-mean slope ρ·σ_i/σ_j and the residual spread
  σ_i·√(1 − ρ²) by role.
- For low-count legs, estimate on events (§3.4).
- Validate at real posted lines:
  - **joint-hit calibration:** bin leg pairs by predicted P(both), compare with realised joint
    hits, date-resampled;
  - **paired four-cell log score** of the pair outcome (both / only i / only j / neither) against
    the alternative;
  - **leave one season out.**

**(4) Precedent.**

- Operators describe same-game-parlay prices as leg prices combined by an in-house correlation
  model, and bar legs they cannot model (Caesars same-game-parlay guide; operator text, not
  evidence of fair pricing).
- Credit baskets: Li 2000 (Gaussian copula); Hull & White 2004 and Krupskii & Joe 2013 (factor
  copulas, conditioning on the factor).
- Daily fantasy: Haugh & Singal 2021 (joint models of players' fantasy points); Hunter, Vielma &
  Zaman 2016 (QB–WR stacking by integer programming).
- Prediction markets: Rana, Nadkarni, Moshrefi & Viswanath 2026 (arXiv:2603.22596), a market maker
  that holds one pairwise exponential-family joint over binary events, so every parlay price is a
  marginal of one distribution. Abstract only.

I found no peer-reviewed sportsbook same-game-parlay pricing method.

### 3.4 Discrete low-count legs

*Literature:* for count data, rank correlations depend on the margins and are attenuated by ties,
and copulas are not unique (Genest & Nešlehová 2007). Polychoric maximum likelihood estimates the
latent correlation from the cell counts (Olsson 1979). Randomised probability integral transforms
remove ties for scoring (Rüschendorf 2009, DOI 10.1016/j.jspi.2009.05.030).

*Measured:* finding 11.

*Python sketch (no new dependency):*

```python
# thresholds from each leg's own margin at the posted lines (or at 0.5 for "1+")
t_i, t_j = norm.ppf(1 - p_i), norm.ppf(1 - p_j)
def nll(r): pb = phi2(-t_i, -t_j, r)  # P(both hit) via the Gauss-Legendre rho-integral
            return -(n11*log(pb) + n10*log(p_i-pb) + n01*log(p_j-pb) + n00*log(1-p_i-p_j+pb))
rho = minimize_scalar(nll, bounds=(-0.95, 0.95), method="bounded").x
```

Feed the estimate into the same role curve and the same copula. Apply it only to legs with means
below about 1: touchdowns, home runs, goals, blocks and steals, stolen bases.

### 3.5 Role curve, structural allocation, assist networks

- **NFL.** *Measured:* the target-share curve is the right parameterisation. A yards-share curve
  adds nothing (−1.8 [−10.0, +6.6]).
  - The WR–TE gap at equal target share (23–30 %: WR +0.445, TE +0.321) narrows at equal *yards*
    share (WR +0.399, TE +0.351), because TEs turn targets into fewer yards.
  - Structural allocation gets the shape right (finding 14) but needs one attenuation or noise
    parameter: receiver yards = share × team yards + idiosyncratic noise, with the noise variance
    fitted to the share-binned QB–receiver correlations.
- **NBA.** Passing networks (Fewell et al. 2012, DOI 10.1371/journal.pone.0047445) are carried by
  the play-by-play assist link (the share of a passer's assisted makes that go to this scorer).
  - *Measured:* beyond scoring share and the link, τ_pair is 0.032. The network adds almost nothing
    pair-specific.
  - On-off redistribution, where usage moves when a teammate sits (Skinner 2010, DOI
    10.2202/1559-0410.1217), is a *margin* (projection) effect. Inside a game it shows up as the
    negative partial link of a shared pie, the same Dirichlet structure.
  - The same allocation model applies: a passer's assists are the sum of his assisted makes over
    scorers, so his assists and a scorer's points share his link to that scorer.

### 3.6 Sample-size reality

*Measured:* finding 13. With k = 137 pair-games (NFL pair), a full season of 17 games earns 11 %
weight on a pair's own history, and three seasons 27 %. For team-season, k = 248 gives 6 % after a
season. NBA k is at least 1,000 for pairs and 6,916 for team-season.

The lower ends of the intervals reach 0 for pair and team-season. Only "receiver" (τ 0.088
[0.047, 0.116]) is clearly above 0, which suggests the player's role, already in the share curve,
is what matters. A receiver-level offset, shrunk with k ≈ 130, is the most that is defensible.

### 3.7 Validation: a sharper test

*Measured* (finding 12): the bivariate copula log density gives t-statistics about 1.5–2× those of
squared error on the same comparison: −3.7 against −1.1 forward, −4.5 against −2.2 leaving one
season out. Use it, with leave-one-season-out folds and date-resampled intervals, as the scoring
rule for dependence candidates.

For 3 or more legs, the variogram score is more sensitive to wrong correlations than the energy
score (Scheuerer & Hamill 2015; Gneiting & Raftery 2007). The money test is joint-hit calibration
on the priced population (profit-engine.md §5.2).

### 3.8 Problem 2: ranked shortlist, kill lines, and what not to build

1. **Exact pairwise joint chance in the beam.** Replace exp(ρV)·p_i·p_j with Φ₂(z_i, z_j; ρ_ij),
   precomputed per board, or score each candidate by the moment-matched chain. This is the last
   correction factor on probabilities in the engine. It ranks correlated far-line stacks near
   independence, so they never reach exact pricing. *Cost:* small, vectorised, no new dependency.
   *Kill line:* replay stored boards. If the top-3 entries per size change on fewer than 2 % of
   boards and the exact EV of chosen entries rises by under 0.1 %, keep the cheaper factor.
2. **Polychoric estimation for low-count legs** (§3.4). *Kill line:* on held-out seasons, the
   paired four-cell log score of low-count leg pairs at posted lines must improve with its interval
   clear of 0. Otherwise keep Spearman.
3. **Conditional re-projection display, plus an allocation prototype.**
   - The display comes from the same copula: exact orthant ratios, no new model. *Kill line:*
     none; it is a display.
   - The allocation model with a noise term is a research project. *Kill line:* it must beat the
     share-curve copula on the bivariate log density, leaving one season out, and match the
     share-binned correlations within their intervals.

**Rule:** every dependence candidate is scored by §3.7.

**Do not build:**

- per-pair or per-team tables (k too large);
- t or vine copulas (no measured asymmetry; a new dependency);
- multivariate Poisson models;
- covariance regression or time-varying correlation;
- play-level simulation (*now*);
- any pairwise-lift product for 3 or more legs.

---

## 4. Direct answer: is the linear approach leaving material accuracy on the table?

**Problem 1.**

- **On quoted lines (class A), no.** The lane's per-book curves are a structural devig plus
  location shade written in log-odds coordinates. Every structural variant I fitted sits within
  ±1.5 per 10,000 of them; the exception is NBA lone sides (+6.2), and the extra parameter that
  closes it is the same function. Remaining information is small:
  - weights add 0.3–3 per 10,000 after levelling, in NHL and MLB;
  - a time-varying shade adds about 1, in MLB only;
  - all books together beat one book by only 3–5.
- **On translating a quote to another line, yes, for low counts.** The continuous probit slope is
  worse than no book in MLB (−72 % of same-line information kept, a gap of about 160 per 10,000)
  and loses about 26 per 10,000 in NHL. That is the one place a "linear" (location-scale) shape is
  the wrong structure, by an order of magnitude more than anything else in Problem 1.
- **Raw two-sided prices.** Storing them would turn the curve's fitted terms into measured ones.
  The accuracy value is probably at most 1–2 per 10,000 on two-sided lines. Its larger value is
  separating hold from dispersion.

**Problem 2.**

- **The final price, no.** The copula and its exact orthant are already the structural,
  order-free conditional the owner wants.
- **Material errors** sit elsewhere:
  - the beam's correction factor understates correlated stacks by 14–26 % at medians and 55–84 %
    at far lines, so they lose out in *selection*;
  - the rank-based estimate understates joint chances of two low-count legs by 9–23 %;
  - a pairwise product, if ever used for 3 or more legs, overstates far-line stacks by 23–83 %.
- **Team-specific dependence beyond role is not estimable.** Pairs and teams earn 4–12 % weight on
  their own history after a full NFL season, and about 1–4 % after an NBA season.

---

## 5. Reality checks

- **Splits.** The Problem 1 structural comparisons use one split (the last fifth of dates) plus the
  lane's walk-forwards. NFL and WNBA differences of 1–2 per 10,000 are inside noise. The structural
  recast is expected to match the curve, not beat it. Its value is named, constrained and partly
  measurable parameters, and correctness on discrete stats.
- **Log loss is not money.** Weights' gains in log loss did not reach the EV fit in the M1 read
  (−0.25 [−1.40, +1.02]). The EV fit carries its own level per league, kind and class, which can
  absorb level-type gains. Judge by profit-engine.md §5.2: priced population first, then the
  scoreboard.
- **Class B (c2).**
  - The size comes from the lane's left-out harness, and a count distribution will not recover
    all of it.
  - MLB class B is out of M2's current scope, and NHL has no ladders. The immediate payoff is
    therefore NFL low counts (touchdowns, receptions) and M2's extension.
  - It is an engineering project (a known method, about one to two days on the lane harness), but
    its transfer to MLB is a bet until the harness reads it.
- **Copula numbers.** They come from a Gaussian copula with illustrative NFL-stack correlations
  (QB–WR1 0.45, TE1 0.40, WR2 0.30). The beam's money effect depends on how often an excluded
  correlated far-line stack would have won exact pricing. Only a board replay says. If the app's
  payouts make far-line stacks rarely positive in EV, the effect is small.
- **Discrete-leg simulation.** It assumed Poisson-type margins on a Gaussian latent. The direction
  (ties attenuate) is general; the size (9–23 %) depends on the means and is largest below about 0.5.
- **τ estimates.** Split-half with a group bootstrap. Pair and team-season intervals reach 0, so
  "small" is measured but "zero" cannot be ruled out. The k values above are point estimates.
- **Literature regime.** Combination results come from macro and expert panels. What transfers is
  the estimation-error mechanism; the magnitudes do not. The SGP precedent is operator text and a
  2026 preprint, not peer-reviewed sportsbook evidence.
- **What could make the recommendations wrong:**
  - per-book hold policies may differ by market enough that a shared lone hold loses more than
    1 per 10,000; the shortlist-1 kill line catches this;
  - MLB's −72 % may be partly a data defect, not discreteness; the MLB home-run weight of −23 is
    similarly suspicious;
  - books may change pricing providers mid-season, which is real drift and would favour short
    windows; persistence diagnostic 3 catches this.

---

## 6. Open questions (for the lane's research list)

1. Raw two-sided prices: how much of the outcome-fitted two-sided slope is hold, and how much the
   books' dispersion error? This needs 8–12 weeks of stored pairs.
2. Is a book's lone-side hold shared across its markets (a per-book hold policy), or market-specific?
3. MLB home runs −23.0 per 10,000 market weight: defect or honest bias? Check before any per-market
   weight ships.
4. Count-distribution class B: does a negative binomial with market-pooled dispersion keep ≥ 50 %
   in MLB and ≥ 95 % in NHL on the lane's harness? Is COM-Poisson needed for under-dispersed counts
   such as pitcher strikeouts?
5. Beam replay: how often does an exactly priced correlated stack outside the top 12 beat the
   chosen entries?
6. Exposure: what share of entries carries two or more low-count legs? That sets the money size of
   the polychoric fix.
7. Allocation model: one noise parameter, or a role-dependent one? Does the NBA passer–scorer
   version reproduce the measured link?
8. Flex payouts: is a one-factor approximation of SIG with the Hull–White recursion within 1 % of
   Monte Carlo, at a fraction of the time?

---

## 7. Diagnostics run (all under 20 minutes total; read-only; held out by date, whole-date resampling)

Scripts and outputs are in the lane folder, `research/diag/`.

| Script | Question | Data | Runtime | Output |
|---|---|---|---|---|
| `p1_structural.py` | Structural devig (power, odds-ratio, additive, proportional, affine) by book and quote type, equal pool, per-market shade, time-varying shade, 1 vs 4 books | lane extracts of stored quotes; test = last fifth of dates; ridge 125 (lane PRIOR 250 equivalent) | about 87 s | `p1_structural.out` |
| `p2_copula_math.py` | Exact orthant against Mendell–Elston, pairwise product, beam factor; discrete-leg attenuation and tetrachoric recovery | analytic and simulation | about 1–2 min | `p2_copula_math.out` |
| `p2_nfl_structure.py` | Scoring rules (squared error against bivariate log density), forward and leave one season out; Dirichlet allocation | NFL gamelog 2020–2026, 19,891 QB×receiver pair-games | about 29 s | `p2_nfl_structure.out` (part A's date-bootstrap τ is invalid and superseded by `p2_tau.py`) |
| `p2_tau.py` | Split-half variance components τ, k by pair, receiver or passer, team-season (NFL, NBA) | NFL and NBA gamelogs; NBA play-by-play assist links | about 3 s | `p2_tau.out` |

Lane outputs read as inputs: `research/m1/linear_pool_*_v2.out`, `consensus_dist_*.out`,
`fair_line.out`, `book_weights_walk_*.out`, `book_weights_tilt_MLB.out`,
`fit_weekly_weights_lone.out`; `research/pairs/*.out`; `research/entries/out/corr_*.txt`; and
`researcher_ev_fit.md`.

---

## 8. Bibliography

Verified column:

- **Record**: author, title, venue and DOI confirmed by fetching the Crossref record this session.
  Content statements are from my reading unless marked otherwise.
- **Abstract**: the abstract page was also fetched.
- **Secondary**: confirmed through another source that cites it.
- **Not verified**: not confirmed this session.

| # | Reference | Identifier | Link | Verified |
|---|---|---|---|---|
| 1 | Aas, K., Czado, C., Frigessi, A. & Bakken, H. (2009). Pair-copula constructions of multiple dependence. *Insurance: Mathematics and Economics* 44(2):182–198 | DOI 10.1016/j.insmatheco.2007.02.001 | https://doi.org/10.1016/j.insmatheco.2007.02.001 | Record |
| 2 | Aitchison, J. (1982). The statistical analysis of compositional data. *JRSS B* 44(2):139–160 | DOI 10.1111/j.2517-6161.1982.tb01195.x | https://doi.org/10.1111/j.2517-6161.1982.tb01195.x | Record |
| 3 | Aitchison, J. & Ho, C. H. (1989). The multivariate Poisson-log normal distribution. *Biometrika* 76(4):643–653 | DOI 10.1093/biomet/76.4.643 | https://doi.org/10.1093/biomet/76.4.643 | Record |
| 4 | Arellano-Valle, R. B. & Azzalini, A. (2006). On the unification of families of skew-normal distributions. *Scand. J. Statistics* 33(3):561–574 | DOI 10.1111/j.1467-9469.2006.00503.x | https://doi.org/10.1111/j.1467-9469.2006.00503.x | Record |
| 5 | Baron, J., Mellers, B. A., Tetlock, P. E., Stone, E. & Ungar, L. H. (2014). Two reasons to make aggregated probability forecasts more extreme. *Decision Analysis* 11(2):133–145 | DOI 10.1287/deca.2014.0293 | https://doi.org/10.1287/deca.2014.0293 | Record |
| 6 | Bates, J. M. & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly* 20(4):451–468 | DOI 10.1057/jors.1969.103 | https://doi.org/10.1057/jors.1969.103 | Record (rolling / discounted variants **not verified**) |
| 7 | Billio, M., Casarin, R., Ravazzolo, F. & van Dijk, H. K. (2013). Time-varying combinations of predictive densities using nonlinear filtering. *J. Econometrics* 177(2):213–232 | DOI 10.1016/j.jeconom.2013.04.009 | https://doi.org/10.1016/j.jeconom.2013.04.009 | Record |
| 8 | Blondell, L., Kos, M. Z., Blangero, J. & Göring, H. H. H. (2021). Genz and Mendell-Elston estimation of the high-dimensional multivariate normal distribution. *Algorithms* 14(10):296 | DOI 10.3390/a14100296 | https://doi.org/10.3390/a14100296 | Record |
| 9 | Box, G. E. P. & Cox, D. R. (1964). An analysis of transformations. *JRSS B* 26(2):211–243 | DOI 10.1111/j.2517-6161.1964.tb00553.x | https://doi.org/10.1111/j.2517-6161.1964.tb00553.x | Record |
| 10 | Breeden, D. T. & Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *J. Business* 51(4):621 | DOI 10.1086/296025 | https://doi.org/10.1086/296025 | Record |
| 11 | Buchen, P. W. & Kelly, M. (1996). The maximum entropy distribution of an asset inferred from option prices. *JFQA* 31(1):143 | DOI 10.2307/2331391 | https://doi.org/10.2307/2331391 | Record |
| 12 | Cheung, K. (2015). Fixed-odds betting and traditional odds (odds-ratio devig). Sports Trading Network note | no DOI | https://cran.r-project.org/package=implied (vignette cites it) | Secondary (via `implied` vignette) |
| 13 | Claeskens, G., Magnus, J. R., Vasnev, A. L. & Wang, W. (2016). The forecast combination puzzle: a simple theoretical explanation. *IJF* 32(3):754–762 | DOI 10.1016/j.ijforecast.2015.12.005 | https://doi.org/10.1016/j.ijforecast.2015.12.005 | Record |
| 14 | Clarke, S., Kovalchik, S. & Ingram, M. (2017). Adjusting bookmaker's odds to allow for overround. *Am. J. Sports Science* 5(6):45–49 | DOI 10.11648/j.ajss.20170506.12 | https://doi.org/10.11648/j.ajss.20170506.12 | Record |
| 15 | Clemen, R. T. & Winkler, R. L. (1985). Limits for the precision and value of information from dependent sources. *Operations Research* 33(2):427–442 | DOI 10.1287/opre.33.2.427 | https://doi.org/10.1287/opre.33.2.427 | Record |
| 16 | Del Negro, M., Hasegawa, R. B. & Schorfheide, F. (2016). Dynamic prediction pools: an investigation of financial frictions and forecasting performance. *J. Econometrics* 192(2):391–405 | DOI 10.1016/j.jeconom.2016.02.006 | https://doi.org/10.1016/j.jeconom.2016.02.006 | Record |
| 17 | Diebold, F. X. & Pauly, P. (1990). The use of prior information in forecast combination. *IJF* 6(4):503–508 | DOI 10.1016/0169-2070(90)90028-A | https://doi.org/10.1016/0169-2070(90)90028-A | Record |
| 18 | Diebold, F. X. & Shin, M. (2019). Machine learning for regularized survey forecast combination: partially-egalitarian LASSO and its derivatives. *IJF* 35(4):1679–1691 | DOI 10.1016/j.ijforecast.2018.09.006 | https://doi.org/10.1016/j.ijforecast.2018.09.006 | Record |
| 19 | Efron, B. & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *JASA* 70(350):311–319 | DOI 10.1080/01621459.1975.10479864 | https://doi.org/10.1080/01621459.1975.10479864 | Record |
| 20 | Engle, R. (2002). Dynamic conditional correlation. *JBES* 20(3):339–350 | DOI 10.1198/073500102288618487 | https://doi.org/10.1198/073500102288618487 | Record |
| 21 | Fewell, J. H., Armbruster, D., Ingraham, J., Petersen, A. & Waters, J. S. (2012). Basketball teams as strategic networks. *PLoS ONE* 7(11):e47445 | DOI 10.1371/journal.pone.0047445 | https://doi.org/10.1371/journal.pone.0047445 | Record |
| 22 | Gatheral, J. & Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance* 14(1):59–71 | DOI 10.1080/14697688.2013.819986 | https://doi.org/10.1080/14697688.2013.819986 | Record |
| 23 | Genest, C. & Nešlehová, J. (2007). A primer on copulas for count data. *ASTIN Bulletin* 37(2):475–515 | DOI 10.2143/AST.37.2.2024077 | https://doi.org/10.2143/AST.37.2.2024077 | Record |
| 24 | Genre, V., Kenny, G., Meyler, A. & Timmermann, A. (2013). Combining expert forecasts: can anything beat the simple average? *IJF* 29(1):108–121 | DOI 10.1016/j.ijforecast.2012.06.004 | https://doi.org/10.1016/j.ijforecast.2012.06.004 | Record |
| 25 | Genz, A. (1992). Numerical computation of multivariate normal probabilities. *JCGS* 1(2):141–149 | DOI 10.1080/10618600.1992.10477010 | https://doi.org/10.1080/10618600.1992.10477010 | Record |
| 26 | Geweke, J. & Amisano, G. (2011). Optimal prediction pools. *J. Econometrics* 164(1):130–141 | DOI 10.1016/j.jeconom.2011.02.017 | https://doi.org/10.1016/j.jeconom.2011.02.017 | Record + Abstract |
| 27 | Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102(477):359–378 | DOI 10.1198/016214506000001437 | https://doi.org/10.1198/016214506000001437 | Record |
| 28 | Gneiting, T. & Ranjan, R. (2013). Combining predictive distributions. *Electronic J. Statistics* 7:1747–1782 | DOI 10.1214/13-EJS823 | https://doi.org/10.1214/13-EJS823 | Record |
| 29 | Hall, S. G. & Mitchell, J. (2007). Combining density forecasts. *IJF* 23(1):1–13 | DOI 10.1016/j.ijforecast.2006.08.001 | https://doi.org/10.1016/j.ijforecast.2006.08.001 | Record + Secondary (KLIC/log-score weights described in Bank of England WP 2014 and a Bundesbank 2017 poster) |
| 30 | Haugh, M. B. & Singal, R. (2021). How to play fantasy sports strategically (and win). *Management Science* 67(1):72–92 | DOI 10.1287/mnsc.2019.3528 | https://doi.org/10.1287/mnsc.2019.3528 | Record |
| 31 | Hoff, P. D. & Niu, X. (2012). A covariance regression model. *Statistica Sinica* 22(2) | DOI 10.5705/ss.2010.051 | https://doi.org/10.5705/ss.2010.051 | Record |
| 32 | Hull, J. & White, A. (2004). Valuation of a CDO and an n-th to default CDS without Monte Carlo simulation. *J. Derivatives* 12(2):8–23 | DOI 10.3905/jod.2004.450964 | https://doi.org/10.3905/jod.2004.450964 | Record |
| 33 | Hunter, D. S., Vielma, J. P. & Zaman, T. (2016). Picking winners in daily fantasy sports using integer programming | arXiv:1604.01455 | https://arxiv.org/abs/1604.01455 | Record (arXiv API) |
| 34 | Jullien, B. & Salanié, B. (1994). Measuring the incidence of insider trading: a comment on Shin. *Economic Journal* 104(427):1418 | DOI 10.2307/2235458 | https://doi.org/10.2307/2235458 | Record |
| 35 | Karlis, D. & Ntzoufras, I. (2003). Analysis of sports data by using bivariate Poisson models. *JRSS D* 52(3):381–393 | DOI 10.1111/1467-9884.00366 | https://doi.org/10.1111/1467-9884.00366 | Record |
| 36 | Kaunitz, L., Zhong, S. & Kreiner, J. (2017). Beating the bookies with their own numbers — and how the online sports betting market is rigged | arXiv:1710.02824 | https://arxiv.org/abs/1710.02824 | Record (arXiv API) |
| 37 | Keelin, T. W. (2016). The metalog distributions. *Decision Analysis* 13(4):243–277 | DOI 10.1287/deca.2016.0338 | https://doi.org/10.1287/deca.2016.0338 | Record |
| 38 | Koop, G. & Korobilis, D. (2012). Forecasting inflation using dynamic model averaging. *Int. Economic Review* 53(3):867–886 | DOI 10.1111/j.1468-2354.2012.00704.x | https://doi.org/10.1111/j.1468-2354.2012.00704.x | Record |
| 39 | Krupskii, P. & Joe, H. (2013). Factor copula models for multivariate data. *J. Multivariate Analysis* 120:85–101 | DOI 10.1016/j.jmva.2013.05.001 | https://doi.org/10.1016/j.jmva.2013.05.001 | Record |
| 40 | Levitt, S. D. (2004). Why are gambling markets organised so differently from financial markets? *Economic Journal* 114(495):223–246 | DOI 10.1111/j.1468-0297.2004.00207.x | https://doi.org/10.1111/j.1468-0297.2004.00207.x | Record |
| 41 | Li, D. X. (2000). On default correlation: a copula function approach. *J. Fixed Income* 9(4):43–54 | DOI 10.3905/jfi.2000.319253 | https://doi.org/10.3905/jfi.2000.319253 | Record |
| 42 | Lichtendahl, K. C., Grushka-Cockayne, Y. & Winkler, R. L. (2013). Is it better to average probabilities or quantiles? *Management Science* 59(7):1594–1611 | DOI 10.1287/mnsc.1120.1667 | https://doi.org/10.1287/mnsc.1120.1667 | Record |
| 43 | Lindstrøm, J. C. `implied`: convert between bookmaker odds and probabilities (R package, vignette lists the basic, Shin, power, odds-ratio, additive, WPO, balanced-book and JSD methods; states additive = Shin for two outcomes) | CRAN package `implied` | https://cran.r-project.org/package=implied | Vignette fetched |
| 44 | McCullagh, P. (1980). Regression models for ordinal data. *JRSS B* 42(2):109–127 | DOI 10.1111/j.2517-6161.1980.tb01109.x | https://doi.org/10.1111/j.2517-6161.1980.tb01109.x | Record |
| 45 | Mendell, N. R. & Elston, R. C. (1974). Multifactorial qualitative traits: genetic analysis and prediction of recurrence risks. *Biometrics* 30(1):41 | DOI 10.2307/2529616 | https://doi.org/10.2307/2529616 | Record |
| 46 | Mitchell, J. & Hall, S. G. (2005). Evaluating, comparing and combining density forecasts using the KLIC… *Oxford Bull. Econ. Stat.* 67(s1):995–1033 | RePEc:bla:obuest:v:67:y:2005:i:s1:p:995-1033 | https://econpapers.repec.org/RePEc:bla:obuest:v:67:y:2005:i:s1:p:995-1033 | Secondary (RePEc listing in search; not opened) |
| 47 | Mosimann, J. E. (1962). On the compound multinomial distribution, the multivariate β-distribution, and correlations among proportions. *Biometrika* 49(1-2):65–82 | DOI 10.1093/biomet/49.1-2.65 | https://doi.org/10.1093/biomet/49.1-2.65 | Record |
| 48 | Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation coefficient. *Psychometrika* 44(4):443–460 | DOI 10.1007/BF02296207 | https://doi.org/10.1007/BF02296207 | Record |
| 49 | Paul, R. J. & Weinbach, A. P. (2002). Market efficiency and a profitable betting rule: evidence from totals on professional football. *J. Sports Economics* 3(3):256–263 | DOI 10.1177/1527002502003003003 | https://doi.org/10.1177/1527002502003003003 | Record |
| 50 | Raftery, A. E., Kárný, M. & Ettler, P. (2010). Online prediction under model uncertainty via dynamic model averaging: application to a cold rolling mill. *Technometrics* 52(1):52–66 | DOI 10.1198/tech.2009.08104 | https://doi.org/10.1198/tech.2009.08104 | Record |
| 51 | Rana, R., Nadkarni, V., Moshrefi, N. & Viswanath, P. (2026). ParlayMarket: automated market making for parlay-style joint contracts | arXiv:2603.22596 | https://arxiv.org/abs/2603.22596 | Abstract |
| 52 | Ranjan, R. & Gneiting, T. (2010). Combining probability forecasts. *JRSS B* 72(1):71–91 | DOI 10.1111/j.1467-9868.2009.00726.x | https://doi.org/10.1111/j.1467-9868.2009.00726.x | Record |
| 53 | Rüschendorf, L. (2009). On the distributional transform, Sklar's theorem, and the empirical copula process. *JSPI* 139(11):3921–3927 | DOI 10.1016/j.jspi.2009.05.030 | https://doi.org/10.1016/j.jspi.2009.05.030 | Record |
| 54 | Satopää, V. A., Baron, J., Foster, D. P., Mellers, B. A., Tetlock, P. E. & Ungar, L. H. (2014). Combining multiple probability predictions using a simple logit model. *IJF* 30(2):344–356 | DOI 10.1016/j.ijforecast.2013.09.009 | https://doi.org/10.1016/j.ijforecast.2013.09.009 | Record |
| 55 | Satopää, V. A., Pemantle, R. & Ungar, L. H. (2016). Modeling probability forecasts via information diversity. *JASA* 111(516):1623–1633 | DOI 10.1080/01621459.2015.1100621 | https://doi.org/10.1080/01621459.2015.1100621 | Record |
| 56 | Scheuerer, M. & Hamill, T. M. (2015). Variogram-based proper scoring rules for probabilistic forecasts of multivariate quantities. *Monthly Weather Review* 143(4):1321–1334 | DOI 10.1175/MWR-D-14-00269.1 | https://doi.org/10.1175/MWR-D-14-00269.1 | Record |
| 57 | Shin, H. S. (1992). Prices of state contingent claims with insider traders, and the favourite-longshot bias. *Economic Journal* 102(411):426 | DOI 10.2307/2234526 | https://doi.org/10.2307/2234526 | Record |
| 58 | Shin, H. S. (1993). Measuring the incidence of insider trading in a market for state-contingent claims. *Economic Journal* 103(420):1141 | DOI 10.2307/2234240 | https://doi.org/10.2307/2234240 | Record |
| 59 | Shmueli, G., Minka, T. P., Kadane, J. B., Borle, S. & Boatwright, P. (2005). A useful distribution for fitting discrete data: revival of the Conway–Maxwell–Poisson distribution. *JRSS C* 54(1):127–142 | DOI 10.1111/j.1467-9876.2005.00474.x | https://doi.org/10.1111/j.1467-9876.2005.00474.x | Record |
| 60 | Skinner, B. (2010). The price of anarchy in basketball. *J. Quantitative Analysis in Sports* 6(1) | DOI 10.2202/1559-0410.1217 | https://doi.org/10.2202/1559-0410.1217 | Record |
| 61 | Smith, J. & Wallis, K. F. (2009). A simple explanation of the forecast combination puzzle. *Oxford Bull. Econ. Stat.* 71(3):331–355 | DOI 10.1111/j.1468-0084.2008.00541.x | https://doi.org/10.1111/j.1468-0084.2008.00541.x | Record |
| 62 | Snowberg, E. & Wolfers, J. (2010). Explaining the favorite–long shot bias: is it risk-love or misperceptions? *J. Political Economy* 118(4):723–746 | DOI 10.1086/655844 | https://doi.org/10.1086/655844 | Record |
| 63 | Stock, J. H. & Watson, M. W. (2004). Combination forecasts of output growth in a seven-country data set. *J. Forecasting* 23(6):405–430 | DOI 10.1002/for.928 | https://doi.org/10.1002/for.928 | Record |
| 64 | Štrumbelj, E. (2014). On determining probability forecasts from betting odds. *IJF* 30(4):934–943 | DOI 10.1016/j.ijforecast.2014.02.008 | https://doi.org/10.1016/j.ijforecast.2014.02.008 | Record |
| 65 | Štrumbelj, E. & Robnik Šikonja, M. (2010). Online bookmakers' odds as forecasts: the case of European soccer leagues. *IJF* 26(3):482–488 | DOI 10.1016/j.ijforecast.2009.10.005 | https://doi.org/10.1016/j.ijforecast.2009.10.005 | Record |
| 66 | Timmermann, A. (2006). Forecast combinations. *Handbook of Economic Forecasting* vol. 1, ch. 4:135–196 | DOI 10.1016/S1574-0706(05)01004-9 | https://doi.org/10.1016/S1574-0706(05)01004-9 | Record |
| 67 | Trinh, G. & Genz, A. (2015). Bivariate conditioning approximations for multivariate normal probabilities. *Statistics and Computing* 25(5):989–996 | DOI 10.1007/s11222-014-9468-y | https://doi.org/10.1007/s11222-014-9468-y | Record |
| 68 | Wang, X., Hyndman, R. J., Li, F. & Kang, Y. (2023). Forecast combinations: an over 50-year review. *IJF* 39(4):1518–1547 | DOI 10.1016/j.ijforecast.2022.11.005; arXiv:2205.04216 | https://doi.org/10.1016/j.ijforecast.2022.11.005 | Record |
| 69 | West, M., Harrison, P. J. & Migon, H. S. (1985). Dynamic generalized linear models and Bayesian forecasting. *JASA* 80(389):73–83 | DOI 10.1080/01621459.1985.10477131 | https://doi.org/10.1080/01621459.1985.10477131 | Record |
| 70 | Winkler, R. L. & Clemen, R. T. (1992). Sensitivity of weights in combining forecasts. *Operations Research* 40(3):609–614 | DOI 10.1287/opre.40.3.609 | https://doi.org/10.1287/opre.40.3.609 | Record |
| 71 | Caesars Sportsbook. Same game parlay betting guide (operator text: leg prices combined by an in-house correlation model; some legs barred) | web page | https://www.caesars.com/sportsbook-and-casino/betting-guide/same-game-parlay | Search snippet only (page not opened) |

Not used, or not verified, from earlier drafts: Andersen, Sidenius & Basu (2003), "All your hedges
in one basket", *Risk*, no DOI, **not verified**; Hegarty & Whelan (UCD working paper), fetch
refused, **not verified, not cited**.

---

## 9. Load-bearing conclusions for the plan

(Targets: `docs/handoffs/profit-engine.md` sections; research holes go to
`docs/handoffs/model_improvement_track.md` §8.2; cross-league caveats go to §7.4.)

1. **profit-engine.md §7 M1, the book-level fit.** The per-book curve is a structural devig
   (two-sided slope = power hold; lone level = odds-ratio hold; lone slope = longshot surcharge or
   ladder scale; market level = location shade) written in log-odds. Recast it as proportional
   two-sided + per-book lone power hold (+ NBA ladder scale) + per-market shade. Expected: equal
   within ±1.5 per 10,000. Kill line: worse by more than 1 per 10,000 with the interval clear of 0
   in a league with at least 10,000 test lines. Shin and additive are killed for props.
2. **profit-engine.md §7 M1 read (weights).** Weights after levelling: NHL and MLB only (0.3–3 per
   10,000); NFL and WNBA about 0 (z² after levelling 1.2 and 1.0). Default: log-score linear pool;
   log w = a[book, type] + d[book, market], shrunk to equal and to the league weight; λ by nested
   walk-forward with the placebo reported; monthly refit on 13 weeks of play shrunk toward
   long-run weights by the persistence r (NBA 0.22, NHL 0.34, MLB 0.57), or forgetting with a
   90–180-day half-life. A 90-day window = a 31-day half-life. Falsifiers: §2.4 diagnostics 1–5.
   Check MLB home runs (−23) for a defect.
3. **profit-engine.md §7 M2 (class B).** The probit slope is right for NBA, NFL and WNBA (keeps
   about 100 %) and wrong for low counts (MLB −72 %, NHL 89 %). Before M2 extends to MLB or NHL,
   or to NFL TD and reception rungs, use a negative-binomial ladder with market-pooled dispersion.
   Kill line: MLB ≥ 50 %, NHL ≥ 95 %, no loss over 1 per 10,000 elsewhere.
4. **profit-engine.md §5.3 (the engine's entry search).** The beam's exp(ρV)·p_i·p_j is the last
   correction factor on probabilities. Replace it with the copula's Φ₂ per pair. Kill line: on a
   board replay, top-3 changes on fewer than 2 % of boards and an EV rise under 0.1 %.
5. **profit-engine.md §5.3 and the correlation table (`training/correlate.py`).** Low-count legs
   need polychoric estimation: the rank estimate halves latent ρ at means of about 0.35, and the
   joint chance runs 9–23 % low. Kill line: four-cell joint log score at posted lines, held-out
   seasons, interval clear of 0.
6. **profit-engine.md §8 working rules (validation).** Dependence candidates are scored by the
   bivariate copula log density, leaving one season out, with date-resampled intervals; t is about
   2× squared error's. Money is judged by joint-hit calibration on the priced population.
7. **model_improvement_track.md §8.2 research holes.**
   - (a) A structural allocation model (shares × team total + noise) for QB/receivers and NBA
     passer–scorer pairs.
   - (b) A hierarchical latent quote model (a research project).
   - (c) A one-factor copula with the Hull–White recursion for Flex.
   - (d) Raw two-sided price storage, to split hold from the books' dispersion. This is a data
     action; it needs the main session's call on the archive writer.
8. **model_improvement_track.md §7.4 cross-league caveats.**
   - Pair or team dependence beyond role is not estimable: NFL k ≈ 130–250 pair-games, NBA ≥ 1,000.
     No per-team tables in any league.
   - Book reliability differs by league after levelling: NHL and MLB unequal; NFL and WNBA equal.
   - A time-varying shade is killed except in MLB.
