# Lane brief — profit engine: one EV fitted where we bet, plays scored in money

> Status: ACTIVE. Built: the Modifiers page fix (step 0), the money table (phase 0, offline and
> nightly), EV with its scoreboard (phase 1: the stamp on every scored record, the nightly
> weights table, the fit's plays, the replay's fit check) and most of phase 2 (§5.3): the
> slate's picks, the entry search, the stories, pick'em, the paper ledger and the dashboard
> read EV. Queued in phase 2: cross-game entries on the board, entries graded in money. The
> model lane (§7) is open.

## 1. Mission & money logic

The board's recommendations lose money, and model work that lowered error at posted lines has
not changed that. This lane attacks the loss where it is made: in what the engine recommends and
what the apps pay for it. Three moves, in order. Score every pick rule in money (the money table,
§5.2). Let one number fitted on settled posted picks, "EV", lead ranking and stakes (§5.1,
§5.3). Aim model work at the information the app's price lacks, measured by the
weights that fit reports (§7).

The record covers games from 2026-10-09 to 2026-11-24, each prop counted once
(`realized.settled_offers` over production's history). `sportstradamus report play-replay`
reproduces the first five rows.

| Finding | Number |
|---|---|
| Recommended legs | 9,386 legs; the board claims a .601 win chance, they hit .493; return −8.8 % a leg |
| By pick kind | Underdog even picks −5.2 % (2,734 legs); raised payout −6.9 % (2,342); cut payout −10.4 % (604); Sleeper −12.3 % (3,706) |
| Even picks by league | NBA .497 on 1,433; NFL .527 on 526; NHL .551 on 741 (+0.8 %). Break-even is .546 a pick, about .536 inside a 2- to 4-pick Power entry |
| Every side the apps posted, taken blind | Underdog even picks −8.5 % a leg; cut payout −11.8 %; raised payout −19.1 %; Sleeper −12.0 % |
| The engine's own same-game entries | 7,799 Underdog 2- and 3-pick entries, 7,664 of them NFL; claimed value 2.22 for 1 staked; all picks hit 9.0 % where 12.0 % was needed (the mean of each entry's own break-even). The search kept only entries claiming 2.0 or more, which selected the largest compounded errors |
| Rules that need no model | Following Underdog's own line moves .493 on 4,829; each market's prior-month winning side .51 to .52; every Under on an even pick .515 on 17,258 |

**Where information beyond the app's price comes from.** On settled posted picks, how much weight
does the data put on a source's disagreement with the app's own price (0: the app already knows
it; 1: trust the source fully)? Legs fall into three classes by what the scoring run could see
of the sportsbooks, in quotes at most 90 minutes old (the stamp's rule when these were read;
§5.1 holds today's). Standard errors in brackets, clustered by game date. The shares and the
class-A book weight are Underdog's; the other weights pool both apps, and the model's are read
on rows a model served
([archive/researcher_ev_fit.md](../archive/researcher_ev_fit.md), E2, E9 and E12).

| Class (share of legs NBA / NFL / NHL) | Sportsbooks | Our model |
|---|---|---|
| A: a sportsbook quotes the app's exact line (28 % / 18 % / 40 %) | The plain mean of the books' own prices: NBA 0.53 (.23), NFL 1.24 (.47), NHL 0.92 (.23) | Beside the raw book it adds nothing: NBA 0.10 (.15), NFL −0.02 (.17), NHL −0.01 (.13) |
| B: a sportsbook quotes another line (21 % / 36 % / 14 %) | Our translation of that quote to the app's line: NBA 0.07 (.10), NFL −0.04 (.11), NHL −0.16 (.33). The information is lost in translation | NBA 0.01 (.10), NFL 0.03 (.07), NHL 0.59 (.27) |
| C: no sportsbook quotes the prop (52 % / 46 % / 47 %) | none | NBA −0.05 (.07), NFL 0.14 (.10), NHL 0.48 (.08) |

Three things follow. Read raw at the same line, the sportsbooks beat the app's price, and the
engine does not use them that way: its `Market Prob` is the consensus turned into a mean and
re-priced through our curve, from a quote a median 79 minutes old (§7, M1). The edge the books
offer is thin, because the app tracks them closely: fitted walk-forward, the books and the model
together beat the app's price in log loss, and still no set of legs credibly returns 1 or more.
The model's own information lives where the books are silent or quote another line, NHL first.
Those weights, not the error at the line, are what the model lane must move.

## 2. Read first (in order)

1. `AGENTS.md`, "Judging model changes": the priced-population rule, the floor under this lane's
   keep rule (§5.2).
2. [`ship_gate.md`](../ship_gate.md), "The realized replay" and the devel → main table.
3. [`underdog_api.md`](../underdog_api.md) §6.8: how an entry is priced (table × multipliers × m).
4. `src/sportstradamus/realized.py` and `src/sportstradamus/plays.py`: the per-offer frame and
   the money table built on it.
5. [`gbdt_feature_study.md`](../gbdt_feature_study.md) §15: earlier verdicts this lane re-reads.

## 3. Verify before you trust

Run `sportstradamus report play-replay --history <frozen history> --entries <frozen parlay_hist>
--start 2026-10-09 --end 2026-11-24` on the frozen copies in the lane directory (§8). A correct
build prints:

- Play `model_edge`, all leagues and kinds: 9,386 legs, claim .601, hit .493, return −8.8 %.
  Underdog even picks 2,734 at .518: NBA 1,433 at .497, NFL 526 at .527, NHL 741 at .551.
  Sleeper 3,706 at .484.
- Play `all` on Underdog even picks: 2-, 3- and 4-pick Power entries return −12.6 %, −18.9 % and
  −25.1 %. Both sides of an even pick return exactly −12.5 %, −18.75 % and −25 %; the gap is the
  offers with one side posted.
- The engine's entries: Underdog 2-pick 200 and 3-pick 7,599 (7,799 together, 135 of them NBA).

Add `--walk-forward` and point `--history` at `history_stamped.parquet` (the same history with
its book stamps rebuilt): the replay prices each of the last 33 game dates from fits on earlier
dates only and prints the fit check. A correct build prints:

- The fit's log-loss gain over the app's price, × 10,000, every leg pooled: +6.5 [+3.5, +9.6] on
  122,627 legs. NBA modified-payout picks: +10.6 on 36,866.
- What the model's side paid, by band of EV: says .875 and paid .887 on 85,957 legs; .914 and
  .921 on 34,401; .951 and .967 on 1,939; .980 and .979 on 288; at 1 or more, says 1.017 and
  paid .858 on 42.
- Legs the lower bound clears: 0 of 139,279. `ev_rank` minus `model_edge`: +0.029 a leg
  [+0.000, +0.058], on 7,115 legs each.
- Play `ev_pick`, the walked dates' picks: 1,956 legs, hit .579 against a break-even of .599,
  return −3.5 % [−7.9, +0.8]; NHL 804 legs at +0.3 %, NBA 894 at −6.9 %, NFL 204 at −2.9 %.
  `ev_pick` minus `model_edge`: +0.049 a leg [+0.008, +0.093].

### Volatile product assumptions

- History carries both sides' payouts (`Payout Over`, `Payout Under`) only from 2026-10-05, so
  nothing before it has an unchosen side to score.
- The payout tables (`underdog_payouts.json`, `sleeper_payouts.json`) and the per-pick baseline
  (`UNDERDOG_BOOST_BASELINE`) are the apps' to change.
- The cut Underdog takes on a same-game entry (its `m`) shows only in the app. Until the owner
  reads it, a stack's worth is a "bet if the app pays at least X" number, never a price.

## 4. Locked decisions (owner)

1. Every pick kind and league stays on the board. The aim is to fix what is recommended, not to
   remove it; modified-payout picks are growing and cannot be ignored.
2. `devel` is the lab: nothing is turned off there. `main` may be gated on a live money test.
3. The fitted number leads: ranking and stake size follow it, and the dashboard calls it "EV".
   It weighs the model and the books against the app's price and has no bias term, and no
   rule balances the two sides: "I don't want to artificially pull the predictions to 50/50.
   If the model has a strong lean then we'll just have to fix that later" (owner, 11-29;
   §5.1). The model's claim stays visible as "Model EV" on a leg's detail, not
   on entries (owner, 12-25) nor in the Board's grid and phone cards, whose model column is the
   projected stat (owner, 11-27). The dashboard wears no "+EV" mark: the Board sorts legs by the fitted number instead (owner, 11-27;
   §5.3). Today's 5 %-edge rule keeps running as a tracked paper play (`model_edge`).
4. Main's money test: a league's recommended even picks over the trailing 90 days, at least 300
   legs and a return at or above zero; it drops off `main` again below −3 %.
5. The owner reads real payouts in the app. No scripted quotes on the owner's account.
6. The engine is patched first, and model work keeps going: it resumes as soon as the engine can
   measure it, aimed at where the model can add information (§7).
7. A better model proves itself on live picks before the fit shifts weight to it: full credit
   takes about two weeks of results (owner, 11-27; the registered change of §5.1).
8. The books' price is a fitted mean, one fit behind both the board's consensus line and the EV
   fit's book input (owner, 11-27). It is a weighted mean of the books' quotes, the weights
   refit on three months of play and free to differ by market; no level or slope is laid on a
   book's price (owner, 11-28). Built for the EV fit's book input; the consensus line is not
   (§7, M1).
9. The books' price reads a prop's newest poll while that poll is at most 8 hours old at the
   run. The owner asked for no bound: "Get rid of the 90 minute cutoff as well. Just use the
   freshest book quotes available" (owner, 11-29). The 90-minute cutoff is gone. The 8-hour
   bound is the build's choice, not the owner's word, and waits on the owner's call: read at
   any age the picks returned 4.6 points less [+1.9, +7.2] (§5.1).
10. Every side the app posts carries an EV: "why are there rows with blank EV in the board?
    that shouldn't be the case. even if the book odds are stale I still want an honest EV
    there" (owner, 11-29). An offer with one side posted is priced from that side's payout
    less the overround the app books on its two-sided offers (§5.1).

`stat_meta.json` stays the owner's to commit.

## 5. Design

### 5.1 EV: one fit on the picks we bet

For each posted offer, the chance behind "EV" is fitted on settled posted picks, as the chance
that the Over hits:

    logit(P) = a * logit(app's fair price)
               + w_book  * (logit(book price)  - logit(app's fair price))
               + w_model * (logit(model's P)   - logit(app's fair price))    a model served
               + w_fb    * (logit(model's P)   - logit(app's fair price))    a withheld cell

The simulation pillar adds a term of its own, and the fit also runs per market level
([three-pillars.md](three-pillars.md) §4).

- **App's fair price**: the posted pair of payouts with the cut removed; one half on an even pick.
  A lone side (the app posts no other) has the app's own overround taken off its implied
  chance: the mean the app books on the two-sided offers of its league read with it,
  Underdog's on its modified payouts. A fit reads its window's and a scoring run its own
  board's, so the number is measured every time and none is typed. Where a board holds no
  two-sided offer of the app in the league, the app's mean over the last nightly fit's window
  stands in (`overround` in `live_fit.parquet`; 17.3 % on Underdog, 12.6 % on Sleeper on
  2026-12-31).
- **Book price**: the sportsbooks' weighted consensus at the app's exact line
  (`book_consensus`; §7, M1): the weighted mean of the books' prices there in the prop's
  newest poll, as the scoring run saw it, read off the archive's `ladder` table (which holds
  every same-line quote the `odds` table holds). A book missing from that poll no longer
  posts the prop, so its earlier quote is left out, and a poll more than 8 hours old at the
  run is no quote (`book_stamp.BOOK_MAX_AGE`). A book's weight depends on whether it posted
  both sides or one, and on the market. Present only in class A; a translated price joins
  class B when the model lane earns it weight (§7, M2).
- **Model's P**: the served `Win Prob`. A withheld cell serves the book consensus under that
  name, so its rows carry their own weight `w_fb` and `w_model` reads served models only.
- One fit per league, app and class, refit nightly over up to 365 completed days of settled
  posted offers. The last two Monday–Sunday weeks with settled offers in that league get double
  weight. Normalize within the fit so the prior still counts actual observations. Game release
  checks retain their separate 14-day and three-month windows. Each pick kind
  (Underdog even, Underdog modified payout, Sleeper) keeps its own slope `a`; an app's kinds
  share the three weights, so Underdog's two kinds are fitted together and Sleeper alone. A
  prior worth 4,000 legs pulls every weight toward the no-evidence point (every w = 0), which
  is the app's fair price; a kind's slope is held to its mean over the app's strata, and no
  weight goes below zero (both below). Each coefficient's prior is scaled by the
  legs that carry its term: scaled by every leg, a term few legs carry (`w_fb` in a league with
  few withheld cells) is held too loosely and overfits them. Below 400 settled legs, counted
  over the app's kinds, a fit is not used and the leg takes that no-evidence value: zero edge,
  on purpose. An app's lone sides are a kind of their own, fitted apart from its two-sided
  offers with a slope and weights of their own, so no two-sided price reads them, and its
  lone sides priced under even (`live_fit.long_lone`) a third kind, apart from both.
- Every row names a side its app sells (`offer_records.finalize_records`): the model's where
  the app posts both, the posted one where it posts one. A third of history's rows hold one
  side, nearly all alternate rungs, and on four in five of them the model's side is the one
  not sold; until 2027-01 such a row named it, with no payout and no price. Named at the sold
  side and fitted as that third kind, those sides read 3.1 points above their hit rate
  [+2.8, +3.4] on walk-forward fits over 69 game dates (the app's own price reads 5.6 above),
  none reaches an EV of 1, and the two-sided offers price as before (Brier −0.01
  [−0.04, +0.02] ×10⁻⁴). Fitted with the app's other lone sides they priced those worse
  (Brier +3.20 [+0.63, +5.73] ×10⁻⁴), and priced by fits that had never seen them they read
  5.6 high and the picks' return fell from −5.0 % to −10.2 %: so `realized.on_sold_sides`
  turned the stored rows whose other payout history kept (from 2026-10-05), for the fit to
  train on, and dropped the rest, at the first `reflect` under the code (the copy before it:
  `history.pre_sold_sides.parquet`).
- Where the app sells both sides the row names the side the fit values higher: the model's,
  or the other where its chance times its payout is the greater, on the price the board
  serves (`ev_stamp._name_higher_ev`, in `price_curves` once the curve has priced the offer;
  the numbers are two bullets down). An offer nothing moved off the app's price is worth the
  same on both sides and stays on the model's. History keeps the model's side of the offer
  (`realized.on_model_sides`, at `record_history`), priced at that side, with the side the
  board named in `Board Bet`: Gate 2, Receipts, the live gap, the realized replay and the
  `model_edge` play read the model's own bets as they did, and `plays.posted_sides` puts the
  pick and the fit's price on the board's side for `ev_pick`, `ev_rank` and `ev_edge`.
  Stored at the board's side instead, 31 % of the two-sided legs the 5 %-edge rule takes
  (3,955 of 12,722 held-out) would have left every recommended cohort. Before the fit was
  corrected the rule was a count of
  three, the model's side unless the books and the simulation both priced the offer and both
  read that side under a half (owner, 2027-01-01: "One pillar shouldn't set the side
  indiscriminately"), and these are the rules read on that earlier fit. On 258,398 held-out
  two-sided offers over 69 game dates, prices as served and only the named side changed, the
  count of three turned 2,837 rows (1.1 %): they returned +3.5 points more a unit
  [−4.5, +12.0] and the picks +0.36 [−0.18, +0.94]. Every wider rule read returned less on
  the picks: the fit's likelier side (14 % of rows, −1.74 [−3.82, +0.11]),
  its higher-EV side (22 %, −1.32 [−3.41, +0.80]), the pillars' pool by their earned shares
  (7 %, −0.69 [−1.62, +0.25]), and every other source against the model, the app's price
  among them (3.4 %, +0.17 [−0.87, +1.21], −4.1 on the rows turned). A vote weighed by the
  fit's weights is no vote: one pillar holds over half the earned weight on 99.6 % of
  two-sided offers, so it sets the side alone. An equal pool of the three chances, where all
  three priced the offer, turns 3.2 % and is the one rule whose turned rows returned more
  with an interval clear of zero (+6.8 [+0.2, +13.1]; NBA +9.1 [+2.0, +15.8], NFL −4.5
  [−19.2, +8.0]), but the picks did not (−0.22 [−1.07, +0.60]), and it is one of twelve rules
  read. Its turns beyond the count of three are the simulation alone against the other two,
  and the simulation alone against the model, at any strength, returned +1.5 [−2.5, +5.6]
  over its 45 NBA, 25 NFL and 10 NHL dates: read again as its dates accrue. The pillars'
  three projections pooled against the line turn 8.5 % (+1.0 [−3.5, +5.7]; picks +0.33
  [−1.03, +1.78]). What the record does show is a side not to take: the books' against the
  model's returned less (−3.9 [−8.0, −0.2] on 11,474 rows; −6.7 [−12.2, −1.8] where no
  simulation priced the offer).
- The test of a side rule is the picks it surfaces: how high their EV, and how honest (owner,
  2027-01-01). The fit's EV is honest on the model's side and not on the other. Both sides of
  the same 258,398 offers, claimed against paid: the model's side says 0.895 and pays 0.903,
  0.965 and 0.963, and its 318 sides at an EV of 1 or more say 1.020 and paid 0.985
  [0.874, 1.097]; the other side says 0.887 and pays 0.877 [0.869, 0.884], 0.963 and 0.898,
  and its 78 at 1 or more say 1.051 and paid 0.684 [0.419, 0.918]. So a rule that lets the
  higher EV name the side surfaces more plays and worse ones (396 saying 1.026, paid 0.926),
  and the top ten of each slate claim more and pay less (0.954 against 0.941, where the
  model's side claims 0.949 and pays 0.945). The count of three and the equal pool leave the
  top ten where they are (paid −0.000 [−0.007, +0.007] and +0.004 [−0.008, +0.017] against
  the model's side). No side rule read surfaces more honest EV on that fit.
- The fit read the side the model is against too high for two reasons, and both are fixed
  in the fit (2027-01-01; `live_fit._slope_priors`, `live_fit._nonneg_fit`). First, the
  4,000-leg prior centred on zero kept about three quarters of a slope at the end of history
  and less before, so favourites read low and long shots high: the model's side hit 0.73
  points above its fitted chance [+0.45, +0.99], 1.26 at an app price of 0.65 or more, and the
  other side's long shots paid 0.034 under what the fit said [−0.046, −0.022]. A slope is how
  an app prices, whatever the league or the books' coverage, so each fit now reads one pick
  kind's slope at one market level over all its strata: a loose first fit per stratum, then
  the DerSimonian-Laird mean and between-strata spread of those slopes as the prior every one
  fits under (at the last date Underdog's modified payouts 0.13 ± 0.05 over 11 strata,
  Sleeper 0.19 over 9 with no spread beyond error, Sleeper's long lone sides 0.41 ± 0.05). A
  stratum counts in that mean by the larger of its slope's two errors, the fit's own and the
  date-clustered one, which a stratum of one game date cannot show. The mean is an estimate
  too: its error is carried into each stratum's covariances, so `Fit Prob Low` stays under a
  slope the strata agree on (the bound sits 0.79 points under the price on average, 0.74
  without it; prices the same, Brier +0.01 [−0.02, +0.04] ×10⁻⁴). Widening the prior itself
  by that error priced a hair worse (+0.05 [+0.01, +0.08]). A
  kind fitted in one stratum keeps the set prior, and so does a game line's slope: read over
  the 12 game dates a game stratum holds, it priced game lines worse (Brier +7.3
  [+1.4, +15.3] ×10⁻⁴ on 37,516, five times the legs valued at 1 or more). Second, a weight fitted below zero bets
  against its pillar: NBA Sleeper class A held the books at −0.08 and a withheld cell's
  consensus at −0.43, and 37 of the 78 other-side offers valued at 1 or more came from it and
  paid 0.66. A pillar now moves a price toward its own read or not at all: the most negative
  weight is dropped and the stratum fits again. The model's weight is held with its
  registered changes added, the weight a leg is priced with, and they drop together. Walk-forward over 69 game dates on history at
  its sold sides (388,693 offers): Brier −2.69 [−3.27, −2.06] ×10⁻⁴ (two-sided −0.62
  [−0.98, −0.25], lone −6.82 [−8.27, −5.41]; NBA −2.13, NHL −2.97, NFL −4.67, each clear of
  zero), mean error +0.27 to −0.10 points, the board's picks −0.16 points [−2.07, +1.70]. The
  model's side now hits +0.24 [−0.02, +0.49] over its fitted chance, +0.29 on favourites, and
  the other side's long shots pay −0.009 [−0.020, +0.005] against it. The slope alone gives
  Brier −2.53, the floor on the weights alone −0.14 [−0.24, −0.03]; on game lines the floor
  is neutral (−0.07 [−1.23, +1.03]). On the board of 2026-12-31 a price moves 0.005 on
  average on Underdog (0.031 at most) and 0.011 on Sleeper (0.066), legs valued at 1 or more
  go from 19 to 18, and 97 of the 114 picks stay. Tried and lost on the
  two-sided base (292,766 offers): a weaker prior on every term (1,000, 250 or 1 leg: the
  sides read true on average, yet Brier +0.05, +0.63 and +2.42 and three to seven times the
  legs valued at 1 or more, paying 0.94 to 0.95); every term's prior estimated as the slope's
  is (+0.65 [+0.03, +1.35] centred on zero, +0.69 on the mean); a 45-day window (+0.12
  [+0.04, +0.21]); a term damping each pillar's large disagreements (+0.21 [+0.01, +0.41]).
  Two misses stay. Near even the Over hits 0.9 points under its fitted chance and the Under
  1.0 over: that is the level the fit does not have. And the other side at an EV of 0.95 to
  1, 419 offers with the simulation far against the model on most, says 0.963 and paid 0.858
  [0.750, 0.995].
- On that fit the higher-EV side is honest. It is the side the model is against on 12.6 % of
  two-sided offers (22 % before), and on those the new side returned +0.9 points more a unit
  [−1.7, +3.6] (−1.2 before). Named by the higher EV, 314 sides are valued at 1 or more and
  paid 0.981 [0.879, 1.087] against a claim of 1.022 (396 paying 0.926 before), and the top
  ten of each slate claim 0.952 and paid 0.953, +0.2 points [−1.1, +1.6] on the model's side.
  The model's side alone gives 285 paying 0.990, the count of three 289 paying 0.977, the
  equal pool 303 paying 0.974: no rule's picks are proven better than another's, and none
  now claims more than it pays. So the row names the higher EV (owner, 2027-01-01: "I only
  care about surfacing the most honestly high EV picks"), read off the curve's price, which
  is the one served. That walk priced each offer alone; with the log-odds step the live
  curve gave each offer added (99,092 offers over the 26 dates since curves went live), the
  rule turns 16.5 %, the turned sides say 0.907 and paid 0.900 [0.881, 0.920] (+2.1 points
  [−1.7, +5.8] on the model's side), the 369 valued at 1 or more say 1.023 and paid 1.007
  [0.894, 1.112], and the top ten of each slate say 0.980 and paid 0.953 [0.891, 1.016]
  (0.977 and 0.956 on the model's side). On the board of 2026-12-31 it names the side the
  model is against on 656 of Underdog's 4,243 two-sided rows and 552 of Sleeper's 2,258;
  legs valued at 1 or more go from 17 to 20 on Underdog and stay at 1 on Sleeper, and 10 of
  the 114 picks are such sides. No row's price moves, the entry search builds 1,479 entries
  where it built 1,477 (706 valued at 1 or more against 679), and history stores the same
  rows under either rule, the board's side read back from them exactly.
- One model weight per league, app and class, not one a market. Read on the same held-out
  offers (owner, 2027-01-01: each market's weight "should be fit for the model's
  performance"), 19 ways of letting a market or a player or line property move the weight
  priced no better than the shared weight (Brier 0.21722; 3,960 picks at −5.03 %): a weight
  of its own a market under the same prior, Brier −0.01 [−0.11, +0.09] ×10⁻⁴ and the picks
  −0.76 points [−2.46, +0.85]; every term a market, picks −2.31 [−4.53, −0.30]; separate fits,
  Brier +1.66 [+1.06, +2.24]; a market term shared across apps with its pooling estimated at
  each fit, Brier +0.06 [−0.01, +0.16], picks −0.18 [−0.84, +0.51]. That estimate puts the
  spread of the weight between markets at nil in the NBA and NHL (median 0) and 0.05 in the
  NFL. A market's own model does differ in-sample (12 of 39 markets sit two standard errors
  off the shared weight where chance gives 2; NBA Blocks+Steals 0.42 ± 0.16, NHL every market
  above), and the market term helped those (Blocks+Steals −2.5, NHL Power Play Points −3.9
  ×10⁻⁴) while costing each large market 0.1 to 0.6. Open: it gains by month in the NHL and
  NFL, so read it again as dates accrue. A weak model already counts for less twice before
  this weight: its cell's ship gate (a withheld cell serves the books, under `w_fb`), and its
  cell's own blend with the books (`Model Weight`), which leaves its served chance nearer
  theirs.
- The fit has no level of its own (owner, 11-29: no bias term). A side's fitted chance moves
  off the app's fair price only as far as the books and the model move it, so a lean on the
  board is a lean in its sources (the read is below).
- A registered model change earns its own weight. `data/config/model_changes.json` lists
  `{league, date, note}`, `date` the first game date the changed models scored. From that date
  the league's served legs carry a second model-weight column; the table's `w_model` is the sum
  of the two, with the change's part in `w_model_change`. Its prior is worth an eighth of the
  fit's served legs over their last 28 days (`live_fit.CHANGE_PRIOR_SHARE`), 3.5 days of legs: a
  true step in the model's weight shows two thirds of itself a week in, four fifths at two
  weeks and nine tenths at four. With nothing registered the fit is the slow one above, which
  shows none of a step at two weeks. A line goes in when a send changes what a served model
  knows (a new input, target, anchor or `book_pull` value), never for the routine weekly
  retrain: a change that is not real costs noise while it is earned (below).
- The side a leg takes stays the model's. The fit values that side; it does not choose it.
- `EV` is the fitted win chance times the posted payout, and it ranks legs. The fit's one-sided
  95 % lower bound rides beside it (`Fit Prob Low`). No stake reads the bound yet: the paper
  play `ev_edge` takes a leg when the bound times the payout reaches 1 (§5.2), the record a
  stake on the bound would rest on. `Win Prob` and `Model EV` keep their meaning.

A scoring run stamps on each record (`blend/ev_stamp.stamp_records`):
`Book Prob`, `Book Mean`, `Book Count`, `Book Class` and `Book Observed At`, the books' price
as that run read the archive (`book_stamp.stamp`; `Book Mean` is the plain mean of the same
quotes, kept to read the weighted consensus against), then `Fit Prob`, `Fit Prob Low` and `EV`
(`live_fit.score` against the nightly table), that chance kept again as `Offer Fit Prob`.
Once both apps are scored, `ev_stamp.price_curves` reads each player offer's `Fit Prob` off
its player-market's one curve ([three-pillars.md](three-pillars.md) §4.1): `Fit Prob Low`
keeps its log-odds gap below it, `EV` its payout, and `Offer Fit Prob` stays the offer's own
chance, the control the curve is judged against (§7). Then `Pick`, the slate's picks by that
`EV` (`live_fit.picks`, §5.3). They ride to the board snapshot and to history.
`reflect` refits the table every night (`data/runtime/live_fit.parquet`) from the predictions
on record. It leaves missing book and simulation prices missing. The old archive and simulation
backfills remain part of the historical evidence and cannot be distinguished from all live
forecasts. A model change earns weight only on predictions published after it takes effect.
The research comparison runs with
`python -m sportstradamus.scripts.dashboard_pillars HISTORY --start YYYY-MM-DD --end YYYY-MM-DD`.
It uses saved posted rungs, groups by original scoring run, freezes each fit at the earlier of
the scoring day and game date and never writes fitted weights. Its monotone curves are a
threshold-only diagnostic. Promotion still requires a complete path replay and §7 gates.

On 57,244 graded offers from November 30 through December 15, 2026, recorded Brier was
0.215058. The recency blend with weighted thresholds scored 0.215065 (difference −0.000145 to
+0.000146 at 95%). The raw blend scored 0.215095. Simulation inputs improved the residual
trees from 0.215195 to 0.215153. A three-book anchor with app fallback scored 0.215624.
On matched three-book coverage, consensus beat Underdog (0.241077 vs 0.241743) and trailed
Sleeper (0.238984 vs 0.238833). Over the 17,292 matched offers combined, consensus
scored 0.239935 against the app's 0.240156. The 95% interval for the paired difference
was −0.000477 to +0.000023 resampling game dates. Keep the served inputs.

The weighted threshold experiment's
top five positive player edges per day produced 46 picks and 43 grades. At individual leg
prices, expected return was +2.02% and realized return was +9.18% (whole-date 95% interval
−19.58% to +35.97%). This check uses each saved line's final score and omits entry rules.

A row from before the weighted consensus holds the
plain mean in `Book Prob` and no `Book Mean`: the weights in force today were fitted on that
row's own outcome, so re-pricing it would let the fit see ahead.
A table the nightly job wrote before the fit lost its level still carries one; `live_fit.score`
reads past it (`_RETIRED_LEVEL`), and that reader is deleted once the job has refit.

The prior, the lower bound and the side rule come from the research brief
([archive/researcher_ev_fit.md](../archive/researcher_ev_fit.md)), walk-forward over the last 33
game dates. Without the prior the fit loses to the app's own price out of sample, and in a
simulated world that holds no edge it still values about a thousand legs at 1 or more. With the
prior it beats the app's price in log loss and is no worse in any league and kind, yet the legs
it values at 1 or more paid 0.79 to 0.90 on fewer than a hundred legs; the lower bound clears
none of them. Where the fit's better side differs from the model's, taking it returned 2.7
points less a leg. So a leg the bound clears stays rare until the evidence grows, and the board
is carried by rank. The brief's six acceptance tests and five kill lines (its §3) are this
fit's own.

The structure was revised on 38 walk-forward dates (2026-10-19 to 11-25, 138,608 legs; brief
[archive/researcher_ev_fit_revision.md](../archive/researcher_ev_fit_revision.md), reads in the
lane's `research/ev_fit/`). Against one fit per pick kind, sharing the weights inside an app
lowers log loss per 10,000 by 0.29 [0.00, 0.59] (Underdog 0.47 [0.00, 0.95]; Sleeper's fit is
the same one) and its picks returned −1.8 % where the per-kind fit's returned −3.3 %. Sharing
across both apps is worse on Sleeper, most on legs paying 1.9 or more (+8.3 [+0.4, +17.7]):
Sleeper's weights sit near zero and Underdog's do not, and a Sleeper deviation shrunk toward
the shared weights fails the same way at every strength tried (+6.7 to +8.5). An always-on
fast correction of the model's weight (a 14-day league term) answers a step within two weeks
and pays for it every day: Sleeper's log loss rises by 1.0 to 1.5 with intervals clear of
zero, and the picks lose up to 2.6 points. No weight drifted in the record (2 of 48 drift tests
past the 5 % point), so the speed is spent only where a change is registered. On real legs with
a planted step, a registered change showed 0.71 of it at two weeks (NBA 0.68 to 0.85 by class,
NHL 0.74 to 0.91, NFL 0.44 to 0.71) where the plain fit showed none. Registering a change that
did not happen cost 1.1 per 10,000 [−0.8, +3.3] and 3.3 points of picks return, inside wide
intervals, over the dates after it. The revision's tests (RT1 to RT5) and kill lines (RK1 to
RK4) are the brief's §5. Not built from it: the nightly drift monitor and the lower bound on
the date-clustered covariance. Its fitted consensus (the brief's §3) gave way to the weighted
mean of §7, M1.

The fit carried a level per pick kind until 2026-11-29, and the level is why a board came out
one side's. Overs hit .485 of settled offers, so every fitted level sat under zero (28 rows,
−0.001 to −0.056 in logit; the NBA's about −0.04). Where the weights on the books and the
model are small that constant outweighed all an offer's own terms said (the model's term
moves an NBA or NFL offer by 0.002 to 0.011, its spread over a board), so every Under
outranked every Over. On prod's board of 2026-11-29 14:20Z, among the NBA's even picks a
book priced at the line, the model's side was the Under on 53 %, the books' price leaned
Under on 48 % and the fit's better side was the Under on 97 %; 77 of the 78 picks on the
board of 02:20Z were Unders, and 86 % of the walked picks. Read walk-forward without the
level (33 game dates, 2026-10-23 to 11-24, 122,627 offers; the lane's `research/lean/`), log
loss per 10,000 moves −0.4 [−2.7, +1.6] (NHL −2.2 [−4.3, −0.2]) and the picks are 72 %
Unders: NBA 55 %, NFL 80 %, NHL 90 %, where the model's side is the Under on 59 %, 70 % and
79 % of offers. They returned −3.5 % a leg where the picks with the level returned −2.7 %:
−0.8 points [−4.2, +2.6], a cost the record does not tell from zero. The slope stays.
Without it as well, log loss rises by 3.4 [+0.3, +6.4], by 5.0 [+1.7, +8.4] on Underdog's
modified payouts, whose picks lose 4.8 points [−8.6, −1.3]: the fair price takes the app's
cut off both sides in proportion, which misstates a favourite against a longshot. A hold
model that splits the cut by price would put that in the price itself; it is not read yet.

A lone side had no EV until 2026-11-29: the fit read no fair price in one payout, and 685 of
the 4,902 rows on prod's 19:20Z board listed blank, Sleeper's 652 of them, every one an Over
with no Under posted. The cut the record supports is the overround the app books on its
two-sided offers. Over the 51 game dates to 11-28 the lone sides the model took (20,838 settled) hit
.85 to .89 of their implied chance in every payout band on Sleeper, a return of −11 % to
−15 %, where Sleeper's two-sided offers carry an overround of 12.6 % and Underdog's modified
payouts 16.1 %. Walked over the fit's 33 dates (16,652 lone sides scored; the lane's
`research/onesided/`):

- **The overround is the price.** A lone side priced at its payout less that overround,
  nothing fitted, says it returns 0.888 and returned 0.880 [0.869, 0.892]. With no overround
  taken off, the fit says 0.95 to 1.00 on legs that returned 0.87 to 0.88, and its log loss
  per 10,000 is 246 worse [+192, +304].
- **The overround is measured, not stored.** Sleeper's holds at 12.5 to 12.8 % every week of
  the window. Underdog's on its modified payouts moved from 15.5 % to 17.4 %, and runs 17.0 %
  in the NBA against 15.7 % in the NFL and the NHL. Read off the offers at hand in place of
  the two stored numbers, the lone sides' log loss is the same (−0.1 [−0.9, +0.6]) and so is
  the picks' return (−0.0 points [−0.1, +0.0]); no fit or date of the walk lacked a two-sided
  offer to read. The mean takes no minimum count, as a thin board is rare and strays little:
  over prod's 485 runs from 10-22 to 11-29, 97 % of Sleeper's priced lone sides and 99.6 % of
  Underdog's stood beside 50 or more two-sided offers, a thinner board's mean sat within one
  point of that day's fuller boards, and 8 lone sides in 254,046 had none to read.
  Estimated per app, league and market instead (game-date means, each market shrunk to its
  league's and a league to its app's), walked over 130,295 settled lone sides on 69 dates to
  2026-12-30, the cut priced them worse: fitted log loss +0.51 [+0.10, +0.92] ×10⁻⁴, Brier
  +0.16 [+0.01, +0.31] ×10⁻⁴; the unfitted price on Underdog +5.8 (NBA), +7.5 (NHL) and +12.1
  (NFL), each clear of zero. Calling a side long where its price less that cut is under even,
  in place of its posted price, gave +0.38 [−0.01, +0.77] and +0.12 [−0.03, +0.27]. The lone
  sides run 4 points high at any cut, which is the slope's to price, not the cut's.
- **Fitted apart, the weights are nil so far.** On the lone sides the NBA's Sleeper model
  weight is −0.01 to 0.04 (standard errors .02 to .04) and the fitted price says 0.885 where
  they returned 0.879 [0.868, 0.890]: log loss −0.6 [−3.4, +2.3] against the price alone. It
  reads true on the NBA's Sleeper sides (0.885 against 0.879 [0.865, 0.893]) and low on the
  NHL's (0.891 against 0.939 [0.910, 0.968]); the NBA's 296 on Underdog returned 0.817
  [0.749, 0.894] against 0.861, each Underdog stratum under the fit's floor of 400 legs.
- **Inside the app's fit they help nothing.** As one more kind of the app's fit, or mixed
  into its kinds, the lone sides' log loss is no better (+0.7 [−2.4, +3.8] either way) and a
  two-sided price moves by up to .05 for no gain (−0.0 [−0.2, +0.2]). Apart, no two-sided
  price moves: 1e-16 at most over 122,627 offers.
- **The picks.** Lone sides compete for their app's places, Underdog's among the modified
  payouts. The picks then hold 58 of them in 1,956 and returned −0.5 % against −1.1 %
  (+0.6 points [−0.1, +1.4]); the 58 returned +3.9 % [−12.0, +20.1] and the picks they
  displaced −16.4 %. Places of their own were read and dropped: 892 more picks at −7.4 %
  [−11.4, −3.2], 2.0 points off the picks' return [−3.7, −0.1].
- **Entries: no harm on money, so lone sides stay in the pools.** A lone side enters a game's
  pool like any priced leg (§5.3). The lane's entry replay ran twice over the same 40 dates,
  lone sides priced and unpriced (18,862 entries an arm; `research/onesided/`). Priced, they
  take 346 of Sleeper's 6,673 pool places in the NBA and 257 of its 2,018 in the NFL, one of
  Underdog's, and 844 entries (4.5 %) hold one. In the games whose pool holds a lone side the
  entries paid 0.980 a unit against 0.953 unpriced: +0.027 [−0.086, +0.161], Sleeper's NBA
  +0.075 [−0.044, +0.208] and its NFL −0.150 [−0.391, +0.169]. That is inside the search's
  own noise, since an entry's price is a Monte Carlo: in the games whose pool holds none,
  where both arms searched the same legs, the arms still differ by −0.011 [−0.024, +0.002]
  and by up to 0.11 in one app and league. The lone legs in entries hit at their fitted
  chance (NBA .507 against .504 on 146 legs, NFL .712 against .731 on 104). The NBA's entries
  claim 1.18 to 1.22 and paid 0.89 to 1.04 with a lone side or without: that gap is the
  per-team correlation tables' (§5.3), not the lone price's.

The stamp dropped a quote more than 90 minutes old until 2026-11-29, which left whole boards
with no book price: every offer of that day's 02:20Z board was class C, and every NFL offer of
the 14:20Z board, whose newest NFL quotes were a day old. It now reads each prop's newest poll
while that poll is at most 8 hours old at the run; an older poll is no quote, so its offers
are priced as they were, in class C by the model's weight. Over the dev archive's 536 runs a
book then prices the line of 45 % of the NBA's offers where the 90-minute rule gave 31 %, of
28 % against 23 % in the NFL and of 64 % against 47 % in the NHL; the polls behind the gained
prices are 2.3 to 5.3 hours old (quartiles), 7.3 at most (the lane's
`research/lean/stamp_check_bound.py`, where the built stamp also equals an independent
reading on all 171,171 settled offers). The read is production's fit and pick rule walked
over the same 33 dates on those offers, the book price their plain mean so that no book
weight has seen an outcome (`replay_bound.py` there).

- **To 8 hours the quote earns its weight.** Class A fitted on polls up to 8 hours old carries
  0.30 (.15) in the NBA, 0.24 (.16) in the NFL and 0.52 (.13) in the NHL on Underdog, against
  0.32 (.18), 0.32 (.18) and 0.56 (.15) on polls up to 90 minutes old. The 549 picks on polls
  of 90 minutes to 8 hours returned +1.1 %, where the 90-minute rule's 241 picks on the same
  offers returned −12.1 % [−22.4, −3.1].
- **Past 8 hours it loses money.** Read at any age, the owner's ask, log loss per 10,000 moves
  −0.6 [−1.9, +0.6] against the 90-minute rule and the picks lose 2.1 points [−5.2, +0.7],
  Sleeper's 5.6 [−10.1, −0.7]: the 252 picks on a poll past 8 hours returned −22.5 %
  [−30.9, −11.0]. A same-line quote's weight by its age, one fit a league over every date on
  Underdog (`fit_pool.py`), reads 0.40 (.31), 0.67 (.56) and 0.75 (.27) at 30 minutes or less
  in the NBA, NFL and NHL, and 0.02 (.22), 0.06 (.59) and −0.72 (.93) past 8 hours. The
  reading: where a stale quote disagrees with the app's price the app has usually moved
  since, and the picks are the offers that disagree most. A fit class of their own for such
  offers did no better: its 118 picks on them returned −29.7 % [−48.2, −18.5], and leaving
  the quote out beat it by 1.5 points [+0.2, +2.9] (`replay_dated_paired.py`).
- **With the bound**, log loss moves −0.4 [−1.6, +0.7] against the 90-minute rule and the
  picks return −1.1 % a leg against −3.5 %: +2.4 points [−0.9, +5.5] (NBA +3.0, NFL +6.2, NHL
  +1.9), and +4.6 [+1.9, +7.2] against any age. The 8 was read off this same record: bounds of
  4, 6 and 12 hours gain 1.0, 1.1 and 0.5 points on the 90-minute rule and 3.2, 3.2 and 2.7 on
  any age (each of those three clear of zero), so about one point is the fairer size.

The fit does not double count the model blend. The served number already passes two trust
stages, the blend of model and book and the `book_pull` knob; the fit sits after both and is
estimated on their output, so it measures only what is left to correct. The end state is one
owner of "how much app, book and model": this fit. The blend keeps its other job, the shape of
the distribution. `book_pull` retires in M1.

### 5.2 Plays and the money table

A **play** is a named rule that picks sides from a day's board (`plays.PLAYS`). Registered:
`model_edge` (the 5 %-edge rule the board ran before EV led it, `realized.recommended`, so
Receipts, the live gap and the replay keep their cohort), two controls that need no model,
`under` (every Under on an even pick) and `all` (every posted side), and the fit's three:
`ev_edge` (the lower bound of §5.1 clears the payout, in the same payout band), `ev_rank` (per
date, league and kind, as many legs as `model_edge` took, the highest by EV) and `ev_pick` (the
board's picks of §5.3, as the scoring run flagged them). A new play registers last, so the
plays before it keep their bounds.

`plays.play_record` scores each play per league and pick kind:

- legs, hit rate, break-even and return a leg, with intervals that resample whole game dates,
  and an anytime-valid bound on the hit rate's excess over break-even, since the table is read
  every night;
- the exact return of every one-leg-per-game Power entry of 2, 3 and 4 picks the play's legs
  could have built that day, at the real payout table and each pick's own multiplier. Nothing is
  sampled: per game take the count of legs and the summed multipliers of the legs that hit, and
  combine games with elementary symmetric polynomials. A league's figure weights each date by
  its legs, so entries are staked as the legs are.

`plays.entry_record` scores the engine's own graded entries the same way. An entry with a pushed
or ungraded leg is left out until phase 2 fills `Profit` (about one in ten today).

The table is built in two places. Nightly, `reflect` writes `data/runtime/play_record.parquet`
over the trailing 90 days (`plays.trailing_record`; games before props counted once, 2026-10-09,
stay out): the window main's money test reads (§5.5). On the dev box, `sportstradamus report
play-replay` scores any window of a history, this box's or a frozen copy.

The **information weights** of §1 are the fit's own table, `data/runtime/live_fit.parquet`: one
row per league, kind and class with its coefficients, their standard errors and its legs. They
are the model lane's scoreboard. `play-replay --walk-forward` prices each game date of a stamped
history from fits on earlier dates, flags that date's picks by the walked EV and prints the
fit's checks: its log-loss gain over the app's price, what each band of EV paid, the count of
legs the lower bound clears, and `ev_rank` and `ev_pick` against `model_edge`
(`live_fit.fit_gain`, `live_fit.ev_bands`; §3 holds the known answers).

**Keep rule.** The priced-population rule stays as the floor: a change may not make error at the
posted line worse. Above that floor, a change of any kind (rule, model, feature, data source) is
kept only if, on later dates, its information weight on the rows it targets rises and its play's
return does not fall. Both are read against the control on the same dates, the weight as a
paired difference on the same legs: that sees a change about half the size two separate reads
can (0.31 against 0.56 on NBA's class B today).

### 5.3 The engine reads EV

Selection is by rank on the fitted number, so no league or kind goes empty, and nothing is
filtered on the model's claim: the story menu's edge floor, the entry search's claimed-value
floors, the leg-pool floors and the pick'em filter's thresholds are gone.

- **Legs.** The board lists legs by `EV`, and the slate's picks (below) are the legs it
  recommends. A lone side carries its EV (§5.1) and competes for its app's places, Underdog's
  among the modified payouts; it has no places of its own.
- **Same-game entries** (`prediction.correlation.find_correlation`,
  `prediction.parlay.beam_search_parlays`). A game's pool is its priced legs by `EV`, at most 4 a
  player, 24 a team and 40 a game (owner, 12-25; 2, 12 and 24 before). On 154 saved game and app
  pairs of 12-17 to 12-20 the wider pool raised a game's best entry from 1.06 to 1.09 and lowered
  none. Those entries paid 0.78 against 0.60 a unit (difference −0.12 to +0.50, resampling games),
  so the gain in money is unproven; most of it is Sleeper NHL stacks of one team's unders, whose
  app discount the replay does not hold. No cap reached 1.13 but takes about 6 s a game. The beam
  ranks a leg set by its pairs: a pair's value is
  the Gaussian copula's chance that both legs hit (`joint.pair_joint`, the two-leg case of the
  entry's own price) times the pair's payout modifiers. Per entry size the search exact-prices
  the first twelve admissible leg sets of its beam on the fitted chances and keeps the three
  worth most, whether or not they clear 1. A row carries `EV`, the fitted value of a unit staked
  and the rank key, beside `Model EV`, the claim. A game can lack an entry at sizes 4 to 6 when
  the sets the beam carries are ones the app refuses ([PARLAY_AUDIT.md](../PARLAY_AUDIT.md)
  §2.1). Against the factor the pair chance replaced (`exp(ρV)·p_i·p_j`, a correction laid on
  the independent product), on the boards of 2026-11-26 to 11-29 (64 games, both apps; each
  grid's twelve sets priced once and its kept three a second time; intervals resample games)
  the two grids keep the same best entry in 81 % of game-sizes; the best entry is worth +0.005
  [+0.003, +0.007] more and the kept three +0.008 [+0.005, +0.011], most at six legs (+0.015
  [+0.007, +0.025]), and no size on either app is worth less. The grid's order agrees with the
  priced value at .91 where the old one agreed at .85. A best entry's shown value runs 0.004
  above a second pricing of it (0.009 at six legs): the Monte-Carlo price that won among twelve.
- **Stories** (`prediction/stories/menu.py`, `families.py`, `lead.py`). A story is a family of
  entries (owner, 12-26): one tightly correlated pair of the game's pool, its game lines
  included, and the entries grown around it from legs that pull against neither. Families come
  tightest pair first, at most five a game, and no two start from the same player or line. A
  family loads its likeliest entry to hit (Bankroll Builder) or its best-paid one (Shoot the
  Moon), each worth at least 0.95 a unit at the fitted chances
  (`families.MIN_ENTRY_EV`: a little under even, so a night of thin edges still has some); a
  game with no such entry has no story. How tight a pair is is the mix of the pair table and the
  game simulation ([pair-correlation.md](pair-correlation.md) §5, "The mix"). A story is led by
  the most prominent player of the legs its two presets share, and each game headlines one, the
  Over-led ones filling toward half of a date's games, counted over every league at once.
- **An entry carries no stake**: `Rec Bet`, a story's `kelly_stake` and the
  pick'em stake are 0. An entry's fitted value rests on how often its picks hit together, which
  the app prices with a cut of its own (§5.4), and the engine's graded entries paid under 1
  where they claimed 2.2 (§1). A stake waits for the entries' own money record (§5.2).
- **Pick'em** (`sportstradamus bet pickem`) emits the search's entries, ranked by `EV`.
- **The paper ledger** runs `policy_v5`
  ([sim-bettor-ledger.md](sim-bettor-ledger.md) §10): every pool prices its legs at the
  fitted chance and drops no entry for its value, and the persona `ev_picks` deals the board's
  picks into cross-game entries. Every persona stakes flat but `kelly_growth`, which commits
  only an entry whose fitted value clears 1: the paper test of an entry stake.
- **The dashboard** leads with "EV", with "Model EV" beside it on a leg's detail only; the Games
  page loads its stories' presets; the Board lists a leg's
  projection in its place: `Fit Median`, the median of its player-market's one fit distribution, the pillars' own distributions
  pooled and tilted to the offers' fitted chances ([three-pillars.md](three-pillars.md) §4.1). The Board sorts and filters on the
  fitted number, and the board's picks show their play's record (§5.2). The slip rail prices a slip
  on the fitted chances, stakes it by Kelly on that value (zero at or under 1) and, for an
  all-or-nothing slip, shows the payout at which it breaks even, for the owner to hold against
  the app's. [DESIGN.md](../../DESIGN.md) governs
  the UI work.
- **Queued.** Cross-game entries on the board, through a `current_entries` snapshot built only
  at the sizes with the lowest break-even (2-, 3- and 4-pick Power, 4-pick Flex). Entries
  graded in money (`Profit` on every graded row), so the entry record counts a pushed leg.

**Picks (built).** `live_fit.picks` names a slate's picks and the scoring run stamps them as
`Pick` (§5.1). A slate is one league's game date on one platform. It has a place for each of its
teams, ten at most (`live_fit.PICKS_PER_SLATE`), per pick kind; each player's highest-EV offer
competes for the places, wherever on the slate it sits. The paper play `ev_pick` scores them
every night as each run flagged them (§5.2); the boards of 2026-11-29 14:20Z to 16:20Z were
flagged under a rule that made the two sides take turns, withdrawn the same day (§4, 3).

The rank runs over the slate, not within each game. Walk-forward over the last 33 game dates
(§3), the picks returned −3.5 % a leg on 1,956 legs where `model_edge` returned −8.4 % on 7,115:
+4.9 points [+0.8, +9.3]. By league the picks returned +0.3 % in NHL (804 legs, [−6.2, +6.8]),
−6.9 % in NBA (894, [−13.5, +0.1]) and −2.9 % in NFL (204, [−13.0, +8.9]). NFL is fourteen
game dates, and its fit's gain over the app's price is not clear of zero there (§3), so its
rank separates little; its picks are read again on the nightly record before anything is built
on them. The rule's shape was chosen on the fit before its revision (the lane's
`research/phase2/`, read 2026-11-26): three places a game returned −7.5 % on 4,887 legs, since
a game the fit has no view of still fills its places; a flat ten a slate returned −4.2 %, and
on slates of one or two games −4.9 % against −1.2 % for a place a team.

The picks lean as far as the model and the books do, and no rule evens them. Three ways to a
balanced list were read on 36 game dates (2026-10-23 to 11-27; the lane's `research/unders/`,
read 2026-11-29, on the fit with its level) and none is built. The two sides taking turns at
the places cost 1.1 points [−5.1, +3.1], and its Over half hit .549 and returned −6.4 % where
the Under half returned −1.7 %. Letting the side follow the fit (the Over wherever the fit's
edge is on it) cost 7.2 points [−13.5, −0.8]: an Over the model does not favour loses.
Ranking the model's side on what the fit adds over a price-only fit left 66 % Unders. An
Over earns a place when the model or the books give it information the app's price lacks,
which is the model lane's work (§7).

**Lenses (retired 12-24).** The owner removed the Board's Lens dropdown: its hand-set cuts no
longer matched the contextual EV the Board shows, and the Board now sorts by EV, Win %, Kelly or
start. The read below is the record of what they listed. The Board's four stance lenses filtered on `EV` and on `Market EV`, the
consensus book's return at the same payout (`dashboard/lenses.py`). The app's cut leaves `EV`
under 1.00 on nearly every leg, so a cut at break-even lists nothing. Each cut sits where
walk-forward history separated legs while still listing a workable number: 38 game dates
(2026-10-19 to 11-25), 138,608 priced legs, about 3,600 a date. Every priced leg returned
−10.2 % [−10.9, −9.7] and the picks −3.4 % [−7.1, +0.5] at 60 a date.

| Lens | Rule | Legs a date | Unders | Returned |
|---|---|---|---|---|
| Sharp edges | `EV` at least 0.923 and `Market EV` at least 0.95 | 86 | 81 % | −6.5 % [−9.7, −3.1] |
| Consensus | `EV` at least 0.916 and `Market EV` over 1.00 | 73 | 87 % | −5.8 % [−8.7, −2.2] |
| Contrarian | `EV` at least 0.916, a sportsbook line, and `Market EV` under 0.88 | 22 | 38 % | −7.0 % [−13.4, −1.0] |
| Longshots | the side pays at least 2.0 and `EV` at least 0.86 | 26 | 64 % | −9.7 % [−15.7, −3.2] |

The `EV` cuts were 0.93 and 0.92 while the fit had a level. Sharp edges keeps the share it
listed then, about the fit's top leg in fifteen. Consensus and Contrarian list about its top
leg in nine: their cut sits just over 0.915, what an even Underdog pick returns at the app's
own fair price, so a leg the fit leaves at that price stays out. A lens leans where its
sources do: the model's side is the Under on 67 % of these legs, and the books return 0.95 or
more on few NHL Overs, so the NHL's Sharp edges are 99 % Unders and its Consensus all Unders,
where the NBA's are 56 % and 65 %. On the fit with its level the four lenses were 91 %, 93 %,
83 % and 70 % Unders.

No lens is a profit yet, and none beats the picks. How far the fit lifts a leg over the app's
price selects less than `EV`'s rank (−7.2 % to −10.1 %, read on the fit with its level) and
the consensus book's lean against the app nothing (−9.0 % to −10.0 %); a same-line book
leaning .04 or more the leg's way returned −5.7 % [−10.3, −0.5] on 52 legs a date, which the
fit's book weight already reads. Contrarian needs the sportsbook line because a leg no book
quotes carries the app's own price as `Market EV`. Sleeper's legs trail Underdog's inside
three of the lenses (Sharp edges −6.8 % against −6.3 %, Consensus −8.8 % against −2.1 %,
Longshots −17.9 % against −4.6 %). On Sleeper's long legs (the side pays 1.9 or more) the fit
sits at about the app's price and the loss it states is the loss they took, within noise (read
on the fit with its level: it says they return 0.89 and they returned 0.85). The served model
claims .53 on those legs and they hit .43, so the model's side there is a forced disagreement
with a price keyed to the market; near-even legs are not marked down for it, since each kind
has its own slope. The cuts are read again with each change to the fit (the lane's
`research/ev_fit/lens_study.py` and `lens_final.py`, read 2026-11-29 on the fit without a
level).

**Per-team correlation tables (retired once every league had a pair table).** A league
without a pair table (below) had its games priced from each team's own slot-pair correlations
(`corr_same_team.parquet`, `corr_opposing.parquet`). A team's pair rests
on that team's games alone, about 58 in the NBA and NHL and about ten in the NFL at the read
below, where the median stored correlation was 0.12 in size, the level of the noise, and a
search that ranks by fitted value picks the largest of them. Replayed walk-forward over 34 game
dates (2026-10-23 to 11-25; every date searched on tables built from earlier weeks' games;
about 14,600 graded entries a table; paid per 1 staked at the payout rules the engine assumes,
§5.4; intervals resample dates), entries searched on the per-team tables claimed 1.164 and paid
0.986 [0.916, 1.061]. In the NBA they claimed 1.238 and paid 0.917, under the 0.942 a search
with no correlation paid there. One league-wide table by market pair claimed 0.953 and paid
0.984 [0.898, 1.075]; no correlation at all claimed 0.933 and paid 0.944. Against no
correlation, paired by date, the league-wide table earned +0.040 [−0.001, +0.082] and the
per-team tables +0.042 [−0.048, +0.132]: the money does not separate the tables, and only the
per-team one claims what it does not pay. League-wide slot detail (a slot pair's own estimate,
alone or pulled toward its market pair's mean) paid no more than the market-pair mean: +0.005
to −0.020 [−0.042, +0.001] against it, though on held-out halves of the games the strongest
slot pairs hold up in the NFL and NHL (the lane's `research/entries/`, read 2026-11-27).

`training/correlate.py` therefore writes the league-wide market-pair table into the `same_team`
and `opposing` scopes of `corr_market_summary.parquet`: one Spearman pass over every team's
games, and a market pair's value is the mean of its slot pairs' weighted by their shared games,
the table the replay read. One addition: a pair resting on fewer than 30 shared games is shrunk
toward zero by that share, as the other scopes shrink theirs. It touches the NFL's two-quarterback
pairs early in a season (20 games at the replay's first cutoff, 29 at its third) and no pair at
its last. The entry search does not read it; the Lab's heat map and the combined-market
prices do.

**What is specific to a team (read, none built).** A layer for the team, for the opponent or
for the game's context (moneyline third, total third) on top of the league-wide table was read
on held-out games. Later games realize −0.02 to +0.04 of an opponent layer's adjustment, every
interval on zero; over all pairs the NBA's team layer across the summer is the only one whose
interval clears zero (+0.21 [0.05, 0.39]), and it moves a correlation by 0.005. Of a per-team
table's departure from the league-wide value, 3 % comes true (0.03 [0.02, 0.04] in the NHL,
0.02 to 0.03 in the NBA, 0.06 [−0.10, 0.19] in the NFL). What holds up is which role pairs
with which, pooled over the league (the lane's `research/entries/`, read 2026-11-27).

**The pair model (built for the NFL).** The owner's direction (2026-11-28) is that dependence
must carry what is specific to a player's role on his team, which one league-wide value a
market pair papers over, across every market combination the board posts. A league with a
table in `data/config/pair_correlation.json` has every pair of a game's legs priced from it
(`prediction/pair_correlation.py`): two teammates, two opponents or two markets of one player,
keyed by each leg's position and market.

- **Form.** ρ = 0.95 · tanh(η). η is the constant of the pair's cell (its scope, and each
  leg's position and market), else of its market pair (the same with the positions pooled),
  else zero, each level kept by its own spread ([pair-correlation.md](pair-correlation.md)
  §4). Where a quarterback's leg meets his own receiver's or tight end's, η also moves with the
  catcher's target share over his last eight games: a slope a cell on the share's distance
  from its mean, held by a ridge. Both teams of a game are read at one strength. The first
  form, cells shrunk toward groups of market kinds with the slope a group, tied this one on its
  own acceptance's pairs and gave way to it (pair-correlation.md §5, "The NFL").
- **Fit.** `training/pair_fit.py` pairs every settled prop the training
  matrices hold at a posted line (a sportsbook's or an app's, pushes out) with every other
  such prop of its game and fits each constant by the copula's own likelihood of the pair's
  four outcomes, each leg over or under. The number is therefore the correlation an entry's
  price is computed with, at lines like the ones the apps post, and not a correlation of stat
  residuals mapped to one: posted pairs show more than the product moment of normal scores
  claims (.17, .24 and .32 where it claims .10, .16 and .22). A prop's own chance is the over
  rate of its market's posted props in the same tenth of the stored price. The NFL table rests
  on 68,805 props since 2022: 2,150,005 pairs, 301 market pairs, 1,037 cells, a slope in 115.
  Meditate refits a league's table at the end of its whole-league pass, and the prod sync
  sends it ([OPERATIONS.md](../OPERATIONS.md)).
- **Acceptance**, registered before its read: every settled pair of two players' posted props
  in one game on one app's board, 2026-10-05 to 11-27 (316,379 pair-games on 24 dates), each
  leg at its last-scored two-sided line with the app's fair chance as its own; log loss of the
  pair's four outcomes under the copula, ×10⁻⁴ a pair-game, intervals resampling dates. A
  table fitted on pairs before 2026-08-01 and read through the serving lookup, less no
  correlation: −11.7 [−19.9, −6.1] (teammates −21.4 [−33.8, −13.0], opponents −3.6
  [−8.9, +1.4]). Less what the per-team tables served, on the game dates those tables had not
  seen (from 10-29): −23.3 [−33.4, −14.4] (teammates −27.7, opponents −19.5). The per-team
  tables as served sat behind no correlation there, +9.2 [+4.2, +12.8]: level with it on
  teammates and worse across the two teams. The model's claims come true band by band
  (claims of −.19, +.20, +.40 and +.53 show −.16, +.20, +.36 and +.40), where the per-team
  table says +.03 to +.10 for pairs that show +.20 to +.40. The first form's committed
  table, fitted through 2026-11-15, read −11.2 [−34.5, −3.5] against no correlation on the six
  dates after it.
- **Money**, report-only. Three searches of the same NFL boards (14 graded dates, 69 games,
  about 1,620 graded same-game entries a search; paid per 1 staked at the payout rules the
  engine assumes, §5.4; intervals resample games): on the per-team tables the search claimed
  1.045 and paid 1.076 [0.829, 1.365], on the model (fitted on pairs before 2026) 0.984 and
  0.794 [0.586, 1.052], with no correlation 0.859 and 0.685 [0.528, 0.859]. The model's search
  paid 0.282 [0.012, 0.577] less than the per-team one through the legs each reused, not
  through dependence: the bets paired inside their entries agree .511 and .510 of the time
  (.501 if independent), while the reused legs hit +0.021 above their fitted chance in the
  per-team search and −0.018 below it in the model's. At no leg luck (a game's paid regressed
  on its legs' hit less fitted chance, read at zero) the three pay 0.886 [0.713, 1.084],
  0.897 [0.722, 1.095] and 0.703 [0.600, 0.808]: same-game NFL entries return about 0.89
  under either table, and the model's claim sits nearer it.
- **What it says** (ρ). A quarterback's passing yards with his own receiver's receiving
  yards: .30 at a target share of .10, .37 at the mean share (.175), .44 at .25, .48 at .30;
  with his tight end's: .28 at .08, .35 at .14, .41 at .20. His passing touchdowns with a
  receiver's touchdowns .53. His attempts with his own back's rushing yards −.18, his passing
  yards with them −.12. Two receivers of one team −.05, a back's rushing with a receiver's
  yards −.04, a tight end with a receiver +.01. The two quarterbacks' passing yards .11, the
  two lead backs' rushing yards −.15. One correlation holds wherever the two lines sit, so a
  quarterback's under moves his catchers as his over does, mirrored.
- **The role slope's evidence.** On five seasons of real-line pairs, each season held out in
  turn, the catcher's share gains −4.5 [−7.3, −1.6] over the constants beside his own
  quarterback when he is a receiver and −3.0 [−6.4, +0.2] when he is a tight end; a share
  slope anywhere else loses. The 24 dates of app boards do not resolve it (−0.2
  [−1.0, +0.6]).
- **Other role keys (read; none added).** On 2,031,772 pairs of settled real-line props
  (2022-09 to 2026-11-15, each season held out in turn), a score test asks whether one more
  slope would improve the built model: 15 keys of either side in each of 20 families of pairs,
  570 tests, 1.5 of them expected past |z| = 3 by chance. None passes 3 (largest 2.92). The
  keys are a player's trailing eight-game target, carry, snap, route-participation, air-yards,
  red-zone target, red-zone carry and first-read target shares; the defense he faces (the
  share of targets it allows his position, the pass rate against it, EPA allowed a pass and a
  rush, pressure rate); and the game's total and spread. With the built slope taken out, six
  of the catcher's shares each gain beside his own quarterback (first-read z −4.1, red-zone
  target −3.9, target −3.7, route participation −3.6, snap −3.5, air yards −3.0; fitted alone,
  −3.0 to −4.7 a pair of that family), and once target share is in none of the others adds
  (route participation z −2.0, first-read −1.9). They are one fact, how much of the passing
  game the catcher is, measured six ways (the lane's `research/pairs/nfl_keys_*.py`, read
  2026-11-29).
- **Defense stays in each leg's own chance.** The five defense keys above (about 190 of the
  tests) reach |z| 2.9 at most, and an opponent layer's adjustment does not come true (above).
  A defense moves what each player is expected to do, which his leg's model prices; given the
  two legs' chances, no read shows it moving how they go together. Nothing here supports
  averaging an offense's factor with a defense's, as the per-team tables did.
- **One player's two markets** carry the largest constants (median .42, the two fantasy
  scores at the cap). An entry never holds two legs of one player, so that scope reaches only
  the board's partner multiplier.

**How the entry search weighed the two teams (per-team tables, retired).** `_build_game_corr_map`
served the first-listed team's own pairs at 0.75 of their table value, the other team's at
0.25, and a pair across the teams at 0.75 of the sum of the two teams' estimates of it. The
0.25 was a leftover. With one matrix a team, each team's own pairs carried 0.75 of their own
value plus 0.25 of how opponents' pairs had moved against the other team; the split into two
files (`0827be85`) kept no such rows and left the second team with the 0.25 alone. Its pairs
were served at a third of the first team's, and which team came first was the order of the
day's offers. Lifting the 0.25 to 0.75 on the per-team tables would also have tripled the noise
the second team's pairs carried, so the weights went with the per-team tables once every league
had a pair table, which reads both teams at full strength.

**The other leagues (read; the NHL and NBA built).** Their roles are less defined than the NFL's,
so the reads below ask what a pair table can key on there: each league's settled props at
posted lines under the pair model's own likelihood (log loss ×10⁻⁴ a pair against no
correlation, negative better, intervals resampling dates). The teammate and opponent columns
hold each fifth of the dates out in turn. The entry-search columns score every posted pair of
two players' legs on this season's boards where the search builds its matrix (the NHL and NBA
on 33 dates, the NFL on 14): a table pooled over the league and fitted on earlier pairs, and
the per-team tables as served. The NHL's pooled table there keys on the listed position,
since serving cannot label a power-play unit yet.

| League | Pairs | Teammates | Opponents | Entry search: pooled table | Entry search: per-team tables |
|---|---|---|---|---|---|
| NFL | 2.2 M | −24.7 [−28.0, −21.7] | −3.8 [−4.9, −2.8] | −13.8 [−24.1, −5.5] | +6.2 [+0.3, +11.2] |
| NHL | 14.6 M | −17.9 [−19.8, −16.2] | −3.0 [−3.4, −2.6] | −16.7 [−21.1, −11.9] | +16.2 [+12.5, +19.9] |
| NBA | 7.5 M | −1.1 [−1.4, −0.8] | −0.1 [−0.2, −0.0] | −0.4 [−0.8, −0.0] | +37.1 [+34.0, +39.9] |
| MLB | 81.1 M | −13.8 [−14.9, −12.9] | −8.2 [−8.7, −7.8] | boards return in the spring | |
| WNBA | 1.0 M | +2.2 [−0.5, +4.8] | +0.5 [−0.4, +1.4] | boards return in May | |

- **The per-team tables lose to no correlation in every league in season.** In the NBA their
  outer bands claim ±.37, and the two bets of a pair land on the same side +0.004 to +0.005
  more often than independent bets in every band of the claim: no information, sign or size.
  In the NHL their claims come true at two fifths of their size or less, and across the two
  teams they cost +34.7 [+30.0, +39.6].
- **Pooling follows each league's own spread.** Two levels fit all of them: a market pair's
  constant with roles pooled, then the role cell around it. A constant keeps
  information · τ² / (information · τ² + 1) of itself, τ the spread of that level's real
  constants in its scope; a level with no spread adds nothing. Between teammates the cells
  spread .07 around their market pairs in the NFL, .055 in the NHL, .047 in MLB and nothing
  in the NBA, where one constant a market pair is the whole table. With no league-specific
  number the rule matches the best hand-picked strengths in the NBA and MLB and between NHL
  teammates, and gives up 0.4 [0.2, 0.7] between NFL teammates and 0.6 [0.4, 0.8] between
  NHL opponents (the table's first two columns).
- **Roles.** NHL: forward or defenseman with the power-play unit (a skater's share of his
  team's power-play time over his last eight games: .45 or more the first unit, .15 or more
  the second), goalies apart; the unit gains −2.9 [−3.5, −2.3] between teammates over the
  listed position, depth by ice time −0.8. That table reads teammates' power-play points with
  each other at .42 to .49 and an opposing skater's points with the goalie's fantasy score at
  −.40 to −.42, the goalie stack of §5.4, which the search then prices itself. NBA and WNBA:
  none; the listed position, depth by minutes and place on the team in the leg's own stat
  each cost or tie one constant a market pair. MLB: the lineup slot between teammates, where
  it gains −2.1 [−2.3, −1.9] over one constant a market pair; against the opposing pitcher
  and lineup the slot adds nothing and the market pair is the table.
- **Two players' own record is too thin to serve.** An offset the same two teammates earned
  on earlier dates, on top of the table: across duos its real spread is within noise of zero
  in the NBA (.035 [−.023, .057]), NFL and WNBA, and serving it costs. In the NHL it is real
  and small (.044 [.031, .055]) and adds −0.2 to −0.4 to a table worth −17.9. What is
  specific to two players has to come through a measured link, as the NFL's target share does.
- **The NBA's link is the pass.** From play-by-play (who assisted whose basket; 1,519 stored
  games), a passer's assists prop against a teammate's points, field goals or threes
  (138,919 settled pairs) lands on the same side +0.008 more often than independent props
  when he has fed that teammate under 0.3 assists a game over his last 15, +0.027 at 0.6 to
  1.0 and +0.047 [+0.024, +0.069] at 1.5 or more. As a slope on feeds a game the pair gains
  −1.07 [−2.00, −0.14] over its constant, the correlation running from .02 at no feeds to
  .10 at 1.1 a game. The reversed pass adds nothing beside it, nor does the link under the
  passer's rebounds (−0.14 [−0.77, +0.48]) or points. Elsewhere two NBA players sit near
  independence: two scorers land together 0.02 to 0.03 less often when one is the fourth
  option or lower, the two lead passers 0.03 less, rebounders and opponents no differently,
  which also closes a factor the whole game shares.
- **The NHL's link is the shared goal.** From the league's game feed (each goal's scorer and
  assisters; 1,805 games), two teammates' props in the markets a goal moves (2.7 M settled
  pairs) land on the same side +0.008 more often than independent props when the two shared
  no goal over their last 15 games and +0.082 [+0.071, +0.093] at one in two games or more,
  +0.025 [+0.015, +0.035] above what the role table claims. As a slope on goals shared off
  the power play a game the pair gains −1.9 [−2.5, −1.3] over that table, the correlation
  running from .08 at none to .25 at 0.47 a game. Goals shared on the power play add nothing
  beside the unit role (−0.3 [−0.6, +0.0]), nor do the two players' own scoring rates (−0.2
  [−0.4, +0.1]), and two goal props do not move with it.

The build these reads call for, its acceptance and its order are the lane brief
[pair-correlation.md](pair-correlation.md): one fit for every league on the two levels and
the spread rule above, each league's role, and a slope on its link once its play-by-play is
collected (the reads are the lane's `research/pairs/`); the other four leagues' tables passed
there (§5).

### 5.4 Stacks: "bet if the app pays at least X"

Underdog pays a same-game entry `table × multipliers × m`, where `m` comes from its own estimate
of how often the picks hit together. An entry is worth a bet only when the app's `m` is lighter
than the truth. We can measure the truth; the app's `m` shows only in the app.

- A census per league and structure (one anchor pick plus one to three linked picks): the share
  of settled posted even main lines on which every pick hit, each date priced only from earlier
  dates, with the pay-at-least number (1 / share) and a cautious one (1 / the interval's low end).
- The board lists tonight's candidates with their pay-at-least number and a field for the app's
  payout; the owner reads the slip in the app and types the payout into Lab › Modifiers.
- A quote of three or more picks is stored whole, per structure. Spreading it evenly over pairs
  is wrong: the app's cut is not a product of pair cuts. Until phase 3 builds that store, only
  a 2-pick read is saved through Lab › Modifiers (`helpers/parlay_modifiers.reconcile` spreads a
  larger slip's cut over its pairs or calls it ambiguous); a read of three or more picks goes in
  the lane's `STATE.md`.
- Serving changes only after quotes show a gap.

### 5.5 Main's money test

`training/graduation.classify_lifecycle` gains one league-level condition, read from the nightly
money table: play `model_edge`, Underdog even picks, trailing 90 days, at least 300 legs, return
at or above zero; a cell already on `main` holds until the return falls below −3 %. The live
Gate 2 stays. `devel` is never gated by it.

## 6. Stage plan

| Stage | What | State |
|---|---|---|
| Step 0 | Lab › Modifiers loads with a cut-payout leg, so the owner's reads (§5.4) can start | Built |
| Phase 0 | The money table, offline: `plays.py`, `sportstradamus report play-replay` | Built |
| Phase 1 | EV and the scoreboard: `live_fit.py` (fit, score, walk-forward, the fit's checks); the EV stamp on each scored record; nightly writes `live_fit.parquet` and `play_record.parquet`; the plays `ev_edge` and `ev_rank`; `play-replay --walk-forward`; history records only a board a bettor could act on (§7, M1). The fit follows the research brief ([archive/researcher_ev_fit.md](../archive/researcher_ev_fit.md)) and passes its acceptance tests on the frozen history (§3) | Built. `EV` is stamped and recorded; ranking and stakes wait for phase 2 |
| Phase 2 | The engine reads EV (§5.3), one subagent per module | In progress. Built: the slate's picks (`live_fit.picks`, the `Pick` stamp, the play `ev_pick`); the entry search, the stories, pick'em, the paper ledger (`policy_v5`) and the dashboard read EV. Queued: cross-game entries on the board; entries graded in money |
| Phase 3 | Stacks (§5.4), after the owner's reads | Queued |
| Phase 4 | Main's money test (§5.5) | Queued |

Where the code lives: `plays.py` holds the play registry, the posted sides, both money tables
and the anytime-valid bound (`sequence_bounds`);
`helpers.leg_kind` names a side's pick kind beside `platform_payout`; `blend/live_fit.py` holds
the fit, the pricing, the pick rule and the fit's checks; `consensus/book_consensus.py` holds the
book weights (the table's reader, a quote's weight, the estimator and reflect's nightly refit);
`consensus/book_stamp.py` reads the books' weighted same-line price for a run's offers and for
stored rows; `blend/ev_stamp.py` lays both on a run's records; `prediction/pair_correlation.py`
holds the pair model (the lookup, the estimator and the table's reader), and
`training/pair_fit.py` refits its table inside meditate. The structure census gets its own
module with phase 3.

## 7. The model lane

**The scoreboard.** The information weights of §1 by league, app and class, with the
play's return beside them: `reflect` writes both every night (`live_fit.parquet`,
`play_record.parquet`), and `play-replay --walk-forward` reads a stamped history the same way
offline. Two parts are not built: the weights by market, and the replay of a candidate model
version (the realized replay's posted legs carry no book stamp). A candidate is judged on the
scoreboard, by the keep rule of §5.2, before it ships. Once it ships, its line in
`model_changes.json` (§5.1) makes the fit read it apart: `w_model_change` with its standard
error is the change's own live weight, at four fifths of full credit two weeks in. Brier and
the six gates remain the test for serving a price; they no longer decide whether model work is
paying.

**When.** M1 ships inside phase 1. M2 and M3 run beside phases 2 to 4. The weekly retrain and
defect fixes never stop.

- **M1. Use the books' own prices** (class A; no retraining). The fit's book input is the
  books' weighted consensus at the app's exact line (next item), over every rung a book posts
  there.
  `book_pull` stays for now: the fit is estimated after it, so nothing is counted twice, and its
  cells have carried it only since 2026-11-23; its retirement is read on the money table with the
  kill lines' first reading. Target: `w_book` near 1 in every league.
- **M1, built: the weighted consensus.** The books are not equally reliable. On each book's
  last pre-game price at every line it posted (the archive's `ladder` table, two to four
  seasons), a test of equal reliability by market and book fails in every league: the mean
  squared z is 4 in NFL, 8 in WNBA, 22 in NBA, 29 in MLB and 35 in NHL, against 1 for equal
  books and 0.8 to 1.0 with each line's quotes dealt to its books at random. A book's weight
  also comes back three months later (slope 0.4 to 0.9 between windows that share no date). So
  a line's price is the weighted mean of its quotes (`book_consensus`). No quote is changed;
  only its weight in the mean is fitted. Each book carries a league weight for a two-sided
  quote and one for a quote devigged from one posted side, and each market carries its own
  factor on each book's weight (the code's "tilt"), so every market has its own set of book
  weights, each starting from the book's league weight. Reflect refits them nightly
  (`book_consensus.refit`) per league by the likelihood of the outcomes under the pooled
  price, on the league's last 13 weeks with a game, each term held by a ridge: 1 pulling a
  book's league weights toward even, 3 pulling a market's factors toward the league weights.
  It writes `data/runtime/book_consensus.json`. Books the outcomes do not tell apart come out
  even. Priced walk-forward, each month by the 13 weeks of play before it, log loss per
  10,000 prop-lines against the plain mean of the same quotes:

  | League | Weighted mean | Books dealt at random |
  |---|---|---|
  | NFL | −4.0 [−7.2, −1.2] | +0.9 |
  | WNBA | −4.9 [−7.4, −2.2] | +0.2 |
  | NHL | −6.6 [−7.3, −6.0] | +0.4 |
  | NBA | −6.6 [−7.5, −5.8] | +0.3 |
  | MLB | −14.3 [−16.0, −12.8] | +0.4 |

  The right column is what fitting costs when the books are equals by construction (each
  line's quotes dealt to its books at random, a ridge of 1 on every term). The gain sits on
  lines that carry a one-sided quote, 6 (NFL, WNBA) to 19 (MLB) over all of them: alternate
  rungs and yes-or-no props (MLB home runs −39, NFL receptions −19, NBA threes −15, NHL goals
  −13). On lines whose quotes are all two-sided it is nil (−0.2 to +0.1 by league, each
  interval across zero): a line's two-sided quotes sit within .004 (NHL) to .011 (NBA) of one
  another, and weights fitted on those quotes alone, at a ridge of 1 or of 0.1, do no better
  than their even mean. Three of some fifty markets are the exception there, read with each
  market's own weights: MLB stolen bases −7.3 [−8.5, −6.2], MLB total bases −1.0
  [−1.4, −0.6] and NHL power-play points −0.9 [−1.3, −0.4]. Over all lines a ridge of 0.1
  gains no more and costs two to three times as much on books dealt at random; a ridge of 10
  returns near-even weights and gives up a tenth to a half of the gain. A window of a year, or
  of every earlier date, does the same as three months; the league's own 13 weeks matches a
  calendar 90 days on the months both price and also prices a season's first months, from the
  end of the last one.
  As the EV fit's book input it changes nothing measurable today: with the weights refit each
  Monday, the fit's walk-forward log loss moves by +0.09 [−0.14, +0.30] per 10,000 over 122,627
  legs (class A +0.24 [−0.33, +0.82] on 45,085), no league and kind clearly worse. The fit
  carries its own slope and book weight per league, kind and class, and class-A legs
  rest 86 % on two-sided quotes, where the books sit within a point or two of one another.
  `Book Mean` keeps the plain mean beside `Book Prob` on every stamped leg, so the two are read
  against each other live. The weights `fit_book_weights` writes for the consensus line
  (`book_weights.json`) are a different fit: put in this pool they lose to the plain mean in
  NFL, NHL and MLB (+4.8, +4.4 and +6.6, intervals clear of zero), with one book carrying a
  market's mean. They stay until the consensus line moves to this pool. The fit concentrates
  where the outcomes name one book. In the table of 2026-11-28 a FanDuel two-sided quote weighs
  9 to 18 times the middle book in NBA (a DraftKings one-sided one 8 to 12) and a Fanatics
  one-sided quote 11 to 20 times in NHL, so a line they price sits close to that one quote and
  their bad quote moves it almost whole; MLB tops out near 6, NFL at 2.3, WNBA at 1.8. On NHL
  goals the reason shows: where Fanatics sits a fifth or more under the other books (2,400 lines
  of the window) it says .04 to .06, they say .07 to .08, and .043 hit; the other books' long
  shots come out of the flat devig high. NBA's weights rest on last spring's alternate rungs,
  and on the season's own lines, nearly all two-sided, the weighted and the plain mean score
  alike (+0.5 [−0.7, +1.4] per 10,000 over the four weeks to 11-21, weights fitted before
  them). The weights are served uncapped, because holding the heavy quote back gives the gain
  away: the lines where one quote takes nine tenths or more of the weight are where the
  weighted mean gains most (NFL −17, WNBA −18, NBA −24, NHL −34, MLB −73), and a cap of one
  half on a quote's share keeps half (NFL, WNBA, MLB) to three quarters (NHL) of a league's
  gain. Traps the study met:
  a ridge heavy enough to return even weights hides unequal books (the first read's "weights
  add under 1" was that); book prices in the `odds` table from before 2026-07-11 are
  re-decoded, not native; a one-sided quote is recognised by the two-decimal price left after
  the flat 6.52 % devig; NHL goals rungs above 0.5 written from 2025-03-28 to 2026-06-14 do not
  hold the rung's price; since 2026-10 the archive holds almost no NBA one-sided rung priced
  away from even, so NBA's one-sided weights rest on spring quotes. Method and reads: lane
  `research/m1/`.
- **M1, next: the one-sided devig, then the consensus line (not built).** Most of what separates
  the books is how each prices a lone side. The flat 6.52 % taken off every one-sided quote is
  wrong by book, market and price, and the weights stand in for it crudely. A lone Over's stored
  chance runs 2 to 3.4 points above its hit rate in every league (NBA .346 against .316, MLB
  .239 against .205): the real hold on a lone price is 15 to 24 %. A lone Under is stored after
  a flip to the Over price, which takes its hold off the wrong side and leaves it 6.1 points
  under its own devig at every price (rare outside NBA FanDuel: 19,317 quotes stored at .105,
  hit .150). One hold a book, fitted on earlier outcomes and applied to its one-sided quotes
  alone, lowers the plain mean's log loss on the same lines by 21 in NFL (its interval reaches
  zero), 19 in WNBA, 20 in NHL, 20 in NBA and 34 in MLB per 10,000, two to five times what the
  weights do, and the weights then add 0 to 6. A level and slope per book and quote type
  reaches 23 to 44 but is the affine map decision 8 rules out. The single hold is not stable by
  market (in NFL it gains 37 on receiving yards and loses 45 on passing yards), so the form
  read since is a hold model with a term a book and a ridge-held term a market, fitted on
  earlier outcomes (lane `research/m2/lone_hold.py`): the posted side's implied chance q is
  priced as q·exp(−K), the same hold at every price, or as q^K, a long shot carrying more of
  it; a lone Under is devigged on its own side; two-sided quotes are untouched. On held-out
  one-sided quotes it beats the stored devig by 8 per 10,000 in NFL (interval across zero), 18
  in WNBA and NBA, 12 in NHL and 42 in MLB; the held-out dates pick the flat form in NFL and
  NBA and the power form in WNBA, NHL and MLB (over flat, NHL −8.0 [−11.8, −4.4] and MLB −13.9
  [−19.0, −8.6]). By book the hold runs, in NBA, from 5 % (FanDuel) and 8 % (DraftKings)
  through 12 % (BetMGM) to 20 % (BetOnline) and 26 % (MyBookie), and a market scales it from
  two thirds (NFL passing yards) to 1.8 times (NBA blocks, rebounds + assists). Money does not
  move on it today: on class-A legs the EV fit shifts by +0.12 [−0.15, +0.37], and class B's
  translated price earns the same weight with it as without (M2). It is a correctness step for
  wherever a book's price is read with no fit after it, the consensus line first. The survey of
  devig forms and pools, with its literature:
  [archive/researcher_methods_beyond_linear.md](../archive/researcher_methods_beyond_linear.md)
  (§2.3 the devig). Waiting on it: the consensus line read from the same pool (the line where
  the pooled chance is one half), which retires `book_weights.json`. Storing both raw prices of
  a two-sided quote, where the archive keeps only their proportional devig, would let each
  quote's own hold be read with no fitted term.
- **M1. The board a bettor can act on.** A run takes about 25 minutes and publishes once, at its
  end; games start on the hour or the half hour. History records a row only when its game was at
  least five minutes ahead as the board went out (`prediction.cli.recordable_rows`): a later scoring
  leaves the stored row alone and an offer first seen that late is never stored, so the money
  record, the closing-line value and the fit read boards a bettor could act on. Rows of games
  through 2026-11-25 hold each offer's last scoring instead, which landed too late for about
  three quarters of offers. The fit excludes scores after known kickoffs, though the original
  publication time for these older rows remains unknown. The run
  fires at :20 and the broad poll at :05: over the 46 days measured, 77 % of last passes then
  land in time, on a board 16 to 21 minutes old at the start, scored on sportsbook quotes at
  most 30 minutes old for 59 % of offers (24 %, 46 to 51 minutes and 37 % with the run at :50
  and the poll at :30). Weights are earned on fresh quotes (an earlier carried price of M2 read
  0.52 at 20 minutes or less against 0.12 at 45 to 90). Since 2027-01-02 `vigil`
  buys each game's one capture ahead of the last run that can record it and of its training
  read (`moneylines._capture_from`), so that board prices on quotes 10 to 50 minutes old for
  the credits the closing capture already cost, and the training row reads the same quote. It answers the morning quote of 2026-12-24, which left the
  later polls no props: on production's history the same-line share of evening starts fell from
  30 % (quotes a median 15 minutes old) to 8 %, and settled props weight a quote under 90
  minutes old at 1.1 [0.6, 1.6] against about 0.3 for an older one. Open: the boards between
  16:00 Central and a game's last run price without a fresh quote, and the feature log and the
  entries record (`parlay_hist`) still keep scorings that landed too late.
- **M2. Translate a book's price to another line** (class B, and every modified-payout rung;
  read, not built). The method read: each market's ladder has a slope in probit against the
  line, its root or its log (the scale picked per market by how well a prop's other lines
  rebuild a left-out one; fitted on earlier dates' ladders, never on outcomes). Every fresh
  quote of the prop at another line is carried to the app's line by the prop's own slope where
  two or more lines are quoted (shrunk to the market's), else by the market's, and the carried
  quotes are pooled. It covers 96 % of class B. As class B's book term on the settled legs of
  10-09 to 11-24 (21,430, nine in ten modified-payout) the weight reads NBA 0.31 (.09), NFL
  0.07 (.05), NHL −0.01 (.08), MLB 0.06 (.06) against a target of 0.5 in NBA and NFL: missed.
  Walk-forward, the fit's log loss with the term on less off is −1.8 [−4.4, +1.1] per 10,000
  on class B (NBA −3.0 [−7.9, +2.1], NFL −0.4, NHL +0.5). In NBA a carried quote is worth about
  what a same-line quote is (class A's own weight reads .33 to .36 under today's fit) and beats
  the engine's `Market Prob` by 37 [8, 68]; in NFL and NHL it carries nothing. It fails with
  distance: with the nearest quoted line within 1 of the app's it ties the app's own fair price
  (+1.5 [−12.2, +15.2]); beyond 1 it loses by 52 [12, 93]. Re-devigging the one-sided rungs
  with the hold model (M1, next) makes the ladders more self-consistent and changes none of
  this (NBA 0.30, NFL 0.06; beyond 1 line +49), so that rerun was dropped by its own kill line
  (a weight within one standard error of the first read's). The model's own curve is not used
  for the shift: on a held-out rung it misses by two to four times the book slope's error.
  Open: a count distribution in place of the continuous slope for low-count markets (the
  probit ladder keeps 89 % of the same-line information in NHL and does worse than no book in
  MLB), and alternate lines in the live polls, which request none, so the season's ladders are
  thin. Reads: lane `research/m2/`.
- **M3. Price what no book quotes** (class C). NHL first, where the model already carries 0.48
  (blocked shots, skater and goalie fantasy points, points and assists for players the books
  skip); target 0.8. NBA gets a diagnosis before any build: class C carries −0.05, so split its
  legs by player tier, minutes volatility and market first. NFL: fantasy points and receptions
  for players the books skip. MLB from Opening Day 2027.
- **M4. A model of the app's price**, trained on posted picks themselves. History has carried
  both sides' payouts only since 2026-10-05, so the first fit runs at 120 days, in early
  February 2027.
- **The per-market level and slope on the model's probability: removed 2027-01-02.** Twelve
  served cells were set to one (NFL attempts' last fit returned none), fitted after the
  temperature on the same validation rows. Walked forward through the EV fit, the price without it against the price with it:

  | Held-out offers | n | Dates | Mean error, points | Brier ×10⁻⁴ |
  |---|---|---|---|---|
  | All | 399,770 | 71 | 0.37, both | −0.005 [−0.015, +0.006] |
  | The twelve cells | 49,630 | 68 | 0.89, both | −0.010 [−0.075, +0.062] |
  | NFL carries | 2,316 | 34 | 2.21 to 2.29 | +0.28 [−0.08, +0.67] |

  The board's picks paid 0.948 without it and 0.942 with it (+0.006 [+0.002, +0.011], 88 of
  4,086 differ), the sides at EV 1 or more 0.973 and 0.968 (one of 326 differs). Against
  it, the twelve cells' sides at EV 0.97 or more paid 0.853 and 0.878 (−0.025 [−0.046, −0.006],
  12 of about 300 differ). The model's information weight on those cells rises from 0.112 to
  0.134 (+0.022 [0.000, 0.040]).
- **The one curve per player-market** ([three-pillars.md](three-pillars.md) §4.1) prices
  every player offer off one tilt of the pillars' pool; history keeps each offer's own fitted
  chance beside it as `Offer Fit Prob`. It feeds nothing back to the fit, so its information
  weights cannot move and error and return decide. Kill line, read 2026-12-26 per league: the
  curve's Brier at the posted line worse than `Offer Fit Prob`'s with its 95 % interval
  (resampling game dates) wholly above zero, or the picks' return per date below the control's
  (`live_fit.picks` on `Offer Fit Prob` × payout) with its interval wholly below zero. A league
  that crosses it goes back to the per-offer price and the numbers go to the owner, whose rule
  the one curve is. NFL and MLB first: history could not rebuild them.

Each step is written into the lane's `STATE.md` with its target rows, its expected weight change
and its kill line before it runs.

Closed by the audit, not to be retried without new data: following line moves and the line-move
agreement rule; the prior-month side; a favourite-or-longshot tilt on modified-payout picks; the
engine's `Market Prob` as a line-shopping signal.

## 8. Rules superseded, and working rules

| Rule | What replaces it |
|---|---|
| No adjustment of the served win chance from market data; the trust layer kill (#0d) | The EV fit leads ranking and stakes |
| "Realized money is never a live threshold" | `main` gets the money test of §5.5; `devel` is never gated, and iteration stays offline |
| "No serving change; models only" (Part C) | Engine changes; model work re-aimed by the scoreboard |
| Entry floors (claimed value at least 2.0), the menu floor, the pick'em filter thresholds | Rank by EV; floors deleted |
| "Parlay EV is leg EV compounded", the premise that holds `parlay-dependence` behind gate D3 | Same-game stacks priced as joint hit rates at posted lines against the app's payout, in this lane's phase 3 (§5.4) |
| `book_pull` as the way to trust the book | The fit's `w_book` on the books' weighted same-line consensus; the knob retires in M1 |

Kept: no scripted quotes on the owner's account; the priced-population rule as the floor; the six
offline gates as the test for serving a price; the dashboard never opens the archive.

Each rule's own doc is revised in the phase that changes it: `AGENTS.md` "Judging model
changes", `ship_gate.md` and `model_improvement_track.md` with phase 1, `sim-bettor-ledger.md`
with phase 2, `parlay-dependence.md` and the roadmap's D3 row with phase 3, the devel → main
table of `ship_gate.md` with phase 4. Until then this table is the record of the owner's
decision, and it wins where an older doc disagrees.

Working rules. Build on a side branch off `devel` and push by commit. The lane directory
`~/backups/sportstradamus/2026-11-25-profit-engine/` holds `STATE.md`, the research briefs and
the frozen `history.parquet` and `parlay_hist/` behind §3. One module per subagent;
`/tidy` on the session's Python diff before review or push; `scripts/check.sh --full` before
"done". The table's returns are ratios; ledger money stays `Decimal`.
