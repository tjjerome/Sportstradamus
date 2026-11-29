# Lane brief — profit engine: one EV fitted where we bet, plays scored in money

> Status: ACTIVE. Built: the Modifiers page fix (step 0), the money table (phase 0, offline and
> nightly), EV with its scoreboard (phase 1: the stamp on every scored record, the nightly
> weights table, the fit's plays, the replay's fit check) and most of phase 2 (§5.3): the
> slate's picks, the entry search, the stories, pick'em, the paper ledger and the dashboard
> read EV, the two sides taking turns wherever the board ranks. Queued in phase 2: cross-game
> entries on the board, entries graded in money. The model lane (§7) is open.

## 1. Mission & money logic

The board's recommendations lose money, and model work that lowered error at posted lines has
not changed that. This lane attacks the loss where it is made: in what the engine recommends and
what the apps pay for it. Three moves, in order. Score every pick rule in money (the money table,
§5.2). Let one number fitted on settled posted picks, "EV", lead ranking and stakes (§5.1,
§5.3). Aim model work at the information the app's price lacks, measured by the
weights that fit reports (§7).

The record covers games from 2026-10-09 to 2026-11-24, each prop counted once
(`realized.settled_offers` over production's history). `sportstradamus admin play-replay`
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
of the sportsbooks, in quotes at most 90 minutes old. Standard errors in brackets, clustered by
game date. The shares and the class-A book weight are Underdog's; the other weights pool both
apps, and the model's are read on rows a model served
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

1. `CLAUDE.md`, "Judging model changes": the priced-population rule, the floor under this lane's
   keep rule (§5.2).
2. [`ship_gate.md`](../ship_gate.md), "The realized replay" and the devel → main table.
3. [`underdog_api.md`](../underdog_api.md) §6.8: how an entry is priced (table × multipliers × m).
4. `src/sportstradamus/realized.py` and `src/sportstradamus/plays.py`: the per-offer frame and
   the money table built on it.
5. [`gbdt_feature_study.md`](../gbdt_feature_study.md) §15: earlier verdicts this lane re-reads.

## 3. Verify before you trust

Run `sportstradamus admin play-replay --history <frozen history> --entries <frozen parlay_hist>
--since 2026-10-09 --until 2026-11-24` on the frozen copies in the lane directory (§8). A correct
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

- The fit's log-loss gain over the app's price, × 10,000, every leg pooled: +6.1 [+2.3, +9.7] on
  122,627 legs. NBA modified-payout picks: +10.4 on 36,866.
- What the model's side paid, by band of EV: says .871 and paid .887 on 78,027 legs; .915 and
  .915 on 41,334; .949 and .949 on 2,874; .980 and .961 on 336; at 1 or more, says 1.019 and
  paid .901 on 56.
- Legs the lower bound clears: 0 of 139,279. `ev_rank` minus `model_edge`: +0.039 a leg
  [+0.007, +0.073], on 7,115 legs each.
- Play `ev_pick`, the walked dates' picks: 1,956 legs, hit .565 against a break-even of .588,
  return −4.0 % [−7.7, −0.1]; NHL 804 legs at −0.8 %, NBA 894 at −5.0 %, NFL 204 at −12.8 %.
  `ev_pick` minus `model_edge`: +0.043 a leg [+0.002, +0.084].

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
3. The fitted number leads: stake size follows it, ranking follows it within a side, and the
   dashboard calls it "EV". A board that is nearly all Unders is not accepted, whatever the
   number says: "A healthy board will be roughly 50/50 and we need to aim for that" (owner,
   11-29), so the two sides take turns wherever the board ranks (§5.3). The model's claim stays
   visible as "Model EV", except in the Board's grid and phone cards, whose model column is the
   projected stat (owner, 11-27). The dashboard wears no "+EV" mark: the Board's lenses sort
   legs by the fitted number instead (owner, 11-27; §5.3). Today's 5 %-edge rule keeps running
   as a tracked paper play (`model_edge`).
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

`stat_meta.json` stays the owner's to commit.

## 5. Design

### 5.1 EV: one fit on the picks we bet

For each posted offer, the chance behind "EV" is fitted on settled posted picks, as the chance
that the Over hits:

    logit(P) = c + a * logit(app's fair price)
                 + w_book  * (logit(book price)  - logit(app's fair price))
                 + w_model * (logit(model's P)   - logit(app's fair price))    a model served
                 + w_fb    * (logit(model's P)   - logit(app's fair price))    a withheld cell

- **App's fair price**: the posted pair of payouts with the cut removed; one half on an even pick.
- **Book price**: the sportsbooks' weighted consensus at the app's exact line
  (`book_consensus`; §7, M1): the weighted mean of each book's own latest price there, at most
  90 minutes old, as the scoring run saw it, read off the archive's `ladder` table (which
  holds every same-line quote the `odds` table holds). A book's weight depends on whether it
  posted both sides or one, and on the market. Present only in class A; a translated price
  joins class B when the model lane earns it weight (§7, M2).
- **Model's P**: the served `Win Prob`. A withheld cell serves the book consensus under that
  name, so its rows carry their own weight `w_fb` and `w_model` reads served models only.
- One fit per league, app and class, refit nightly on the trailing 90 days. Each pick kind
  (Underdog even, Underdog modified payout, Sleeper) keeps its own level `c` and slope `a`; an
  app's kinds share the three weights, so Underdog's two kinds are fitted together and Sleeper
  alone. A prior worth 4,000 legs pulls every coefficient toward the no-evidence point (c = 0,
  a = 1, every w = 0), which is the app's fair price. Each coefficient's prior is scaled by the
  legs that carry its term: scaled by every leg, a term few legs carry (`w_fb` in a league with
  few withheld cells) is held too loosely and overfits them. Below 400 settled legs, counted
  over the app's kinds, a fit is not used and the leg takes that no-evidence value: zero edge,
  on purpose. An offer with one side posted has no fair price and gets no EV: a third of
  history's rows, nearly all alternate rungs, and on one in five of them (7 % of all rows,
  mostly Sleeper's) the posted side is the model's.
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

A scoring run stamps nine columns on each record (`prediction/ev_stamp.stamp_records`):
`Book Prob`, `Book Mean`, `Book Count`, `Book Class` and `Book Observed At`, the books' price
as that run read the archive (`book_stamp.stamp`; `Book Mean` is the plain mean of the same
quotes, kept to read the weighted consensus against), then `Fit Prob`, `Fit Prob Low` and `EV`
(`live_fit.score` against the nightly table), then `Pick`, the slate's picks by that `EV`
(`live_fit.picks`, §5.3). They ride to the board snapshot and to history.
`reflect` refits the table every night (`data/runtime/live_fit.parquet`), and for history rows
scored before the stamp existed it fills the five Book columns from the archive as their run
could read it (`book_stamp.fill_history`), so the fit's window is full from its first night.
A stamped row keeps what its run wrote. A row from before the weighted consensus holds the
plain mean in `Book Prob` and no `Book Mean`: the weights in force today were fitted on that
row's own outcome, so re-pricing it would let the fit see ahead.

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
stay out): the window main's money test reads (§5.5). On the dev box, `sportstradamus admin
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

**The sides take turns (built; owner, 11-29).** Ranked on `EV` alone the board is one side's.
The apps shade their lines, so an Under starts ahead: on settled offers the Over hit .485, the
model's side is the Under on 66 % of offers, and a kind's fitted level sits under zero where
the weights on the books and the model are small, so nearly every Under outranks nearly every
Over. On the walked dates below 86 % of the picks ranked on `EV` were Unders, and 77 of the 78
picks on prod's board of 2026-11-29 02:20Z. Such a list says only "take the Under", which the
app's price already says. So wherever the board ranks, each side is ranked on its own `EV` and
the sides take turns, the Over leading a turn (`live_fit.in_turns`): the best Over and the best
Under, then each side's second, and so on, a side that runs out leaving its places to the
other. The rule runs in the picks, in each game's pool, in the entry search (by an entry's
lean) and down the Board's list; a lens lists each side's best in its own way (Lenses, below).
`EV` itself is untouched: it is still the fitted return a leg
shows and the number a stake reads. The stories draw on the pools and have a lead rule of their
own (Stories, below).

- **Legs.** The board lists legs by `EV`, the sides in turn, and the slate's picks (below) are
  the legs it recommends. A rung with one side posted carries no EV (§5.1), so it is never a
  pick, though on 7 % of rows the model's side is the only one posted: it lists after the legs
  EV ranks, by `Model EV`, with no stake.
- **Same-game entries** (`prediction.correlation.find_correlation`,
  `prediction.parlay.beam_search_parlays`). A game's pool is its priced legs by `EV`, the sides
  in turn, at most 2 a player, 12 a team and 24 a game. The beam ranks a leg set by its pairs:
  a pair's value is the Gaussian copula's chance that both legs hit (`joint.pair_joint`, the
  two-leg case of the entry's own price) times the pair's payout modifiers. An entry's lean is
  the side most of its legs take (more Overs, an even split, more Unders), and the leans take
  turns twice: among the thousand sets the beam carries from one size to the next, and among
  the three entries a size keeps. Per entry size the search exact-prices the first twelve
  admissible leg sets of its beam on the fitted chances and keeps three of them, each lean's
  best first, whether or not they clear 1. A row carries `EV`, the fitted value of a unit
  staked and the rank key, beside `Model EV`, the claim. A game can lack an entry at sizes 4 to
  6 when the sets the beam carries are ones the app refuses
  ([PARLAY_AUDIT.md](../PARLAY_AUDIT.md) §2.1). On prod's board of 2026-11-29 02:20Z (40 game
  pools on the two apps, 570 entries either way, the search's run time unchanged), 78 % of the
  entries' legs were Unders and 78 % of the entries leaned Under. With the pools and the
  entries in turn 56 % of the legs are Unders and the entries lean Over, even and Under 39 %,
  19 % and 42 %, at a mean fitted value of 1.01 where it was 1.07. The NFL's legs come out 48 %
  to 50 % Under and the NBA's 64 % to 68 %: the model's side was the Over on 164 of the NBA's
  521 priced Underdog offers that night and three of its seven Sleeper games posted no Over, so
  a pool there runs out of Overs. Giving the place an odd count leaves over to the higher value
  instead keeps the Under lean at three and five legs (59 % of legs) (the lane's
  `research/entries/lean_turns.py`, read 2026-11-29). Against the factor the pair chance replaced (`exp(ρV)·p_i·p_j`, a correction laid on
  the independent product), on the boards of 2026-11-26 to 11-29 (64 games, both apps; each
  grid's twelve sets priced once and its kept three a second time; intervals resample games)
  the two grids keep the same best entry in 81 % of game-sizes; the best entry is worth +0.005
  [+0.003, +0.007] more and the kept three +0.008 [+0.005, +0.011], most at six legs (+0.015
  [+0.007, +0.025]), and no size on either app is worth less. The grid's order agrees with the
  priced value at .91 where the old one agreed at .85. A best entry's shown value runs 0.004
  above a second pricing of it (0.009 at six legs): the Monte-Carlo price that won among twelve.
- **Stories** (`prediction/stories/menu.py`, `lead.py`). A game's story legs are its pool. Up
  to two stories are led: one grows from the game's most prominent Over, only where the game's
  script runs hot or lopsided (owner, 2026-10-17), and one from its most prominent Under; the
  rest grow from the best leg left. A story's presets are its best entry of two or three legs
  (Builder) and its best larger one (Moon), both by fitted value, the lead in both. Each game
  headlines one led story, the Over-led ones filling toward half of a date's games. On prod's
  board of 2026-11-29 02:20Z, rebuilt with the games' real scripts, the pools in turn take the
  stories' legs from 80 % Unders to 60 % and the presets from leaning Over, even and Under
  7 %, 13 % and 80 % to 25 %, 25 % and 50 %. Two things still lean. A story attaches its legs
  by `EV` and picks its presets by value, so a story led by an Over is still 59 % Unders (one
  led by an Under 78 %). And the half is counted over a date's games in every league at once,
  the most prominent first, so that night's Over leads went to the NFL (17 of its 23 headline
  stories) and the NBA headlined an Over in 4 of 14. Queued: a led story's presets leaning its
  lead's side, and the half counted per league (the lane's `research/stories/`, read
  2026-11-29).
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
- **The dashboard** leads with "EV" and shows "Model EV" beside it, on a leg's detail,
  entries, stories and the slip; the Board lists a leg's `Projection` in its place (the served
  mean for the stat: the model's, pooled with the book consensus where one is quoted, and the
  consensus alone on a book-fallback leg). The Board's lenses rank on the fitted number
  (below), and the board's picks show their play's record (§5.2). The slip rail prices a slip
  on the fitted chances, stakes it by Kelly on that value (zero at or under 1) and, for an
  all-or-nothing slip, shows the payout at which it breaks even, for the owner to hold against
  the app's. [DESIGN.md](../../DESIGN.md) governs
  the UI work.
- **Queued.** Cross-game entries on the board, through a `current_entries` snapshot built only
  at the sizes with the lowest break-even (2-, 3- and 4-pick Power, 4-pick Flex). Entries
  graded in money (`Profit` on every graded row), so the entry record counts a pushed leg.

**Picks (built).** `live_fit.picks` names a slate's picks and the scoring run stamps them as
`Pick` (§5.1). A slate is one league's game date on one platform. It has a place for each of its
teams, ten at most (`live_fit.PICKS_PER_SLATE`), per pick kind, and the sides take turns at the
places: each player's highest-EV Over and highest-EV Under compete, wherever on the slate they
sit, and a player holds one place. The paper play `ev_pick` scores the picks every night as
each run flagged them (§5.2), so its record follows this rule from the boards of 2026-11-29 and
the EV-only rule before them.

What the turns cost, walk-forward over 36 game dates (2026-10-23 to 11-27; 134,944 offers, each
date priced from fits on the 90 days before it; the lane's `research/unders/`, read
2026-11-29). Ranked on `EV` alone the picks were 86 % Unders and returned −2.9 % a leg on 2,100
legs [−6.9, +1.1]. In turns they are half and half on every one of the 279 slates and kinds and
returned −4.0 % [−7.9, +0.0]: 1.1 points under the EV-only picks on the same dates [−5.1,
+3.1], a cost the record does not tell from zero. The Over picks hit .549 and returned −6.4 %
where the fit says .924; the Under picks hit .581 and returned −1.7 % where it says .951. The
fit prices the Over half about 2.7 points lower, and that is about what it paid. Against the
EV-only picks by league: NBA +0.8 [−5.7, +6.9], NHL −2.2 [−7.2, +2.4], and NFL −7.4 [−19.1,
+6.2] on 228 legs, whose Over picks hit .430 on 114, the weakest read on the board. By kind:
Underdog even picks 0.0 [−5.9, +6.1], modified payouts −2.5 [−8.8, +4.0], Sleeper −0.8 [−6.2,
+4.2]. On the frozen history (§3) the picks return −4.0 % on 1,956 legs where `model_edge`
returned −8.4 % on 7,115: +4.3 points [+0.2, +8.4]. NFL is fourteen game dates, and its fit's
gain over the app's price is not clear of zero there (§3), so its rank separates little; its
picks are read again on the nightly record before anything is built on them.

Three other ways to a balanced list were read on the same dates and not built. Ranking the
model's side on what the fit adds over a price-only fit leaves 66 % Unders. Letting the side
follow the fit (the Over wherever the fit's edge is on it) reaches 49 % and returns −10.1 %,
7.2 points under the EV-only picks [−13.5, −0.8]: an Over the model does not favour loses. One
offer a player, in place of his best on each side, costs 3.0 points [−6.4, +0.3]. Turns show
each side's best; they cannot give the Overs information the fit lacks, which is the model
lane's work (§7).

The places run over the slate, not within each game. On the EV-only picks and the fit before
its revision (the lane's `research/phase2/`, read 2026-11-26), three places a game returned
−7.5 % on 4,887 legs where a place a team returned −2.7 % on 1,956, since a game the fit has no
view of still fills its places; a flat ten a slate returned −4.2 %, and on slates of one or two
games −4.9 % against −1.2 % for a place a team.

**Lenses (built).** Each of the Board's four stance lenses keeps the legs that meet a stance
and lists each slate's five best of them on each side by `EV` (`dashboard/lenses.py`). A
stance is read off `Market EV`, the consensus book's return at the same payout, or off the
payout. A side short of its five lists what it has and the other side does not take its
places, so a lens leans only as far as its stance does. Walk-forward on the fit as served: 38
game dates (2026-10-19 to 11-25), 138,608 priced legs, about 3,600 a date, which returned
−10.2 % [−10.9, −9.7] taken whole.

| Lens | Stance | Legs a date | Unders | Returned | Less the level cuts |
|---|---|---|---|---|---|
| Sharp edges | `Market EV` at least 0.95 | 40 | 65 % | −5.7 % [−10.8, −0.4] | −0.7 [−5.8, +4.7] |
| Consensus | `Market EV` over 1.00 | 30 | 69 % | −6.8 % [−13.4, −0.3] | −1.9 [−7.9, +3.9] |
| Contrarian | a sportsbook line and `Market EV` under 0.88 | 58 | 50 % | −10.8 % [−14.6, −7.1] | −3.6 [−7.7, +0.8] |
| Longshots | the side pays at least 2.0 | 23 | 62 % | −10.5 % [−16.7, −4.0] | −2.5 [−8.8, +4.0] |

The last column is the cost of the sides' balance, paired by date. The rule replaced kept legs
whose `EV` cleared a level (0.93 for Sharp edges, 0.92 for Consensus and Contrarian, 0.86 for
Longshots), and the Under side clears a level far more often: on the same legs those lenses
were 91 %, 93 %, 83 % and 70 % Unders, and on prod's board of 2026-11-29 02:20Z Sharp edges
listed 14 Unders of 14, Consensus 30 of 32 and Contrarian 14 of 16. On that board the built
rule lists 64 legs at 61 % Unders, 39 at 67 %, 76 at 51 % and 33 at 48 %. Where a lens still
leans, its stance does: the books return 0.95 or more on few NHL Overs, so the NHL's Sharp
edges are 89 % Unders and its Consensus 99 %, where the NBA's are 50 % and 53 %.

The Over half is what the balance costs. With no stance at all, each side's best five a slate
returned −4.1 % on 60 legs a date [−7.7, −0.6]: the Unders +0.2 %, the Overs −8.4 %. No
stance beats that ranking, and no lens is a profit yet. A book's price against a leg is right
more often than the fit's rank for it: Contrarian's Overs returned −14.0 % and its Unders
−7.6 %. Contrarian needs the sportsbook line because a leg no book quotes carries the app's own
price as `Market EV`. Sleeper's legs trail Underdog's inside three of the lenses (Sharp edges
−7.0 % against −4.6 %, Consensus −12.4 % against −1.9 %, Longshots −18.7 % against −3.7 %). On
Sleeper's long legs (the side pays 1.9 or more) the fit sits at about the app's price and the
loss it states is the loss they took, within noise: it says they return 0.89 and they returned
0.85. The served model claims .53 on those legs and they hit .43, so the model's side there is
a forced disagreement with a price keyed to the market; near-even legs are not marked down for
it, since each kind has its own level and slope.

What else was read as a lens rule and selects less than `EV`'s rank: how far the fit lifts a
leg over the app's price (−7.2 % to −10.1 %), the consensus book's lean against the app (−9.0 %
to −10.0 %), and a same-line book leaning .04 or more the leg's way (−5.7 % [−10.3, −0.5] on 52
legs a date, which the fit's book weight already reads). The lenses are read again with each
change to the fit (the lane's `research/ev_fit/lens_side_places.py` and
`lens_side_places_paired.py`, read 2026-11-29; `lens_study.py`, read 2026-11-28).

**Per-team correlation tables (every league but the NFL).** A league without a pair table
(below) has its games priced from each team's own slot-pair correlations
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
  leg's position and market). A constant fitted on n settled pairs keeps n / (n + 300) of
  itself; the rest is the constant of its group, the same cell with markets of one kind pooled
  (passing volume, receiving volume, rushing volume, each kind of score), which shrinks toward
  zero the same way. A cell under 30 pairs reads its group's and a pair with no group reads
  zero. Where a quarterback's leg meets his own receiver's or tight end's, η also moves with
  the catcher's target share over his last eight games: a slope on the share's distance from
  the group's mean, held by a ridge. Both teams of a game are read at one strength.
- **Fit.** `training/pair_fit.py` pairs every settled prop the training
  matrices hold at a posted line (a sportsbook's or an app's, pushes out) with every other
  such prop of its game and fits each constant by the copula's own likelihood of the pair's
  four outcomes, each leg over or under. The number is therefore the correlation an entry's
  price is computed with, at lines like the ones the apps post, and not a correlation of stat
  residuals mapped to one: posted pairs show more than the product moment of normal scores
  claims (.17, .24 and .32 where it claims .10, .16 and .22). A prop's own chance is the over
  rate of its market's posted props in the same tenth of the stored price. The NFL table rests
  on 68,805 props since 2022: 2,150,005 pairs, 1,108 cells, 387 groups, a slope in 36 groups.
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
  table says +.03 to +.10 for pairs that show +.20 to +.40. The committed table, fitted
  through 2026-11-15, reads −11.2 [−34.5, −3.5] against no correlation on the six dates after
  it.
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
  averaging an offense's factor with a defense's, as the per-team tables do.
- **One player's two markets** carry the largest constants (median .42, the two fantasy
  scores at the cap). An entry never holds two legs of one player, so that scope reaches only
  the board's partner multiplier.

**How the entry search weighs the two teams (per-team tables only).** `_build_game_corr_map`
serves the first-listed team's own pairs at 0.75 of their table value, the other team's at
0.25, and a pair across the teams at 0.75 of the sum of the two teams' estimates of it. The
0.25 is a leftover. With one matrix a team, each team's own pairs carried 0.75 of their own
value plus 0.25 of how opponents' pairs had moved against the other team; the split into two
files (`0827be85`) kept no such rows and left the second team with the 0.25 alone. Its pairs
are served at a third of the first team's, and which team is first is the order of the day's
offers. Lifting the 0.25 to 0.75 on the per-team tables would also triple the noise the
second team's pairs carry, so the weights go with each league's pair table and not before it.

**The other leagues (read; one build queued).** Their roles are less defined than the NFL's,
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

*The build* is one for every league. (1) `pair_correlation.fit` takes the two levels and the
spread rule in place of the hand-made market kinds and the fixed 300, on pairs collapsed to
counts: a prop's chance takes one of ten values a market, so a pair is its cell, its two
tenths and its four outcomes, and the NHL's 14.6 M pairs become about 500,000 rows with
nothing lost. The NFL moves onto it when its registered acceptance shows no loss, and
`MARKET_TYPES` and the kind groups then retire. (2) A league's role is one function of the
listed position and the player's trailing shares going into the game (what `ROLE_SHARES`
reads today), called by the fit and by serving in place of serving's digit-stripped slot. (3)
A slope stays a per-group option, on a link read from play-by-play: the NBA's needs one
`PlayByPlayV3` call a finished game in the NBA update, the NHL's one game-feed request a
finished game in the NHL update. (4) Serving keeps its lookup: the cell, else its market
pair's constant, else zero. A league with a table stops reading its per-team tables; when
all five have one, `_build_game_corr_map`, `_team_tables` and the per-team parquets retire,
and `corr_market_summary.parquet` keeps feeding the Lab's heat map and the combined markets.

*Acceptance*, registered per league before its read, is the NFL's, through the entry search
on boards after the table's last fitted date: the table beats what the per-team tables
served, and beats no correlation or, where a league has nothing to find between two players,
stays within 1 of it; by band of the served correlation the two bets agree as often as
claimed; the three-search money replay is reported raw and at no leg luck. A table that loses
to no correlation is not served. A role or a link is kept only if its interval against the
table without it clears zero on held-out dates.

*Order.* The NHL and NBA first and together: both are in season, their per-team tables cost
the most, and the build is the same. The NHL takes its unit role and the NBA its market-pair
table; each takes its link (shared goals, the pass) once its play-by-play is collected. MLB
before its opening day, accepted on held-out seasons of real-line pairs. The WNBA's table
does not beat no correlation between two players on its two seasons; it is re-read on the
NBA's form before its season (the lane's `research/pairs/`).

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
| Phase 0 | The money table, offline: `plays.py`, `sportstradamus admin play-replay` | Built |
| Phase 1 | EV and the scoreboard: `live_fit.py` (fit, score, walk-forward, the fit's checks); the EV stamp on each scored record; nightly writes `live_fit.parquet` and `play_record.parquet`; the plays `ev_edge` and `ev_rank`; `play-replay --walk-forward`; history records only a board a bettor could act on (§7, M1). The fit follows the research brief ([archive/researcher_ev_fit.md](../archive/researcher_ev_fit.md)) and passes its acceptance tests on the frozen history (§3) | Built. `EV` is stamped and recorded; ranking and stakes wait for phase 2 |
| Phase 2 | The engine reads EV (§5.3), one subagent per module | In progress. Built: the slate's picks (`live_fit.picks`, the `Pick` stamp, the play `ev_pick`); the entry search, the stories, pick'em, the paper ledger (`policy_v5`) and the dashboard read EV; the sides take turns in the picks, the pools, the entries and the Board's list, and a lens lists each side's best. Queued: a led story's presets leaning its lead's side and the Over leads' half counted per league; cross-game entries on the board; entries graded in money |
| Phase 3 | Stacks (§5.4), after the owner's reads | Queued |
| Phase 4 | Main's money test (§5.5) | Queued |

Where the code lives: `plays.py` holds the play registry, the posted sides, both money tables
and the anytime-valid bound (`sequence_bounds`, which `scripts/books_lean.py` also reads);
`helpers.leg_kind` names a side's pick kind beside `platform_payout`; `live_fit.py` holds the
fit, the pricing, the pick rule and the fit's checks; `book_consensus.py` holds the book
weights (the table's reader, a quote's weight, the estimator and reflect's nightly refit);
`book_stamp.py` reads the books' weighted same-line price for a run's offers and for stored
rows; `prediction/ev_stamp.py` lays both on a run's records; `prediction/pair_correlation.py`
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
  carries its own level, slope and book weight per league, kind and class, and class-A legs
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
  least five minutes ahead as the board went out (`prediction.cli._recordable`): a later scoring
  leaves the stored row alone and an offer first seen that late is never stored, so the money
  record, the closing-line value and the fit read boards a bettor could act on. Rows of games
  through 2026-11-25 hold each offer's last scoring instead, which landed too late for about
  three quarters of offers, and the fit's 90-day window carries them until they age out. The run
  fires at :20 and the broad poll at :05: over the 46 days measured, 77 % of last passes then
  land in time, on a board 16 to 21 minutes old at the start, scored on sportsbook quotes at
  most 30 minutes old for 59 % of offers (24 %, 46 to 51 minutes and 37 % with the run at :50
  and the poll at :30). Weights are earned on fresh quotes (an earlier carried price of M2 read
  0.52 at 20 minutes or less against 0.12 at 45 to 90). Open: a capture before every run lifts the
  fresh-quote share to 99 % for about 4,300 credits a month, and the feature log and the entries
  record (`parlay_hist`) still keep scorings that landed too late.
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

Each rule's own doc is revised in the phase that changes it: `CLAUDE.md` "Judging model
changes", `ship_gate.md` and `model_improvement_track.md` with phase 1, `sim-bettor-ledger.md`
with phase 2, `parlay-dependence.md` and the roadmap's D3 row with phase 3, the devel → main
table of `ship_gate.md` with phase 4. Until then this table is the record of the owner's
decision, and it wins where an older doc disagrees.

Working rules. Build on a side branch off `devel` and push by commit. The lane directory
`~/backups/sportstradamus/2026-11-25-profit-engine/` holds `STATE.md`, the research briefs and
the frozen `history.parquet` and `parlay_hist/` behind §3. One module per subagent;
`refactoring-specialist` on every touched Python file before review or push; the three quality
gates before "done". The table's returns are ratios; ledger money stays `Decimal`.
