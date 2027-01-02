# Changelog

Notable changes, newest first. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/). Detail lives in git history.

## [Unreleased]

### Changed
- The NBA game score model's moneyline is its margin curve as it stands: the weekly slope on its log odds is gone. Without it the home win chance's Brier over 2,429 games of three seasons moves −3.2 [−7.5, +1.1] ×10⁻⁴; no posted price moves by more than 0.01 points.
- `vigil` buys each game's one capture 66 to 94 minutes before its start, ahead of the last `prophecize` run that can record the game and of its training read, where it bought it 5 to 25 minutes out: the last board a bettor can act on prices on sportsbook quotes 10 to 50 minutes old, at no added credit, and the game's training row reads the same quote. Since the morning quote of 2026-12-24 the later polls bought no props and 8 % of evening offers had a same-line quote (30 % before). The capture stays the game's closing line, so `Market CLV` of a row scored on that board reads near zero.
- Every row names a side its app sells: the model's where the app posts both, the posted one where it posts one. A row on a lone alternate rung named the model's side with no payout and no EV when the app sold only the other (670 of Underdog's 4,969 rows and 1,713 of Sleeper's 5,000 on one board); it now carries the sold side's chance, payout and EV. On held-out offers those sides read 3 points above their hit rate (the app's own price reads 5.6 above), none reaches an EV of 1, and the other offers price as before.
- A lone side priced under even is a pick kind of its own in the EV fit, keeps its own offer's price as its Win % and gives its player-market's curve no target. The board keeps both payouts of every offer (`Payout Over`, `Payout Under`).
- The cap of three lines a player and the even-pick multiple filter are gone from scoring: every posted rung keeps its row.
- Stored history is turned to the sold side where it kept the other payout (172,996 rows since 2026-10-05) and cleared of the rest (216,704) at the next `reflect`, after a copy to `history.pre_sold_sides.parquet`.
- The EV fit holds a pick kind's slope on the app's price to its mean over the app's strata, estimated at each fit, where a set prior pulled it toward zero, and no pillar's weight goes below zero. Favourites read 1.3 points low and the other side's long shots 3 high before; on 388,693 held-out offers Brier falls 2.69 [2.06, 3.27] ×10⁻⁴ and the picks return the same.
- On an offer the app sells both ways, the row names the side the fit values higher: the model's, or the other where its chance times its payout is the greater (12.6 % of 258,398 held-out two-sided offers). Named so, the sides valued at 1 or more say 1.022 and paid 0.981 [0.879, 1.087].
- History keeps the model's side of such an offer, priced at that side, and the side the board named in a new `Board Bet` column: Gate 2, Receipts, the live gap and the model-edge play score the model's own bets as before, and the pick and EV plays score the side the board named.
- Gate 6 holds each league's stars to what that league's stable stars keep of their form, measured on its training matrices at every report, where NHL and MLB were held to basketball's typed 0.95 and the NFL to 0.94. The references read NHL 0.972, MLB 0.946, NBA 0.947, WNBA 0.950 and NFL 0.936; none of the 19 cells the leg judges changes verdict.
- A league's season start is read off its game log (the last opening day after 60 days without a game) and its average team total is refit nightly by `reflect` from a year of the log, where both were typed by hand; the typed values stand only for a box with no log. NHL's total moves from 2.67 to 3.09, WNBA's 81.7 to 85.5, NBA's 111.7 to 113.2, NFL's 22.7 to 22.4 and MLB's 4.67 to 4.23. About 1.8 % of scored NBA rows, 0.5 % of NFL's and a handful elsewhere read one. Rows logged before keep the typed value and no model is retrained for it: the move shifts a shipped NBA, NHL or NFL model's raw output by 0.02 at most.
- The MLB props pull no longer buys the first-inning spread, one credit less a game at each of its fetches (ten on a historical one). It was bought to split the first-inning total between the teams and never did: each of the 16,660 book-and-team quotes checked from 2026 is half the total, and no model, price or simulation reads them. The first-inning game lines keep their spread quotes from the morning, spare-credit and `vigil` buys.
- `prophecize`'s time limit is 25 minutes, where it was 20: the first board of 2027-01-02, 22,824 offers with the lines the three-a-player cap used to drop, took 21 and was reported as a failure with every stage but the last done. Twice the limit still ends a hung run before the next hour's.
- NFL files nflverse publishes (player ids, FTN charting, Next Gen Stats, weekly PFR, injuries, season plays) all load through `nflreadpy`; the retired `nfl-data-py` is no longer installed, nor `fastparquet`, `cramjam`, `fsspec` and `appdirs` with it. Plays keep float64 where they were cut to float32, which moves four comp-profile averages by 3.3e-6 at most; no value moves otherwise.
- A posted game total or spread is read at how far its league's results scatter about the line (`consensus/game_line_spread.py`, refit nightly in `reflect`; an NBA total 17.9 points, a hockey margin 2.56 goals), where it was read at a spread as wide as the line itself: an NBA total of 220.5 priced 52 % to go over stood for 232 points and now for 221.4. A team's expected score in the archive moves 0.39 points in the NBA, 0.22 goals in the NHL and 0.28 runs in MLB on average, and its squared error falls in the NHL (0.085 [0.068, 0.103]) and MLB (0.090 [0.054, 0.125]); the other three cannot tell. Models read the new values from the next gamelog update and train on them as games are added; held-out prices move 0.3 of a point or less with Brier unchanged.
- An offer whose player-market draws no curve (34 rows from 2026-12-19 to 2027-01-02, all but one NFL, most on a served mean near 0) shows its own price, `Offer Fit Prob`, as its Win % and EV (0.81 to 1.00 on those rows), where it showed none. It is never a pick, a play or an entry's leg (`live_fit.playable`); on a replayed board of 16,683 rows no other price and no pick moves.
- The cut taken off an offer posted one way, where its board holds no offer of the app's league posted both ways, is the app's mean over the nightly EV fit's window (17.3 % on Underdog, 12.6 % on Sleeper), where it was typed (16.1 %, 12.6 %). No price moves on 205,214 settled offers over 30 dates, each of which had a pair beside it. A cut estimated per market was tried and priced lone sides worse.
- A scoring run keeps what two of its rules cut, and no price, pick or count moves. History stores the model's chance before its cut at 90 % (`Uncut Win Prob`; 1,036 rows of one board, 4 bytes each), and the unquoted offers the 15-point gate holds off the board go to `gated_offers.parquet` (90 of 20,711 offers on 2026-12-31, 67 KB), graded nightly in `reflect` and read by nothing else.
- No market's model probability passes through a level-and-slope map after its temperature (`prob_recal_platt`, `prob_recal_book_citl`): eleven served cells did, and serving takes them unmapped with no retrain. On 399,770 held-out offers the fitted price's Brier moves −0.005 [−0.015, +0.006] ×10⁻⁴, on those cells' 49,630 −0.010 [−0.075, +0.062], and the picks pay 0.948 against 0.942.
- The desktop Board shows every league's fourteen columns at 1440px, where the last 152px (Kelly, App gap, Cons Edge) ran off the right edge: cells keep 4px of side padding and each column the width of its widest value. Every themed grid loads Cinzel and Plex Mono in its own frame beside Spectral.
- A Tonight card's ring and pick count, and each mark of the offer dialog's context strip, open their words on a tap or Enter, as a phone Board card's ring does; they lived in hover titles, which a Tonight card's own button hid from the mouse too.
- Every remove-leg button, the phone Board's "more", the offer dialog's back, open and add, and the Board's snapshot popover carry a word for a screen reader beside their icon; each was named by the icon's code name.

### Fixed
- An NFL team's carries budget counts one passer. A team with no quarterback on the board left its backs every snap (10 backs since 2026-10-18 read 19.0 carries too high, now 1.0), and one listing two took both men's attempts off the run (3.4 too low, now 1.1 too high). On 4,882 held-out posted offers the projection's mean error falls 0.16 [0.04, 0.27]; the other 950 backs' reads stand.
- An NFL player's profile and comps read play-by-play and tracking data through the week before the game, where a finished game's training row read the whole season, its own game included. No served model reads those columns; quarterback comps do, so a board that follows games of its own week can move: over 16 Mondays by 0.01 points on average, 0.9 at most, with the error unchanged.
- NFL target projections stand as their model reads them. A team budget held eight targets a game back for unlisted receivers, who draw about two, so listed receivers were projected at 3.39 targets where they drew 5.19 (the model reads 4.80). Over 934 receiver games from 2026-10-11 to 12-31 the projection's absolute error falls from 2.55 to 2.12 and the whole curve's squared error from 1.952 to 1.632 (−0.321 [−0.378, −0.252]). Carries keep their budget, which earns its place on backs who may not play. No model reads the projection as a feature, so none is retrained.
- A pair direction nobody quoted is stored as `null` in `banned_combos.json`, not as a quote of 1.0 (320 Underdog directions), and the Modifiers page solves it from the first quote that isolates it. It still prices at 1.0, so no entry moves: the typical quoted modifier missed the three such directions later read in the app by 0.123 on average, 1.0 by nothing. Each pair has one key; 210 pairs had two, and a correction saved under the first never reached the price.
- The supersede test's Sharpe z (S3) uses the variance Memmel (2003) published; one term too many spread the z of two equal models correlated 0.99 to 1.1–1.7 where it should be 1, and turned the variance negative, read as z = 0, on 66 of 235 real retrain pairs. Seven of those pairs change side of the 1.645 bar (three lose the pass, four gain it); none of the 15 verdicts on record does.
- Gate 2's live metrics count the offers Receipts counts (`realized.settled_offers`): a prop whose line moved counted once at every line it had held, 44,133 of 186,659 rows in the 30 model cells over the 30 days to 2027-01-02. Two cells change state: NFL completions falls under the 200-offer floor (209 to 120, graduated to in test) and NFL tds clears (live skill −0.0002 to +0.0029, demoted to graduated).
- The NBA's corner and above-the-break threes carry their own names, as the source's header and the WNBA have them: each read the other's column, in the stored seasons and in the comp weights fitted on them. Seasons and weights are renamed together, so the same shares keep the same weights and no price moves (1 of 3,546 comp lists differs, by rounding at its radius). A zone's points per shot is zeroed on its own attempts, where mid-range and above-the-break read the corners'.
- The NBA and WNBA logs keep the same games, those of a minute or more, by one constant: the WNBA also dropped a game of exactly 60 seconds. The NBA's 637 one-minute games stay (each ran 60 to 89 seconds by the play-by-play; a shorter one reads 0).
- A sportsbook that posts a total and no spread is left out of the two teams' expected scores, where it counted as a pick'em and pulled both toward half the total (770 of 9,944 NHL book rows, in 106 of 118 games since 2026-12-17; 11 rows in the NBA, 6 in the NFL). A true pick'em is read as one, with its price (19 NBA rows, 27 NFL), where it was taken for no spread.
- The correlation cache counts each game once: a warm start rebuilt the latest cached date on top of itself, and the NFL's table held one week twice (48 of 464 team-games, pair correlations off by 0.02 on average). Each cached team-game names its game; a cache written before that is built again at the next `meditate`.
- Receipts' By side table and the nightly realized-by-side file count a game line under the side it names (Under, Away, Home); every one counted as an Over.
- A zero-heavy count's line of exactly 0 takes half of the whole zero atom as its push; it left the gate's mass whole (0.434 under where 0.259 is right). No prop on record was posted at 0.
- A shipped cell with no model file says so in the log, and a model file no `stat_meta.json` cell names is not served (default-deny). Neither case exists on either box today.
- A hurdle row whose model mean is 0 keeps its cell's gate instead of taking a gate of 0 through a divide by zero.
- An NFL sum the books left unpriced takes its parts' archived means in training, as the other leagues' do; it always read 0, which the quote resolver takes as no number. A row built from now on gets one for about half of `qb yards`' unquoted props. No board row read the 0.
- The NFL's first downs come from the play-by-play's own flag. The count wanted more yards than the distance, so a gain of exactly it was missed: 2,358 quarterback games since 2021 move, by +0.9 on average (2026 from 4,830 to 5,306). Stored games take the period store's count at the next `reflect`; the unpriced `first downs` keeps the old count in its old rows. On 1,017 held-out quarterback games passing first downs' error falls from 2.98 to 2.91 and its bias from −0.88 to +0.12; no app has posted the market.
- A receiver's man and zone yards per route run are his own. Both read his overall rate, so the two differences from it were 0 on 93 % of rows. Each `meditate` now reads a stored NFL matrix's FantasyPoints columns again, so a changed column reaches its old rows too. On 24,682 held-out receiver offers the error falls 6.1 [2.1, 10.1] ×10⁻⁴ of a standard deviation and Brier is level.
- The play record grades a game line at its own price: it multiplied an Underdog game line's decimal price by the pick'em baseline again, so `ev_edge` read 6,690 legs at +75 % a leg over the trailing 90 days where 432 legs at −3 % is right (`ev_rank` +7 % against −4 %, `model_edge` −7.5 % against −9.2 %).
- A combined market reads a fitted dispersion where the cell's stored CV is exactly 1: it priced such a player as Poisson (0.423 under where 0.485 is right). No fitted cell holds a CV of 1, so no price moves today.
- The skew-normal's log-CDF comes from `torch.special.log_ndtr`: its second derivative was infinite in float32 9 to 11.5 deviations into the left tail, and a fit that met one could stop early, and past 11.5 the value was flat at -69.8 with no slope. Two refitted cells price the same, so no model is retrained for it.
- Small training records read true: a model file's `Over%` is a share of the confident rows (6 of 67 files held more than 1, one 169) and its empty `r_book` key is gone, a file without a spread or zero rate no longer writes zeros over the stored ones, the nominee ledger stamps UTC, and a zero-inflated cell that never saw a zero fits its blend weight on the gate it applies. No price moves.

## [5.1.0] - 2026-12-31

### Breaking
- `sportstradamus.spiderLogger` is `sportstradamus.helpers.plain_log`: same logger, handlers and uncaught-exception hook under a snake-case name. A script importing the old name must be updated.
- `dashboard/slip_engine.py` is `strategies/slip_engine.py`, and `NFL_REGULAR_SEASON_WEEKS` lives in `helpers.config`: the bettor ledger no longer imports the dashboard and NFL stats no longer import a collector.
- `tail-scorecard`, `realized-replay`, `play-replay` and `feature-parity` are commands of a new `sportstradamus report` group; they left `admin`, which keeps archive and data maintenance.
- One spelling per option. Date windows are `--start` / `--end`: `report play-replay` and the `dashboard_pillars`, `entry_recheck` and `entry_audit` scripts (were `--since` / `--until`), `simulate validate` (was `--from` / `--to`), `report realized-replay --live-start` / `--live-end` (were `--live-since` / `--live-until`). Output paths are `--out`: `admin merge-archives`, `comp_feature_stability`, `optimize_comp_weights` (were `--output`).
- Removed: `scripts/reset_stat_structs.py`: asked for every league it rebuilt only the NFL, its seasons stopped at 2025, and no command, doc or job named it.
- Removed: `strategies.kelly.joint_kelly_portfolio` and `KellyCandidate`, which nothing called, and with them the `cvxpy` dependency.
- Removed: `admin backfill-history-eras` and `scripts/backfill_history_eras.py`: nothing read the `history_eras.parquet` it wrote.
- Removed: the names `sportstradamus.strategies` re-exported (`construct_entries`, `fractional_kelly_stake` and five more); nothing imported them there. Import each from its module.
- Removed: `fetch fp import-curl --weekly/--season-long`, the catalog field `weekly` and the cadence column of `fetch <source> list`: `run`, `backfill` and `season` fetched both kinds alike.
- Removed: the catalog fields `method` and `json_body`, and the method in `fetch <source> list`, `run --dry-run` and the run report: every collector request is a GET.
- A slip's bankroll and stake are `Decimal` from the bankroll widget to the saved file: `user_slips.parquet` and `user_slips_settled.parquet` hold them as `decimal128(12, 2)`. A file with float columns reads as the same amounts and is converted by the next save, delete or nightly archive.
- `sportstradamus.training` re-exports nothing; import each name from its own module. `prophecize` and `reflect` no longer load torch and the training command at import, and `meditate`'s `UserWarning` filter and numpy divide/invalid silence apply only inside `meditate`. Every command now prints a Python stack when a native library kills it (`faulthandler`, enabled in `sportstradamus/cli.py`); only jobs that imported the training command had it.

### Added
- `admin backfill-gamelog --dry-run` counts the rows and games a run would fill; it fetches and writes nothing.

### Changed
- `prophecize` reads the board's consensus and reference lines in one archive read a slate (`Archive.get_slate_lines`) and matches a game's legs to their board rows once a game; the board is the same, the line read about a sixth of its time and the partner lists under half.
- Receipts' Edge captured header tip says what the number is, the share of the claimed edge that came true on the legs a sportsbook priced; its formula no longer reproduced from the Hit and Model columns beside it, which count every leg.
- Lab Diagnostics' Simulation health checks show Status, Check and Detail alone on a phone; seven columns left each word a letter or two a line.
- Receipts' entry simulator keeps Flex, Sleeper and Estimated payouts in an expander under its table, and Lab EV Fit keeps the weights' standard errors in one under its table and the play record's dates and bounds in two; every column at once ran each table off its right edge.
- A blank cell prints a dash, as the Board's does, in Lab EV Fit's two tables, Lab Training's tabs and Diagnostics' Game line replay; each printed "None". Their rates now show two decimals throughout (37.50%, once 37.5%).
- Lab Training's Ship gates tab shows Gate 4's statistic and its bar (`g4_pit_ks`, `g4_pit_ks_max`), which `model_stats.parquet` held and the tab left out.
- Lab Training's lifecycle funnel and Lab Correlations' pair matrix drop the empty band above and under each, plotly's room for a title and an axis neither has; above, each keeps the height of the chart toolbar.
- Receipts' backtest chart draws its four strategies in the chart palette (slots 6, 1, 5 and 3); one line was the brand gold, which is never a data mark.
- Nine reference lines on Receipts' and the Lab's charts take the gray token; they were plotly's keyword `gray` (#808080).
- Lab Diagnostics' Skill bars keep a red or blue step at zero skill; the ramp's cream middle read as a missing value.
- Receipts' running-units chart labels days on a window of a month or less (each day up to ten, then each week); it ticked by month alone, so a one-week window showed no date.
- The worst-month label on Receipts' running-units chart is set in `theme.RED_TEXT`, the red that clears AA at small sizes; its dot stays `RED`.
- The Receipts hero's rule kicker is a tab stop, so a tap or a Tab reaches the rule's wording its hover title held; the Lab's section notes and what its charts leave out get the same route through the shared section heading.
- The four icon-only download buttons (Receipts, the entry replay, Lab Diagnostics, Lab Correlations) say what they export in a text label beside the icon, which a screen reader reads.
- The themed grids rerun the page on a row click alone (`update_on`), no longer on every sort and filter, and state their own `autoSizeStrategy`; streamlit-aggrid's deprecated `update_mode` and `fit_columns_on_grid_load` are gone.
- A league with no game-line model file logs a warning when its games are priced.
- A game-line tilt the optimiser cannot fit logs a warning naming the game.
- The confirm walk prints the cause when a read-back leg fails closed on an unreadable file.
- The sweep board's `code_rev` comes from `helpers.provenance.git_sha`, the stamp every other artifact uses; `git_sha` asks git in the package's own folder, so a job started outside the checkout no longer stamps "unknown".
- `double_poisson.py` clamps phi to `helpers.distributions`' `DP_PHI_FLOOR` and `DP_PHI_CEILING` instead of its own copies; the centered SkewNormal docstring states the 0.99 skew bound the code applies.
- The parlay history's upsert and read, the book stamp and the settled-slip archive stack frames through `helpers.frames.concat_rows`: same stored dtypes, no pandas concat `FutureWarning`.
- Serving and the volume head find a model pickle through `helpers.io.model_pickle_path`, as training does.
- The odds archive runs its schema upgrade once per schema version (a `schema_version` table it stamps), not on every connect; an unstamped archive is upgraded and stamped on its next writable connect.
- Small red text on a panel (Tonight's locks-soon kicker, a stat strip's losing delta, a floating slip's Under letter) takes a new `theme.RED_TEXT` token, `#E7555A`: 4.69:1 on the surface, where `redColor` is 4.31:1 and AA asks 4.5. `redColor` stays for marks, fills and large text.
- Tonight cards and the phone Board's offer cards are edged in the border token; they wore `#3a3450`, a purple from the mock-up that DESIGN.md does not hold.
- The offer dialog's line slider draws the app line, its knob and label, the projection mark and the boost notch in the text token; they were pure white.
- The star map's four colours of its own are theme tokens: a slip star's caption is the text token (was `#C7CEDA`), a lens star the fit did not price is `GRAY_SECONDARY` (was `#5f6b80`), and the two team tags are the diverging ramp's light warm and cool steps (were `#e2909b` and `#8ea6c9`).
- Streamlit's Deploy button and its other developer options (rerun, clear cache) no longer show: `.streamlit/config.toml` sets `[client] toolbarMode = "viewer"`. They showed on localhost only.
- Every Cinzel label in the theme and the custom components is at least 11px: kickers, stat-strip and kicker-stat labels, the Tonight card kicker, the offer dialog's stat names, the phone card's alt tag, the astrolabe's labels, the line slider's side marks and the Receipts hero's labels ran from 9 to 10.5px. The astrolabe's label column widens to keep ALL HIT on one line.
- A note that lived in a hover title alone opens on a tap or a Tab too: a hinted section heading, a titled stat, the empty-state eclipse, a chart's seal and its legend glyphs take focus and print the title under themselves while they hold it.
- Margins, paddings and gaps in the theme stylesheet, the page chrome and the four custom components sit on the 4 / 8 / 12 / 16 / 24 scale: each off-scale value moved to the nearest step, a tie to the smaller, except a button's padding, which took the larger.
- A phone Board card keeps its open and add buttons at its right edge: a long strip wraps inside the card, where it used to push them onto a row of their own.
- The Games hero leaves out a Total or Spread no book has posted, where it printed a dash over the forecast panel's own figures.
- The Games win bar parts its sides with a gap, and the away side takes the text token's neutral where the two team colours are close (two reds read as one bar).
- Desktop Board grid: a game line's Market cell is blank (its label already names the market), League is hidden while one sport or one league is chosen, the Move trace is drawn 48px wide in a 120px column, and the grids' text cells load Spectral inside their own frame.
- The offer dialog's charts draw the offer's line, the projection point and its label in the text token, not pure white.
- Games hero and forecast panel, the phone slip dock and the Receipts ticket rail keep to the 4/8/12/16/24 spacing steps, and the ticket rail's corners to the 4px radius.
- Tooling and plain libraries move to their current releases (pytest 9.2, pytest-xdist 3.9, mypy 2.5, playwright 1.66.1, pyyaml 6.0.5, idna 3.22, urllib3 2.8.1, matplotlib 3.11.2, altair 6.4, optuna-dashboard 0.21, nba-api 1.12, click 8.5); playwright's hand tools need `poetry run playwright install chromium` once.
- numba 0.68.1 and optuna 5.1: simulated games and the seeded searches reproduce exactly, the search now naming the independent TPE that optuna 5 stopped defaulting to. lightgbm stays at 4.6.0 and nflreadpy at 0.1.5; the reasons sit beside their pins.
- ruff 0.17.8, its one new rule (`PLR0917`, positional parameters) ignored beside `PLR0913`; the lock drops cvxpy and its solvers; CI's secret scan is gitleaks-action v3. pyarrow stays at 23.0.1: 26 will not import under NumPy 1.

### Fixed
- `prophecize`'s history stage holds about two whole copies of the year of history at its peak, where it held about six: the upsert sorts and dedups the thirteen columns it decides on and takes the surviving rows once, the stored frame is let go as soon as its rows are concatenated, and the read hands back the gigabyte of decode buffers pyarrow keeps after freeing them. On the 1.43M-row file the stage peaks at 3.0 GB, down from between 5.5 and 6.4 GB, and writes the same bytes; the production box's kernel had killed every run at that stage on 2026-12-31, after the board was published and before the history file, the ledger pool and the entry replay board were written.
- Lab Diagnostics' interval coverage reads a zero-gated count or gamma row (ZINB, ZAGamma) from the mean before its gate; it took the stored after-gate mean as that base and so counted the gate twice. On the last 90 days' 8,914 gated rows coverage at 50/80/90% reads 86.4/98.1/99.8%, was 79.3/89.7/95.6%; other rows are unchanged.
- `prophecize` shows the warnings its feature build raises (`model/serve.py` `match_offers` hid them all); the two a full board raised are gone at their source: an NBA game whose injury sheet lists nobody out, and a ladder rung whose side the app does not post.
- `ship config --model-stats` / `--live-metrics`: a typed path that names no file is refused; under `--branch main` it once read as nothing graduated and demoted every `shipped: main` cell.
- `bet ledger-commit` on a board over two hours old answers in one line (run `prophecize`) and exits 1; it ended in a traceback.
- `report realized-replay --league X` replaces only that league's rows in `realized_replay.parquet`; it left the file holding X alone.
- `scripts/run_job.sh` takes its lock folder from `SPORTSTRADAMUS_LOCK_DIR`, the name `helpers/locks.py` reads; under its own `LOCK_DIR`, setting either left the shell and Python locking different files.
- `backfill_historical_odds --check-all` logs a bought date as `YYYY-MM-DD`, as every other run does, so a date is not bought twice; an older resume log is read in either format and rewritten in the one, atomically.
- `bankroll.parquet`'s `n_entries_pending` counts the slate's committed entries the trajectory still holds unsettled; every row had carried a placeholder 0 (rows written before stay 0).
- `prophecize --contest-variant` help no longer names a `bet pickem` path through `prophecize` or a 2-3 / 4-6 leg split the pools do not have.
- A job's Healthchecks ping carries a `notes:` line from the run's NOTE lines (`scripts/stage_summary.sh`): `prophecize` counts there the captures it could not write (lineup, weather, injury, Underdog poll), which were only an ERROR in the log, and `meditate`'s ship-gate warnings show there too. Neither changes the job's exit status.
- `fetch fp|ctg|savant run` (and `fetch fp backfill|season`) exits non-zero when every endpoint comes back empty and none holds rows on disk, so a lapsed login no longer passes as a green `fp fetch` stage; empty replies for an NFL week not yet played still pass.
- A non-200 from Sleeper's lines or games feed fails prophecize's `score Sleeper` stage, as a timeout does; the stage used to pass with an empty Sleeper board.
- `reflect` says "failed" for a grade or settle stage that failed, in its closing line (once "Parlays: None resolved.") and in a `failed` list in `resolve_meta.json`, which it now writes even when the history grade fails; Lab Diagnostics warns under its timestamp.
- `fetch fp import-curl` refuses a curl that is not a GET; it used to record a POST and its body, which `run` then sent as a GET.
- `fetch fp|ctg|savant run --refetch` (and `fetch fp backfill|season --refetch`) keeps the stored snapshot when the reply is empty, and records the reply as `empty`; it used to write the empty table over the rows.
- A blank `Win Prob` scores as missing in the Brier skill scores and the Murphy decomposition; `Model EV` no longer stands in for it.
- Lab Diagnostics' interval coverage draws a SkewNormal prediction from its own curve (sigma, served skew, gate), where it read a Gamma with sigma as the shape.
- Adding a leg from the offer dialog's Correlated tab redraws the page, so the slip's count on the phone dock reads the new slip at once; the dialog comes back on that tab.
- Receipts' Edge captured reads the hit, model and book rates on the same legs, those a sportsbook priced; it set every leg's hit rate against the book rate of the priced ones.
- A leg no sportsbook prices has no consensus edge: it is out of the strategy backtest's pool, where it passed as a coin flip at any payout over 2, and its Cons Edge cell on the Board reads a dash.
- The astrolabe's Lift and Edge legend dots take the color of the arc and the bead they key, red below zero; Lift was always gold and Edge always green.
- The astrolabe's sparkles peak at 0.7 opacity, DESIGN.md's cap for a twinkle; they reached 0.8.
- The starfield no longer shows behind the Games forecast panel's scores and chances: the panel takes the page's ground, as a table does (DESIGN.md §3, never behind a stat grid).
- A slip float that fails to open says why under its buttons: no picture-in-picture in the browser, not allowed for the page, a tap that had expired, or the browser's own message; it said "This browser can't float a slip" for every cause.
- The Games star map says in one line that it did not load when the Plotly script cannot be downloaded; the frame was blank.
- Receipts and Lab Correlations warn under their timestamp when the nightly run failed a grade or settle stage, as Lab Diagnostics does; the fresh timestamp alone read as up to date.
- A Receipts ticket shows cents on a stake or return under $10; whole dollars read a $0.40 stake as $0.
- A screen reader hears a name, not an icon's code, on the phone slip dock's toggle, the Games lock toggle, a phone Board card's Detail and Add buttons and the shelf's View, Edit and Delete; each still shows its icon alone.
- Receipts by-side ROI heat cells: text clears 4.5:1 on all four fills (it ran 1.96 to 4.15). The two light fills take dark text; the two strong fills move one step deeper on the diverging ramp, where the light text clears it.
- A phone Board card's Kelly and projection (app gap on a line) open under its EV ring on a tap or Enter; they sat only in a hover title, which a phone never shows.
- The shelf's Edit and a game script's Load take a second press over legs not yet locked, as Delete does; each replaced them without a word. A reopened slip says "Editing a locked slip" beside its lock.
- The Board's sort, search and filters are still set after a look at another page; each reset on the way back. The Win % and EV range sliders still start over.
- The offer dialog's context strip sets a lean against the bet (team total, opponent defense) in the lighter red that clears 4.5:1 on a panel.
- A weekly simulation refit whose pilots' leans carried nothing is refused and the held table stays; it wrote a spread that was not a number, or one from a division by zero.
- Every MLB statsapi read (schedule, teams, box score, players) gives up after `REQUEST_TIMEOUT_S`; a hung MLB host held the board run and the nightly update for good.
- A hockey side with one listed goalie (a new team before anybody has been in net for it) is simulated with him as starter and relief; its game raised `IndexError`.
- The NFL loaders (player stats, snap counts, schedule, the FantasyPoints loader's play-by-play aggregates and id table) read only a network or file error (`OSError`, or a transfer cut off mid-file) as no data; a changed column or a mistake of ours raises instead of passing for an empty week. The season play-by-play, Next Gen Stats and player-id downloads behind the NFL season aggregates follow the same rule.
- A dobbersports game page the NHL update cannot fetch raises an error naming the page; it raised `TypeError` from the date parse.
- A failed read of the NFL schedule behind the comp and FantasyPoints week lookup raises; it answered week 18 of the season for every date until the process ended.
- An NFL backfill over rows of another season no longer moves `season_start`: each row is parsed from its own season's files, and a 404 is read as "not published yet" only for this season's.
- The replay keeper (`simulation/monitor.py`) and the NFL update's first rows no longer take a column's type by pandas' rule for an empty frame in a concat, which pandas 3 changes; the frames written keep the types they had and the FutureWarning is gone from both.
- The short-line drop on yards markets exempts only a real "A vs. B" matchup, not any name with "vs" and one more character.
- The two-part CDF correction raises on a positive value whose role and position group the blob never fitted, where it returned unset memory.
- Training no longer stops on a test set whose settled rows all went one way.
- `model_stats` fills `ece_equal_mass`, `ece_null_bias`, `ece_debiased`, `g1_ci_lo/hi` and `g1_ci_lo/hi_oracle`, blank until now, from the gate layer's values.

### Removed
- `CookieClient.post` and the collector client's JSON request body: no catalog entry has been a POST since `import-curl` began refusing them.
- The simulation's readers for weekly tables older than football's layout 4 and basketball's 6, for a table with no layout stamp, and for a stored game from before score windows; both boxes hold the current layouts.
- `--confirm`'s league activation guard, empty since MLB and NHL went live.

### Security
- A guard test pins why CI's audit may ignore the LightGBM SHAP advisory (GHSA-fhjh-xqqj-cjf5): only `training/shap.py` imports `shap`, and no module asks a booster for contributions.

## [5.0.0] - 2026-12-28

A cleanup release: nine review passes over the whole codebase and new permanent gates. Major
because imports move (the five largest modules are split, with no re-export bridges), three
`Stats` methods now require `date`, and several failures that passed quietly now raise.
Model outputs are unchanged: the training, scorecard, sweep and stats parity harnesses
reproduce the pre-release results.

### Added
- `scripts/check.sh --full` gates on mypy (every module outside the ratchet list in `pyproject.toml`), vulture dead code and ruff's security rules; CI adds gitleaks, pip-audit and a pinned skip list (`tests/ci_skips.txt`).
- A `DeprecationWarning` or `FutureWarning` raised from our own modules fails the test that reaches it.
- `[tool.mutmut]` and CONTRIBUTING "Mutation runs": the payout and entry-pricing arithmetic, 964 of 1,050 mutants killed.
- Two guard tests: the package imports only modules the main dependency group declares, and no module reaches another module's underscore name.
- `/deep-clean`: the owner's code and UI checklists as a whole-repo sweep to run before a major version (`.claude/skills/deep-clean/`); `/tidy` stays the pass over one diff.
- Closed-form tests for flex contributions, void repricing and Combo quotes, and each distribution family's price against scipy.
- Constellation stars sit on their drawing: a busy game's extra stars trace its lines, and 80 templates' line-work was redrawn to follow the art.
- Entries holding a game line carry an EV at the app's posted prices, in the search and on the slip, so one can be a game's best entry.
- The slip shelf's Float slips toggle floats a locked slip's summary over the Underdog or Sleeper app in a picture-in-picture window.
- `meditate --sync` pulls from prod, trains and pushes; in a terminal `meditate` draws a live view of the run with an ETA.
- NHL first-period and MLB first-inning and first-five game lines settle from play-by-play.
- Full-game forecasts, simulated early lines, and quote-based game-line and Combo pricing for Underdog and Sleeper.
- Underdog game-price captures include alternate spreads and totals with their observation times.
- Nightly game replay grades each pillar with shared Brier and pooled weekly top-decile returns by market.
- Team, matchup and game lines are four-point diamond stars on the constellation; the Board's phone cards and the offer-detail header show the player's headshot.
- The Games forecast reads as a scoreboard with a win-chance bar and the Games hero no longer overlaps its glyph on a phone.
- The nightly replay keeps each new game's simulated read of every posted pair of two players.
- Stories read the game simulation: the case and the dek say which way the game must go, in at most 25 and 20 words with no figure, and the dashboard shows the chances beside them.
- Each game script on the Games page loads its preset into the constellation again and its menu shows only the headline.
- The game simulation, pillar 3 (`simulation/`): the NFL's games played 10,000 times give
  each player offer `Sim Prob` and `Sim Mean`, weighed by the EV fit; `simulate` reports a
  game, a slate and the validation under the league's art (the NFL's field goal).
- Lab Diagnostics' Pillars section: each pillar graded nightly against the app's price
  (`blend/pillar_scores.py`).
- `ship priced` prints `deff_player`, the player design effect, beside each interval.
- MLB pitch counts per player-game from Savant's game feed (`stats/mlb_pitch.py`), and inputs
  built on them (`stats/mlb_profile.py`): pitch-level rates, leash, lineup spot, platoon
  splits and the opposing lineup's rates against the pitcher's hand.
- Odds backfill, a `reflect` stage: buys odds history with the credit cycle's leftover,
  newest date first. `odds_budget.backfill_allowance` grants it on the cycle's last day only
  (balance above the governor's reserve and a day of broad runs);
  `backfill_historical_odds` gains `--surplus-only` / `--newest-first`.
- `backfill_historical_odds` `--key-name` / `--dates-from` / `--props-only`: fund the paid
  calls from a named creds entry, seed game-dates from an archived market, skip the
  sport-level game-line call; the NFL combo markets (`yards`, `qb yards`) are mapped for
  the Odds API, so live `confer` polls 12 NFL markets.
- `fetch fp season`: one split request per tool pulls a whole NFL season, postseason
  included, halving on the API's row cap; ~200 calls a season instead of ~1,300.
- NFL FantasyPoints Tier 1 batch: passing-situation splits (QB), pace ×2 (team + faced),
  OL lineup-combos units, and the raw-count wins (xTD, RYOE, red-zone carry shares,
  end-zone attempt rate, xYards) — 47 recipe outputs, 4 catalog entries, `ybc` revived.
- Games constellations draw their template's art beneath the stars: a faint light-blue
  drawing on 99 of 101 shapes, with a credit line for the CC BY game-icons.net art.
- Dashboard slips price the apps' pair rules (`current_pair_modifiers.parquet`): a
  refused pair prices $0, blocks Lock it in! and crosses its stars.

### Changed
- The five largest modules are split along their seams, outputs bit-identical on a parity harness: `training/pipeline.py` (5,251 → 807 lines, 17 stage modules), `training/scorecard.py` (3,185 → 643, gates in `training/gate_*.py`), `stats/base.py` (2,975 → 2,029), `training/model_strategy/sweep.py` (2,566 → 714, `sweep_*.py`), `stats/nfl.py` (2,083 → 1,252). No re-export bridges: a moved name is imported from its new module (`docs/ARCHITECTURE.md` §Package Map).
- The gate functions, ship-gate thresholds and bootstrap helpers other modules import are public names (`gate6_legs`, `SHIP_GATES`, `bootstrap_mean_ci`).
- Every name another module or a test imports is public: 277 lost their underscore, and so did eight modules (`strategies/ledger_{bankroll,selection,settlement,store}.py`, `training/group_conditional_cdf/pipeline_steps_*.py`). `training.hyperparams._BoundedResponseFn` keeps its name because saved models store it.
- Tests drive public functions, pipeline stages and commands instead of private helpers.
- CLI spellings: `ship graduation --model-stats` / `--live-metrics` (was `--model-stats-path` / `--live-metrics-path`), and `--out` (was `--output`) on `admin backfill-history-eras` and `admin backfill-live-metrics`. `reflect --league` takes one of the five leagues.
- `Stats.get_stats`, `get_volume_stats` and `check_combo_markets` require `date`; `base_profile`, `profile_market` and `get_depth` read today when called, not when stats was imported.
- Failures that passed quietly now raise: a malformed meta file, a collector source answering 1xx or 3xx, an unknown FantasyPoints file kind, a two-part frame without its row contract.
- Time zones come from `zoneinfo`; the owner's zone is `helpers.config.OWNER_ZONE` and the game day's zone `simulation.inputs.GAME_DAY_ZONE`.
- Ruff enforces 32 rules it ignored; the ignore list holds standing decisions only, each with its reason.
- `lightgbm`, `optuna`, `matplotlib` and `altair` are main dependencies, since `src/` imports them; pandas' floor is 2.2.
- Story headlines are composed from an entry's legs in each league's own stat words, teams read by nickname, and story text is plainer; a sample of stories is logged with its legs.
- A story's most prominent player leads it on either side: the rule that an Over leads only a shootout or a blowout is gone.
- Two players' correlation mixes the pair table with the game's simulation, by weights refit nightly on how each has done.
- Game scripts are families of tightly correlated entries, game lines included, and load only entries worth 0.95 a unit or more.
- The constellation gives each game-line question one star, its highest-EV side, draws strong correlations bolder, and previews on hover only the ties that help.
- The constellation draws a line for a correlation of 0.1 or more (was 0.05) and seats its stars so the strongest lines follow the drawing.
- A game's entry pool holds up to 4 legs a player, 24 a team and 40 a game (was 2, 12 and 24).
- Entries show EV alone; Model EV stays on leg details and on slips saved before EV existed.
- Story anchors, the edge line, Lab Correlations and the entry record read the fitted win chance.
- `meditate`'s hyperparameter trials run about 13 % faster: torch shares LightGBM's 8-thread cap.
- `vigil` no longer buys the books' alternate game-line ladders at the close, to save credits.
- The dashboard drops its explanatory notes and hints on Games, Tonight, the Board, the slip, offer details and Receipts; empty states say only what is missing.
- `prophecize` about half as long, same board: team lines read once a run, the offer
  details, theses and stories built off one index a board, cached name and price inversions,
  Underdog's scrape beside Sleeper's scoring.
- Cron runs one job per cadence, each as named stages (`helpers/stages.py`): `prophecize`
  hourly (20 min limit), `confer` (10 min), `reflect` nightly (3 h), `meditate` weekly by
  hand (8 h); `close-lines` is `vigil`. A failed stage is named in the job's alert and the
  stages after it still run. The ledger commits inside `confer` off the board run's scored
  offers; the odds backfill, Fantasy Points, Cleaning the Glass, gate-status and headshot
  jobs are `reflect` stages; `export-line-movement` is gone.
- The Board's Projection is `Fit Mean`, the mean of the fit's distribution: the pillars'
  distributions pooled by their earned weights and pinned to Win % (`blend/fit_curve.py`);
  the detail's Model tab draws that curve.
- `ship sweep` / `--confirm` pick a priced cell's recipe on priced rows (rule PR-1,
  `model_strategy/priced_select.py`); `--min-model-weight` and its blend-weight floor are gone.
- `admin backfill-nhl-gamelog` is now `admin backfill-gamelog --league NHL`; `--league MLB`
  fills the MLB pitch columns a season at a time, resuming where a stopped run stopped.
- A withheld cell's props that a sportsbook quotes serve the book consensus instead of leaving
  the board (`prediction/scoring.py::match_offers`).
- Gate 1's ship CI resamples game dates; the row bootstrap's interval decides when its upper
  bound is higher.
- `trim_matrix` reads the line, never the outcome: the `Result` band and the over/under
  balancing that cut stars' big games from book-less cells are gone (lever T, branch `lever-t`).
- Training's SkewNormal push probabilities use the cell's `step`, as serving does.
- Gate 1 and the blend-weight fit count sportsbook quotes only: a cohort priced only by
  DFS platforms is the new `pickem` provenance class (a real line, trim-protected, not
  book evidence), so a DFS-only cell is book-less and ships on gates 2–6 at weight 1.0.
- Training-matrix trim floor 15,000 → 20,000 rows (`pipeline._MATRIX_TRIM_FLOOR`): the six NFL
  WR/RB/TE cells the balancing was cutting keep 2.4–5.8k more rows (+14–41%); every league's
  matrices keep more unquoted rows from their next persist on.
- NFL models retrained on the Tier 1 FantasyPoints feature set and the gamelog-keyed
  training population (every NFL matrix rebuilt cold, play-by-play stats recomputed): 11/20
  ship (12/20 after the 2026-09-27 trim-floor retrain), the nine failing cells
  `shipped: "withheld"`; verdict in
  `docs/handoffs/model_improvement_track.md` §10, recovery plan in
  `docs/handoffs/nfl-ship15-recovery.md`.
- Games constellation stars sit on their template's drawing; a narrow shape's extra stars
  spread across the team's half.
- Games star click ~0.9 s → ~10 ms: the star lights before the server answers (~0.25 s),
  and quick double clicks both land. Pair maps prebuilt once, one script run per click,
  Streamlit's post-run full GC off and websocket compression on (`.streamlit/config.toml`).
- Games astrolabe always shows, at rest below two legs, and sweeps between prices; lens
  changes fade and glide instead of stuttering.
- Dependency bumps: optuna 4.9, shap 0.49.1, mypy 2.3, playwright 1.62,
  optuna-dashboard 0.20; CI actions checkout/setup-python to v7. The Optuna 4 move
  swaps the sweep's journal storage to `JournalFileBackend`; existing journals resume.
- torch stays at 2.9.1 — lightgbmlss 0.6.1 caps it below 2.10.
- numpy stays below 2.0 — the centered SkewNormal hessian overflows float32 and
  numpy 2 moves where that stops boosting.
- Parlay history is now one parquet per game date (`data/runtime/parlay_hist/`);
  prophecize and reflect rewrite only the days they touch instead of the whole
  multi-million-row file (43% of a warm prophecize run, line-profiled). The old
  single-file store self-migrates on the first run; parlays now share the
  history parquet's 365-day retention.

### Removed
- Dependencies nothing imported: `pytz`, `line-profiler` (and its decorators on nine production functions), `h5py`, `scrapeops-python-requests`, `protobuf`, `sphinx-pdj-theme`, `sphinx-pyproject`.
- Dead code in every package, with the tests that covered only it: `scripts/model_calibration/test_model_weight.py`, `fit_distro`, the group-CDF `StrategyConfig` dispatcher, the `Stats.parse_game` hook, `collector_snapshots.load_asof`, unread stats attributes and training arguments.
- Two job logs tracked by accident (`logs/2026-05-07/`).
- CLI options that did nothing: `fetch fp run|backfill --no-cache` (and the request body behind it) and `fetch fp import-curl --response-format`.

### Fixed
- A click on a row of the desktop Board opens its offer and offers it to the slip again; it had done neither since Dec 24, when the Starts countdown joined the grid. A second click on a closed offer's row opens it again.
- Receipts grades a settled game line on its own result and pays it at its posted price, in every table and in the strategy backtest: over the default dates the recommended legs read -8.4% (was -7.0%) and all posted sides -10.3% (was -1.5%).
- A Tonight card opens its game in the running session, so the slip, the bankroll and the phone layout survive the click; with a slip held, the card and the Games picker open the game they name.
- The slip saves once on a double-clicked lock, takes a leg once, and asks for a second press before a locked slip is deleted; locking, clearing, deleting and a repeated leg each say so.
- The phone dock shows the page's own change at once, stays on a page that stops early, and shares one bankroll with the sidebar; a Combo quote reprices its bar.
- A partial slip with no recorded payout reads a dash, not $0; a reopened slip or loaded script says how many legs it lost.
- Every one-choice switch keeps a choice lit, and the Lab's cell filter and an offer's opponent filter survive a page change or a rerun.
- Pages with nothing to show say what is missing, and a machine with no data tree names the missing file and the commands that write it.
- Lab: the Modifiers rows and armed save belong to their slip, its picker lists every locked slip and saving a pair says when it fills in the unquoted direction; each ship gate states its own pass mark; Correlations loses a cell filter and a note that did nothing.
- Keyboard and screen reader: the star map, line slider, alt-line rungs and float buttons work from the keyboard with a visible focus, headings, marks and icons carry names, reduced motion is honoured, and icon buttons have a 26-pixel target.
- `sportstradamus dashboard` exits with Streamlit's status.
- A bad command-line argument is a usage error that says what to pass, not a traceback: `reflect --league`, `bet kelly --bankroll`, `bet pickem --date`, `fetch fp import-curl`, `admin merge-archives`, `ship config --meta` and `fetch … verify --catalog`; `bet pickem` with no pool or board names the missing file.
- `ship config --prune --dry-run` lists what the real run would prune; it read the file the dry run had not written.
- The story build takes no median of a team with no total, so prophecize logs no `Mean of empty slice` warning.
- `simulate game AWAY@HOME` with no `--date` reads today in the game day's zone, not off the box's clock.
- A one-league `model_stats` send stops when a new bool or int column cannot be left empty on the other leagues' rows.
- One Underdog alternate-line block page costs that market's rungs, not the whole board.
- A collector source answering 1xx or 3xx raises at once instead of sleeping through its backoff into a `TypeError`.
- A malformed snapshot or resolve meta file fails instead of reading as a job that has not run; the resolve summary and the modifier configs are written whole.
- The live-window scorecard reads each league's own player column: NBA and WNBA scored no rows.
- The confirm walk treats a blank Gate 4 as no retry instead of raising.
- The meditate supervisor closes its log handles when a child fails to start; the odds backfill closes its archive connection when a query fails.
- A board with no fitted chance is unpriced at every size with a float EV column, where pandas 3 would raise.
- The odds fetch reads the clock when called, not when the module was imported, and takes today from the owner's zone: a box on another zone read an evening's live run as a historical one and fetched nothing.
- The entry search and two training functions no longer switch off warnings for the whole process.
- An NFL offer past its team's next game reads its own game's side, weekday and playoff flag; MLB reads its own playoff flag and series round.
- A slip, a story's lead, the Games page and the Modifiers lab read a game by league, date and matchup, so two leagues sharing a game label, or a matchup on two dates, no longer read each other's correlations, refused pairs or stories; the Games picker names the league.
- Game lines price at what each app posts (Underdog's displayed payout, Sleeper's ask plus fee), so they reach the board and history; hand-entered game quotes are removed.
- A game line no fit row covers prices at its app's fair price and reaches the board and the history, so the first lines of a kind can earn the fit that validates them; prophecize logs a level whose scored lines all miss the board.
- Simulation total alignment damps oscillations around the sportsbook line.
- NBA simulation follows the opening tip for regulation quarter starts and rebounds only the last free throw of a trip.
- NFL simulation resolves terminal tries, kickoffs and postseason overtime possessions under the game clock.
- Sleeper GETs read for 120 s and try 3 times (`books/sleeper.py`): the games feed's origin took
  4-113 s on a CDN miss, so the one 60 s read failed `prophecize` and `ledger-commit`.
- `HurdleZINB` caps its count stage's mean at the largest positive training count: fit on the
  positive rows only, it read ~480 goals for some NHL low scorers (MLB home runs test MSE +698 %).
  P(Y = 0) is unchanged; pickles fit before the cap predict as before.
- Atomic writes (`helpers/io._atomic_tmp`, now also the keys, odds-ledger and `stat_meta` writers)
  each stage to their own temp file, removed on failure; a shared `<path>.tmp` let parallel MLB
  re-quotes corrupt `game_starts.parquet`.
- MLB cells drop rows that cannot settle: a hitter with no plate appearance (1.4 % of hits)
  or a pitcher who faced no batter (walks allowed held 131 hitters).
- MLB profiles stop seeding the team, age, position z, defense position and defense comps
  columns, which read 0 on every row.
- NFL team-weeks parsed before nflverse published their FTN charting or weekly PFR rows
  re-parse once it does (production held zeros in those columns for every 2026 week); PFR's
  `LA` reads as the Rams' `LAR`.
- The withheld prune keeps volume-denominator pickles (`VOLUME_STATS`: NFL targets /
  attempts / carries, NBA and WNBA MIN, MLB pitches thrown, NHL timeOnIce / shotsAgainst);
  a withheld denominator still serves nothing but the league's other cells keep their
  volume projections.
- `inject_backfilled_odds` no longer dies on NFL (`KeyError: 'position'`): the fantasy combo
  hook answers before reading the profile, and the repair runs `get_depth` per gameday
  only for the two depth-quoted fantasy cells.
- LightGBMLSS start values: a row whose player has no dispersion history (`STDYr` 0, one game
  in the window) seeds its scale head at the batch's median dispersion instead of the `1e-6`
  clip floor, whose gradient blew the scale head up for every row sharing its leaves (the
  deterministic WNBA PA fit drifted from scale 6.5 to 62 over 30 rounds on 25 such rows).
- Training matrices no longer erode on every `meditate`: `trim_matrix` applies the line
  clip only to the rows appended since the last trim
  (`new_rows` from `_step_load_matrix`), so a cache with no new games re-trims to itself
  (NFL fantasy prizepicks had lost 859 rows a pass, receptions 273). The floor-bounded
  balancing is unchanged.
- NFL play-by-play stats resolve every skill player's id, not only the roster's: players who
  had left the league carried all-zero pbp columns (and zero `passing first downs` /
  `sacks taken` targets) on every past game once the depth-chart fix admitted them.
- Past-gameday depth charts are keyed on the gamelog, not the build-day roster: unrostered
  players no longer vanish from training history (an NFL cold rebuild's population depended
  on its run date). NFL serve-time `Player depth` is a within-team rank again (team codes
  were mapped to NaN; the Patriots' `NEP` roster code is mapped to `NE` so the team rescale
  no longer raises on it), and the NFL fantasy spec reads the profile position.
- Model Lab Modifiers page no longer crashes on a banned pair; it solves the app's quote.

### Security
- The sync scripts take the production address from a gitignored `.prod.env` and stop without it; TLS key and certificate files are ignored.
- gitleaks scans each commit and each CI push (30 history findings baselined by fingerprint in `.gitleaksignore`); pip-audit checks the lockfile in CI and weekly; Dependabot groups minor and patch bumps.
- API keys are masked in a failed request's error text and blanked in the body `run_job.sh` sends to healthchecks; the Odds API key is no longer loaded into the config module.
- ruff's security rules are enforced; md5 and sha1 fingerprints are marked not-for-security; bumps filelock 4.7.0, tornado 6.6.2, pylint 4.2.1.
- Dependabot fixes: Pillow 13.0, certifi 2026.10.23, Brotli 1.2.1, urllib3 2.8, setuptools 84.2;
  dev virtualenv 21.14, filelock 4.2, tornado 6.6, Mako 1.4.3. streamlit 1.62 → 1.66.1, its
  first release that allows Pillow 13.

## [4.2.0] - 2026-08-09

First tagged release. Five-league prediction pipeline (NBA, WNBA, MLB, NHL, NFL),
LightGBMLSS distributional models with a six-gate offline ship harness, DuckDB odds
archive, Underdog/Sleeper pick'em strategy tooling, and the Streamlit dashboard.
Git history was rewritten prior to this release to remove credential files committed
in 2023; the affected keys were rotated.

### Security
- Request timeouts on every production HTTP call; ScrapeOps header fetch over TLS.
- Dashboard HTML output escapes API-origin strings (stored-XSS hardening).
- Column-name allowlist ahead of DuckDB identifier interpolation.

### Changed
- **All 19 flat console scripts replaced by one `sportstradamus` umbrella command**
  (`prophecize`/`confer`/`meditate`/`reflect`/`dashboard` top-level; `bet`, `fetch`,
  `ship`, `admin` groups). Cron dispatches via `python -m sportstradamus`; job tokens,
  logs, and healthchecks are unchanged. `meditate --help` now shows only the
  production flags — research axes are hidden (documented in docs/MODEL_LIFECYCLE.md).
- `--legacy-correlation` escape hatch removed (one-cycle window closed).
- `poetry.lock` now committed; `networkx` and `sympy` declared as real dependencies; abandoned `importlib` backport dropped.
- CI installs from the lock (no more on-the-fly pyproject rewrite) and runs the integration suite serially.
- Golden suite pruned of characterization pins (35 files); the rotted root-level
  suite revived and folded into the default run (~60 s wall clock on a dev box).

### Added
- MIT license, security policy, code of conduct, issue/PR templates, Dependabot config.
