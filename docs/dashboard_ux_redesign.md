# Dashboard UX redesign — "the Oracle" spec

Canonical home of the owner-approved dashboard design (approved wireframes:
[docs/mockups/site-map.html](mockups/site-map.html),
[docs/mockups/facelift.html](mockups/facelift.html)). This doc says **what** the dashboard is;
the closed lane brief [archive/dashboard-ux.md](archive/dashboard-ux.md) records how it was built;
[../DESIGN.md](../DESIGN.md) owns the visual tokens and bans. Don't restate either here.

## 1. Product intent

- **Audience**: owner + friends. Semi-public: self-explanatory views, no auth, no onboarding flow,
  but a skeptic must be able to verify profitability unaided.
- **Agency**: the model recommends; the user decides. Every recommendation is editable, every
  number explainable one click deep, every model claim provable on the Receipts surface.
- **Narrative first**: a parlay is a *story* (one game-script thesis; legs are its consequences).
  The thesis headline sells the slip; the evidence chain backs every leg.
- **Precompute-first**: everything visible is computed by the `prophecize`/`reflect` crons and
  persisted to parquet snapshots. The dashboard reads snapshots and does trivial math only
  (the one exception: slip joint-probability recompute — pure numpy/scipy on ≤6 legs).
- **Free resources only**: no paid APIs. Prose is deterministic template/phrase-bank text
  generated at prophecize time. An optional LLM-rewriter seam may layer on later **only** if a
  free API is available — never a dependency, always falling back to templates.
- **Hard rule inherited**: the dashboard never touches DuckDB (CLAUDE.md §Hard rules).

## 2. Naming map (prophecy voice) & platform taxonomy

Display copy leans mystic; internal field names do not change.

| Concept | Display name |
|---|---|
| Model-built correlated parlay (a row of `current_parlays`) | **Prophecy** |
| Thesis headline for a prophecy | the prophecy's **headline** |
| Per-leg reason string | **the case** |
| Recommendation track record page | **Receipts** |
| Model diagnostics area | **Model Lab** |

Platform taxonomy (binding for all display copy and slip logic):

- Platforms are **Underdog** and **Sleeper**. Nothing else is a "platform".
- Every page prices a player leg as one pick of a **3-pick Power** entry (`lenses.BOARD_ENTRY_SIZE`;
  no size control since 12-24). Only the slip's astrolabe prices the actual number of selected
  legs: two through four play Power (Max on Sleeper) and five or six Flex, so adding the fifth
  leg switches to Flex and removing it restores Power.
- Rivals legs are retired since 2026-09-10 (Underdog dropped the product); the H2H chip is gone.
- Internal pipeline names (`contest_variant` in pickem emit/parquet) are unchanged; the taxonomy
  governs UI language and slip-engine rules only.
- **Game lines** (team totals, spreads, moneylines, game totals, first-half and period lines;
  `Market Level` `team` / `matchup` / `game`) are pick'em legs on Underdog's lobby: an entry
  holds one only beside a player of each team of its game (owner, 2026-12-01). They are priced
  by the three-pillar blend like every leg, and their engine, pricing and Friday plug-ins live
  in [handoffs/three-pillars.md](handoffs/three-pillars.md); this doc owns presentation only
  (§5b), scarred (§8) until their rows arrive. Underdog "Prediction Picks" and Sleeper
  "Sleeper Markets" are a separate product: event contracts at market prices that combine with
  player picks only via a **Combo Entry** ([handoffs/dfs-products.md](handoffs/dfs-products.md)
  §3).
- **Ladders is a play type** (Underdog: 3–5 picks × 3 rungs, payout keyed to the lowest rung
  reached). Product names stay the DFS apps' own — Ladder, Combo Entry, game lines — in
  every voice; no prophecy-voice renames (locked,
  [handoffs/dfs-products.md](handoffs/dfs-products.md) §4).

## 3. The surfaces (`st.navigation`, Material icons, sport switch on every page)

Four top-level surfaces plus the Model Lab group. The planned Game and Slips pages were folded
into **Games** and the Pick'em tab retired, both owner-approved during the build.

| Surface | Job | Key content |
|---|---|---|
| **Tonight** (home) | "What's on tonight?" | Nebula game cards: matchup, tip-off urgency, the story engine's `game_headline` (the lead story's, quoted, with no side mark), the game's top EV in a small omen ring, the game's pick count as "◈ n"; those two open a note of what each of the card's marks says, the shape glyph's too, so no legend row (live 12-24). Cards sort urgent first, then by the star prominence of the game's picks (per-league normalized), then pick count, then tip-off. Click → Games. |
| **Board** | Cross-game shopping | One app at a time (Underdog / Sleeper toggle, Underdog first, shared with Games), sort (EV, Win %, Kelly, start) and a player-or-team search; a team lists its players and its games' lines. Filters layer: today only (on), alt lines (off; a shown alternate is tagged "alt"), players or lines, side, league, market, Win % and EV ranges, and rows correlated with the slip; the sort, the search and every filter but the two ranges are still set after a look at another page. A row that pairs with the slip (ρ at or over the constellation's edge floor) glows and is marked "∿". The grid and phone cards show fitted Win %, EV, Kelly, Projection (the shared distribution’s median), start time, movement and offer details. A phone card (live 12-24) is one symbol strip: omen ring with EV and Win %, team dot, countdown glyph, line move and the gold "∿ +ρ" pair mark, Kelly, Proj and app gap on hover and, since a phone shows no hover title, under the ring once it is tapped open, with icon buttons for Detail and Add. |
| **Games** | One matchup, fully told — and the slip editor | Platform + game picker → Total / Spread hero (the shape glyph names itself on hover), the game's simulated lines and the app's own lines (or their scar), the game script menu (opens on the lead story; loads its Bankroll Builder or Shoot the Moon preset into the constellation), the constellation (click or tap stars to build; deeper / wider lenses; hover card with last five + movement), satellite and disliked-leg pickers, legs panel, Lock it in. |
| **Receipts** | Prove it | Every number prices posted sides at the platform payout (`realized.settled_offers`), a prop whose line moved counted once for games from 2026-10-09. Hero: the model's recommended legs (edge ≥ 5% at the payout, payout ≤ 2.5×) — ROI / hit / model read / breakeven / avg payout / record — over an all-posted context row. Skeptic checks: CLV beat rate, Brier vs book, worst month (losers shown, never hidden). Realized-by-side panel (league / platform / cell / quote splits, edge captured), reliability panel by cohort, rolling accuracy against breakeven, precomputed strategy-sim grid + live Customize, **your slips** graded nightly. |
| **Model Lab** (Diagnostics · EV Fit · Correlations · Training · Modifiers) | How the sausage is made | Per-cell health (model_stats + live metrics + lifecycle), calibration/diagnostics with each pillar graded against the app's price (`pillar_scores`), the fit behind EV and every play's record (EV Fit), correlation heatmap from `corr_market_summary`, gate matrix, the modifier reconciler; deep-link target from every "market trust" line. |

Global chrome: sport switch (All · WNBA · MLB · NBA · NFL · NHL) filters every surface; the slip
rail is mounted on every page. Every page opens on its gold oracle name alone with a bare
timestamp, and every section heading is a gold kicker whose longer wording rides its hover
(DESIGN §2 Page chrome; live 12-24, Model Lab included).

## 4. The slip rail (persistent builder)

Board EV and Consensus Edge use the chosen size. Power values a leg at its share of the all-hit
payout. Flex estimates its contribution alongside independent, break-even picks. Only a complete
entry accounts for the selected tiers, voids, correlations and pairing adjustments. A game
contract keeps its own quote. Four-leg Sleeper Max needs a confirmed entry quote, so its Board
EV stays blank and Games shows a labeled two-pick reference for star sizes. A player quote
expires when the selection changes or leaves the board, or at kickoff. If neither app has a
kickoff for that team in the selected game, the board must be less than an hour old and the
game date must be today or later in Central time.

The slip lives in session state across surfaces. Users add individual offers on the Board
or click stars in Games, or load a game script's preset there, which replaces the slip.
Choosing a game script alone leaves the slip untouched.

Shows, live, per edit: platform toggle (Underdog | Sleeper) · legs with remove buttons ·
automatic play type (§2) · independent joint
probability (∏p) **and** correlation-adjusted joint probability (Gaussian copula over the
per-game correlation slices; cross-game pairs ρ=0) · payout multiplier (platform + play type +
leg count) · EV · fractional-Kelly stake from a bankroll input. Money
is `Decimal`. EV, both joints and the stake read the legs' fitted chances, and the
stake is zero unless EV clears 1. A priced Power or
Max slip adds the payout it breaks even at ("worth a bet if the app pays at least 4.10x (we
assume 3.50x)", `1 / joint`), for the owner to hold the app's real payout against; with two
legs from one game it adds that the value is unproven until that check, since the app cuts a
same-game entry by its own read of how the picks hit together. A slip holding a leg the fit did
not price (one saved while a lone side had no price) names that leg and shows its Model EV,
the same pricing at the model's own chances, instead: no joint, no dials, stake 0; it can still
be locked.

Save slip → `data/runtime/user_slips.parquet`; `reflect` grades pending slips nightly and moves
each settled one to `data/runtime/user_slips_settled.parquet`, so the sidebar shelf holds only
pending slips. A slip still ungradable 3 days after its last leg's date (a postponed game) moves
as `void`. Receipts shows both files ("your record vs the model's"). A locked slip keeps the pricing version, selected tiers,
pair adjustment, and an estimate flag. Confirm the in-app schedule to override estimated tiers.
The Board hides locked player stats across platforms, sides and alternate lines, and Games does
by default. Another stat for the same player is available on another entry.

The shelf's Edit and a game script's Load replace the builder's legs, so over legs not yet
locked each takes a second press ("Press again to replace your slip"; the shelf's narrower
button drops the last two words), as the shelf's Delete
always does; a change to the slip stands an armed press down. A reopened slip says so beside
its lock ("Editing a locked slip · locking replaces it").

The shelf's **Float slips** toggle shows a button per app holding locked slips. A tap floats that
app's slips over whatever app is in front, in the phone's picture-in-picture window, for copying
them in: entry type and stake, then each leg's last name, market and side, with its line only off
the main one. The window's skip buttons move between slips (`components/slip_float_component`).

The [astrolabe](../src/sportstradamus/dashboard/components/astrolabe_component/README.md)
shows the all-hit chance, percentage-point lift over independence, net expected return around
break-even and Kelly fraction. Hover and lens changes preserve the selection.

The apps' leg-pairing rules price in too, from the pair modifiers prophecize priced with
(`current_pair_modifiers`, §7): each same-game pair's platform modifier multiplies into the boost
product, and the slip names any pair the platform reprices. A pair the platform refuses
(modifier 0.0) prices the slip at $0 and disables **Lock it in!** under a warning that names both
legs, and the constellation puts an orange × on every star the platform won't pair with the slip
(DESIGN §4a).

## 5. Evidence chain ("why this pick")

**Deep-dive dialog v2** (row click anywhere; keeps today's three tabs, adds the case):

- Header: headshot ringed in the team's color, market, the side's arrow + line, the matchup's
  team dots, and the **omen seal** (live 12-24): a ring filled to the fitted win chance, green
  over an EV of 1 and red under, the EV inside, a gray tick at the model's own win chance, the
  model's numbers on hover; empty with "—" on a leg the fit did not price. The context strip and
  the six tabs are symbols, their words in hover titles (DESIGN §3 "Show, don't label"), which a
  tap on a strip mark opens under it; an empty
  tab shows the eclipse empty mark.
- **Projected distribution** (the Model tab) — the player-market's one fit distribution
  ([handoffs/three-pillars.md](handoffs/three-pillars.md) §4.1), the same on every line and
  app, as bars by side of the line, the consensus line, and the projection marked at the
  curve's median; no value below 0. It is the place to shop alt lines (live 12-24,
  `components/line_slider_component`): drag the white line and each side's win chance and
  the least boost that makes it +EV as a 3-pick Power pick follow; a button per line the
  offer's app posts loads it and its boosts, wearing a gem for its better side's EV. At the
  offer's own line the Win % is the Board's. A row with no curve says why in one caption.
- **Stat chips** — the inputs that feed the projection (Avg L5, Avg H2H, DVPOA, game total,
  moneyline, minutes trend, comps*), ranked by per-market SHAP importance
  (`data/training/feature_importances.csv`). Clicking a chip flips the chart below to that
  stat's view (last-10 vs line, H2H-only, minutes trend…). *Comps read
  `current_offer_details.parquet` (`comps_vs_opp`, written by `prophecize`); MLB comps are empty
  because pitcher/hitter comps use a different structure, and the panel says so.
- **The case** — precomputed why-string (template prose: form, matchup, model-vs-book
  disagreement).
- **Market trust** — this market's live 30-day record (`live_metrics_per_market.parquet`
  precision for the bet side) + deep link to its Model Lab cell page.
- **Pairs well with** (the Correlated tab) — the offer's correlated same-team and opponent
  legs, each side's best few by the pair's EV (Model EV beside it); a partner the platform
  refuses or the fit did not price is left out; view and add-to-slip inline.
- **Movement** tab — the app's posted line and its price-blended fair line over time
  (`current_line_movement.parquet`).

**Swap-a-leg dialog** (from any prophecy or the rail): keeps the story context on top
(headline + remaining legs); candidates from the same game ranked by **story fit** = corr with
remaining legs × edge; each row shows the slip-EV delta if swapped in; anti-correlated
candidates are shown but flagged "fights the thesis".

## 5b. New bet-type presentation (game-line combos · Ladders · alt lines)

Presentation design for the dfs-products lane's surfaces. Data producers and engine
math live in [handoffs/dfs-products.md](handoffs/dfs-products.md); every element here
is a scar (§8) until its snapshot artifact exists, and builds queue behind the lane
brief's current phase.

**Ladders** (Games board + Receipts):
- Per-pick rung display: the 3 rung lines with model survival probability each; a rung
  selector only if stage-0 capture finds rungs user-selectable (VERIFY — dfs-products §3).
- Slip-level payout-distribution strip: P(lowest rung = r) × payout for r ∈
  {fail, 1, 2, 3} — the discrete outcome vector, not a single EV number.
- Live rung-progress on graded/pending entries: each pick shows the highest rung
  reached; the entry grades at the minimum. Receipts grades ladders per-rung (payout
  tier reached), never binary win/loss.
- Rail: ladder slip mode shows payout preview = f(lowest rung) and the discrete-Kelly
  stake from dfs-products stage 3.

**Game-line / combo legs** (rail + Games board + Receipts):
- Contract chip on an event leg: market price (the probability the exchange charges) +
  our de-vigged consensus beside it; divergence badge when the dfs-products B4 trigger
  fires. Provenance stated honestly: "market price, not model."
- Combo Entry in the rail: fee-split EV breakdown (contract stake vs fantasy
  reservation, compounded payout); correlation-aware combo EV appears only once the pair
  table carries line cells (three-pillars §6.7); cash-out is not valued (dfs-products §4).
- Evidence chain for a game line: the header, the case, the context strip and the Movement
  tab, under the line's distribution over its game's simulated scores (a total, a spread as
  the backed team's margin, a team total, and their first-segment forms), with the app's line
  marked. A line whose game is not in `current_sim_games`, or which the simulated scores do
  not hold (a moneyline, a quarter), wears the scar (§8); the player-model tabs never open on
  a line.

**Alt-line markers** (Board + rail + Receipts):
- Live 12-24: the snapshot's `Main Line` (`team_legs.main_line`, the rung nearest even money
  per ladder) hides alternates on the Board unless "Show alt lines" is on, where each reads
  "· alt"; the constellation draws them only under *Look deeper*, clustered on their main;
  parlays never use them. Receipts can still split record by standard-vs-alt line (history's
  `Alt Line`) using the sanctioned gold identity swatch (DESIGN.md §4a exception — identity,
  never a plotted value).
- Rung-price provenance chip once dfs-products stage 2 lands: whether the book prob at
  an alt line came from a real archived rung or dist-inversion.

**Constellation application** (grammar home stays DESIGN.md §4a; changes owner-only):
- Moneyline/spread star fills with that team's color — grammar-consistent, no change.
- Game-total star has no single team: it fills with a gradient blend of the two teams'
  primary colours, centre-anchored between the team clusters (locked, dfs-products §4).
- Ladder picks render as one star per pick (no new mark grammar); rung detail lives in
  the hover card and rail only.
- Edges to game-line stars appear only when player×game-line ρ exists (the pair table's line
  cells, three-pillars §6.7); until then game-line stars render edge-less.
- Every star (main map, *deeper* and *wider* lenses) carries a thin green/red border
  for the model's own Over/Under call (`theme.GREEN`/`theme.RED`) — leg-type-agnostic,
  a grammar channel alongside fill/size/brightness (locked, DESIGN §4a).

## 6. Asset layer

The slot catalog (every slot, its placeholder, source, license, priority) is
[docs/art_assets.md](art_assets.md); this section is the contract.

- **Player assets**: headshots, owned by the [`player-headshots`](archive/player-headshots.md)
  lane — `fetch headshots` fills a gitignored per-box disk cache from the league CDNs monthly
  and a `shots` side channel carries the faces into the constellation card. A player this box
  has no file for keeps the initials disc, so a box that never runs the job renders as before.
- **Team assets**: committed `data/config/team_assets.json` (team → primary/secondary hex only;
  league marks are an owner IP decision), generated once by `scripts/build_team_assets.py`.
- **Ambient imagery**: slot manifest at `data/assets/ambient/ambient_manifest.json` (slot →
  file, opacity, placement, attribution, source_url); slots `ambient_tonight` (card deck,
  `night_sky.jpg`), `ambient_receipts_hero` and `ambient_games_hero` (both `nebula.jpg`).
  `dashboard/assets.py:ambient_css` renders a slot only when its entry names a file on
  disk (downscaled to 1600 px at import); otherwise the caller's token gradient renders
  byte-identical. `placement` picks the geometry: heroes crop to cover, the Tonight deck
  tiles the image down the column and each card shows the next slice. Licensing is the
  owner's check before a file lands (`attribution` / `source_url` are notes the loader
  never reads). Rules (opacity ceiling, contrast floor, never behind tables, no AI art) are
  FIXED in DESIGN.md §3.
- **Favicon + logo**: hand-authored `dashboard/static/favicon.svg` (`page_icon`); `st.logo`
  renders `dashboard/static/logo_wordmark.png` / `logo_mark.png` only when they exist — the
  commission brief is `docs/art_briefs/logo_guru.md`.

### Artist/stock depiction brief (owner asked for suggestions; pick on acquisition)

1. **Sports equipment as constellations** — basketball seams, goalpost, helmet traced in stars
   on a night sky. The strongest single motif: it *is* the brand (use for
   `constellation_backdrop`, league-specific variants).
2. Hourglass with sand pouring into a court/field silhouette (`countdown_motif` — lock
   countdown).
3. Crystal ball reflecting stadium lights (`hero_wash`).
4. Astrolabe / star chart overlaid on a court diagram (`page_backdrop`, very faint).
5. Moon phases as a countdown strip; tarot-frame borders for prophecy cards; nebula behind a
   goalpost silhouette (alternates).

All stock or commissioned; the owner clears the license before a file lands and notes
attribution in the manifest entry; semi-transparent per DESIGN.md §3 limits.

## 7. Data contracts the UI reads

Owned by the pipeline (canonical detail in code; this table is the UI's reading list):

| Artifact | New in redesign | Consumed by |
|---|---|---|
| `current_offers.parquet` + `Kelly`, `Why`, `Game` | columns | Board, Games, deep dive, shelf |
| `current_parlays.parquet` + `Thesis` | column | Tonight, Games |
| `data/runtime/current_game_corr.parquet` (League, Date, Game, leg_a, leg_b, rho; leg key `Player\|Market\|Bet`) | new file | shelf math, constellation |
| `data/runtime/current_pair_modifiers.parquet` (Platform, League, Date, Game, leg_a, leg_b, modifier; only pairs ≠ 1.0, 0.0 = refused) | new file | slip pricing + pair note, constellation × |
| `data/runtime/current_game_context.parquet` + `current_game_stories.parquet` | new files | Games story menu, Tonight cards |
| `data/runtime/current_offer_details.parquet` (comps, volume, other stats) | new file | deep dive |
| `data/runtime/user_slips.parquet` | new file | shelf save, Receipts |
| `data/runtime/user_slips_settled.parquet` | new file (written by `reflect`) | Receipts, Lab Modifiers |
| `data/runtime/player_assets.parquet` | not built (owner decision, §6) | — |
| `data/config/team_assets.json` (colours only) | new file | constellation, cards |
| `data/assets/ambient/ambient_manifest.json` | new file | `assets.py` ambient slots |
| `data/training/feature_importances.csv` | existing, newly wired | deep-dive chip ranking |
| `data/runtime/live_metrics_per_market.parquet` | existing, newly wired | market-trust lines, Model Lab |
| `data/runtime/current_line_movement.parquet` (per-offer posted + fair line history) | new file (written by `prophecize`) | Board `Move` column, deep-dive Movement tab, Games hover card |
| `Market Level` (player / team / matchup / game), `Sim Prob`, `Sim Mean`, the pillars' shares, `Offer Fit Prob`, `Fit Mean` and `Fit Median` in `current_offers`; `data/runtime/current_sim_legs.parquet` | columns and a new file (three-pillars; line rows arrive with its §6) | Board Markets control and Projection, Games lines, deep dive Model tab, constellation, rail |
| `data/runtime/current_sim_games.parquet` (League, Date, Game; the teams, the books' team totals, and per segment the mean scores, win and tie chances, even total and each game line's values and weights) | new file (game-simulation; a league's rows arrive with its engine) | Games simulated lines, a line's deep dive |
| `Alt Line` flag column in `current_offers` | later stage (dfs-products stage 2c; `persist.py` `_OFFER_KEEP_COLS`) | §5b alt markers, Receipts split |
| ladder entry/rung columns (new snapshot artifact) | later stage (dfs-products stage 3) | §5b Ladders views, Receipts per-rung grading |

## 8. Placeholder register (scars — visible, honest, roadmap-backed)

Every scar renders a real panel with "coming" microcopy, feature-detects its data artifact
(flips on when the file/column exists), and is registered in the closed lane brief's follow-ups
(builds queue behind the producing lane). Filled since this spec was written: the comps panel
(`current_offer_details`), the Board sparkline (`Move`, line movement), the card's last five,
the ambient-image slots (owner-sourced files, [art_assets.md](art_assets.md)), the ticket
card's player headshots (§6), and the rail's pairing rules (§4).

1. Game lines ([handoffs/three-pillars.md](handoffs/three-pillars.md) §6.9) have a Board
   lens including unquoted selections. Games and offer details read fitted scores from
   `current_game_forecasts`. NFL and NBA include the first half. Other leagues show the
   full game with a simulation placeholder until their engine serves. A slip holding a
   line shows its EV at the app's posted prices.
   Model Lab Diagnostics reads the nightly model and simulation replay.
2. Team marks — skipped by the owner, colours only ([art_assets.md](art_assets.md)).
3. Optional free-LLM prose rewriter seam — documented only; templates are the contract.
4. Ladders views (§5b) — flip on the ladder snapshot artifact (dfs-products stage 3).
5. Per-rung Receipts grading (§5b) (dfs-products stage 2c); the Board's alt marker is live.
6. Combo-EV chips on the rail (§5b) — flip on game-line rows
   ([handoffs/three-pillars.md](handoffs/three-pillars.md)).

## Changelog

- 2026-12-24 — Model tab becomes the alt-line explorer; Board and Games switch apps on one toggle (§3, §5).
- 2026-12-01 — game lines priced by the three-pillar blend: Board Markets control, Games lines, line evidence chain, `Market Level` / `Sim Prob` contracts, scars #1 and #6 rewritten (§2, §3, §5b, §7, §8).
- 2026-09-13 — rail prices the apps' pair modifiers; refused pair = $0, lock off, star ×; pairing scar filled, §8 renumbered (§4, §7; DESIGN §4a).
- 2026-09-13 — star border keyed to the model's Over/Under call, green/red (§5b; DESIGN §4a).
- 2026-09-12 — product names locked to the DFS apps' own and the game-total star fill to a two-team gradient (§2, §5b; dfs-products §4); headshots routed to the `player-headshots` lane (§6, §8).
- 2026-09-11 — lane closed: §3 trued to the shipped nav (Games absorbs Game + Slips, Pick'em retired); Sleeper pricing, comps, `Move` spark and the asset layer trued; §8 renumbered; brief archived.
- 2026-07-10 — §5b new bet-type presentation added (Ladders, game-line combos, alt-line markers); taxonomy + contracts + scars extended; producers = dfs-products lane.
