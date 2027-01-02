# Sportstradamus Roadmap (v3)

Master index for the program. This doc holds exactly four kinds of fact:
the swimlane index, cross-lane constraints and decision gates, the deferred
register, and the doc map. It **never** holds live counts, gate thresholds,
lever detail, stage detail, or per-cell anything — those have canonical homes
(§9); restating them here is a bug. §4.1 renders the same facts as a
build-path diagram — a visual index, never a fifth kind of fact. Predecessor:
[`archive/sportstradamus_roadmap_v2.md`](archive/sportstradamus_roadmap_v2.md)
(archived; status claims stale).

## 1. Mission

A full toolset to profit on DFS pick'em apps — **Underdog and Sleeper** — by
handing their parlay builders better-calibrated probabilities than the apps'
implied prices (the lens of
[`model_improvement_track.md`](handoffs/model_improvement_track.md) §1: beat the apps,
blend with the sharp books, calibration is the product). Model correctness
leads; draft products (Best Ball) target the 2027 season. Non-normative
background vision: [`underdog_edge_suite.md`](underdog_edge_suite.md).

## 2. Ground truth — run, don't read

Numbers drift on every ship. Derive them; never trust prose (including this
file's):

```bash
# Shipped counts per league (withheld / devel / main)
python3 -c "import json,collections; m=json.load(open('src/sportstradamus/data/config/stat_meta.json')); [print(l, dict(collections.Counter(c['shipped'] for c in v.values()))) for l,v in m.items()]"

# Per-cell gate numbers (g1–g6, ship) — fresh after every meditate
ls -la src/sportstradamus/data/training/model_stats.csv

# What production tracks
git fetch origin && git log --oneline origin/devel -5
```

Breadth targets (D3/D5 inputs) live in
[`model_improvement_track.md`](handoffs/model_improvement_track.md) §1 — don't
restate them here. MLB/NHL: D1/D2 = GO; their post-GO grind runs in
model-track WS-2.

## 3. Foundations already shipped

Stable, verified-in-code one-liners (everything in-flight lives in brief
ledgers, not here):

- Kelly sizing — `strategies/kelly.py` + `sportstradamus bet kelly` (fractional,
  shrinkage blend).
- Pick'em engine — `strategies/underdog_pickem.py` + `sportstradamus bet pickem`
  (`--platform underdog|sleeper`) → recommendations YAML.
- Parlay pricing — `prediction/parlay.py` (beam search) + `prediction/payouts.py`
  (`contest_variant` payout tables/curves) + `prediction/joint.py` (Gaussian
  copula, push-aware EV, PSD repair — the swappable Σ seam; ARCHITECTURE
  §Stable Seams).
- CLV — `clv.py` wired into `nightly.py:run` (the `reflect` command);
  per-segment summaries.
- Retrospective strategy backtest — `strategies/profit_sim.py` + the Receipts
  strategy simulator (nightly precomputed grid + live Customize; Monte Carlo
  over resolved history).
- Structured JSON logging — `helpers/logging.py`; fake-mode end-to-end
  integration test — `tests/integration/test_end_to_end.py`.
- Dashboard — the `dashboard/` package (Tonight / Board / Games / Receipts +
  Model Lab): constellation slip builder, story engine, phone money loop,
  celestial skin; reads parquet snapshots only
  ([`dashboard_ux_redesign.md`](dashboard_ux_redesign.md)).
- Model lifecycle — six offline gates ([`ship_gate.md`](ship_gate.md)),
  live Gate-2 graduation (`sportstradamus ship graduation`, `reflect`'s monthly `gate status` stage),
  `stat_meta.json` `shipped` release control
  ([`MODEL_LIFECYCLE.md`](MODEL_LIFECYCLE.md) §4–§5).

## 4. Swimlane index

Lanes run **in parallel**. Any lane not BLOCKED is fair game — pick by season,
owner call, or appetite; pivoting lanes when stuck is the intended motion, not
an exception. A session works one lane and reads that lane's brief.

| Lane | Mission | Status | Entry gate | Brief |
|---|---|---|---|---|
| `model-track` | Profit-first: beat the DFS apps/mispriced books live (WS-1) + standing breadth harvest → D3/D5 + MLB/NHL post-GO grind (WS-2); the lead lane | ACTIVE | — | [model_improvement_track.md](handoffs/model_improvement_track.md) |
| `skewnormal-hessian` | Non-finite hessians in the centered SkewNormal head; blocks the numpy 2 pin | ACTIVE | — (stage 0 decides whether the early boosting stop is damage or convergence) | [handoffs/skewnormal-hessian-float32.md](handoffs/skewnormal-hessian-float32.md) |
| `profit-engine` | Recommendations that pay: every pick rule scored in money, one EV fitted on settled posted picks leading ranking and stakes, same-game stacks priced against the app's own payout, a money test for `main`, and model work aimed at what the app's price lacks | ACTIVE | — (step 0, phases 0 and 1 built; phase 2, the engine reads EV, built but for cross-game entries on the board and entries graded in money, which are next) | [handoffs/profit-engine.md](handoffs/profit-engine.md) |
| `pair-correlation` | A pair table for every league: same-game entries priced from one table fitted at posted lines and keyed by each leg's role, with what is specific to two players read from play-by-play | DONE (closed 2026-11-30; every league's table built and served on one fit, the per-team tables and the NFL's first form retired) | — | [handoffs/pair-correlation.md](handoffs/pair-correlation.md) |
| `three-pillars` | Every offer priced from three pillars (sportsbook consensus, LightGBMLSS models, a game simulation) blended by the EV fit, and game lines (first half included) on the board, in the entry search and on the slip | ACTIVE (opened 2026-12-01; the preparation is built: pillar packages, the simulation term, line seams dormant and scarred; the simulation's NFL engine built; the team-market pricer is next) | — | [handoffs/three-pillars.md](handoffs/three-pillars.md) |
| `game-simulation` | Pillar 3 in every league: an event-level game simulation, 10,000 games a game, read at each offer's line as `Sim Prob`, full game and first segment, with its dashboard panels | OPEN (opened 2026-12-04; the shared core, the NFL, NBA, NHL, WNBA and MLB engines and the panels are built; the close is next) | — | [handoffs/game-simulation.md](handoffs/game-simulation.md) |
| `nfl-ship15-recovery` | NFL back to ≥15/20 honest ships after the FantasyPoints bump re-rolled every verdict; passing / rushing / receiving yards, the two yards combos and targets mandatory | OPEN (count goal met: the seven `stat_meta` flips committed `8dfbe48c` 2026-10-10, the NFL rebuilt and retrained 2026-10-15, those models on production since 2026-10-16 (honest-receipts decision 70); passing yards withheld — next step is FantasyPoints feature design) | owner decisions in the brief §6 | [handoffs/nfl-ship15-recovery.md](handoffs/nfl-ship15-recovery.md) |
| `sim-bettor-ledger` | Pre-registered paper-trading ledger + circuit breakers | ACTIVE | — (stages 1–2 live from cron; stage 3 analytics + circuit breaker next) | [handoffs/sim-bettor-ledger.md](handoffs/sim-bettor-ledger.md) |
| `sleeper-parity` | Full Sleeper decision-layer parity | QUEUED (stages 0–4 merged to `devel` 2026-07-14, `b9f8a95e`; stage 5 live soak open, its acceptance `sportstradamus bet pickem --platform sleeper` output on live slates (owner, 2026-10-16); blocks nothing) | — | [handoffs/sleeper-parity.md](handoffs/sleeper-parity.md) |
| `parlay-dependence` | Copula on PIT residuals — biggest product-EV lever | BLOCKED (on: D3; same-game stack pricing against the app's payout runs in `profit-engine` phase 3) | D3 | [handoffs/parlay-dependence.md](handoffs/parlay-dependence.md) |
| `dfs-products` | New bet-type decision engines: Underdog Ladders + alt-line hardening (game lines moved to `three-pillars` 2026-12-01) | ACTIVE | — (stage 0 near-done; 1 retired; 2a/2b/2c startable) | [handoffs/dfs-products.md](handoffs/dfs-products.md) |
| `mlb-nhl-activation` | Activated both leagues (D1/D2 = GO); post-GO grind runs in model-track WS-2; brief keeps the per-league detail | DONE (absorbed: model-track WS-2) | — | [archive/mlb-nhl-activation.md](archive/mlb-nhl-activation.md) |
| `dashboard-ux` | Narrative-first dashboard: surfaces, slip builder, receipts, celestial skin, phone loop | DONE (closed 2026-09-11; the §5b UI scars flip on behind dfs-products and three-pillars, spec §8) | — | [archive/dashboard-ux.md](archive/dashboard-ux.md) |
| `bestball-2027` | Draft products for the 2027 season | BLOCKED (on: D4) | D4 | [handoffs/bestball-2027.md](handoffs/bestball-2027.md) |
| `low-weight-models` | Repaired the model legs hidden behind a floor blend weight; its criterion (free `w ≥ 0.3` + 6/6 gates) is retired | CLOSED 2026-11-24 (rule PR-1 picks a priced cell's recipe on the rows we price, no weight floor: [ship_gate.md](ship_gate.md) "Recipe choice on priced rows"; the record keeps the census and three unchecked owner packets) | — | [handoffs/low_weight_models.md](handoffs/low_weight_models.md) |
| `hygiene-closeout` | Triage, calibration re-run, drift fixes, recurring checks | ACTIVE | — | [handoffs/hygiene-closeout.md](handoffs/hygiene-closeout.md) |
| `cleanup-pass` | The five debts the dashboard close-out routed: Sleeper/ladder archive, Rivals residue, dead depth recompute, voice bank, `market_display` | DONE | — | [archive/cleanup-pass.md](archive/cleanup-pass.md) |
| `player-headshots` | Fetch, cache and render headshots for every player in all five leagues; monthly refresh picks up rookies | DONE (all four stages closed 2026-09-13; the cache is per-box, so each box runs `sportstradamus fetch headshots` once) | — (owner installs the monthly cron row) | [archive/player-headshots.md](archive/player-headshots.md) |
| `constellation-art` | Replace the generated constellation silhouettes with filtered licence-free line art; shape bank re-fit to the images | DONE (closed 2026-10-16; 99 of 101 templates have art, `the-chain-gang` and `the-crossover` on the owner's hand-hunt list) | — | [archive/constellation-art.md](archive/constellation-art.md) |
| `story-balance` | Honest ledger by bet side at platform payouts (Kelly / profit-sim / CLV / Gate-2 fixes), Over-led and Under-led star stories per game, live-analyst voice; selection-shrink lever researched and KILLED | CLOSED 2026-10-18 (lead rule in `prediction/stories/lead.py`; the killed lever in `docs/archive/researcher_selection_shrink.md`; records and the two open asks in honest-receipts §7–§8; the star lean fixed by lever T, nfl-ship15-recovery §11) | — | [handoffs/honest-receipts.md](handoffs/honest-receipts.md) §7 |
| `live-gap-2` | Why cells pass the six offline gates and lose live: stale 70 % boosters, first-to-pass gate selection, the count cells' broken book leg, the disagreement band; instrumentation first, offline experiments on data in hand, then each fix shipped as proven | OPEN (opened 2026-10-21; week 1 on the owner's go) | — | [handoffs/live-gap-2.md](handoffs/live-gap-2.md) |
| `honest-receipts` | One pricing truth for realized performance (posted sides, platform payouts, the recommended cohort as the hero), decision-time columns in history, and the three research briefs (selection-aware trust layer, parlay-pricer repairs, train/serve skew) that decide the gated model-side fixes; no model is pulled on money, no model-free engine | OPEN (the 2026-10-08 follow-ups are done and live on `devel` and production, the NHL, NFL and WNBA models sent 2026-10-16; open: the brief's §6 reads and the late-October version-age test) | — | [handoffs/honest-receipts.md](handoffs/honest-receipts.md) |

Model-track sub-lane briefs with no row of their own:
[breadth75_plan.md](handoffs/breadth75_plan.md),
[combo-market-pricing.md](handoffs/combo-market-pricing.md),
[shape_bound_triage.md](handoffs/shape_bound_triage.md). Closed 2026-10-16, code kept:
[model-strategy-reachability-repairs.md](archive/model-strategy-reachability-repairs.md).

### 4.1 Build path (visual index)

Solid arrows are hard blockers; thick arrows are the critical path; dotted
lines are advisory (preferred ordering / coordination / never-interleave).
Node color = recommended Claude agent tier for the work's complexity
(legend); yellow diamonds are owner-only decision gates — no agent flips
them. Statuses live in the §4 table and counts/thresholds in their §9
homes; update this diagram only when a dependency edge, stage, or gate
appears or disappears.

```mermaid
flowchart LR
    classDef haiku fill:#d9f2d9,stroke:#2e7d32,color:#111
    classDef sonnet fill:#d6e8fa,stroke:#1565c0,color:#111
    classDef opus fill:#ead6f7,stroke:#6a1b9a,color:#111
    classDef fable fill:#ffe0cc,stroke:#bf360c,color:#111
    classDef owner fill:#fff3bf,stroke:#b8860b,color:#111
    classDef ext fill:#eeeeee,stroke:#777777,color:#333
    classDef crit stroke:#c62828,stroke-width:3px

    subgraph MT["model-track — lead lane (standing)"]
        MT1["WS-1 live alignment (P1)"]:::fable
        MT0["WS-0 breadth harvest (monthly)"]:::sonnet
        MT2["WS-2 MLB/NHL post-GO grind"]:::sonnet
        MT3["WS-3 family escalation (research-gated)"]:::fable
        MT5["WS-5 targeted features (M-1 pilots)"]:::opus
    end

    subgraph SP["sleeper-parity — S0-S4 merged 2026-07-14"]
        SP0["S0 product-rules verify (owner-assisted)"]:::sonnet
        SP14["S1-S4 Sleeper EV engine + plumb-through + dashboard + tests"]:::sonnet
        SP5["S5 live soak (acceptance needs re-scoping)"]:::haiku
        SP0 --> SP14 --> SP5
    end

    subgraph DP["dfs-products"]
        DP0["S0 wrap: tax-curve sweep + owner packet"]:::sonnet
        DP1["S1 Rivals difference-pricer (retired)"]:::sonnet
        DP2a["S2a Sleeper alt-line de-vig (startable)"]:::sonnet
        DP2bc["S2b/2c ladder + alt-line snapshot columns"]:::sonnet
        DP3["S3 Ladders QMC pricer + DeepScore"]:::opus
    end

    subgraph TP["three-pillars"]
        TP0["Prep: pillar packages, simulation term, line seams (built)"]:::opus
        TP1["Team-market pricer"]:::fable
        TP2["Line cells in the pair table (was dfs-products S5)"]:::opus
        TP0 --> TP1 --> TP2
    end

    subgraph GS["game-simulation"]
        GS0["Shared core + NFL engine (built)"]:::fable
        GS1["Dashboard panels (built)"]:::sonnet
        GS2["NBA engine (built)"]:::fable
        GS3["NHL engine (built)"]:::fable
        GS4["MLB + WNBA engines (built)"]:::fable
        GS0 --> GS1
        GS0 --> GS2 --> GS3 --> GS4
    end
    TP0 --> GS0

    subgraph PD["parlay-dependence"]
        PD0["S0 census script (pre-runnable)"]:::sonnet
        PD14["S1-S4 copula on PIT residuals (DONE-no-ship valid)"]:::fable
    end

    subgraph SBL["sim-bettor-ledger"]
        SBL0["S0 policy spec draft"]:::sonnet
        SBL14["S1-S4 commit path + settlement + analytics + goldens"]:::sonnet
    end

    subgraph HG["hygiene-closeout"]
        HG23["S2 calibration re-run (owner-assisted) + S3 recurring sweeps"]:::haiku
    end

    DU["dashboard-ux — DONE 2026-09-11 (archive/dashboard-ux.md)"]:::sonnet
    BB["bestball-2027 S0-S6 (simulators S3-S4: Opus)"]:::sonnet
    CP["cleanup-pass DONE"]:::sonnet
    PH["player-headshots DONE"]:::sonnet
    CA["constellation-art DONE"]:::sonnet

    D3{"D3 start parlay-dependence"}:::owner
    D4{"D4 start bestball-2027 (~Nov 2026)"}:::owner
    D5{"D5 declare Ship-90"}:::owner
    D6{"D6 ledger policy sign-off"}:::owner
    D7["D7 real-stake scaling (outside repo)"]:::ext

    MT0 --> D3
    MT0 --> D5
    SP14 --> D3
    SP14 --> DP2bc
    D3 --> PD14
    PD0 -.-> PD14
    DP0 --> DP3
    SBL0 --> D6
    D6 --> SBL14
    SBL14 --> D7
    D4 --> BB
    HG23 -. "calibration baseline" .- PD14
    DP2bc -. "coordinate columns" .- DU
    PD14 -. "never interleave (§5)" .- TP2

    subgraph LEG["Legend — recommended agent tier"]
        L0["Haiku — mechanical / soaks / sweeps"]:::haiku
        L1["Sonnet — well-specified engineering"]:::sonnet
        L2["Opus — heavy engineering + research support"]:::opus
        L3["Fable — frontier research / novel statistical design"]:::fable
        L4{"Owner decision gate (no agent)"}:::owner
    end
```

## 5. Hard constraints (the only serialization)

Everything not listed here is pivot-free.

1. File serialization on the joint-pricing surface — **operational, not
   architectural** (the import graph is acyclic; the risk is two lanes editing
   the same files): `parlay-dependence` and `three-pillars`' pair-table work
   for lines (its §6.7, formerly `dfs-products` stage 5), which touch
   `prediction/joint.py` + `correlation.py` Σ assembly (ARCHITECTURE §Stable
   Seams) or `payouts.py`, never interleave.
   `sleeper-parity`, the third lane on that surface, merged its code stages
   first (`b9f8a95e`, 2026-07-14). Import-only / new-module / ingestion / docs
   stages are pivot-free.
2. `parlay-dependence` needs ≥ 2 leagues at their breadth target (PITs of
   uncalibrated marginals are noise) **and** an Opus research brief in hand
   (gate D3).
3. `sim-bettor-ledger` schema lands before `sleeper-parity` finishes
   (preferred, not strict) — so Sleeper logs into the ledger from day one.
   Met: the ledger landed 2026-07-12, and sleeper-parity stage 4 wired Sleeper
   in before the 2026-07-14 merge.
4. Review bandwidth is real: one owner. Advisory, not a rule — keep at most
   one code-heavy lane in flight beside `model-track`.

**Critical path:** none today. `sleeper-parity` merged its code stages
2026-07-14 (`b9f8a95e`) and blocks nothing: D3 is the owner's call once its
§7 inputs hold, `dfs-products` 2b/2c are startable, and `three-pillars`' line
cells never interleave with `parlay-dependence` (constraint 1).

### Seasonality (advisory — best windows, never a schedule)

| Window | In season | Best-fit lanes |
|---|---|---|
| Jun–Aug | WNBA, MLB | model-track live-alignment (WS-1 — WNBA is the only live feedback pre-Sep), ledger (live slates to log) |
| Sep–Jan | NFL, NBA, NHL | NFL cell grind (Gate-2 soak needs live games), Sleeper payoff |
| Feb–May | NBA | parlay-dependence, Ship-90, Best Ball foundations (D4) |

## 6. Change-absorption protocol

Setbacks are expected: methods fail, apps change their products, plans change.
Three failure classes, each with a standing response — failure is per-lever,
never per-operation (model_improvement_track.md §1: every lane carries more
levers than it has cells to flip).

- **Method fails** (a lever doesn't move its metric): record the verdict +
  evidence pointer in the brief's ledger, take the stage's if-it-fails branch
  or kill the stage. Never grind: two consecutive sessions with no acceptance
  criterion moving is a hard stop (brief §8).
- **Product changes** (Underdog/Sleeper payouts, rules, API shapes): every
  brief lists its volatile product assumptions with re-verify steps (brief §3).
  On drift: stop, re-verify the lane's stage-0 facts, revise the brief in
  place, resume.
- **Blocked / pivot** (external dependency, owner unavailable, season
  mismatch): append a ledger line with the reason, set the brief status to
  `BLOCKED (on: …)`, flip the §4 row here (and §4.1 only if a dependency edge
  changed), and pick another lane.

## 7. Decision gates (owner-only)

Gates resolve by owner commit. Sessions prepare decision packets; they never
flip a gate.

| Gate | Decision | Input | Window |
|---|---|---|---|
| D1 | MLB activation go/no-go | `mlb-nhl-activation` stage-0 MLB packet | RESOLVED — GO 2026-07-09 |
| D2 | NHL activation go/no-go | stage-0 NHL packet | RESOLVED — GO 2026-07-09 |
| D3 | Start `parlay-dependence` | ≥2 leagues at target + Opus research brief + sleeper-parity merged (merged 2026-07-14, `b9f8a95e`) | when inputs exist |
| D4 | Start `bestball-2027` | calendar ≥ ~Nov 2026 + model-track health | before 2027 drafts open |
| D5 | Declare Ship-90 | Ship-75 targets met; [`model_improvement_track.md`](handoffs/model_improvement_track.md) §6.8 decision packet | at 75% breadth |
| D6 | Ledger policy spec v1 sign-off | `sim-bettor-ledger` stage-0 spec | RESOLVED — GO 2026-07-12 |
| D7 | Real-stake scaling | ledger CLV/ROI over a meaningful sample | outside repo scope; named so the ledger has a customer |

## 8. Deferred & not-doing register

One line + pointer each, so no session rediscovers these as gaps. Design
sketches live in the archived v2.

- **Alerts / push** — deferred; revisit only if polling cadence < ~10s, a
  websocket feed lands, or high-edge windows are demonstrably missed
  (archived v2 §4.1).
- **Streaks** — deferred; sequential-decision problem needing its own design
  pass (archived v2 §3.5). Ladders graduated to `dfs-products` (not
  sequential — lowest-shared-rung pricing; stage-0 brief in
  `archive/researcher_ladders_stage0.md`).
- **Pick'em Champions** — removed; pari-mutuel ≠ static-line arbitrage
  (archived v2 §3.4).
- **Placed-bet logging / `tracking/` package** — **replaced by**
  `sim-bettor-ledger`; do not resurrect (archived v2 §2.2/2.3).
- **Model speculative tail** — conformal ladder + CQR, CLV-CRPS dashboard,
  TabPFN-as-platform, multi-task NN, spliced/Pareto tails, MZINB — deferred
  behind breadth; pointers in model_improvement_track.md §6.6/§8 and archived
  v2 §Phase 6.
- **Streamlit → FastAPI rewrite** — only if real-time push ever becomes the
  product (archived v2 §Suggestions).
- **Empirical-vs-model ρ overlay** — Correlations Lab heatmap overlay flagging
  pairs the copula mis-prices (P8 spec §6.4).
- **Dashboard logo commission** — the ambient files landed; the `st.logo` slot
  waits on the commissioned mark (`docs/art_briefs/logo_guru.md`).
- **Dashboard follow-ups at lane close** — the constellation residuals in [archive/dashboard-ux.md](archive/dashboard-ux.md)
  §11. The name / star-fill decisions are locked in dfs-products §4; the routed
  debts, headshots and silhouettes each have a lane (§4).
- **Idea backlog** — archived v2 §Suggestions for Further Improvement.

## 9. Doc map (canonical homes)

| Fact | Home |
|---|---|
| Shipped counts / release surface | `src/sportstradamus/data/config/stat_meta.json` (`shipped`) |
| Gate thresholds g1–g6, Gate 2 | [`ship_gate.md`](ship_gate.md) |
| Model lever stack, per-league path, stop rules | [`model_improvement_track.md`](handoffs/model_improvement_track.md) §6–§8 |
| Per-cell gate numbers | `src/sportstradamus/data/training/model_stats.csv` (mirror of the parquet) |
| Which market and pillar to improve first, and how to measure a candidate | [`pillar_sensitivity_study.md`](pillar_sensitivity_study.md) |
| Stable code seams (import-don't-edit contracts) | `docs/ARCHITECTURE.md` §Stable Seams |
| Lane procedure, locked decisions, status | `docs/handoffs/{lane}.md`, closed lanes `docs/archive/{lane}.md` (model track: [`model_improvement_track.md`](handoffs/model_improvement_track.md)) |
| Dashboard UX design (surfaces, slip rail, taxonomy, scars) | [`dashboard_ux_redesign.md`](dashboard_ux_redesign.md) |
| Package map, league/market how-to | `docs/ARCHITECTURE.md` |
| Session law (gates, subagents, hard rules) | `CLAUDE.md` |
| Code style | `docs/STYLE_GUIDE.md` |
| History | `docs/archive/` + git |

## Changelog

- 2026-12-31 — skewnormal-hessian lane opened (§4 row): the centered SkewNormal's non-finite hessians, which hold numpy below 2.
- 2026-12-18 — game-simulation: NBA, NHL, WNBA and MLB engines built (§4 row, §4.1 nodes); Stage 7, the close, is next.
- 2026-12-04 — game-simulation lane opened (§4 row, §4.1 nodes): NFL engine built on `sim-pillar`; other leagues + panels moved off three-pillars.
- 2026-12-01 — three-pillars lane opened (§4 row, §4.1 nodes); dfs-products' game-line stages 4–5 moved to it and the stage-4 go/no-go gate retired by the owner's call; §5 constraint 1 re-cut; hygiene S1 node gone (`src/deprecated/` deleted).
- 2026-10-16 — constellation-art DONE, brief archived; reachability sub-lane closed (code kept), brief archived; sleeper-parity stage 5 acceptance = `bet pickem --platform sleeper` on live slates; NFL row: retrained models on production.
- 2026-10-16 — trued to git: sleeper-parity merged (`b9f8a95e`) → no critical path, §5 constraint 1 re-cut, constraint 3 met, stage 5 acceptance needs re-scope; honest-receipts / story-balance / nfl-ship15 / ledger / dfs-products rows trued; seven closed briefs → `docs/archive/`; §3 CLI names; §4 sub-lane note.
- honest-receipts briefs back: R1 trust layer KILL; R2 pricer sound, legs fail (I5 = payout-truth refresh); R3 skews ≤0.7 pp of 12.5 pp selected-tail gap, rest = selection w/ little at-market info → I6 = model information (feature log, version-age test, as-of inputs); `report tail-scorecard` diagnostic added; §4 row trued.
- honest-receipts lane opened: Receipts/Lab/reflect graded at platform payouts via `realized.py` (flat −110 retired), history gains decision-time columns, three research briefs dispatched; ship_gate devel→main row trued to the implemented rule (no realized-money threshold); §4 row added.
- player-headshots lane DONE: `fetch headshots` cache, monthly job, and the face on the ticket card; owner cleared all five league CDNs for the private box; §4 row trued.
- three follow-on lanes briefed off the dashboard close-out — `cleanup-pass`, `player-headshots`, `constellation-art` (§4 rows, §4.1 nodes); owner locked product names + game-total star fill (dfs-products §4); §8 trimmed.
- dashboard-ux lane closed: Phase E scaffolding (art catalog, manifest loader, favicon, logo slot), constellation modules split, ledger debts fixed or routed; §3/§4/§8 trued; brief archived.
- sleeper-parity stages 0-4 done (EV engine, decision-layer plumb-through, live-rail pricing, ledger integration incl. 2 push-refund bug fixes); PR to devel opened; §4 row trued.
- roadmap trued vs audit: D1/D2 RESOLVED GO; mlb-nhl lane DONE→model-track WS-2; dfs-products ACTIVE; sleeper-parity flagged CRITICAL PATH (next code-heavy lane); §4.1 build-path diagram added; §5 constraints 1+5 merged post parlay.py seam split (payouts.py + joint.py, ARCHITECTURE §Stable Seams); breadth thresholds de-duped to model-track §1; model_stats path fixed.
- dfs-products lane added (game-line combos verify-first, Ladders graduated from §8, alt-line hardening, Rivals pricer); §5 gains its serialization rule; PARLAY_AUDIT refreshed w/ dispositions; stage-0 briefs in docs/archive.
