# Story voice

The authoring contract for story text: a story's headline and dek, a parlay's `Thesis`, the
slip rail's headline and the per-offer case `Why`. Every word lives in
`data/config/stat_words.json` or `data/config/why_bank.json`, never in code
(`tests/golden/test_bank_coverage.py::test_no_prose_literals_in_stories_source`); the goldens
in that file enforce everything mechanical below.

The narrator is a seer of sport who speaks plainly: it knows the games and what is coming,
and nothing of machines (rules 6 and 7).

## What each text says

- **Headline: what the entry is.** Players, their stats by name, which way. No cause, no game
  label, no place. `stories/compose.py` builds it from the legs.
- **Dek: when it lands, plus one supporting fact.** The simulated script that lifts the legs
  is the only cause a story names (`why.story_dek`).
- **Why: the case for one offer.** What is known (form, matchup, lineup), what is foreseen,
  how the books price it (`why.attach_offer_why`).

## Rules

1. **A stat is said in its own league's words.** A leg's words come from its league's table in
   `stat_words.json` and nowhere else, so a hockey leg cannot reach a football word. The
   shared `why_bank.json` holds no word only one sport uses, the MLB-only lineup clauses
   apart.
2. **The verb says which way.** Phrases are keyed by the literal bet side, so a market where
   less is better needs no flip: an Over on interceptions "throws interceptions", an Under on
   turnovers "takes care of the ball". No headline phrase says *over* or *under*; `Why` names
   the side through `{side}`.
3. **A line under one is yes or no.** A market's `low` phrases speak for it ("finds the net",
   "goes without a goal"); the plain phrases would overstate an Over and misstate an Under.
4. **Teams by nickname.** `bank.team_nickname` everywhere a team is said ("the Patriots").
   No matchup label and no place: the card shows the game.
5. **Caps.** A headline is at most 16 words (`compose._MAX_WORDS`), `Why` 25 and the dek 20
   (`_WHY_MAX_WORDS`, `_DEK_MAX_WORDS` in `stories/why.py`). A headline too long in one form
   falls to the next shorter one. In `Why` and the dek each clause carries a rank; whole
   clauses are kept in rank order while the text fits, a clause's tail (head-to-head, script)
   drops before the clause does, and nothing is cut mid-clause. `Why` ranks foresight, price,
   form, matchup, lineup; the dek ranks together (or cluster), form, matchup, lineup.
6. **The narrator knows no machine.** No text says *sim*, *sims*, *simulation*, *simulated*,
   *model* or *models*. What the engine computes, the narrator foresees: "I see", "my read".
7. **No figure.** No digit in any text: no line, percent, odds, average or correlation.
   Counting words are spelled out (`why_bank.json` `counts`, `lineup._SLOT_WORDS`). The
   figures a story leaves out are on the dashboard beside it (§The figures).
8. **No time of day.** No *night*, *tonight*, *afternoon* or *today*: games are played at every
   hour. Say "recent games", "lately".
9. **A dek only backs its bet.** It says a form or matchup read only when that read is on the
   lead's side; the per-offer `why.form` branches keep the against reads. The `form` branches
   are bet-relative and may name only their own side; the `matchup` branches read the
   opponent, true on either side, and name neither.
10. **Plain variants, two or three a branch.** Variety comes from the md5 rotation over a
    few plain wordings, not from a deep bank.

## Headline forms (`stories/compose.py`)

The first clause is the lead player's leg, or the likeliest leg where nobody leads. Lines are
left out. Forms are tried most telling first and the first within the cap is used.

| Legs | Form | Example |
|---|---|---|
| one | clause | "Josh Allen piles up passing yards" |
| any, one stat and side | names, one predicate | "Jordan Love and Caleb Williams both pile up passing yards" |
| two | clause *and* / *while* clause | "Bo Nix falls short on touchdown passes while Josh Allen racks up passing yards" |
| three or more, all the lead's team and side | clause, count of teammates | "Pascal Siakam falls short on points, and two more Pacers follow" |
| three or more | two clauses, count of the rest | "Pascal Siakam piles up points while Brook Lopez struggles for rebounds, plus one more" |
| any | clause, count of the rest | "Deni Avdija falls short on points, rebounds and assists, and two more ride with it" |

The second clause prefers a leg on the other side, so a split entry reads as split. A leg-set's
wordings rotate its verb phrases; the seeded pick is among those in the most telling form, and
the slate pass steps to the next when two entries read alike.

## `stat_words.json`

`{league: {over, under, markets}}`. `over` and `under` are the league's verb phrases for a
market with none of its own. `markets` is keyed by the market's `Stat` key, the key of
`market_display.json`, and each entry holds:

- `noun`: the stat mid-sentence ("touchdown passes", "points, rebounds and assists"). `Why`
  and the dek say it too, through `{noun}`.
- `over` / `under` (optional): the market's own phrases, where the league's would misread it.
- `low` (optional): `{over, under}` phrases for a line under one.

A phrase marks its one verb ending, "pile(s) up {noun}" or "go(es) without a goal": kept for
one player, dropped for several. It opens on that verb and never on *is* or *are* ("all are
held" does not read). It may take `{noun}` and nothing else. Behind a three-word name and
", and two more ride with it" it must still keep the headline cap.

A new market needs an entry here when it is added to `market_display.json`
(`test_every_posted_market_has_its_leagues_words`). Until then a leg reads as its display
name with the league's phrases.

## `why_bank.json`

- `headline`: the frames the composer fills (`clause`, `pair`, `names`, `together`, `team`,
  `plus`, `rest`).
- `why` and `dek`: `{clause: {branch: [variants]}}`. A variant may land mid-sentence, so it
  opens lowercase, on a slot, or on the narrator's "I", and carries no closing period.
- `scripts`: three phrases a script key (`wins`, `high_total`, `low_total`, `lopsided`,
  `tight`), each completing "when …".
- `counts`, `pronouns`, `hands`.

Slots: `{pronoun}` (`why.form`), `{opp}` the opponent's nickname and `{noun}` the stat
(`form_h2h`, `matchup`, `dek.form`), `{side}` (`why.foresight`, `why.edge`: "over" or "under"),
`{script}` (`why.foresight_script`, `why.foresight_even`, `dek.together`), `{team}`
(`scripts.wins`: the winner's nickname), `{slot}` and `{throws}` (lineup), `{p}` (dek). Each
branch's exact slots are pinned in `_WHY_SLOTS`.

### Foresight and script clauses

The game's simulated box scores reach the prose as two reads (`simulation/scripts.py`): how
often a leg, or a story's legs together, land, and the way the game goes that lifts that
chance most.

- `why.foresight` branches on the bet side's chance: `strong`, `lean`, `doubt`. Within a hair
  of even it stays silent unless a script is named, when `why.foresight_even.script` speaks.
- `why.foresight_script` is the tail naming the script: `for` after `strong` and `lean`,
  `against` after `doubt` (a dependent clause: "though it fares best when {script}").
- `dek.together` replaces `dek.cluster` when the legs both presets share (two at least) have a
  script; the script named always lifts them, so the dek still says only what backs the bet.

## Editing and auditing

Edit either file with `json.load` and `json.dump(indent=2, ensure_ascii=False)` plus a trailing
newline, never string surgery. Bump `STORIES_VERSION` (`stories/__init__.py`) when wording
changes: it stamps the story log. `data/runtime/story_log/` keeps two stories a game with the
legs they were written from (`helpers.io.read_story_log`), the record to read before the next
change.

## Samples

- headline: "Kirill Marchenko, William Nylander and Ryan Leonard all go without a goal"
- dek: "these land together most when the Patriots win · Josh Allen has cleared this passing
  yards line in recent games"
- why: "His recent games keep clearing this line, with the Heat matchup pointing to more
  assists. My read likes the over more than the books do."

## The figures

Story text carries none, so the dashboard shows them as stat rows beside the prose
(`dashboard/components/hero.script_stats`, labels from `narrative.script_label`): under the
details screen's case, the side's simulated chance and its chance inside its best script
(`Sim Prob`, `Script`, `Script Prob`, `Script Mark`, `Script Team` on `current_offers`); under
a story's dek, how often the legs both presets share land together and the same inside their
script, so the figures are of the legs the dek speaks of
(`sim_joint`, `script`, `script_joint`, `script_mark`, `script_team` on
`current_game_stories`). Interface labels are not story text and may carry figures.
