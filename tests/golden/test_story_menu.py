"""Story-menu generator golden tests.

Exercises ``prediction.stories.menu.build_game_stories`` on hand-built ``GameScoringContext``
fixtures (synthetic ``GameArrays`` with explicit correlation and probabilities, the shape
``find_correlation`` hands the generator). A game's stories are its families of entries,
tightest pair first and at most five; each loads the family's likeliest entry and its best-paid
one, both worth ``MIN_ENTRY_EV`` or more on the real copula scorer.
"""

from __future__ import annotations

import re
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import io
from sportstradamus.prediction import persist
from sportstradamus.prediction.joint import parlay_payout_prob, psd_or_none
from sportstradamus.prediction.parlay import (
    GameArrays,
    GameScoringContext,
    leg_market_map,
    resolve_leg_stat,
)
from sportstradamus.prediction.payouts import payout_curve_for
from sportstradamus.prediction.stories import menu as menu_mod
from sportstradamus.prediction.stories.bank import why_bank
from sportstradamus.prediction.stories.families import MIN_ENTRY_EV
from sportstradamus.prediction.stories.legs import validate_parlay_legs
from sportstradamus.prediction.stories.menu import build_game_stories
from sportstradamus.prediction.stories.pricing import score_subset


def _leg_keys(legs: list[dict]) -> frozenset:
    return frozenset((leg["player"], leg["bet"], leg["line"], leg["market"]) for leg in legs)


def _bet_id(legs: list[dict]) -> tuple[int, ...]:
    """A row's legs back to their fixture positions (``_ctx`` names leg i ``Player{i}``)."""
    return tuple(int(leg["player"].removeprefix("Player")) for leg in legs)


def _priced(sctx, bet_id, p) -> float:
    """The copula scorer called directly: the value of a unit staked when the legs win with ``p``.

    ``_ctx`` sets every pick multiplier and pair modifier to 1, so the payout is the
    size's base.
    """
    g = sctx.g
    arr = np.asarray(bet_id)
    size = len(bet_id)
    payout = sctx.payout_base_by_size[size]
    sig = psd_or_none(g.C[np.ix_(bet_id, bet_id)])
    return float(
        parlay_payout_prob(p[arr], g.p_push[arr], sig, size, 1.0, payout, sctx.full_payouts, payout)
    )


def _ctx(
    probs,
    corr,
    *,
    fits=None,
    evs=None,
    platform="Underdog",
    teams=None,
    game="AAA/BBB",
    max_size=None,
    players=None,
    bets=None,
    stars=None,
    date="2026-06-12",
    commence="",
):
    """Build one synthetic GameScoringContext + its matching offers frame.

    ``probs`` is each leg's claimed chance (``p_model``, ``Win Prob``) and ``fits``
    its fitted one (``p_fit``, ``Fit Prob``), the claimed chance unless given.
    ``evs`` is each leg's ``EV``: 0.90 unless given, under 1 like every leg on the
    live board, and tied, so an order by it falls to the earlier leg. ``stars`` is
    the offers frame's ``Star`` column (all 0.0 by default, so a seed falls to the
    earlier player name).
    """
    n = len(probs)
    probs = np.asarray(probs, dtype=float)
    fits = probs.copy() if fits is None else np.asarray(fits, dtype=float)
    evs = [0.90] * n if evs is None else evs
    teams = teams or (["AAA"] * (n // 2) + ["BBB"] * (n - n // 2))
    players = players or [f"Player{i}" for i in range(n)]
    bets = bets or ["Over"] * n
    stars = [0.0] * n if stars is None else stars
    names = ["Points", "Rebounds", "Assists", "Steals", "Blocks", "Turnovers", "FG3M", "FTM"]
    markets = [names[i % len(names)] for i in range(n)]
    g = GameArrays(
        C=np.asarray(corr, dtype=float),
        M=np.ones((n, n)) - np.eye(n),
        EV=np.zeros((n, n)),
        lift=np.ones((n, n)),
        p_model=probs,
        p_fit=fits,
        p_books=probs.copy(),
        p_push=np.zeros(n),
        boosts=np.ones(n),
        opp_boost=np.full(n, np.nan),
    )
    bet_df = {
        i: {
            "EV": evs[i],
            "Fit Prob": fits[i],
            "Pick": False,
            "Bet": bets[i],
            "Team": teams[i],
            "Player": players[i],
            "Market": markets[i],
            "Line": 5.5 + i,
            "Win Prob": probs[i],
            "Commence": commence,
        }
        for i in range(n)
    }
    search, full = payout_curve_for(platform, "pooled")
    if max_size is not None:
        full = {s: full[s] for s in full if s <= max_size}
    pay_base = {s: search[s - 2] for s in range(2, len(search) + 2) if s <= max(full)}
    sctx = GameScoringContext(
        platform=platform,
        league="NBA",
        game=game,
        date=date,
        g=g,
        bet_df=bet_df,
        leg_indices=tuple(range(n)),
        full_payouts=full,
        payout_base_by_size=pay_base,
        max_size=max(pay_base),
    )
    stat_by_label = leg_market_map("NBA", platform)
    offers = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Date": date,
                "Player": players[i],
                "Bet": bets[i],
                "Line": 5.5 + i,
                "Market": markets[i],
                "Stat": resolve_leg_stat(markets[i], stat_by_label),
                "Game": game,
                "Team": teams[i],
                "Position": "",
                "Avg 5": 2.0,
                "DVPOA": 0.10,
                "Star": stars[i],
            }
            for i in range(n)
        ]
    )
    return sctx, offers


def _context_frame(*games, date="2026-06-12", shape="shootout"):
    """Context frame giving each game one script; a shootout by default, so an Over may lead."""
    return pd.DataFrame([{"League": "NBA", "Game": g, "Date": date, "shape": shape} for g in games])


def _block_diag_corr(block_sizes, rho):
    """A correlation matrix of independent ρ-blocks (each block = one cluster)."""
    n = sum(block_sizes)
    corr = np.eye(n)
    start = 0
    for size in block_sizes:
        for i, j in combinations(range(start, start + size), 2):
            corr[i, j] = corr[j, i] = rho
        start += size
    return corr


def test_caps_at_five_stories():
    corr = _block_diag_corr([2] * 6, 0.4)  # six separable two-leg clusters
    # Interleave teams so every 2-leg block spans both sides — a single-team block
    # is not a valid parlay and the menu would (correctly) drop it.
    sctx, offers = _ctx([0.62] * 12, corr, teams=["AAA", "BBB"] * 6)
    out = build_game_stories([sctx], offers, pd.DataFrame(), None)
    assert out["story_id"].nunique() == 5
    assert set(out["objective"]) == {"builder", "moon"}
    assert len(out) == 10  # five stories × two objectives


def test_legs_that_move_together_make_a_story_and_uncorrelated_ones_make_none():
    probs, teams = [0.66, 0.65, 0.64], ["AAA", "BBB", "AAA"]
    apart, offers = _ctx(probs, np.eye(3), teams=teams)
    assert build_game_stories([apart], offers, pd.DataFrame(), None).empty
    # One player's own markets move together and never share an entry.
    alone, offers = _ctx(probs, _block_diag_corr([3], 0.4), players=["A"] * 3)
    assert build_game_stories([alone], offers, pd.DataFrame(), None).empty


def test_a_preset_may_lose_a_little_and_a_game_with_only_worse_has_no_story():
    """Owner rule (2026-12-26): presets load winning entries, and slightly losing ones so a
    night of thin edges keeps some. The two-pick entry is worth 0.96, then 0.93."""
    for fit, stories in ((0.498, 1), (0.489, 0)):
        sctx, offers = _ctx([0.70] * 2, _block_diag_corr([2], 0.15), fits=[fit] * 2)
        out = build_game_stories([sctx], offers, pd.DataFrame(), None)
        assert out["story_id"].nunique() == stories, _priced(sctx, (0, 1), sctx.g.p_fit)
        assert out["ev"].between(MIN_ENTRY_EV, 1).all()


def test_stories_run_tightest_first_and_each_is_led_by_its_brightest_player():
    """The loosest block holds the likeliest legs and the brightest star, and still comes last."""
    corr = _block_diag_corr([2, 2, 2], 0.2)
    corr[2, 3] = corr[3, 2] = 0.5
    corr[4, 5] = corr[5, 4] = 0.35
    corr[np.ix_([0, 1], [2, 3, 4, 5])] = corr[np.ix_([2, 3, 4, 5], [0, 1])] = -0.1
    corr[np.ix_([2, 3], [4, 5])] = corr[np.ix_([4, 5], [2, 3])] = -0.1
    sctx, offers = _ctx(
        [0.70, 0.70, 0.62, 0.61, 0.60, 0.60],
        corr,
        teams=["AAA", "BBB"] * 3,
        bets=["Over"] * 2 + ["Under"] * 2 + ["Over"] * 2,
        stars=[3.0, 0.0, 0.0, 2.0, 1.0, 0.0],
    )
    out = build_game_stories([sctx], offers, _context_frame("AAA/BBB"), None)
    builder = out[out["objective"] == "builder"].set_index("story_id")
    assert builder["lead_player"].to_dict() == {
        "AAA/BBB#0": "Player3",
        "AAA/BBB#1": "Player4",
        "AAA/BBB#2": "Player0",
    }
    assert builder["lead_side"].tolist() == ["Under", "Over", "Over"]
    assert builder["star"].tolist() == [2.0, 1.0, 3.0]
    # The lead sits in both presets of its story, on the side it leads.
    for row in out.to_dict("records"):
        assert (row["lead_player"], row["lead_side"]) in {
            (leg["player"], leg["bet"]) for leg in row["legs"]
        }
    # The slate pass flags one story on both of its rows.
    flagged = out[out["lead"]]
    assert flagged["story_id"].nunique() == 1 and len(flagged) == 2


def test_led_story_headline_is_routed_to_its_lead(monkeypatch):
    leads = []

    def stub(_legs, _ctxs, lead=None):
        leads.append(lead)
        return ["Story"], 0, {}

    monkeypatch.setattr(menu_mod, "thesis_variants", stub)
    sctx, offers = _ctx(
        [0.66, 0.65, 0.70, 0.69],
        _block_diag_corr([2, 2], 0.4),
        teams=["AAA", "BBB"] * 2,
        bets=["Over", "Over", "Under", "Under"],
    )
    out = build_game_stories([sctx], offers, _context_frame("AAA/BBB"), None)
    assert out["lead_side"].tolist() == ["Over", "Over", "Under", "Under"]
    assert leads == ["Player0", "Player2"]


def test_one_lead_per_menu_and_the_brighter_over_lead_takes_the_over():
    # Two games leave one Over lead. AAA/BBB's Over lead is the brighter, so the game
    # takes it although ZZZ/YYY tips first.
    corr = _block_diag_corr([2, 2], 0.4)

    def game(name, commence, stars=None):
        return _ctx(
            [0.66, 0.65, 0.66, 0.65],
            corr,
            game=name,
            teams=[name[:3], name[-3:]] * 2,
            players=[f"{name}{i}" for i in range(4)],
            bets=["Over", "Over", "Under", "Under"],
            stars=stars,
            date="2026-10-03",
            commence=commence,
        )

    early, offers_early = game("ZZZ/YYY", "2026-10-03T17:00:00Z")
    late, offers_late = game("AAA/BBB", "2026-10-03T20:00:00Z", stars=[2.0, 0.0, 0.0, 0.0])
    offers = pd.concat([offers_early, offers_late], ignore_index=True)
    out = build_game_stories(
        [late, early], offers, _context_frame("AAA/BBB", "ZZZ/YYY", date="2026-10-03"), None
    )
    assert out["lead"].dtype == bool
    menus = out[out["lead"]].groupby(["platform", "Date", "Game"])
    assert menus["story_id"].nunique().eq(1).all()
    assert menus["objective"].nunique().eq(2).all()  # both rows of the one story
    sides = out[out["lead"]].drop_duplicates("story_id").set_index("Game")["lead_side"]
    assert sides.to_dict() == {"AAA/BBB": "Over", "ZZZ/YYY": "Under"}


def test_commence_by_game_takes_the_first_non_empty_commence(monkeypatch):
    captured = {}
    real = menu_mod.assign_leads

    def spy(frame, commence_by_game):
        captured.update(commence_by_game)
        return real(frame, commence_by_game)

    monkeypatch.setattr(menu_mod, "assign_leads", spy)
    corr = _block_diag_corr([2], 0.4)
    # Sleeper rows carry no tip and come first; the Underdog context fills the key.
    sleeper, offers = _ctx([0.66, 0.65], corr, platform="Sleeper")
    underdog, _ = _ctx([0.66, 0.65], corr, commence="2026-06-12T23:00:00Z")
    untimed, _ = _ctx([0.66, 0.65], corr, game="CCC/DDD", teams=["CCC", "DDD"])
    build_game_stories([sleeper, underdog, untimed], offers, pd.DataFrame(), None)
    assert captured == {
        ("2026-06-12", "AAA/BBB"): "2026-06-12T23:00:00Z",
        ("2026-06-12", "CCC/DDD"): "",
    }


def test_builder_is_the_likeliest_entry_worth_playing_and_moon_the_best_paid():
    """Among the entries that hold the tightest pair and clear the floor on the fitted chances,
    which run against the claimed ones; a leg that pulls against the pair joins neither."""
    corr = _block_diag_corr([5], 0.1)
    corr[2, 3] = corr[3, 2] = 0.4
    corr[4, [2, 3]] = corr[[2, 3], 4] = -0.2
    sctx, offers = _ctx(
        [0.80, 0.75, 0.70, 0.45, 0.80],
        corr,
        fits=[0.55, 0.60, 0.56, 0.54, 0.80],
        teams=["AAA", "BBB", "AAA", "BBB", "AAA"],
    )
    out = build_game_stories([sctx], offers, pd.DataFrame(), None)
    out = out[out["story_id"] == "AAA/BBB#0"].set_index("objective")
    stat_by_label = leg_market_map(sctx.league, sctx.platform)
    entries = [
        score_subset((2, 3, *more), sctx, stat_by_label)
        for size in range(3)
        for more in combinations([0, 1], size)
    ]
    worth = [entry for entry in entries if entry["ev"] >= MIN_ENTRY_EV]
    likeliest = max(worth, key=lambda entry: entry["win_prob"])
    best_paid = max(worth, key=lambda entry: entry["payout"])
    assert _leg_keys(out.loc["builder", "legs"]) == _leg_keys(likeliest["legs"])
    assert _leg_keys(out.loc["moon", "legs"]) == _leg_keys(best_paid["legs"])
    assert out.loc["builder", "bet_size"] < out.loc["moon", "bet_size"]


def test_play_type_cap_honored():
    corr = _block_diag_corr([6], 0.25)
    probs = [0.71, 0.70, 0.69, 0.68, 0.67, 0.66]
    # Underdog pooled reaches the 6-leg flex.
    ud = build_game_stories([_ctx(probs, corr)[0]], _ctx(probs, corr)[1], pd.DataFrame(), None)
    assert ud["bet_size"].max() == 6
    # A 3-cap platform (truncated payout table) never emits a 4+ leg story.
    capped_sctx, capped_offers = _ctx(probs, corr, max_size=3)
    capped = build_game_stories([capped_sctx], capped_offers, pd.DataFrame(), None)
    assert capped["bet_size"].max() <= 3


def test_platforms_are_independent():
    """Each platform prices the same legs on its own table: Underdog's pays 3.5x and 6.5x, and
    Sleeper pays the picks' own multipliers, one of which here leaves no entry worth playing."""
    corr = _block_diag_corr([3], 0.3)
    menus = {}
    for sleeper_pays in (1.0, 1.7):
        underdog, offers = _ctx([0.72, 0.70, 0.68], corr, platform="Underdog")
        sleeper, _ = _ctx([0.72, 0.70, 0.68], corr, platform="Sleeper")
        sleeper.g.boosts[:] = sleeper_pays
        out = build_game_stories([underdog, sleeper], offers, pd.DataFrame(), None)
        menus[sleeper_pays] = dict(list(out.groupby("platform")["ev"]))
    assert menus[1.0].keys() == {"Underdog"} and menus[1.7].keys() == {"Underdog", "Sleeper"}
    assert menus[1.7]["Underdog"].tolist() == menus[1.0]["Underdog"].tolist()
    assert menus[1.7]["Sleeper"].tolist() != menus[1.7]["Underdog"].tolist()


def test_rows_price_the_fit_beside_the_claim_and_stake_nothing():
    """``ev`` and ``joint_p`` price a preset on the fitted chances and ``model_ev`` prices
    the same legs on the claimed ones, so the two differ wherever the chances do. Each
    preset's fitted value clears 1, where full Kelly would stake it, yet ``kelly_stake``
    is 0.0: an entry gets no stake until the entries' money record supports one."""
    sctx, offers = _ctx(
        [0.70, 0.65, 0.60],
        _block_diag_corr([3], 0.3),
        fits=[0.50, 0.55, 0.60],
        teams=["AAA", "BBB", "AAA"],
    )
    out = build_game_stories([sctx], offers, pd.DataFrame(), None)
    assert len(out) == 2
    for row in out.to_dict("records"):
        bet_id = _bet_id(row["legs"])
        assert row["ev"] == pytest.approx(_priced(sctx, bet_id, sctx.g.p_fit), rel=1e-3)
        assert row["model_ev"] == pytest.approx(_priced(sctx, bet_id, sctx.g.p_model), rel=1e-3)
        assert row["joint_p"] == pytest.approx(row["ev"] / sctx.payout_base_by_size[len(bet_id)])
        assert 1 < row["ev"] < row["model_ev"] - 0.5
        assert row["kelly_stake"] == 0.0


def test_flex_loss_tier_prices_the_largest_multipliers_times_the_pair_modifier():
    # One sure loss on a 5-pick Flex: the 1-loss tier pays on the four largest pick
    # multipliers, whichever pick lost, times the pair-modifier product.
    sctx, _ = _ctx([1.0, 1.0, 0.0, 1.0, 1.0], np.eye(5))
    sctx.g.boosts[:] = [0.9, 1.1, 1.2, 0.8, 1.0]  # the loser holds the largest multiplier
    sctx.g.M[0, 1] = sctx.g.M[1, 0] = 0.85
    stat_by_label = leg_market_map(sctx.league, sctx.platform)

    scored = score_subset((0, 1, 2, 3, 4), sctx, stat_by_label)

    one_loss_tier = sctx.full_payouts[5][1]
    assert scored["win_prob"] == 0
    assert scored["ev"] == pytest.approx(one_loss_tier * 1.2 * 1.1 * 0.9 * 0.85, rel=1e-3)


def test_an_over_leads_only_a_shootout_or_a_blowout():
    """Owner rule (2026-10-17): in a grind, a coinflip, an unquoted game ("even") or a game with
    no context row, a family of Overs stays on the menu and nobody leads it."""
    sctx, offers = _ctx(
        [0.66, 0.65, 0.70, 0.69],
        _block_diag_corr([2, 2], 0.4),
        teams=["AAA", "BBB"] * 2,
        bets=["Over", "Over", "Under", "Under"],
    )
    for shape in ("shootout", "blowout", "grind", "coinflip", "even", None):
        led = {"Over", "Under"} if shape in ("shootout", "blowout") else {"Under", ""}
        context = pd.DataFrame() if shape is None else _context_frame("AAA/BBB", shape=shape)
        out = build_game_stories([sctx], offers, context, None)
        assert set(out["lead_side"]) == led, shape


def test_a_story_reads_its_own_games_context_and_its_own_legs_offers():
    """A ``Game`` label names no game and a player, side and line no offer. An NBA and an NHL
    game share ``TOR/WAS`` on one board and a matchup repeats on a later date, so a story
    reads the script of its own league and date; a player posts two markets at one line, so
    a leg reads the offer of its own market."""
    sctx, offers = _ctx(
        [0.66, 0.65, 0.70, 0.69],
        _block_diag_corr([2, 2], 0.4),
        teams=["AAA", "BBB"] * 2,
        bets=["Over", "Over", "Under", "Under"],
        game="TOR/WAS",
    )
    context = pd.concat(
        [
            _context_frame("TOR/WAS", shape="shootout"),
            _context_frame("TOR/WAS", shape="grind").assign(League="NHL"),
            _context_frame("TOR/WAS", shape="grind", date="2026-06-14"),
        ]
    )
    other_market = offers.iloc[[0]].assign(Market="Other", Stat="other", Star=3.0)

    out = build_game_stories([sctx], pd.concat([other_market, offers]), context, None)

    assert "Over" in set(out["lead_side"])
    assert out["star"].max() == 0.0


def _row_players(legs: list[dict]) -> list[str]:
    return [leg["player"] for leg in legs]


def test_presets_are_entries_an_app_takes():
    """Distinct players and both teams, in a game whose tightest legs are one player's own
    markets and whose tight pairs sit on one team."""
    corr = _block_diag_corr([4, 2], 0.6)
    corr[:4, 4:] = corr[4:, :4] = 0.05
    sctx, offers = _ctx(
        [0.66, 0.65, 0.64, 0.63, 0.62, 0.61],
        corr,
        teams=["AAA"] * 4 + ["BBB"] * 2,
        players=["Star", "Star", "Star", "Mate", "Foe", "Rival"],
    )
    out = build_game_stories([sctx], offers, pd.DataFrame(), None)
    assert not out.empty
    records = list(sctx.bet_df.values())
    for legs in out["legs"]:
        held = [
            next(r for r in records if (r["Player"], r["Line"]) == (leg["player"], leg["line"]))
            for leg in legs
        ]
        assert validate_parlay_legs(held)[0]


def test_single_team_game_emits_single_team_story():
    # When the game's story legs are ALL on one team, a single-team preset IS allowed —
    # the user completes it with a cross-game satellite leg in the editor. (Whole-game gate.)
    corr = _block_diag_corr([3], 0.3)
    sctx, offers = _ctx([0.66, 0.65, 0.64], corr, teams=["AAA", "AAA", "AAA"])
    out = build_game_stories([sctx], offers, pd.DataFrame(), None)
    assert not out.empty
    team_of = dict(zip(offers["Player"], offers["Team"], strict=True))
    for legs in out["legs"]:
        players = _row_players(legs)
        assert len(set(players)) == len(players)  # distinct players still required
        assert {team_of[p] for p in players} == {
            "AAA"
        }  # single-team preset, the game being one-sided


def _divergent_presets():
    """One story whose Moon adds legs its Builder leaves out."""
    corr = _block_diag_corr([5], 0.1)
    sctx, offers = _ctx([0.90, 0.75, 0.70, 0.65, 0.60], corr, teams=["AAA", "BBB"] * 2 + ["AAA"])
    return build_game_stories([sctx], offers, pd.DataFrame(), None)


def test_builder_and_moon_share_headline_and_dek():
    """One story, one headline, one dek — the mode chip must never swap the prose."""
    out = _divergent_presets()
    builder = out[out["objective"] == "builder"].iloc[0]
    moon = out[out["objective"] == "moon"].iloc[0]
    assert _leg_keys(builder["legs"]) != _leg_keys(moon["legs"])  # divergent presets
    for _sid, grp in out.groupby("story_id"):
        assert grp["headline"].nunique() == 1
        assert grp["dek"].nunique() == 1
        # The headline names only players both presets share.
        shared = set.intersection(*(set(_row_players(legs)) for legs in grp["legs"]))
        named = set(re.findall(r"Player\d+", grp["headline"].iloc[0]))
        assert named <= shared


def test_headlines_dedupe_across_a_slate(monkeypatch):
    """Two games on one (platform, Date) draw distinct variants; another date starts fresh."""
    monkeypatch.setattr(
        menu_mod,
        "thesis_variants",
        lambda _legs, _ctxs, lead=None: (["Same story", "Second story"], 0, {}),
    )
    corr = _block_diag_corr([2], 0.4)
    first, offers = _ctx([0.66, 0.65], corr)
    second, _ = _ctx([0.66, 0.65], corr, game="CCC/DDD", teams=["CCC", "DDD"], players=["C", "D"])
    tomorrow, _ = _ctx(
        [0.66, 0.65],
        corr,
        game="EEE/FFF",
        teams=["EEE", "FFF"],
        players=["E", "F"],
        date="2026-06-13",
    )
    out = build_game_stories([first, second, tomorrow], offers, pd.DataFrame(), None)
    headlines = out.drop_duplicates("story_id").set_index("Game")["headline"]
    assert headlines.to_dict() == {
        "AAA/BBB": "Same story",
        "CCC/DDD": "Second story",
        "EEE/FFF": "Same story",
    }


def test_dek_is_deterministic_and_reads_core_correlation():
    corr = np.eye(2)
    corr[0, 1] = corr[1, 0] = 0.45
    sctx, offers = _ctx([0.62, 0.60], corr)
    first = build_game_stories([sctx], offers, _context_frame("AAA/BBB"), None)
    second = build_game_stories([sctx], offers, _context_frame("AAA/BBB"), None)
    assert first["dek"].tolist() == second["dek"].tolist()
    dek = first["dek"].iloc[0]
    assert dek
    # The 2-leg core's mean pairwise rho clears the floor, so the cluster clause speaks.
    assert any(v in dek for v in why_bank()["dek"]["cluster"])
    # The anchor's form/matchup clauses render only if offer_index keeps the
    # "Avg 5"/"DVPOA" facts — Player0 is the Over lead and the leg with the highest
    # fitted chance, so it is the dek's subject either way.
    assert "Player0" in dek


def _led_pair_stories() -> pd.DataFrame:
    """An Over-led story of Player0 and Player1 and an Under-led one of Player2 and Player3.

    Player1 and Player3 carry the higher fitted chance, Player0 and Player2 the star. Every
    offer runs 2.0 above its line in a matchup that gives the stat (``_ctx``), so those facts
    back an Over and cut against an Under.
    """
    corr = _block_diag_corr([2, 2], 0.4)
    corr[:2, 2:] = corr[2:, :2] = -0.1
    sctx, offers = _ctx(
        [0.60, 0.70, 0.60, 0.66],
        corr,
        teams=["AAA", "BBB"] * 2,
        bets=["Over", "Over", "Under", "Under"],
        stars=[2.0, 0.0, 2.0, 0.0],
    )
    out = build_game_stories([sctx], offers, _context_frame("AAA/BBB"), None)
    return out.drop_duplicates("story_id")


def test_led_story_dek_is_about_its_lead():
    """A led story's dek names its lead and nobody else, not the likelier leg beside him."""
    stories = _led_pair_stories().set_index("lead_side")
    assert stories["lead_player"].to_dict() == {"Over": "Player0", "Under": "Player2"}
    over_dek, under_dek = stories.loc["Over", "dek"], stories.loc["Under", "dek"]
    assert set(re.findall(r"Player\d", over_dek)) == {"Player0"}
    above_for = why_bank()["dek"]["form"]["above_for"]
    assert any(v.format(p="Player0") in over_dek for v in above_for)
    # An Under lead running above the line in a matchup that gives the stat gets neither
    # the form nor the matchup clause: the dek keeps the cluster read and names nobody
    # (the per-offer Why keeps both reads, see test_stories).
    assert under_dek in why_bank()["dek"]["cluster"]


def test_a_simulated_games_script_binds_the_dek_and_fills_the_rows_read():
    """A game the run simulated reads each preset's legs off its scripts: the dek says the
    script that lifts the shared legs in place of the cluster clause, and each row keeps the
    read for the story card. A game it did not simulate keeps the cluster clause and blanks."""
    corr = np.eye(2)
    corr[0, 1] = corr[1, 0] = 0.45
    sctx, offers = _ctx([0.62, 0.60], corr)
    read = SimpleNamespace(chance=0.31, script="lopsided", script_chance=0.42, mark=12.0, team="")
    asked = []
    scripts = SimpleNamespace(read=lambda legs: asked.append(legs) or read)
    sims = {(sctx.league, sctx.date, sctx.game): scripts}
    told = build_game_stories([sctx], offers, _context_frame("AAA/BBB"), None, sims)
    bank = why_bank()
    bound = {
        v.format(script=phrase)
        for v in bank["dek"]["together"]
        for phrase in bank["scripts"]["lopsided"]
    }
    for dek in told["dek"]:
        assert any(v in dek for v in bound), dek
        assert not any(v in dek for v in bank["dek"]["cluster"])
    assert told[
        ["sim_joint", "script", "script_joint", "script_mark", "script_team"]
    ].drop_duplicates().to_dict("records") == [
        {
            "sim_joint": 0.31,
            "script": "lopsided",
            "script_joint": 0.42,
            "script_mark": 12.0,
            "script_team": "",
        }
    ]
    # One read a story, of the legs both presets share: one leg lands together with nothing.
    assert len(asked) == told["story_id"].nunique()
    assert all(len(legs) >= 2 and "Player" in leg for legs in asked for leg in legs)
    untold = build_game_stories([sctx], offers, _context_frame("AAA/BBB"), None, {})
    assert untold["script"].eq("").all() and untold["sim_joint"].isna().all()


def test_the_story_log_keeps_two_stories_a_menu_and_a_reruns_text(tmp_path, monkeypatch):
    """Each run logs the menu's headlined story and one other with the legs both presets
    share; a later run of the same date retells a story in place."""
    monkeypatch.setattr(io, "STORY_LOG_DIR", tmp_path)
    sctx, offers = _ctx(
        [0.66, 0.65, 0.70, 0.69, 0.64, 0.63],
        _block_diag_corr([2, 2, 2], 0.4),
        teams=["AAA", "BBB"] * 3,
        bets=["Under"] * 6,
    )
    stories = build_game_stories([sctx], offers, _context_frame("AAA/BBB"), None)
    assert stories["story_id"].nunique() == 3

    persist.write_story_log(stories, pd.Timestamp("2026-06-12 15:00"))
    persist.write_story_log(stories.assign(headline="Retold"), pd.Timestamp("2026-06-12 18:00"))

    logged = io.read_story_log(["2026-06-12"])
    assert len(logged) == 2 and logged["lead"].sum() == 1
    assert set(logged["headline"]) == {"Retold"}
    assert set(logged["scored_at"]) == {pd.Timestamp("2026-06-12 18:00")}
    for story in logged.to_dict("records"):
        presets = stories.loc[stories["story_id"] == story["story_id"], "legs"]
        shared = set.intersection(*({leg["player"] for leg in legs} for legs in presets))
        assert {leg["player"] for leg in story["legs"]} == shared
        assert set(story["legs"][0]) == {"league", "player", "team", "stat", "bet", "line"}
