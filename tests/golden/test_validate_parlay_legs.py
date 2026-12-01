"""Pins for ``stories.legs.validate_parlay_legs`` — same-game parlay validity rules.

A valid same-game entry has distinct subjects, covers both teams with its player legs,
and holds a line only beside a player of each of its game's teams. The rule lives
in the prediction layer so both sides share one copy: the constellation builder
gates lock-in on it, and the story-menu preset generator enumerates only valid
subsets (so a seeded preset is valid by construction).
"""

from __future__ import annotations

from sportstradamus.prediction.stories.legs import validate_parlay_legs


def _leg(player: str, team: str | None) -> dict:
    return {"Player": player, "Team": team}


def test_both_teams_distinct_players_is_valid():
    ok, reason = validate_parlay_legs([_leg("A", "NYK"), _leg("B", "SAS")])
    assert ok
    assert reason == ""


def test_duplicate_player_is_invalid():
    ok, reason = validate_parlay_legs([_leg("A", "NYK"), _leg("A", "SAS")])
    assert not ok
    assert "player" in reason.lower()


def test_single_team_is_invalid():
    ok, reason = validate_parlay_legs([_leg("A", "NYK"), _leg("B", "NYK")])
    assert not ok
    assert "team" in reason.lower()


def test_legs_without_team_dont_count_toward_both_sides():
    # A combo leg carrying no Team can't satisfy the both-teams rule on its own.
    ok, _ = validate_parlay_legs([_leg("A", "NYK"), _leg("B", None)])
    assert not ok


def test_single_team_valid_when_both_teams_not_required():
    # The story menu relaxes the both-teams rule for a game whose model edge is
    # one-sided — a single-team preset is then a legitimate starting point.
    ok, reason = validate_parlay_legs(
        [_leg("A", "NYK"), _leg("B", "NYK")], require_both_teams=False
    )
    assert ok
    assert reason == ""


def test_duplicate_player_invalid_even_without_both_teams_rule():
    # Relaxing the both-teams rule never relaxes the distinct-player rule.
    ok, reason = validate_parlay_legs(
        [_leg("A", "NYK"), _leg("A", "NYK")], require_both_teams=False
    )
    assert not ok
    assert "player" in reason.lower()


def _line(market: str, level: str = "matchup", team: str = "BOS") -> dict:
    """A line of the BOS/NYK game, keyed on ``team``: the home side unless a team's own."""
    return {
        "Player": team,
        "Team": team,
        "Game": "BOS/NYK",
        "Market": market,
        "Market Level": level,
    }


def test_a_line_needs_a_player_of_each_of_its_teams_beside_it():
    # Underdog refuses a game line unless a player of both teams is selected.
    moneyline = _line("match moneyline")
    ok, reason = validate_parlay_legs([moneyline, _leg("A", "BOS")])
    assert not ok
    assert reason
    assert validate_parlay_legs([moneyline, _leg("A", "BOS"), _leg("B", "NYK")]) == (True, "")


def test_relaxing_both_teams_never_relaxes_a_lines_own_rule():
    ok, _ = validate_parlay_legs(
        [_line("match moneyline"), _leg("A", "BOS"), _leg("C", "MIA")], require_both_teams=False
    )
    assert not ok


def test_a_line_never_counts_as_a_side():
    # The NYK team line names NYK, not a player of it.
    ok, _ = validate_parlay_legs([_line("team points", "team", "NYK"), _leg("A", "BOS")])
    assert not ok


def test_a_games_matchup_and_total_never_share_an_entry():
    legs = [
        _line("match spread"),
        _line("match points", "game"),
        _leg("A", "BOS"),
        _leg("B", "NYK"),
    ]
    ok, reason = validate_parlay_legs(legs)
    assert not ok
    assert "line" in reason.lower()


def test_a_combo_shares_a_subject_with_its_player():
    ok, reason = validate_parlay_legs([_leg("A Smith", "NYK"), _leg("A Smith + B Jones", "SAS")])
    assert not ok
    assert "player" in reason.lower()
