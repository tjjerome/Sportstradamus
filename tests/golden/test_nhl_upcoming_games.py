"""The NHL schedule read behind serve-time ``Home`` and the predicted goalie: dobbersports.

``StatsNHL._fetch_upcoming_games_nhl`` reads the week's games, then each game's detail for its
date and predicted goalies. The stub answers only at the API's current host, in the live
responses' shape trimmed to the keys the read uses, so a request to a host that no longer
resolves comes back empty, as the scraper returns it. Nothing here touches the network.
"""

from datetime import date

from sportstradamus.stats import nhl
from sportstradamus.stats.nhl import StatsNHL

_API = "https://core-api.dobbersports.com/v1"
_TODAY = date(2026, 11, 30)

_WEEKLY = {
    "data": {
        "content": {
            "weeklyGames": [
                {
                    "teamName": "Buffalo Sabres",
                    "games": [
                        {
                            "gameId": "g1",
                            "teamType": "AWAY",
                            "opponentTeam": {"name": "Edmonton Oilers"},
                        }
                    ],
                },
                {
                    "teamName": "Edmonton Oilers",
                    "games": [
                        {
                            "gameId": "g1",
                            "teamType": "HOME",
                            "opponentTeam": {"name": "Buffalo Sabres"},
                        }
                    ],
                },
            ]
        }
    }
}
_GAME = {
    "data": {
        "gameDate": "2026-12-01T01:00:00Z",
        "predictedGoalies": {
            "HOME": [{"goalie": {"fullName": "Stuart Skinner"}}],
            "AWAY": [{"goalie": {"fullName": "Devon Levi"}}],
        },
    }
}


class _Dobbersports:
    """Answers the API's two paths at its current host; any other URL gets nothing."""

    def get(self, url: str) -> dict:
        answers = {f"{_API}/weekly-schedule/weekly-games?week=0": _WEEKLY, f"{_API}/game/g1": _GAME}
        return answers.get(url, {})


def test_each_team_gets_its_opponent_side_and_predicted_goalie(monkeypatch):
    monkeypatch.setattr(nhl, "scraper", _Dobbersports())
    stats = StatsNHL.__new__(StatsNHL)

    stats._fetch_upcoming_games_nhl(_TODAY)

    assert stats.upcoming_games == {
        "BUF": {"Opponent": "EDM", "Home": False, "Goalie": "Devon Levi"},
        "EDM": {"Opponent": "BUF", "Home": True, "Goalie": "Stuart Skinner"},
    }
