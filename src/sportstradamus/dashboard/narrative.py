"""Narrative display values and cross-surface handoffs from the prophecize snapshots.

Pure lookups the Tonight, Games, and deep-dive surfaces use to turn the precomputed
thesis and game-context artifacts into per-game display text — no Streamlit, no I/O, so
they unit-test directly. Most key on the canonical ``Game`` slash key (``"NYK/SAS"``)
plus ``Date`` so a doubleheader's two games stay distinct.
"""

from __future__ import annotations

import html

import pandas as pd

from sportstradamus.dashboard import theme
from sportstradamus.prediction.team_legs import is_line

# Game-shape gloss, shared by the Games banner and the deep-dive context strip.
SHAPE_HELP = (
    "Projected game script: shootout (high total), grind (low total), blowout "
    "(lopsided), coinflip (tight), or clouded (no moneyline quoted yet). It tilts "
    "which counting stats run hot."
)

# Display name per pipeline shape, the hover word of its glyph. ``classify_shape`` returns
# "even" when no moneyline was quoted — an unknown-sentinel, not a game script — so it shows
# as "Clouded" on the cloud glyph rather than implying a read on the game.
SHAPE_DISPLAY = {
    "shootout": "Shootout",
    "blowout": "Blowout",
    "coinflip": "Coinflip",
    "even": "Clouded",
    "grind": "Grind",
}

# Interface labels of the game scripts a read can name (``simulation.scripts``), by key. The
# stories themselves say a script in words alone; a label beside them may carry its figure.
_SCRIPT_LABELS = {
    "wins": "{team} wins",
    "high_total": "total over {mark}",
    "low_total": "total under {mark}",
    "lopsided": "margin {mark}+",
    "tight": "margin within {mark}",
}


# Colorblind-safe side cues (spec §3.2): shape (up/down triangle) plus color both
# carry Over/Under, so the aggrid JsCode cell renderer in Phase B can key off shape
# alone if color is unavailable. Sourced from theme.GREEN/RED, not re-hardcoded.
_ARROW_UP = (
    f'<svg class="ar" viewBox="0 0 9 10" width="9" height="10">'
    f'<path d="M4.5 0 9 10 0 10Z" fill="{theme.GREEN}"/></svg>'
)
_ARROW_DOWN = (
    f'<svg class="ar" viewBox="0 0 9 10" width="9" height="10">'
    f'<path d="M4.5 10 9 0 0 0Z" fill="{theme.RED}"/></svg>'
)


def team_mark(league: str, code: str) -> str:
    """A team's code behind a dot of its primary color."""
    primary = theme.team_colors(league, code)[0]
    return f'<span class="team-dot" style="background:{primary}"></span>{html.escape(code)}'


def bet_arrow(bet: str) -> str:
    """Colorblind-safe side cue: shape + color both carry Over/Under."""
    return _ARROW_UP if bet == "Over" else _ARROW_DOWN


def script_label(script: str, team: str, mark: float) -> str:
    """A game script as the stat row names it: ``"BOS wins"``, ``"total over 47.5"``.

    ``script`` is a read's script key, ``team`` the winner of a ``wins`` script and ``mark``
    the threshold any other is cut at.
    """
    return _SCRIPT_LABELS[script].format(team=team, mark=f"{round(mark, 1):g}")


def match_label(team: str, opp: str, home: bool) -> str:
    """Player-team-first matchup: 'LVA @ IND' away, 'LVA v IND' home (spec §3.4)."""
    return f"{team} {'v' if home else '@'} {opp}"


def game_date_mask(df: pd.DataFrame, game: str, date) -> pd.Series:
    """Mask of ``df``'s rows for one ``(Game, Date)``, the key that keeps a doubleheader apart."""
    return (df["Game"] == game) & (df["Date"].astype(str) == str(date))


def _top_row(df: pd.DataFrame, fitted: str, claim: str) -> pd.Series | None:
    """The row with the highest ``fitted`` value; the highest ``claim`` when no row has a
    fitted value (an entry snapshot from before the fit priced entries). ``None`` on no row.
    """
    key = fitted if df[fitted].notna().any() else claim
    df = df.dropna(subset=[key])
    return None if df.empty else df.loc[df[key].idxmax()]


def top_thesis(parlays: pd.DataFrame, *, game: str, date) -> str:
    """The headline of the highest-EV parlay for one game (``""`` when none).

    ``parlays`` is ``current_parlays``; the top per-leg-set thesis is the ``Thesis`` of the
    max-``EV`` row in ``(Game, Date)``, or of the max-``Model EV`` row when none has an
    ``EV``.
    """
    if parlays.empty or "Thesis" not in parlays.columns or "Model EV" not in parlays.columns:
        return ""
    top = _top_row(parlays.loc[game_date_mask(parlays, game, date)], "EV", "Model EV")
    if top is None:
        return ""
    return str(top["Thesis"]) if pd.notna(top["Thesis"]) else ""


def best_entries(parlays: pd.DataFrame, *, game: str, date, platform: str) -> list[pd.Series]:
    """The entry the search values highest for one game on ``platform``, then its best with a line.

    The second is there only when the first holds no team, matchup or game line: a line seldom
    clears its price, so ranked by value alone it would seldom show. Sleeper's line entries
    carry no ``EV``, as Sleeper publishes no payout rule for them, and are left out.
    """
    if parlays.empty:
        return []
    rows = parlays.loc[game_date_mask(parlays, game, date) & parlays["Platform"].eq(platform)]
    rows = rows.dropna(subset="EV").sort_values("EV", ascending=False)
    holds_line = rows["legs"].map(lambda legs: any(map(is_line, legs))).astype(bool)
    lead = rows.head(1)
    if not holds_line.head(1).any():
        lead = pd.concat([lead, rows[holds_line].head(1)])
    return [row for _, row in lead.iterrows()]


def _story_rows(stories: pd.DataFrame, game: str, date, platform: str | None) -> pd.DataFrame:
    if stories.empty:
        return stories
    mask = game_date_mask(stories, game, date)
    if platform is not None:
        mask &= stories["platform"] == platform
    return stories.loc[mask]


def game_headline(
    stories: pd.DataFrame,
    parlays: pd.DataFrame,
    *,
    game: str,
    date,
    platform: str | None = None,
) -> str:
    """Story-engine headline for one ``(Game, Date)``, optionally scoped to ``platform``.

    Prefers the slate's ``lead`` story for that key, falling back to every matching row
    when none is marked lead, and returns that subset's highest-``ev`` ``headline`` (the
    highest ``model_ev`` when none has an ``ev``). Falls back to ``top_thesis(parlays)``
    when ``stories`` has no usable row, and ``""`` when both are empty.
    """
    rows = _story_rows(stories, game, date, platform)
    if not rows.empty and {"headline", "model_ev"} <= set(rows.columns):
        lead = rows.loc[rows["lead"]]
        top = _top_row(lead if not lead.empty else rows, "ev", "model_ev")
        if top is not None and pd.notna(top["headline"]) and str(top["headline"]):
            return str(top["headline"])
    return top_thesis(parlays, game=game, date=date)


def home_away(group: pd.DataFrame) -> tuple[str, str]:
    """``(home, away)`` team codes for one game's offer rows.

    The home side is the one whose rows carry ``Home == True`` (a model feature);
    without that column — snapshots written before it was surfaced — the canonical
    ``Game`` slash key (alphabetical) orders the matchup so it still renders
    deterministically. Dedups the two per-team orderings of one game to a single label.
    """
    teams = str(group["Game"].iloc[0]).split("/")
    if "Home" in group.columns:
        hosts = group.loc[group["Home"].astype(object).eq(True), "Team"]
        if not hosts.empty:
            home = str(hosts.iloc[0])
            away = next((t for t in teams if t != home), "")
            if away:
                return home, away
    return (teams[0], teams[1]) if len(teams) == 2 else (teams[0] if teams else "", "")


def context_strip(ctx_df: pd.DataFrame, *, game: str, date) -> dict | None:
    """Total / derived spread / favorite / shape / league baseline total for one game.

    ``None`` if the game is absent. ``ctx_df`` is ``current_game_context`` (keyed
    ``League, Game, Date``). The caller formats — ``game_total`` and ``spread`` are NaN on a
    game the books have not priced, and ``fav_team`` may be ``None`` on a game with no
    moneyline (an even game has spread 0).
    """
    if ctx_df.empty:
        return None
    sub = ctx_df.loc[game_date_mask(ctx_df, game, date)]
    if sub.empty:
        return None
    row = sub.iloc[0]
    return {
        "game_total": float(row["game_total"]),
        "spread": float(row["spread"]),
        "fav_team": row["fav_team"],
        "shape": row["shape"],
        "baseline_total": float(row["baseline_total"]),
    }
