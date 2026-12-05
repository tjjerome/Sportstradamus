"""Chart builders for the offer-detail dialog."""

import altair as alt
import numpy as np
import pandas as pd

from sportstradamus.dashboard.data import load_gamelog
from sportstradamus.dashboard.theme import GOLD, GRAY, GREEN, RED

# A value on the line is a push: the stake comes back, so it is neither an Over nor an Under and
# the History and Model charts draw it in the neutral gray, not a settled side's green or red. The
# split keys off position against the line, so a color legend would be chart junk (mockup rev 3).
SIDE_COLOR = alt.Color(
    "Side:N",
    scale=alt.Scale(domain=["Over", "Under", "Push"], range=[GREEN, RED, GRAY]),
    legend=None,
)


def side(values: np.ndarray, line: float) -> np.ndarray:
    """Each value's side of ``line``, the ``SIDE_COLOR`` domain: a value on it pushes."""
    return np.select([values > line, values < line], ["Over", "Under"], "Push")


def app_line_rule(line: float, channel: str) -> alt.Chart:
    """The offer's own line as the dialog's white dashed rule, on ``channel`` (``"x"``/``"y"``).

    One definition so every deep-dive chart marks the line the user would bet the same way:
    the History bars and the Movement steps run it across (``"y"``), the Model curve up it
    (``"x"``).
    """
    return (
        alt.Chart(pd.DataFrame({"Line": [line]}))
        .mark_rule(strokeDash=[6, 3], color="#FFFFFF", strokeWidth=1.5)
        .encode(**{channel: "Line:Q"})
    )


def history_chart(df: pd.DataFrame, line: float) -> alt.Chart:
    """Bar chart of recent games with a dashed betting-line rule and gold line tag.

    ``df`` must have columns ``Label`` (ordered x-axis string), ``StatValue`` (y) and
    ``Side`` (``"Over"`` / ``"Under"`` / ``"Push"``, each value read against the line by
    :func:`side`). The most-recent game should be last so the bars read left-to-right
    chronologically. Bars over the line read green, under it red and a push gray; the
    white dashed rule sits in front, gold-tagged with its value.
    """
    bars = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Label:N", sort=None, title="", axis=alt.Axis(labelAngle=-40)),
            y=alt.Y("StatValue:Q", title=""),
            color=SIDE_COLOR,
            tooltip=["Label:N", "StatValue:Q"],
        )
    )
    # Gold "line {x}" callout anchored to the leftmost bar at the line's height.
    tag_df = pd.DataFrame(
        {"Label": [df["Label"].iloc[0]], "Line": [line], "tag": [f"line {line:.10g}"]}
    )
    tag = (
        alt.Chart(tag_df)
        .mark_text(align="left", baseline="bottom", dx=-14, dy=-3, color=GOLD, fontWeight="bold")
        .encode(x=alt.X("Label:N", sort=None), y="Line:Q", text="tag:N")
    )
    return bars + app_line_rule(line, "y") + tag


def _has_cols(df: pd.DataFrame, *cols: str | None) -> bool:
    # schema.get() yields None for absent fields, so guard truthiness too.
    return all(c and c in df.columns for c in cols)


def _append_date_suffix(labels: pd.Series, games: pd.DataFrame, dcol: str | None) -> pd.Series:
    if not _has_cols(games, dcol):
        return labels
    dates = pd.to_datetime(games[dcol]).dt.strftime("%m/%d")
    return labels + ", " + dates


def _history_frame(label_vals, stat_vals, line, opp_vals) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Label": label_vals,
            "StatValue": stat_vals,
            "Side": side(stat_vals, line),
            "Opponent": opp_vals,
        }
    )


def build_recent_history(
    row: pd.Series, league: str, stat_key: str, line: float, schema: dict
) -> pd.DataFrame:
    gl = load_gamelog(league)
    pcol, dcol = schema["player"], schema.get("date")
    ocol, hcol = schema.get("opp"), schema.get("home")
    if gl.empty or not _has_cols(gl, pcol, stat_key):
        return pd.DataFrame()

    pg = gl[gl[pcol] == row["Player"]].copy()
    if _has_cols(pg, dcol):
        pg = pg.sort_values(dcol)
    pg = pg.tail(10)

    if _has_cols(pg, ocol, hcol):
        labels = np.where(pg[hcol].astype(bool), "", "@") + pg[ocol].astype(str)
    elif _has_cols(pg, ocol):
        labels = pg[ocol].astype(str)
    elif _has_cols(pg, "week"):
        labels = pd.Series([f"Wk {w}" for w in pg["week"]], index=pg.index)
    else:
        labels = pd.Series([str(i + 1) for i in range(len(pg))], index=pg.index)
    labels = _append_date_suffix(labels, pg, dcol)

    opp_vals = pg[ocol].values if _has_cols(pg, ocol) else ""
    return _history_frame(labels.values, pg[stat_key].values, line, opp_vals)


def build_h2h_history(
    row: pd.Series, league: str, stat_key: str, line: float, opponent: str, schema: dict
) -> pd.DataFrame:
    gl = load_gamelog(league)
    pcol, dcol = schema["player"], schema.get("date")
    ocol, hcol = schema.get("opp"), schema.get("home")
    if gl.empty or not _has_cols(gl, pcol, ocol, stat_key):
        return pd.DataFrame()

    games = gl[(gl[pcol] == row["Player"]) & (gl[ocol] == opponent)].copy()
    if _has_cols(games, dcol):
        games = games.sort_values(dcol)
    games = games.tail(10)
    if games.empty:
        return pd.DataFrame()

    if _has_cols(games, hcol):
        prefix = np.where(games[hcol].astype(bool), "", "@")
        labels = pd.Series([f"{p}{opponent}" for p in prefix], index=games.index)
    else:
        labels = pd.Series([opponent] * len(games), index=games.index)
    labels = _append_date_suffix(labels, games, dcol)

    opp_vals = games[ocol].values if _has_cols(games, ocol) else opponent
    return _history_frame(labels.values, games[stat_key].values, line, opp_vals)


def sparkline(series: list[float], *, height: int = 44) -> alt.Chart:
    """A minimal axis-less gold line for a short value series (Other-stats tab)."""
    df = pd.DataFrame({"i": range(len(series)), "v": series})
    return (
        alt.Chart(df)
        .mark_line(color=GOLD, strokeWidth=2, point=alt.OverlayMarkDef(color=GOLD, size=18))
        .encode(x=alt.X("i:Q", axis=None), y=alt.Y("v:Q", axis=None), tooltip=["v:Q"])
        .properties(height=height)
    )
