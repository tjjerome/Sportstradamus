"""Fit the pair model: ``data/config/pair_correlation.json``.

For each league ``pair_correlation.MARKET_TYPES`` names, every settled prop the cached training
matrices hold at a posted line (a sportsbook's or an app's) is paired with every other such
prop of its game: two markets of one player, two teammates, two opponents.
``pair_correlation.fit`` estimates the league's table from those pairs. Dev-side: it reads the
training matrices and the gamelog. Run it beside the weekly retrain and commit the table:

    sportstradamus admin fit-pair-correlation
"""

from __future__ import annotations

import importlib.resources as pkg_resources
import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus import data
from sportstradamus.helpers.io import market_file_slug, read_gamelog
from sportstradamus.helpers.training_quotes import PRICED_AUTHENTICITY
from sportstradamus.nightly import LEAGUE_CLASSES
from sportstradamus.prediction import pair_correlation

_TABLE_PATH = Path(str(pkg_resources.files(data) / "config" / "pair_correlation.json"))
# A table's values are written to this many places: a correlation moves under 1e-4.
_PLACES = 4
# A prop's chance to go over is the over rate of its market's props in the same tenth of the
# stored price. The stored price itself runs off the outcomes in the markets near even, and a
# marginal that is off shows up as correlation.
_PRICE_BANDS = 10
# A market with no more distinct stored prices than this is one band: the apps' fantasy
# scores carry a handful.
_MIN_DISTINCT_PRICES = 20
# No band's rate is taken closer to 0 or 1 than this: the copula scores a chance by its
# normal quantile.
_CHANCE_CLIP = 0.02


def settled_props(league: str) -> pd.DataFrame:
    """A league's settled props at posted lines, one row a player, game and market.

    A row carries its ``game``, ``team``, ``player``, ``position`` (the label the entry search
    keys a leg by), ``market``, ``date``, whether it went ``over``, its chance ``p`` to, and
    the player's role shares going into the game (one column a share ``ROLE_SHARES`` names).
    A push, a stand-in line and a prop whose game the gamelog does not hold are left out.
    """
    stat_data = LEAGUE_CLASSES[league]()
    keys = stat_data.log_strings
    shares = sorted(set(pair_correlation.ROLE_SHARES[league].values()))
    log = read_gamelog(league.lower())["gamelog"].sort_values([keys["player"], keys["date"]])
    through = pair_correlation.trailing_shares(log, keys["player"], keys["date"], shares)
    # The shares join one game back: a prop is priced before its own game is played.
    games = pd.DataFrame(
        {
            "player": log[keys["player"]],
            "date": log[keys["date"]],
            "game": log[keys["game"]].astype(str),
            "team": log[keys["team"]],
        }
    ).join(through.groupby(log[keys["player"]]).shift(1))

    frames = []
    for market in pair_correlation.MARKET_TYPES[league]:
        matrix = pd.read_parquet(
            pkg_resources.files(data)
            / "training_data"
            / f"{market_file_slug(league, market)}.parquet",
            columns=[
                "Date",
                "Player",
                "Line",
                "Odds",
                "Result",
                "QuoteAuthenticity",
                "Player position",
            ],
        )
        posted = matrix[
            matrix["QuoteAuthenticity"].isin(PRICED_AUTHENTICITY)
            & (matrix["Result"] != matrix["Line"])
        ]
        over = posted["Result"] > posted["Line"]
        band = (
            pd.qcut(posted["Odds"].rank(method="first"), _PRICE_BANDS, labels=False)
            if posted["Odds"].nunique() > _MIN_DISTINCT_PRICES
            else pd.Series(0, index=posted.index)
        )
        frames.append(
            pd.DataFrame(
                {
                    "player": posted["Player"],
                    "date": posted["Date"].dt.strftime("%Y-%m-%d"),
                    # The matrix numbers a position by its place in the league's list, from 1.
                    "position": posted["Player position"].map(
                        lambda slot: stat_data.positions[int(slot) - 1]
                    ),
                    "market": market,
                    "over": over,
                    "p": over.groupby(band).transform("mean").clip(_CHANCE_CLIP, 1 - _CHANCE_CLIP),
                }
            )
        )
    return pd.concat(frames, ignore_index=True).merge(games, on=["player", "date"])


def settled_pairs(props: pd.DataFrame, league: str) -> pd.DataFrame:
    """Every pair of one game's props, as ``pair_correlation.fit`` takes them.

    Side a is the leg with the smaller ``(position, market)``, the order
    ``pair_correlation.correlation`` reads a pair in. ``share_b`` is the side-b player's role
    share where ``ROLE_SHARES`` names one for the pair's scope and positions, blank elsewhere.
    """
    roles = pair_correlation.ROLE_SHARES[league]
    side = [
        "game",
        "team",
        "player",
        "position",
        "market",
        "p",
        "over",
        *sorted(set(roles.values())),
    ]
    pairs = (
        props[side]
        .add_suffix("_a")
        .merge(props[side].add_suffix("_b"), left_on="game_a", right_on="game_b")
    )
    # NUL sorts below every name character, so a key orders as its (position, market) tuple
    # does: the order ``pair_correlation.correlation`` reads a pair in.
    key_a = pairs["position_a"] + "\0" + pairs["market_a"]
    key_b = pairs["position_b"] + "\0" + pairs["market_b"]
    # The merge holds each pair in both orders and each prop against itself. One order stays:
    # the smaller key first, and two players on one key by name.
    pairs = pairs[
        (key_a < key_b) | ((key_a == key_b) & (pairs["player_a"] < pairs["player_b"]))
    ].copy()
    pairs["scope"] = np.select(
        [pairs["player_a"] == pairs["player_b"], pairs["team_a"] == pairs["team_b"]],
        ["player", "team"],
        "opp",
    )
    pairs["share_b"] = np.nan
    for (scope, position_a, position_b), share in roles.items():
        named = (
            (pairs["scope"] == scope)
            & (pairs["position_a"] == position_a)
            & (pairs["position_b"] == position_b)
        )
        pairs.loc[named, "share_b"] = pairs.loc[named, f"{share}_b"]
    columns = [
        "scope",
        "position_a",
        "market_a",
        "position_b",
        "market_b",
        "p_a",
        "p_b",
        "over_a",
        "over_b",
        "share_b",
    ]
    return pairs[columns].reset_index(drop=True)


@click.command()
@click.option(
    "--league",
    "leagues",
    multiple=True,
    type=click.Choice(sorted(pair_correlation.MARKET_TYPES)),
    help="Fit only these leagues (repeatable); needs --out.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Where to write the tables (default: the committed data/config/pair_correlation.json).",
)
def main(leagues: tuple[str, ...], out: Path | None) -> None:
    """Fit each league's pair model on its settled props at posted lines."""
    if leagues and out is None:
        raise click.UsageError(
            "--league needs --out: a partial file would leave every other league without a table"
        )
    fitted, tables = {}, {}
    for league in tqdm(
        leagues or sorted(pair_correlation.MARKET_TYPES), desc="fitting pair models"
    ):
        props = settled_props(league)
        pairs = settled_pairs(props, league)
        table = pair_correlation.fit(pairs, league)
        tables[league] = json.loads(
            json.dumps(table), parse_float=lambda text: round(float(text), _PLACES)
        )
        fitted[league] = {
            "from": props["date"].min(),
            "through": props["date"].max(),
            "pairs": len(pairs),
        }
        tqdm.write(
            f"{league}: {len(props):,} props, {fitted[league]['from']} to "
            f"{fitted[league]['through']}; {len(pairs):,} pairs "
            f"({pairs['scope'].value_counts().to_dict()}); {len(table['cells']):,} cells, "
            f"{len(table['groups']):,} groups, slopes in {len(table['slopes'])}"
        )
    out = out or _TABLE_PATH
    out.write_text(json.dumps({"fitted": fitted, "leagues": tables}, indent=1))
    print(f"wrote {len(tables)} leagues to {out}")
