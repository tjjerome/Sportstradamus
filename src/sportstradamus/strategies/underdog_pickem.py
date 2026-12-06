"""Pick'em orchestrator for Underdog and Sleeper.

Pure orchestrator over ``prediction.scoring.score_platforms`` (each platform's scoring,
then the curves) and ``prediction.correlation.find_correlation`` (one search per contest
variant). Each search row becomes an entry valued at its fitted ``EV`` and staked 0;
rank/dedupe and YAML emit live in :mod:`._pickem_emit` to keep this file under the
CLAUDE.md 300-line ceiling.
"""

from __future__ import annotations

import datetime
import hashlib
import math
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import click
import pandas as pd

from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.leg_schema import leg_label
from sportstradamus.spiderLogger import logger
from sportstradamus.strategies._pickem_emit import emit_yaml, rank_and_dedupe

if TYPE_CHECKING:
    from sportstradamus.stats import Stats

_RECOMMENDATIONS_DIR = Path("data") / "recommendations"


@dataclass(frozen=True)
class PickemConfig:
    """Which entries :func:`construct_entries` searches for, and how many it keeps."""

    entry_sizes: tuple[int, ...] = (3, 5)
    contest_variants: tuple[str, ...] = ("power", "flex")
    top_k: int = 20
    max_overlap: int = 2


@dataclass(frozen=True)
class RecommendedEntry:
    """One ranked entry emitted to the recommendations YAML."""

    id: str
    contest_variant: str
    entry_size: int
    legs: tuple[str, ...]
    joint_prob: float
    payout_multiplier: float
    ev: float
    recommended_stake: Decimal
    canonical_legs: tuple[dict, ...] = ()
    extras: dict[str, str] = field(default_factory=dict)
    platform: str = "Underdog"
    # Product of the entry's same-game pair modifiers, as the search priced it.
    pair_modifier: float = 1.0


def _row_to_entry(row: pd.Series, variant: str, platform: str = "Underdog") -> RecommendedEntry:
    """One search row as an entry, valued at its fitted ``EV``, never its ``Model EV``."""
    payout = float(row["Boost"])
    fitted_ev = float(row["EV"])
    canonical_legs = tuple(row["legs"])
    legs = tuple(leg_label(leg) for leg in canonical_legs)
    digest = hashlib.sha1("|".join(legs).encode()).hexdigest()[:12]
    return RecommendedEntry(
        id=digest,
        contest_variant=variant,
        entry_size=int(row["Bet Size"]),
        legs=legs,
        # EV is the value of a unit staked: the win chance the all-hit payout makes worth it.
        joint_prob=fitted_ev / payout,
        payout_multiplier=payout,
        ev=fitted_ev - 1.0,
        # No entry is staked until the entries' money record supports a stake, the search's
        # reason for its Rec Bet of 0 (docs/handoffs/profit-engine.md 5.3).
        recommended_stake=Decimal("0"),
        canonical_legs=canonical_legs,
        extras={"league": str(row.get("League", "")), "game": str(row.get("Game", ""))},
        platform=platform,
        pair_modifier=float(math.prod(row["Boost Pairs"])),
    )


def construct_entries(
    config: PickemConfig | None = None,
    *,
    parlay_dfs: dict[str, pd.DataFrame] | None = None,
    platform: str = "Underdog",
) -> list[RecommendedEntry]:
    """Build Pick'em entries on ``platform``, ranked by their fitted value; none is staked.

    ``parlay_dfs`` injection short-circuits the live scraper so tests and
    offline reruns do not hit the network.

    Raises:
        RuntimeError: If the live load built no board for ``platform``; ``live_load``
            logged why.
    """
    config = config or PickemConfig()
    if parlay_dfs is None:
        # Function-local, as are ``live_load``'s imports: the dashboard imports
        # ``strategies.kelly`` and the package loads this module with it, so the league
        # loaders, scrapers and scoring stack stay off the dashboard's import path.
        from sportstradamus.stats import load_live_leagues

        # A league whose gamelog update failed is logged by the loader and sits this build
        # out; the board run of the same hour is what raises the alarm.
        stats, _ = load_live_leagues()
        # What failed is logged; only this platform's missing board leaves nothing to build.
        boards, _ = live_load(config, stats)
        try:
            parlay_dfs, _ = boards[platform]
        except KeyError:
            msg = f"{platform} has no board: its scrape, scoring or search failed (logged above)"
            raise RuntimeError(msg) from None

    entries: list[RecommendedEntry] = []
    for variant in config.contest_variants:
        parlays = parlay_dfs.get(variant, pd.DataFrame())
        if parlays.empty:
            continue
        # The size is the only cut: no value floor, the rank decides.
        parlays = parlays[parlays["Bet Size"].isin(config.entry_sizes)]
        entries.extend(_row_to_entry(row, variant, platform) for _, row in parlays.iterrows())

    return rank_and_dedupe(entries, config)


def live_load(
    config: PickemConfig, stats: dict[str, Stats]
) -> tuple[dict[str, tuple[dict[str, pd.DataFrame], pd.DataFrame]], list[str]]:
    """Re-run the prophecize scrape, scoring and curves on ``stats``, then search. Heavy.

    ``stats`` comes from ``load_live_leagues``, which the caller runs because it updates
    every league from its API. Both platforms are scraped and scored on it under one run
    stamp, and each player-market's curve drawn over both apps' lines, as prophecize does,
    before either platform's search: its entries are built from the curves' prices, one
    search per contest variant, every record reaching each, and the rank chooses among
    them. What fails is logged and costs only its own part, as in prophecize: a platform
    whose scrape, scoring or search raises gets no board, and curves that fail leave each
    offer the price its own stamp gave it. The caller decides what a failure does to its job.

    Returns:
        ``(boards, failed)``. ``boards`` is ``{platform: (parlay_dfs, offers_df)}`` for each
        platform that made it through: its entries per contest variant, and its offers with
        ``Platform`` stamped. ``Boost`` on ``offers_df`` is the platform's raw pick
        multiplier, the value the parlay rows' ``legs`` carry. ``failed`` names what failed,
        in order: ``score_platforms``' names (a platform, or ``"fit curves"``), then each
        platform whose search raised.
    """
    # Function-local, see ``construct_entries``; also so a patch of ``books.get_ud``,
    # ``books.get_sleeper`` or ``prediction.correlation.find_correlation`` takes effect, as
    # does one of ``prediction.scoring.process_offers`` or ``.price_curves``, which
    # ``score_platforms`` reads from its own module.
    from sportstradamus.books import get_sleeper, get_ud
    from sportstradamus.prediction.correlation import find_correlation
    from sportstradamus.prediction.scoring import score_platforms

    scored_at = pd.Timestamp.now("UTC").tz_localize(None)
    records, failed = score_platforms(
        {"Underdog": get_ud, "Sleeper": get_sleeper}, stats, scored_at=scored_at
    )

    boards = {}
    for platform, priced in records.items():
        try:
            searches = {
                variant: find_correlation(priced, stats, platform, contest_variant=variant)
                for variant in config.contest_variants
            }
        except Exception:
            logger.exception(f"Failed to build {platform}'s entries")
            failed.append(platform)
            continue
        # Each variant's search hands back the same offers. The search doesn't stamp
        # Platform — prophecize adds it to its own copies (prediction/cli.py), and
        # build_leg/parlay pricing require the column here too.
        offers_df, _ = searches[config.contest_variants[0]]
        offers_df["Platform"] = platform
        if platform == "Underdog":
            # process_offers scales an Underdog Boost by the per-pick baseline and each
            # search divides it back out of its own copy; prophecize does the same before
            # it persists (prediction/cli.py). An entry pays on the raw multiplier.
            offers_df["Boost"] = offers_df["Boost"] / UNDERDOG_BOOST_BASELINE
        parlay_dfs = {variant: parlays for variant, (_, parlays) in searches.items()}
        boards[platform] = parlay_dfs, offers_df
    return boards, failed


@click.command()
@click.option("--date", default="today", help="Slate date (YYYY-MM-DD or 'today').")
@click.option(
    "--platform",
    type=click.Choice(["Underdog", "Sleeper"], case_sensitive=False),
    default="Underdog",
    show_default=True,
    help="DFS platform to build Pick'em entries for.",
)
@click.option(
    "--out",
    "out_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="Override output YAML path.",
)
def pickem_build(date: str, platform: str, out_path: str | None) -> None:
    """Build the slate's Pick'em entries, ranked by fitted EV and unstaked, as a recommendations YAML."""
    slate_date = datetime.date.today() if date == "today" else datetime.date.fromisoformat(date)
    config = PickemConfig()
    entries = construct_entries(config, platform=platform)
    target = (
        Path(out_path)
        if out_path
        else _RECOMMENDATIONS_DIR / f"{slate_date.isoformat()}_{platform.lower()}.yaml"
    )
    path = emit_yaml(entries, slate_date, config, target)
    click.echo(f"wrote {len(entries)} entries -> {path}")


if __name__ == "__main__":
    pickem_build()
