"""Pick'em orchestrator for Underdog and Sleeper.

Pure orchestrator over the board run's scored records (``helpers.io.read_ledger_pool``) and
``prediction.correlation.find_correlation`` (one search per contest variant). Each search
row becomes an entry valued at its fitted ``EV`` and staked 0; rank/dedupe and YAML emit
live in :mod:`._pickem_emit` to keep this file under the CLAUDE.md 300-line ceiling.
"""

from __future__ import annotations

import datetime
import hashlib
import math
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import click
import pandas as pd

from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.helpers.io import read_ledger_pool
from sportstradamus.helpers.plain_log import logger
from sportstradamus.leg_schema import leg_label
from sportstradamus.strategies._pickem_emit import emit_yaml, rank_and_dedupe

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
    digest = hashlib.sha1("|".join(legs).encode(), usedforsecurity=False).hexdigest()[:12]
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

    ``parlay_dfs`` injection short-circuits the pool search so tests and offline reruns
    need no board run.

    Raises:
        RuntimeError: If the pool search built no board for ``platform``.
    """
    config = config or PickemConfig()
    if parlay_dfs is None:
        # What failed is logged; only this platform's missing board leaves nothing to build.
        boards, _ = pool_load(config)
        try:
            parlay_dfs, _ = boards[platform]
        except KeyError:
            msg = (
                f"{platform} has no board: the board run's pool holds none of its offers, "
                "or its search failed (logged above)"
            )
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


def pool_load(
    config: PickemConfig,
) -> tuple[dict[str, tuple[dict[str, pd.DataFrame], pd.DataFrame]], list[str]]:
    """Search each platform's records in the board run's pool, one search per contest variant.

    The pool holds the records ``prophecize`` scored and priced off the curves, as it handed
    them to its own search, so the entries are built from the board's prices with nothing
    scraped or scored again. Every record reaches each variant's search, and the rank chooses
    among the entries. The leagues the pool holds are loaded, not updated: the search reads
    their gamelogs, which the board run's update wrote, but an MLB hitter takes his usual
    batting slot, as the posted lineups arrive only with an update. A platform whose search
    raises is logged and gets no board; the caller decides what that does to its job.

    Returns:
        ``(boards, failed)``. ``boards`` is ``{platform: (parlay_dfs, offers_df)}`` for each
        platform searched: its entries per contest variant, and its offers with ``Platform``
        stamped. ``Boost`` on ``offers_df`` is the platform's raw pick multiplier, the value
        the parlay rows' ``legs`` carry. ``failed`` names each platform whose search raised.
    """
    # Function-local: the dashboard imports ``strategies.kelly`` and the package loads this
    # module with it, so the league loaders and the search stack stay off its import path.
    from sportstradamus.prediction.correlation import find_correlation
    from sportstradamus.stats.live import LIVE_LEAGUES, load_live

    pool = read_ledger_pool()
    held = {record["League"] for records in pool.values() for record in records}
    stats = {
        league: struct
        for league, cls in LIVE_LEAGUES
        if league in held and (struct := load_live(league, cls)) is not None
    }

    boards, failed = {}, []
    for platform, priced in pool.items():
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


def _slate_date(_ctx: click.Context, _param: click.Parameter, value: str) -> datetime.date:
    if value == "today":
        return datetime.date.today()
    try:
        return datetime.date.fromisoformat(value)
    except ValueError:
        raise click.BadParameter("pass YYYY-MM-DD or 'today'") from None


@click.command()
@click.option(
    "--date",
    "slate_date",
    default="today",
    callback=_slate_date,
    help="Date stamped on the YAML and its file name (YYYY-MM-DD or 'today'). The entries "
    "are the last board run's, whatever the date.",
)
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
def pickem_build(slate_date: datetime.date, platform: str, out_path: str | None) -> None:
    """Build the slate's Pick'em entries, ranked by fitted EV and unstaked, as a recommendations YAML."""
    config = PickemConfig()
    try:
        entries = construct_entries(config, platform=platform)
    except FileNotFoundError as exc:
        raise click.ClickException(
            f"{exc.filename} is missing: bet pickem builds from the pool and gamelogs "
            "the last prophecize run left"
        ) from exc
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    target = (
        Path(out_path)
        if out_path
        else _RECOMMENDATIONS_DIR / f"{slate_date.isoformat()}_{platform.lower()}.yaml"
    )
    path = emit_yaml(entries, slate_date, config, target)
    click.echo(f"wrote {len(entries)} entries -> {path}")


if __name__ == "__main__":
    pickem_build()
