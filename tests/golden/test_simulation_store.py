"""A game's stored simulation: what comes back, what its fingerprint tells apart, what is pruned."""

import zipfile
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import store
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.inputs import Game

GAME = Game("NFL", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")


@dataclass(frozen=True)
class Tables:
    rates: np.ndarray


@dataclass(frozen=True)
class Inputs:
    players: tuple[str, ...]
    play_chance: np.ndarray
    weights: dict[str, float]
    tables: Tables
    playoff: bool = False


INPUTS = Inputs(("back", "reserve"), np.array([1.0, 0.5]), {"a": 1.0, "b": 2.0}, Tables(np.eye(2)))


@pytest.fixture(autouse=True)
def draws_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SIM_DRAWS_DIR", tmp_path)
    return tmp_path


def stored(fingerprint: str = "inputs") -> store.Stored:
    rng = np.random.default_rng(0)
    box = rng.poisson(5.0, (50, 2, 3)).astype(np.int16)
    score = rng.poisson(21.0, (50, 2)).astype(np.int16)
    draws = GameDraws(
        league="NFL",
        teams=("AWY", "HOM"),
        players=("back", "reserve"),
        side=np.array([0, 1], dtype=np.int8),
        stats=("carries", "rushing yards", "rushing tds"),
        box=box,
        first_box=box // 2,
        score=score,
        first_score=score // 2,
        played=rng.random((50, 2)) < 0.8,
        tilt=rng.standard_normal((50, 2)).astype(np.float32),
        scoring={"fantasy": {"rushing yards": 0.1, "rushing tds": 6.0}},
    )
    return store.Stored(
        draws, np.array([0.1, -0.2]), np.array([20.5, 23.0]), fingerprint, pd.Timestamp.now("UTC")
    )


def test_a_stored_simulation_reads_back_as_it_was_written():
    written = stored()

    store.write(GAME, written)
    back = store.read(GAME)

    for name in ("side", "box", "first_box", "score", "first_score", "played", "tilt"):
        kept, was = getattr(back.draws, name), getattr(written.draws, name)
        assert kept.dtype == was.dtype and (kept == was).all()
    for name in ("league", "teams", "players", "stats", "scoring"):
        assert getattr(back.draws, name) == getattr(written.draws, name)
    assert back.strength.tolist() == [0.1, -0.2] and back.own.tolist() == [20.5, 23.0]
    assert back.fingerprint == "inputs" and back.simulated_at == written.simulated_at


def test_a_game_never_simulated_has_nothing_stored_and_a_new_simulation_replaces_the_old():
    assert store.read(GAME) is None

    store.write(GAME, stored("before the news"))
    store.write(GAME, stored("after the news"))

    assert store.read(GAME).fingerprint == "after the news"
    assert [path.name for path in store.path_of(GAME).parent.iterdir()] == ["AWY@HOM.npz"]


def test_a_stored_game_is_deflated_and_one_stored_plain_still_reads():
    written = stored()
    store.write(GAME, written)

    with np.load(store.path_of(GAME)) as file:
        plain = {name: file[name] for name in file.files}
    held = sum(array.nbytes for array in plain.values())
    with zipfile.ZipFile(store.path_of(GAME)) as archive:
        packed = sum(member.compress_size for member in archive.infolist())
        assert {member.compress_type for member in archive.infolist()} == {zipfile.ZIP_DEFLATED}
    assert packed < held
    # A game a box stored before its games were deflated.
    np.savez(store.path_of(GAME), **plain)
    back = store.read(GAME)
    assert back.fingerprint == "inputs" and (back.draws.box == written.draws.box).all()


def test_a_file_an_older_engine_wrote_reads_as_nothing_stored():
    store.write(GAME, stored())
    with np.load(store.path_of(GAME)) as file:
        older = {name: file[name] for name in file.files if name != "tilt"}
    np.savez(store.path_of(GAME), **older)

    assert store.read(GAME) is None


def test_a_fingerprint_moves_with_any_input_and_with_the_engines_code(monkeypatch):
    same = replace(INPUTS, weights={"b": 2.0, "a": 1.0}, play_chance=np.array([1.0, 0.5]))
    changed = [
        replace(INPUTS, play_chance=np.array([1.0, 0.0])),
        replace(INPUTS, players=("back", "another reserve")),
        replace(INPUTS, weights={"a": 1.0, "b": 2.5}),
        replace(INPUTS, tables=Tables(np.eye(2) * 2)),
        replace(INPUTS, playoff=True),
    ]

    prints = {store.fingerprint(inputs) for inputs in (INPUTS, same, *changed)}

    assert store.fingerprint(same) == store.fingerprint(INPUTS)
    assert len(prints) == 1 + len(changed)
    monkeypatch.setattr(store, "_code", lambda: b"another engine")
    assert store.fingerprint(INPUTS) not in prints


def test_pruning_deletes_the_games_of_days_past_and_keeps_todays(draws_dir):
    played = replace(GAME, date=pd.Timestamp("2026-12-03"))
    other_league = replace(played, league="NBA")
    for game in (GAME, played, other_league):
        store.write(game, stored())

    store.prune(pd.Timestamp("2026-12-06 13:20"))

    assert store.read(GAME) is not None
    assert store.read(played) is None and store.read(other_league) is None
    assert sorted(path.name for path in draws_dir.glob("*/*")) == ["2026-12-06"]
