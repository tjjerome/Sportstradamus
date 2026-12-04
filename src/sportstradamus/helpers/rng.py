"""Seeded random generators that a partial run reproduces."""

import zlib

import numpy as np


def key_rng(seed: int, key: str) -> np.random.Generator:
    """One generator per key: a run over one key draws what a run over all of them draws for it."""
    return np.random.default_rng([seed, zlib.crc32(key.encode())])
