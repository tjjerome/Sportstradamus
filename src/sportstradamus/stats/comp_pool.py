"""Comp pools: each player's nearest neighbours in a position's profile space.

The league classes fit a tree over a position's standardized profiles and hand it to
``build_comps``; ``Stats._comp_pairs`` flattens the pools it holds through
``flatten_comp_records``.
"""

import numpy as np

# A position with fewer candidates than this gets no comps: a tree over so few points
# returns neighbours that are not meaningfully similar.
COMP_POOL_MIN_PLAYERS: int = 7


def build_comps(knn, profile_df, min_comps=5, max_comps=20):
    """Build comp lists with distances using a hybrid k-NN + radius approach.
    Guarantees at least min_comps and caps at max_comps per player.
    Results are sorted by distance (closest first).
    """
    n_players = len(profile_df)
    # +1 to k-NN query to account for self being excluded
    k_floor = min(min_comps + 1, n_players)
    k_ceil = min(max_comps, n_players - 1)

    # Step 1: k-NN to get guaranteed minimum comps (includes self at distance 0)
    d_knn, i_knn = knn.query(profile_df.values, k=k_floor)
    # Step 2: radius from median of k-NN max distances
    r = np.quantile(np.max(d_knn, axis=1), 0.5)
    i_rad, d_rad = knn.query_radius(profile_df.values, r, sort_results=True, return_distance=True)

    players = profile_df.index
    comps = {}
    for j in range(n_players):
        # Merge k-NN and radius results, deduplicate, exclude self
        seen = {idx: dist for idx, dist in zip(i_knn[j], d_knn[j], strict=False) if idx != j}
        for idx, dist in zip(i_rad[j], d_rad[j], strict=False):
            if idx != j and (idx not in seen or dist < seen[idx]):
                seen[idx] = dist
        sorted_pairs = sorted(seen.items(), key=lambda x: x[1])[:k_ceil]
        comps[players[j]] = {
            "comps": [str(players[idx]) for idx, _ in sorted_pairs],
            "distances": [round(float(dist), 4) for _, dist in sorted_pairs],
        }
    return comps


def flatten_comp_records(comps: dict) -> list[tuple]:
    """Flatten ``{position: {player: {comps, distances}}}`` to
    (player, comp, position, dist, weight) records, weight = 1/(1+dist).

    Skips non-dict levels and MLB-style list comp structures (which yield no
    records here). The Python tuple-loop runs once per comp-pool swap via the
    ``_comp_pairs`` cache, not once per gameday.
    """
    records = []
    for position, pos_comps in comps.items():
        if not isinstance(pos_comps, dict):
            continue
        for player, comp_data in pos_comps.items():
            if not isinstance(comp_data, dict):
                continue
            comps_list = comp_data.get("comps")
            dist_list = comp_data.get("distances")
            if not comps_list or dist_list is None:
                continue
            for comp, dist in zip(comps_list, dist_list, strict=False):
                if comp == player:
                    continue
                d = float(dist)
                records.append((player, comp, position, d, 1.0 / (1.0 + d)))
    return records
