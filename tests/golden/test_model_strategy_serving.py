"""Serving-boundary guards for generic model-strategy identity, and the signature's scope.

``canonical_signature`` answers "did this strategy's implementation change?". It once hashed
the whole spec, so adding one value to a shared search axis rotated every family's signature
and, through ``corner_fingerprint``, orphaned every model pickle, board row, and ledger row at
once. The signature pins hold that a search-space edit is invisible to the hash and a version
bump is not; corner membership (``strategy_controls``) is what rejects an artifact whose
controls left the pool.
"""

from __future__ import annotations

import dataclasses
from copy import deepcopy

import pytest

from sportstradamus.model.model_prob import _resolve_serving_strategy
from sportstradamus.training.model_strategy import (
    BASE_STRUCTURAL_STRATEGY,
    MODEL_STRATEGY_MODEL_KEY,
    InactiveStrategyArtifactError,
    build_artifact_identity,
    corner_fingerprint,
    get_strategy,
    registered_strategies,
    strategy_controls,
)
from sportstradamus.training.structural_strategies import (
    ROLE_COLUMNS,
    TWO_PART_STRATEGY,
)

_MATRIX_HASH = "d" * 64


def _receiving_model(*, status: str = "active", include_split: bool = True) -> dict:
    slug = TWO_PART_STRATEGY
    spec = get_strategy(slug)
    controls = strategy_controls(spec)[0]
    adapter = {
        "slug": slug,
        "schema_version": spec.artifact_schema_version,
        "status": status,
    }
    if include_split:
        adapter["validation_audit"] = {"split_fingerprint_sha256": "split-sha256"}
    identity = build_artifact_identity(
        slug,
        "NFL",
        "receiving yards",
        controls,
        adapter,
        matrix_hash=_MATRIX_HASH,
    )
    return {
        "distribution": "SkewNormal",
        "expected_columns": [*ROLE_COLUMNS, "Player position"],
        "target_normalization": "ratio_meanyr",
        "normalized": True,
        "sn_param": "direct",
        # The method rides the ``posthoc`` calibration pool: its slug IS the persisted value.
        "posthoc": slug,
        "structural_calibration": adapter,
        MODEL_STRATEGY_MODEL_KEY: identity.as_model_blob(),
    }


def test_generic_active_identity_selects_structural_dispatch():
    identity = _resolve_serving_strategy(_receiving_model(), "NFL", "receiving yards")

    assert identity.structural_strategy == (TWO_PART_STRATEGY)


def test_identity_absent_base_legacy_model_remains_serveable(subtests):
    for distribution in ["SkewNormal", "DPO"]:
        with subtests.test(distribution=distribution):
            identity = _resolve_serving_strategy(
                {"distribution": distribution},
                "NFL",
                "passing yards",
            )

            assert identity.strategy_slug == distribution
            assert identity.structural_strategy == BASE_STRUCTURAL_STRATEGY
            assert identity.corner_fingerprint is None


def test_identity_absent_research_only_legacy_model_cannot_serve():
    with pytest.raises(ValueError, match="lacks serve capability"):
        _resolve_serving_strategy(
            {"distribution": "Mixture"},
            "WNBA",
            "points",
        )


def test_generic_identity_for_wrong_cell_fails_closed():
    with pytest.raises(ValueError, match="wrong-cell strategy identity"):
        _resolve_serving_strategy(_receiving_model(), "NFL", "rushing yards")


def test_inactive_generic_identity_cannot_serve():
    with pytest.raises(InactiveStrategyArtifactError, match="cannot serve"):
        _resolve_serving_strategy(
            _receiving_model(status="killed_fallback"),
            "NFL",
            "receiving yards",
        )


def test_tampered_corner_identity_fails_closed(subtests):
    for field in ["controls_json", "corner_fingerprint"]:
        with subtests.test(field=field):
            model = deepcopy(_receiving_model())
            model[MODEL_STRATEGY_MODEL_KEY][field] = (
                "{}" if field == "controls_json" else "tampered"
            )

            with pytest.raises(ValueError, match=r"strategy controls|corner fingerprint"):
                _resolve_serving_strategy(model, "NFL", "receiving yards")


def test_generic_runtime_transform_must_match_signed_controls(subtests):
    for field, value, message in [
        ("target_normalization", "centered_additive_mean10", "target_normalization"),
        ("sn_param", "centered", "sn_param"),
        ("normalized", False, "normalized"),
        ("posthoc", "roe_mean", "posthoc"),
    ]:
        with subtests.test(field=field):
            model = _receiving_model()
            model[field] = value

            with pytest.raises(ValueError, match=message):
                _resolve_serving_strategy(model, "NFL", "receiving yards")


def test_generic_research_only_strategy_cannot_serve():
    spec = get_strategy("Mixture")
    controls = strategy_controls(spec)[0]
    model = {
        "distribution": "Mixture",
        "expected_columns": [],
        "target_normalization": controls["normalization"],
        "normalized": True,
        "posthoc": controls["posthoc"],
        MODEL_STRATEGY_MODEL_KEY: build_artifact_identity(
            spec.slug,
            "WNBA",
            "points",
            controls,
            matrix_hash=_MATRIX_HASH,
        ).as_model_blob(),
    }

    with pytest.raises(ValueError, match="not applicable/capable"):
        _resolve_serving_strategy(model, "WNBA", "points")


_SIGNATURE_MATRIX_HASH = "matrix-sha"


def _searchable_specs():
    return [spec for spec in registered_strategies() if spec.axes]


def test_widening_a_search_axis_leaves_the_signature_and_fingerprints_alone(subtests):
    for spec in _searchable_specs():
        with subtests.test(spec=spec.slug):
            axis = next(iter(spec.axes))
            wider = dataclasses.replace(
                spec, axes={**spec.axes, axis: (*spec.axes[axis], "a-value-nobody-has-trained")}
            )
            corner = strategy_controls(spec)[0]

            assert wider.canonical_signature == spec.canonical_signature
            assert corner_fingerprint(wider, corner, _SIGNATURE_MATRIX_HASH) == corner_fingerprint(
                spec, corner, _SIGNATURE_MATRIX_HASH
            )


def test_a_version_bump_rotates_the_signature(subtests):
    for spec in registered_strategies():
        with subtests.test(spec=spec.slug):
            bumped = dataclasses.replace(
                spec, implementation_version=spec.implementation_version + 1
            )
            reschemad = dataclasses.replace(
                spec, artifact_schema_version=spec.artifact_schema_version + 1
            )

            assert bumped.canonical_signature != spec.canonical_signature
            assert reschemad.canonical_signature != spec.canonical_signature


def test_families_keep_distinct_signatures():
    signatures = {spec.slug: spec.canonical_signature for spec in registered_strategies()}
    assert len(set(signatures.values())) == len(signatures)


def test_membership_still_rejects_a_corner_whose_axis_value_was_pulled(subtests):
    for spec in _searchable_specs():
        with subtests.test(spec=spec.slug):
            axis, values = next((axis, vals) for axis, vals in spec.axes.items() if len(vals) > 1)
            corner = next(c for c in strategy_controls(spec) if c[axis] == values[0])
            narrowed = dataclasses.replace(spec, axes={**spec.axes, axis: values[1:]})

            # The signature no longer notices, so this membership test is the whole guard.
            assert narrowed.canonical_signature == get_strategy(spec.slug).canonical_signature
            assert corner not in strategy_controls(narrowed)
