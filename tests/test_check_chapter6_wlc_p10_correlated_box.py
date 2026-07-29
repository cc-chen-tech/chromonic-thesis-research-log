from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from scripts import check_chapter6_wlc_p10_correlated_box as checker


def test_root_batch_forwards_custom_coordinate_bounds(monkeypatch):
    root = SimpleNamespace(converged=True)
    context = object()
    cell = object()
    rows = (object(),)
    bounds = ((-0.1, 0.0), (-0.2, 0.0), (-0.3, 0.0), (-0.4, 0.4))
    captured = {}

    monkeypatch.setattr(
        checker.box_checker,
        "_authoritative_context_from_root",
        lambda candidate: context if candidate is root else None,
    )

    def evaluate_context_batch(candidate_root, candidate_context, degrees, box):
        captured["arguments"] = (
            candidate_root,
            candidate_context,
            degrees,
            box,
        )
        return candidate_context, cell, rows

    monkeypatch.setattr(
        checker,
        "_evaluate_context_batch",
        evaluate_context_batch,
    )

    result = checker._evaluate_root_batch(
        root,
        (10,),
        coordinate_bounds=bounds,
    )

    assert result == (context, cell, rows)
    assert captured["arguments"] == (root, context, (10,), bounds)


def test_common_block_family_hull_contains_every_direction():
    arb, arb_mat, ctx = checker._load_flint()
    previous = ctx.prec

    def matrix(entries):
        result = arb_mat(2, 2)
        for row in range(2):
            for column in range(2):
                result[row, column] = arb(entries[row][column])
        return result

    try:
        ctx.prec = 128
        families = (
            (
                matrix((("-1.0", "0.1"), ("0.1", "-2.0"))),
                matrix((("0.2", "-0.3"), ("0.4", "0.5"))),
                matrix((("0.01", "0.02"), ("0.03", "0.04"))),
                matrix((("-0.01", "-0.02"), ("0.03", "0.04"))),
            ),
            (
                matrix((("-0.9", "0.2"), ("0.0", "-2.1"))),
                matrix((("-0.4", "0.6"), ("0.7", "-0.8"))),
                matrix((("0.05", "-0.02"), ("0.01", "0.08"))),
                matrix((("0.02", "-0.05"), ("0.06", "-0.03"))),
            ),
        )
        hull, inputs_enclosed, hull_finite, maximum_radius = (
            checker._arb_coefficient_block_family_hull(families)
        )
    finally:
        ctx.prec = previous

    assert inputs_enclosed
    assert hull_finite
    assert maximum_radius > 0.0
    assert len(hull) == 4
    for family in families:
        for source, enclosure in zip(family, hull):
            for row in range(2):
                for column in range(2):
                    assert enclosure[row, column].contains(
                        source[row, column]
                    )


def test_common_block_hull_response_contains_each_exact_response():
    arb, arb_mat, ctx = checker._load_flint()
    previous = ctx.prec

    def diagonal(first, second):
        result = arb_mat(2, 2)
        result[0, 0] = arb(first)
        result[1, 1] = arb(second)
        return result

    try:
        ctx.prec = 128
        zero = diagonal("0", "0")
        generator = diagonal("-0.7", "-1.4")
        families = (
            (generator, diagonal("0.1", "0"), zero, zero),
            (generator, diagonal("-0.05", "0"), zero, zero),
        )
        hull, inputs_enclosed, hull_finite, _ = (
            checker._arb_coefficient_block_family_hull(families)
        )
        high = diagonal("0.2", "0")
        hull_jet = checker.evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=hull,
            high_direction_ball=high,
            activity_ball=arb("0.8"),
            molecular_density_ball=arb("2.3"),
            spectral_gap_lower=0.7,
            precision_bits=128,
        )
        exact_jets = tuple(
            checker.evaluate_chapter6_arb_correlated_one_high_jet(
                generator_coefficient_blocks=family,
                high_direction_ball=high,
                activity_ball=arb("0.8"),
                molecular_density_ball=arb("2.3"),
                spectral_gap_lower=0.7,
                precision_bits=128,
            )
            for family in families
        )
    finally:
        ctx.prec = previous

    assert inputs_enclosed
    assert hull_finite
    assert hull_jet.closed
    assert all(jet.closed for jet in exact_jets)
    assert all(
        hull_jet.normalized_one_high_third_derivative_ball.contains(
            jet.normalized_one_high_third_derivative_ball
        )
        for jet in exact_jets
    )


def test_cubic_direction_groups_partition_p8_free_and_active_paths():
    frame = chapter6_p2468_anchored_cubic_frame()

    groups = checker._p2468_cubic_direction_groups(frame)

    assert tuple(len(group) for group in groups) == (10, 10)
    assert sorted(index for group in groups for index in group) == list(
        range(frame.component_count)
    )
    assert all(frame.directions[index][-1] == 0 for index in groups[0])
    assert all(frame.directions[index][-1] != 0 for index in groups[1])


def test_cubic_support_groups_partition_activity_and_support_count():
    frame = chapter6_p2468_anchored_cubic_frame()

    groups = checker._p2468_cubic_support_direction_groups(frame)

    assert tuple(len(group) for group in groups) == (3, 6, 1, 1, 6, 3)
    assert sorted(index for group in groups for index in group) == list(
        range(frame.component_count)
    )
    expected_signatures = (
        (False, 1),
        (False, 2),
        (False, 3),
        (True, 1),
        (True, 2),
        (True, 3),
    )
    for group, signature in zip(groups, expected_signatures):
        assert all(
            (
                bool(frame.directions[index][-1] != 0),
                sum(value != 0 for value in frame.directions[index]),
            )
            == signature
            for index in group
        )
    assert tuple(
        len(group)
        for group in checker._p2468_cubic_direction_groups(frame)
    ) == (10, 10)


def test_hull_wrappers_forward_their_exact_partitions(monkeypatch):
    captured = []
    sentinel = (object(), object(), (object(),))

    def evaluate(*args, direction_groups, **kwargs):
        captured.append(tuple(len(group) for group in direction_groups))
        return sentinel

    monkeypatch.setattr(
        checker,
        "_evaluate_context_grouped_hull_batch",
        evaluate,
        raising=False,
    )
    bounds = ((-0.1, 0.1),) * 4

    legacy = checker._evaluate_context_hull_batch(
        object(),
        object(),
        (10,),
        bounds,
    )
    support = checker._evaluate_context_support_hull_batch(
        object(),
        object(),
        (10,),
        bounds,
    )

    assert legacy is sentinel
    assert support is sentinel
    assert captured == [(10, 10), (3, 6, 1, 1, 6, 3)]


def test_smoke_row_closes_source_adjacent_p10_without_ball_promotion(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.p2468_base_cell_enclosed
    assert row.p10_correlated_one_high_tensor_enclosed
    assert row.p10_correlated_frobenius_upper < row.mixed_fourth_target
    assert row.finite_angular_projection_only
    assert not row.omitted_high_coupling_enclosed
    assert not row.p10_full_p2468_ball_enclosed
    assert not row.fixed_mass_tensor_certified
    assert checker.main(["--mode", "smoke"]) == 0
    assert "p10_full_p2468_ball_enclosed=0" in capsys.readouterr().out


def test_checker_rejects_full_ball_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        p10_full_p2468_ball_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"


def test_smoke_row_supports_p12_without_claim_promotion(capsys):
    row = checker._evaluate_smoke_row(checker.CHAPTER6_P12_DEGREE)

    assert checker._failed_gate(
        row,
        expected_full=False,
        expected_high_degree=checker.CHAPTER6_P12_DEGREE,
    ) is None
    assert row.high_degree == 12
    assert not row.p10_full_p2468_ball_enclosed
    assert checker.main(
        ["--mode", "smoke", "--high-degree", "12"]
    ) == 0
    output = capsys.readouterr().out
    assert "correlated_high_frobenius_upper=" in output
    assert "source_adjacent_high_budget_positive=1" in output
    assert "check=passed: source-adjacent correlated P12 box enclosed" in output


def test_smoke_row_supports_p14_without_claim_promotion():
    row = checker._evaluate_smoke_row(checker.CHAPTER6_P14_DEGREE)

    assert checker._failed_gate(
        row,
        expected_full=False,
        expected_high_degree=checker.CHAPTER6_P14_DEGREE,
    ) is None
    assert row.high_degree == 14
    assert not row.p10_full_p2468_ball_enclosed


def test_finite_projection_degree_domain_reaches_p240_and_fails_closed():
    assert checker._validated_high_degrees((16, 18, 240)) == (16, 18, 240)
    assert checker._evaluate_smoke_row(240).high_degree == 240

    for values in ((14, 14), (15,), (242,), (True,)):
        with pytest.raises((TypeError, ValueError)):
            checker._validated_high_degrees(values)


def test_restricted_high_gaunt_matrices_match_full_extended_basis():
    source = even_legendre_wlc_basis(8, 512)
    extended = even_legendre_wlc_basis(16, 512)
    degrees = (10, 12, 16)

    restricted = checker._restricted_high_gaunt_matrices(source, degrees)

    assert len(restricted) == len(degrees)
    for degree, matrix in zip(degrees, restricted):
        np.testing.assert_allclose(
            matrix,
            extended.gaunt_tensors[
                degree // 2,
                : len(source.degrees),
                : len(source.degrees),
            ],
            rtol=2e-13,
            atol=2e-13,
        )
