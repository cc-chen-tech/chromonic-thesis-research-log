from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_normalized_high_block_operator_envelope,
    evaluate_chapter6_arb_signed_high_direction_sum_hull,
    evaluate_chapter6_arb_normalized_high_direction_hull,
)


def test_normalized_high_direction_hull_contains_every_explicit_degree():
    gaunt16 = np.array(((2.0, -0.5), (-0.5, 1.0)), dtype=float)
    gaunt18 = np.array(((-1.0, 0.75), (0.75, 3.0)), dtype=float)

    result = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=(gaunt16, gaunt18),
        high_degrees=(16, 18),
        basis_maximum_degree=9,
        precision_bits=128,
    )

    assert result.closed
    assert result.high_degrees == (16, 18)
    assert len(result.normalized_direction_balls) == 2
    assert result.minimum_high_degree == 16
    assert result.maximum_explicit_degree == 18
    assert result.gaunt_selection_limit == 18
    assert result.gaunt_selection_tail_zero
    assert result.every_normalized_direction_enclosed
    assert result.normalized_direction_hull_enclosed
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity
    for degree, gaunt in zip((16, 18), (gaunt16, gaunt18)):
        normalized = -gaunt / math.sqrt(2 * degree + 1)
        direction_ball = result.normalized_direction_balls[
            (degree - 16) // 2
        ]
        for row in range(2):
            for column in range(2):
                assert direction_ball[row, column].contains(
                    float(normalized[row, column])
                )
                assert result.normalized_direction_ball[
                    row,
                    column,
                ].contains(float(normalized[row, column]))
    assert result.normalized_direction_ball[0, 1].overlaps(
        result.normalized_direction_ball[1, 0]
    )


def test_signed_high_direction_sum_hull_contains_every_polarization_sum():
    gaunt16 = np.array(((2.0, -0.5), (-0.5, 1.0)), dtype=float)
    gaunt18 = np.array(((-1.0, 0.75), (0.75, 3.0)), dtype=float)
    source = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=(gaunt16, gaunt18),
        high_degrees=(16, 18),
        basis_maximum_degree=9,
        precision_bits=128,
    )

    result = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        source,
        multiplicity=2,
    )
    larger = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        source,
        multiplicity=3,
    )

    assert result.closed
    assert result.multiplicity == 2
    assert result.source_high_degrees == (16, 18)
    assert result.every_signed_sum_enclosed
    assert result.polarization_sum_hull_enclosed
    assert not result.continuum_source_enclosed
    directions = (
        -gaunt16 / math.sqrt(33.0),
        -gaunt18 / math.sqrt(37.0),
    )
    for first in directions:
        for second in directions:
            for first_sign in (-1.0, 1.0):
                for second_sign in (-1.0, 1.0):
                    signed_sum = first_sign * first + second_sign * second
                    for row in range(2):
                        for column in range(2):
                            assert result.signed_sum_direction_ball[
                                row,
                                column,
                            ].contains(float(signed_sum[row, column]))
    for row in range(2):
        for column in range(2):
            assert larger.signed_sum_direction_ball[row, column].contains(
                result.signed_sum_direction_ball[row, column]
            )


def test_normalized_high_block_operator_envelope_has_no_dimension_factor():
    result = evaluate_chapter6_normalized_high_block_operator_envelope(
        high_multiplicity=4,
        block_count=3,
    )

    assert result.closed
    assert result.high_multiplicity == 4
    assert result.block_count == 3
    assert result.real_spherical_harmonic_addition_bound
    assert np.array_equal(
        result.block_operator_norm_upper,
        np.full((3, 3), 4.0),
    )
    assert result.normalized_legendre_multiplication_contractive
    assert result.orthogonal_projection_blocks_contractive
    assert result.signed_sum_triangle_bound_enclosed
    assert result.continuum_high_direction_enclosed
    assert not result.continuum_source_enclosed


def test_normalized_high_envelope_rejects_missing_addition_theorem():
    result = replace(
        evaluate_chapter6_normalized_high_block_operator_envelope(
            high_multiplicity=1,
            block_count=3,
        ),
        real_spherical_harmonic_addition_bound=False,
    )

    assert not result.closed


@pytest.mark.parametrize(
    ("degrees", "basis_maximum_degree"),
    (
        ((16,), 9),
        ((16, 20), 10),
        ((16, 18), 10),
    ),
)
def test_normalized_high_direction_hull_requires_complete_selection_support(
    degrees,
    basis_maximum_degree,
):
    matrices = tuple(np.eye(2, dtype=float) for _ in degrees)

    with pytest.raises(
        ValueError,
        match="exhaust the finite Gaunt support",
    ):
        evaluate_chapter6_arb_normalized_high_direction_hull(
            high_gaunt_matrices=matrices,
            high_degrees=degrees,
            basis_maximum_degree=basis_maximum_degree,
        )


def test_normalized_high_direction_hull_rejects_nonsymmetric_matrix():
    with pytest.raises(ValueError, match="symmetric"):
        evaluate_chapter6_arb_normalized_high_direction_hull(
            high_gaunt_matrices=(
                np.array(((1.0, 2.0), (0.0, 1.0)), dtype=float),
                np.eye(2, dtype=float),
            ),
            high_degrees=(16, 18),
            basis_maximum_degree=9,
        )
