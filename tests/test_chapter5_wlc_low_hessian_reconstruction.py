from fractions import Fraction

import pytest

from chromonic.chapter5_wlc_low_hessian_reconstruction import (
    bound_chapter5_wlc_symmetric_hessian_operator_norm,
    bound_chapter5_wlc_symmetric_hessian_spectral_norm,
    chapter5_wlc_symmetric_hessian_direction_design,
    reconstruct_chapter5_wlc_symmetric_hessian_intervals,
)


def _point(value):
    scalar = Fraction(value)
    return scalar, scalar


def test_ten_ray_design_reconstructs_exact_symmetric_hessian():
    design = chapter5_wlc_symmetric_hessian_direction_design()
    matrix = (
        (Fraction(1), Fraction(2), Fraction(3), Fraction(4)),
        (Fraction(2), Fraction(5), Fraction(6), Fraction(7)),
        (Fraction(3), Fraction(6), Fraction(8), Fraction(9)),
        (Fraction(4), Fraction(7), Fraction(9), Fraction(10)),
    )

    values = []
    for direction in design.directions:
        values.append(
            _point(
                sum(
                    Fraction(direction[i]) * matrix[i][j] * Fraction(direction[j])
                    for i in range(4)
                    for j in range(4)
                )
            )
        )
    result = reconstruct_chapter5_wlc_symmetric_hessian_intervals(values)

    assert design.dimension == 4
    assert len(design.directions) == 10
    assert result.closed
    assert result.matrix_intervals == tuple(
        tuple(_point(matrix[i][j]) for j in range(4)) for i in range(4)
    )


def test_symmetric_hessian_operator_bound_is_outward_and_fail_closed():
    intervals = tuple(
        tuple(_point(Fraction(int(i == j), 2)) for j in range(4)) for i in range(4)
    )
    result = bound_chapter5_wlc_symmetric_hessian_operator_norm(intervals)

    assert result.closed
    assert result.operator_norm_upper >= 0.5
    assert result.operator_norm_upper < 0.500000000001
    assert result.strict_contraction


def test_symmetric_hessian_operator_bound_uses_interval_row_sum():
    intervals = tuple(
        tuple(
            (
                (Fraction(-1, 10), Fraction(1, 10))
                if i != j
                else (Fraction(2, 5), Fraction(3, 5))
            )
            for j in range(4)
        )
        for i in range(4)
    )
    result = bound_chapter5_wlc_symmetric_hessian_operator_norm(intervals)

    assert result.operator_norm_upper >= 0.9
    assert result.operator_norm_upper < 0.900000000001
    assert result.strict_contraction


def test_symmetric_hessian_spectral_bound_is_tighter_than_the_row_sum():
    matrix = (
        (Fraction(2, 5), Fraction(1, 5), Fraction(0), Fraction(0)),
        (Fraction(1, 5), Fraction(1, 10), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(1, 25), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(0), Fraction(3, 100)),
    )
    intervals = tuple(tuple(_point(matrix[i][j]) for j in range(4)) for i in range(4))

    row_sum = bound_chapter5_wlc_symmetric_hessian_operator_norm(intervals)
    spectral = bound_chapter5_wlc_symmetric_hessian_spectral_norm(intervals)

    assert spectral.closed
    assert spectral.midpoint_spectral_upper >= 0.5
    assert spectral.operator_norm_upper >= 0.5
    assert spectral.operator_norm_upper < 0.500000000001
    assert spectral.operator_norm_upper < row_sum.operator_norm_upper
    assert spectral.interval_perturbation_operator_upper >= 0.0
    assert spectral.strict_contraction


def test_symmetric_hessian_reconstruction_rejects_missing_or_reversed_data():
    with pytest.raises(ValueError, match="exactly 10"):
        reconstruct_chapter5_wlc_symmetric_hessian_intervals((_point(1),))

    values = [_point(1) for _ in range(10)]
    values[3] = (Fraction(2), Fraction(1))
    with pytest.raises(ValueError, match="lower endpoint"):
        reconstruct_chapter5_wlc_symmetric_hessian_intervals(values)
