from __future__ import annotations

import math

from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
)
from chromonic.chapter6_wlc_c2_source_schur_jets import (
    evaluate_chapter6_arb_scalar_second_jet_norm,
)


def _quadratic_directional_series(*, constant, gradient, hessian):
    arb, _, _ = _load_flint()
    frame = chapter6_p2468_anchored_quadratic_frame()
    result = []
    for direction in frame.directions:
        norm = math.sqrt(sum(value * value for value in direction))
        unit = tuple(value / norm for value in direction)
        linear = sum(value * slope for value, slope in zip(unit, gradient))
        second = sum(
            unit[row] * hessian[row][column] * unit[column]
            for row in range(frame.dimension)
            for column in range(frame.dimension)
        )
        result.append((
            arb(str(constant)),
            arb(str(linear)),
            arb(str(0.5 * second)),
        ))
    return tuple(result), frame


def test_scalar_second_jet_norm_reconstructs_gradient_and_hessian():
    series, frame = _quadratic_directional_series(
        constant=1.0,
        gradient=(3.0, 4.0, 0.0, 0.0),
        hessian=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 2.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, -2.0),
        ),
    )

    result = evaluate_chapter6_arb_scalar_second_jet_norm(
        series,
        frame=frame,
        jet_radius=0.5,
    )

    assert result.closed
    assert result.constant_absolute_upper >= 1.0
    assert result.constant_absolute_upper < 1.000000000001
    assert result.gradient_l2_upper >= 5.0
    assert result.gradient_l2_upper < 5.000000000001
    assert result.hessian_frobenius_upper >= 3.0
    assert result.hessian_frobenius_upper < 3.000000000001
    assert result.jet_norm_upper >= 3.875
    assert result.jet_norm_upper < 3.875000000001


def test_scalar_second_jet_norm_can_reconstruct_inverse_series():
    series, frame = _quadratic_directional_series(
        constant=2.0,
        gradient=(0.0, 0.0, 0.0, 0.0),
        hessian=(
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
        ),
    )

    result = evaluate_chapter6_arb_scalar_second_jet_norm(
        series,
        frame=frame,
        jet_radius=0.5,
        invert_series=True,
    )

    assert result.closed
    assert result.series_inverted
    assert result.constant_absolute_upper >= 0.5
    assert result.constant_absolute_upper < 0.500000000001
    assert result.gradient_l2_upper < 1e-300
    assert result.hessian_frobenius_upper < 1e-300
    assert result.jet_norm_upper >= 0.5
    assert result.jet_norm_upper < 0.500000000001


def test_scalar_second_jet_norm_reconstructs_increment_from_reference():
    reference, frame = _quadratic_directional_series(
        constant=1.0,
        gradient=(1.0, 2.0, 3.0, 4.0),
        hessian=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
    )
    displaced, _ = _quadratic_directional_series(
        constant=1.25,
        gradient=(1.0, 2.0, 3.0, 4.0),
        hessian=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
    )

    result = evaluate_chapter6_arb_scalar_second_jet_norm(
        displaced,
        frame=frame,
        jet_radius=0.5,
        reference_directional_series=reference,
    )

    assert result.closed
    assert result.reference_series_subtracted
    assert result.constant_absolute_upper >= 0.25
    assert result.constant_absolute_upper < 0.250000000001
    assert result.gradient_l2_upper < 1e-12
    assert result.hessian_frobenius_upper < 1e-12
