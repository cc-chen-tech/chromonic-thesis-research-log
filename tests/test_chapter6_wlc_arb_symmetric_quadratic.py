from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
    evaluate_chapter6_arb_symmetric_quadratic_tensor_nd,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for Arb quadratic reconstruction tests",
)


def test_p2468_quadratic_frame_is_exact_and_minimal():
    frame = chapter6_p2468_anchored_quadratic_frame()

    assert frame.dimension == 4
    assert frame.component_count == 10
    assert len(frame.directions) == 10
    assert frame.exact_frame_certified


def test_quadratic_reconstruction_recovers_known_symmetric_tensor():
    arb, _, ctx = _load_flint()
    previous = ctx.prec
    matrix = (
        (1.0, 0.1, -0.2, 0.3),
        (0.1, 2.0, 0.4, -0.5),
        (-0.2, 0.4, 3.0, 0.6),
        (0.3, -0.5, 0.6, 4.0),
    )
    frame = chapter6_p2468_anchored_quadratic_frame()
    try:
        ctx.prec = 128
        directional = []
        for direction in frame.directions:
            norm_squared = sum(value * value for value in direction)
            polynomial = sum(
                matrix[row][column] * direction[row] * direction[column]
                for row in range(4)
                for column in range(4)
            )
            directional.append(arb(str(polynomial)) / arb(norm_squared))
        result = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
            tuple(directional),
            frame=frame,
        )
    finally:
        ctx.prec = previous

    assert result.closed
    for row in range(4):
        for column in range(row, 4):
            alpha = tuple(
                int(index == row) + int(index == column)
                for index in range(4)
            )
            component = result.component_balls[alpha]
            assert float(component.mid()) == pytest.approx(
                matrix[row][column],
                abs=1e-15,
            )
            assert float(component.rad()) < 1e-15
    expected = math.sqrt(sum(
        matrix[row][column] ** 2
        for row in range(4)
        for column in range(4)
    ))
    assert result.frobenius_norm_upper_bound == pytest.approx(
        expected,
        rel=1e-14,
    )


def test_quadratic_frobenius_remains_finite_when_components_cross_zero():
    arb, _, _ = _load_flint()
    frame = chapter6_p2468_anchored_quadratic_frame()
    result = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
        tuple(
            arb(0, str(0.01 * (index + 1)))
            for index in range(frame.component_count)
        ),
        frame=frame,
    )

    assert result.closed
    assert math.isfinite(result.frobenius_norm_upper_bound)
    assert result.frobenius_norm_upper_bound > 0.0
