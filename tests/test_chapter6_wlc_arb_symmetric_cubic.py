from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
    chapter6_symmetric_cubic_frame,
    evaluate_chapter6_arb_symmetric_cubic_tensor_nd,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_p2468_anchored_fourth_frame,
)


def test_four_dimensional_cubic_frame_is_exact_and_minimal():
    frame = chapter6_symmetric_cubic_frame(4)

    assert frame.dimension == 4
    assert frame.component_count == math.comb(6, 3) == 20
    assert len(frame.directions) == frame.component_count
    assert len(frame.multi_indices) == frame.component_count
    assert frame.exact_frame_certified


def test_p2468_cubic_frame_reuses_existing_fourth_frame_directions():
    cubic = chapter6_p2468_anchored_cubic_frame()
    fourth = chapter6_p2468_anchored_fourth_frame()

    assert cubic.exact_frame_certified
    assert cubic.component_count == 20
    assert set(cubic.directions).issubset(set(fourth.directions))


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for Arb cubic reconstruction",
)
def test_arb_cubic_reconstruction_recovers_diagonal_polynomial():
    arb, _, _ = _load_flint()
    frame = chapter6_symmetric_cubic_frame(4)
    coefficients = (1.0, -0.5, 0.25, 2.0)
    directional = []
    for direction in frame.directions:
        norm = math.sqrt(sum(entry * entry for entry in direction))
        directional.append(arb(str(sum(
            coefficient * (entry / norm) ** 3
            for coefficient, entry in zip(coefficients, direction)
        ))))

    tensor = evaluate_chapter6_arb_symmetric_cubic_tensor_nd(
        tuple(directional),
        frame=frame,
    )

    assert tensor.closed
    for axis, coefficient in enumerate(coefficients):
        alpha = tuple(3 if index == axis else 0 for index in range(4))
        assert tensor.component_balls[alpha].contains(coefficient)
    assert tensor.frobenius_norm_upper_bound >= math.sqrt(sum(
        coefficient**2 for coefficient in coefficients
    ))
    assert not tensor.one_high_fixed_mass_tensor_certified
