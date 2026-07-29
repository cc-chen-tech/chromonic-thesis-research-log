from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_length_moment_jet import (
    evaluate_chapter6_arb_length_moment_jet,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for length-moment tests",
)


def _scalar_matrix(value, arb_mat):
    result = arb_mat(1, 1)
    result[0, 0] = value
    return result


def _moment(q: float, order: int) -> float:
    return math.fsum(
        (length**order) * q**length for length in range(1, 1000)
    )


def test_length_moment_jet_matches_scalar_geometric_moments():
    arb, arb_mat, _ = _load_flint()
    base = -1.1
    direction = 0.2
    activity = 0.7
    result = evaluate_chapter6_arb_length_moment_jet(
        generator_coefficient_blocks=(
            _scalar_matrix(arb(str(base)), arb_mat),
            _scalar_matrix(arb(str(direction)), arb_mat),
            _scalar_matrix(arb(0), arb_mat),
            _scalar_matrix(arb(0), arb_mat),
            _scalar_matrix(arb(0), arb_mat),
        ),
        activity_ball=arb(str(activity)),
        maximum_length_moment=5,
        precision_bits=128,
    )

    assert result.closed
    assert result.taylor_order == 4
    assert result.maximum_length_moment == 5
    assert len(result.length_moment_coefficient_balls) == 6
    q = math.exp(base)
    for moment_order in range(6):
        coefficients = result.length_moment_coefficient_balls[moment_order]
        assert len(coefficients) == 5
        assert coefficients[0].contains(
            activity * _moment(q, moment_order)
        )
        assert coefficients[1].contains(
            activity * direction * _moment(q, moment_order + 1)
        )


def test_length_moment_jet_rejects_insufficient_moment_order():
    arb, arb_mat, _ = _load_flint()

    with pytest.raises(ValueError, match="from one through five"):
        evaluate_chapter6_arb_length_moment_jet(
            generator_coefficient_blocks=(
                _scalar_matrix(arb(-1), arb_mat),
                _scalar_matrix(arb(0), arb_mat),
            ),
            activity_ball=arb(1),
            maximum_length_moment=0,
        )
