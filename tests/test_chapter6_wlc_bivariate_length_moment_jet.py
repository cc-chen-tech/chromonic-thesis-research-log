from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_bivariate_length_moment_jet import (
    evaluate_chapter6_arb_bivariate_length_moment_jet,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for bivariate length-moment tests",
)


def _scalar_matrix(value, arb_mat):
    result = arb_mat(1, 1)
    result[0, 0] = value
    return result


def _moment(q: float, order: int) -> float:
    return math.fsum(
        (length**order) * q**length for length in range(1, 1000)
    )


def test_bivariate_length_moment_jet_extracts_mixed_scalar_coefficients():
    arb, arb_mat, _ = _load_flint()
    base = -1.1
    first = 0.2
    second = 0.3
    activity = 0.7
    result = evaluate_chapter6_arb_bivariate_length_moment_jet(
        generator_coefficient_blocks={
            (0, 0): _scalar_matrix(arb(str(base)), arb_mat),
            (1, 0): _scalar_matrix(arb(str(first)), arb_mat),
            (0, 1): _scalar_matrix(arb(str(second)), arb_mat),
        },
        activity_ball=arb(str(activity)),
        maximum_total_order=4,
        maximum_length_moment=5,
        precision_bits=128,
    )

    assert result.closed
    assert result.maximum_total_order == 4
    assert len(result.monomials) == 15
    q = math.exp(base)
    for moment_order in range(6):
        for first_order, second_order in ((1, 1), (2, 1), (1, 2)):
            total = first_order + second_order
            expected = (
                activity
                * first**first_order
                * second**second_order
                / (
                    math.factorial(first_order)
                    * math.factorial(second_order)
                )
                * _moment(q, moment_order + total)
            )
            assert result.coefficient_ball(
                moment_order,
                first_order,
                second_order,
            ).contains(expected)


def test_bivariate_length_moment_jet_rejects_out_of_range_monomial():
    arb, arb_mat, _ = _load_flint()
    result = evaluate_chapter6_arb_bivariate_length_moment_jet(
        generator_coefficient_blocks={
            (0, 0): _scalar_matrix(arb(-1), arb_mat),
            (1, 0): _scalar_matrix(arb(0), arb_mat),
        },
        activity_ball=arb(1),
        maximum_total_order=2,
        maximum_length_moment=1,
    )

    with pytest.raises(ValueError, match="outside the retained triangle"):
        result.coefficient_ball(0, 2, 1)
