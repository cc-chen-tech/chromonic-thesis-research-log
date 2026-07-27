import math

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_length_moment_jet import (
    evaluate_chapter6_arb_length_moment_jet,
)
from chromonic.chapter6_wlc_length_moment_majorant import (
    evaluate_chapter6_arb_bivariate_scalar_length_moment_majorant,
    evaluate_chapter6_arb_scalar_length_moment_majorant,
)


def test_scalar_length_moment_majorant_closes_through_l5_c4():
    result = evaluate_chapter6_arb_scalar_length_moment_majorant(
        spectral_gap_lower=0.17,
        activity_prefactor=0.002,
        generator_coefficient_norm_uppers=(5.0, 2.0, 8.0, 90.0),
        maximum_length_moment=5,
        precision_bits=128,
    )

    assert result.closed
    assert result.taylor_order == 4
    assert result.maximum_length_moment == 5
    assert len(result.length_moment_coefficient_upper_bounds) == 6
    assert all(
        len(coefficients) == 5
        for coefficients in result.length_moment_coefficient_upper_bounds
    )
    assert all(
        math.isfinite(value) and value >= 0.0
        for coefficients in result.length_moment_coefficient_upper_bounds
        for value in coefficients
    )
    assert result.length_moment_coefficient_upper_bounds[3][0] > 0.0
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_scalar_length_moment_majorant_rejects_negative_norm_bound():
    try:
        evaluate_chapter6_arb_scalar_length_moment_majorant(
            spectral_gap_lower=0.17,
            activity_prefactor=0.002,
            generator_coefficient_norm_uppers=(5.0, -1.0, 8.0, 90.0),
        )
    except ValueError as error:
        assert "nonnegative" in str(error)
    else:
        raise AssertionError("negative operator-norm bound was accepted")


def test_scalar_majorant_dominates_noncommuting_two_by_two_jet():
    raw_blocks = (
        np.diag((-0.3, -0.5)),
        np.array(((0.2, 0.1), (0.1, -0.1))),
        np.array(((0.04, -0.03), (-0.03, 0.02))),
        np.array(((0.01, 0.02), (0.02, -0.01))),
        np.array(((0.005, -0.004), (-0.004, 0.003))),
    )
    norm_uppers = tuple(
        math.nextafter(float(np.linalg.norm(block, 2)), math.inf)
        for block in raw_blocks[1:]
    )
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = 128
        blocks = []
        for raw in raw_blocks:
            block = arb_mat(2, 2)
            for row in range(2):
                for column in range(2):
                    block[row, column] = chapter6_enclose_binary64(
                        raw[row, column]
                    )
            blocks.append(block)
        direct = evaluate_chapter6_arb_length_moment_jet(
            generator_coefficient_blocks=tuple(blocks),
            activity_ball=chapter6_enclose_binary64(0.002),
            maximum_length_moment=5,
            precision_bits=128,
        )
    finally:
        ctx.prec = previous
    majorant = evaluate_chapter6_arb_scalar_length_moment_majorant(
        spectral_gap_lower=0.3,
        activity_prefactor=0.002,
        generator_coefficient_norm_uppers=norm_uppers,
        maximum_length_moment=5,
        precision_bits=128,
    )

    assert direct.closed
    assert majorant.closed
    for moment_order in range(6):
        for coefficient_order in range(5):
            direct_upper = float(
                abs(
                    direct.length_moment_coefficient_balls[moment_order][
                        coefficient_order
                    ]
                ).upper()
            )
            assert direct_upper <= (
                majorant.length_moment_coefficient_upper_bounds[
                    moment_order
                ][coefficient_order]
            )


def test_bivariate_scalar_majorant_resolves_two_direction_counts():
    result = evaluate_chapter6_arb_bivariate_scalar_length_moment_majorant(
        spectral_gap_lower=0.17,
        activity_prefactor=0.002,
        first_direction_operator_norm_upper=1.0,
        second_direction_operator_norm_upper=3.0,
        multiplier_coefficient_absolute_uppers=(0.2, 1.0, 5.0, 30.0),
        maximum_length_moment=5,
        precision_bits=128,
    )

    assert result.closed
    assert result.maximum_total_order == 4
    assert result.maximum_length_moment == 5
    assert len(result.monomials) == 15
    assert all(
        len(coefficients) == 15
        for coefficients in result.length_moment_coefficient_upper_bounds
    )
    first = result.monomials.index((1, 0))
    second = result.monomials.index((0, 1))
    assert (
        result.length_moment_coefficient_upper_bounds[1][first]
        <= result.length_moment_coefficient_upper_bounds[1][second]
    )
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity
