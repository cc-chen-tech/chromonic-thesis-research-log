from __future__ import annotations

import pytest

from chromonic.chapter6_wlc_multiplier_schur import (
    evaluate_chapter6_base_multiplier_shift_bracket,
    evaluate_chapter6_bivariate_fixed_mass_multiplier_schur_majorant,
    evaluate_chapter6_fixed_mass_multiplier_schur_majorant,
)


def test_multiplier_schur_preserves_quadratic_stationary_cancellation():
    result = evaluate_chapter6_fixed_mass_multiplier_schur_majorant(
        mass_residual_coefficient_uppers=(0.0, 0.0, 2.0, 0.0, 0.0),
        length_moment_coefficient_absolute_uppers=(
            (4.0, 0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        mass_susceptibility_lower=4.0,
        molecular_density=3.0,
    )

    assert result.closed
    assert result.multiplier_displacement_coefficient_uppers == (
        0.0,
        0.0,
        pytest.approx(0.5),
        0.0,
        0.0,
    )
    assert result.legendre_correction_coefficient_uppers[4] == pytest.approx(
        0.5
    )
    assert result.normalized_c4_correction_upper == pytest.approx(4.0)
    assert result.base_mass_residual_removed
    assert result.stationary_linear_term_cancelled
    assert not result.continuum_source_enclosed


def test_multiplier_schur_rejects_nonzero_base_residual():
    with pytest.raises(ValueError, match="constant coefficient must be zero"):
        evaluate_chapter6_fixed_mass_multiplier_schur_majorant(
            mass_residual_coefficient_uppers=(1e-6, 0.0, 0.0, 0.0, 0.0),
            length_moment_coefficient_absolute_uppers=(
                (4.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0, 0.0),
            ),
            mass_susceptibility_lower=4.0,
            molecular_density=3.0,
        )


def test_base_multiplier_shift_bracket_closes_monotone_mass_residual():
    result = evaluate_chapter6_base_multiplier_shift_bracket(
        base_mass_residual_upper=3.0e-6,
        mass_susceptibility_lower=20.0,
        third_length_moment_upper=900.0,
    )

    assert result.closed
    assert result.multiplier_shift_lower == 0.0
    assert 0.0 < result.multiplier_shift_upper < 2.0e-7
    assert result.endpoint_mass_decrease_lower >= 3.0e-6
    assert result.endpoint_susceptibility_lower > 0.0
    assert result.monotone_mass_bracket_enclosed
    assert not result.continuum_source_enclosed


def test_bivariate_multiplier_schur_preserves_stationary_cancellation():
    monomials = tuple(
        (first, total - first)
        for total in range(5)
        for first in range(total, -1, -1)
    )
    zero = [0.0] * len(monomials)
    residual = zero.copy()
    residual[monomials.index((1, 1))] = 2.0
    l2 = zero.copy()
    l2[0] = 4.0

    result = evaluate_chapter6_bivariate_fixed_mass_multiplier_schur_majorant(
        monomials=monomials,
        mass_residual_coefficient_uppers=residual,
        length_moment_coefficient_absolute_uppers=(
            l2,
            zero,
            zero,
            zero,
        ),
        mass_susceptibility_lower=4.0,
    )

    assert result.closed
    assert result.multiplier_displacement_coefficient_uppers[
        monomials.index((1, 1))
    ] == pytest.approx(0.5)
    assert result.legendre_correction_coefficient_uppers[
        monomials.index((2, 2))
    ] == pytest.approx(0.5)
    assert result.stationary_linear_term_cancelled
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity
