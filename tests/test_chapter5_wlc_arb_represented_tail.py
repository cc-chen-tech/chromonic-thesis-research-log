import math

import numpy as np
import pytest

from chromonic.chapter5_wlc_arb_represented_tail import (
    _initial_product_integral,
    _next_product_integral_ratio,
    certify_chapter5_wlc_arb_finite_represented_tail,
)
from chromonic.chapter5_wlc_h4_semigroup import _legendre_triple_fraction


def _small_center() -> tuple[np.ndarray, float]:
    return (
        np.array([-0.42, -0.031], dtype=float),
        1.18,
    )


def test_exact_legendre_product_recurrence_matches_closed_form() -> None:
    for first, second in ((0, 0), (2, 8), (12, 6), (20, 20)):
        third = abs(first - second)
        integral = _initial_product_integral(first, second)
        while third <= first + second:
            assert integral == _legendre_triple_fraction(
                first,
                second,
                third,
            )
            if third == first + second:
                break
            integral *= _next_product_integral_ratio(
                first,
                second,
                third,
            )
            third += 2


def test_finite_arb_tail_encloses_its_mass_identity() -> None:
    field, multiplier = _small_center()
    result = certify_chapter5_wlc_arb_finite_represented_tail(
        field_coefficients=field,
        persistence_length=10.0,
        lambda_effective=multiplier,
        molecular_density=2.0,
        retained_maximum_degree=4,
        represented_maximum_degree=20,
        precision_bits=96,
    )

    assert result.finite_molecular_density_lower > 0.0
    assert (
        result.finite_molecular_density_lower
        <= result.finite_molecular_density_direct_nearest
        <= result.finite_molecular_density_upper
    )
    assert result.mass_identity_defect_upper < 1e-10
    assert result.represented_energy_lower >= 0.0
    assert (
        result.represented_energy_lower
        <= result.represented_energy_nearest
        <= result.represented_energy_upper
    )
    assert result.exact_gaunt_enclosed
    assert result.finite_galerkin_residual_enclosed


def test_finite_galerkin_tail_fails_closed_before_infinite_transfer() -> None:
    field, multiplier = _small_center()
    result = certify_chapter5_wlc_arb_finite_represented_tail(
        field_coefficients=field,
        persistence_length=10.0,
        lambda_effective=multiplier,
        molecular_density=2.0,
        retained_maximum_degree=4,
        represented_maximum_degree=20,
        precision_bits=96,
    )

    assert not result.infinite_galerkin_transfer_enclosed
    assert not result.represented_interval_enclosed
    assert not result.multiplier_precision_sufficient
    assert not result.source_rectangle_transferred
    assert not result.joint_interval_newton
    assert not result.continuous_coexistence_root_certified
    assert result.status == "chapter5_wlc_finite_galerkin_tail_enclosed"
    assert result.closed


def test_finite_arb_tail_keeps_zero_containing_high_modes_finite() -> None:
    field, multiplier = _small_center()
    result = certify_chapter5_wlc_arb_finite_represented_tail(
        field_coefficients=field,
        persistence_length=10.0,
        lambda_effective=multiplier,
        molecular_density=2.0,
        retained_maximum_degree=4,
        represented_maximum_degree=68,
        precision_bits=96,
    )

    assert math.isfinite(result.represented_energy_lower)
    assert math.isfinite(result.represented_energy_upper)
    assert result.finite_galerkin_residual_enclosed


@pytest.mark.parametrize(
    ("retained", "represented"),
    [(5, 20), (4, 19), (20, 20), (22, 20)],
)
def test_finite_arb_tail_rejects_invalid_degree_pair(
    retained: int,
    represented: int,
) -> None:
    field, multiplier = _small_center()
    with pytest.raises(ValueError):
        certify_chapter5_wlc_arb_finite_represented_tail(
            field_coefficients=field,
            persistence_length=10.0,
            lambda_effective=multiplier,
            molecular_density=2.0,
            retained_maximum_degree=retained,
            represented_maximum_degree=represented,
            precision_bits=96,
        )


def test_finite_arb_tail_rejects_nonfinite_center() -> None:
    field, multiplier = _small_center()
    field[0] = math.nan
    with pytest.raises(ValueError):
        certify_chapter5_wlc_arb_finite_represented_tail(
            field_coefficients=field,
            persistence_length=10.0,
            lambda_effective=multiplier,
            molecular_density=2.0,
            retained_maximum_degree=4,
            represented_maximum_degree=20,
            precision_bits=96,
        )
