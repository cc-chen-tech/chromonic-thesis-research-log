from fractions import Fraction
import math

import pytest

from chromonic.chapter5_wlc_one_high_reconstruction import (
    bound_chapter5_wlc_one_high_cubic_sector_frobenius,
    bound_chapter5_wlc_one_high_cubic_unit_sphere,
    chapter5_wlc_one_high_cubic_direction_design,
    reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals,
    reconstruct_chapter5_wlc_one_high_cubic_coefficients,
)


def test_four_mode_one_high_cubic_design_is_exactly_invertible():
    design = chapter5_wlc_one_high_cubic_direction_design()

    assert design.dimension == 4
    assert design.degree == 3
    assert len(design.directions) == 20
    assert len(design.exponents) == 20
    assert design.exact_rank == 20
    assert design.exact_inverse_closed


def test_one_high_cubic_design_reconstructs_synthetic_tensor_exactly():
    design = chapter5_wlc_one_high_cubic_direction_design()
    coefficients = tuple(
        Fraction((-1) ** index * (index + 2), index + 3) for index in range(20)
    )
    values = tuple(
        sum(
            Fraction(entry) * coefficient
            for entry, coefficient in zip(row, coefficients)
        )
        for row in design.design_matrix
    )

    assert reconstruct_chapter5_wlc_one_high_cubic_coefficients(values) == coefficients


def test_one_high_cubic_interval_reconstruction_contains_true_tensor():
    design = chapter5_wlc_one_high_cubic_direction_design()
    coefficients = tuple(Fraction(index - 7, index + 2) for index in range(20))
    values = tuple(
        sum(
            Fraction(entry) * coefficient
            for entry, coefficient in zip(row, coefficients)
        )
        for row in design.design_matrix
    )
    width = Fraction(1, 10_000)

    enclosure = reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals(
        tuple((value - width, value + width) for value in values)
    )

    assert enclosure.direction_intervals_closed
    assert enclosure.coefficient_intervals_closed
    assert all(
        lower <= coefficient <= upper
        for coefficient, (lower, upper) in zip(
            coefficients,
            enclosure.coefficient_intervals,
        )
    )


def test_one_high_cubic_reconstruction_fails_closed_on_missing_direction():
    with pytest.raises(ValueError, match="exactly 20"):
        reconstruct_chapter5_wlc_one_high_cubic_coefficients([Fraction(0)] * 19)


def test_one_high_cubic_unit_sphere_bound_uses_sharp_monomial_factor():
    design = chapter5_wlc_one_high_cubic_direction_design()
    target = design.exponents.index((2, 1, 0, 0))
    coefficients = [Fraction(0) for _ in range(20)]
    coefficients[target] = Fraction(1)
    values = tuple(
        sum(
            Fraction(entry) * coefficient
            for entry, coefficient in zip(row, coefficients)
        )
        for row in design.design_matrix
    )
    enclosure = reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals(
        tuple((value, value) for value in values)
    )

    bound = bound_chapter5_wlc_one_high_cubic_unit_sphere(enclosure)
    exact_factor = 2.0 / (3.0 * math.sqrt(3.0))

    assert bound.directed_rounding_closed
    assert bound.monomial_sphere_factor_upper_bounds[target] >= exact_factor
    assert bound.monomial_sphere_factor_upper_bounds[target] < exact_factor + 1e-14
    assert bound.unit_sphere_absolute_upper_bound >= exact_factor
    assert bound.unit_sphere_absolute_upper_bound < exact_factor + 1e-14


def test_one_high_cubic_sector_frobenius_restores_tensor_multiplicities():
    design = chapter5_wlc_one_high_cubic_direction_design()
    target = design.exponents.index((2, 1, 0, 0))
    coefficients = [Fraction(0) for _ in range(20)]
    coefficients[target] = Fraction(1)
    values = tuple(
        sum(
            Fraction(entry) * coefficient
            for entry, coefficient in zip(row, coefficients)
        )
        for row in design.design_matrix
    )
    enclosure = reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals(
        tuple((value, value) for value in values)
    )

    bound = bound_chapter5_wlc_one_high_cubic_sector_frobenius(enclosure)

    assert bound.directed_rounding_closed
    assert bound.low_cubic_frobenius_upper >= 1.0 / math.sqrt(3.0)
    assert bound.low_cubic_frobenius_upper < 1.0 / math.sqrt(3.0) + 1e-14
    assert bound.symmetric_high_slot_count == 4
    assert bound.symmetric_high_slot_factor == 2.0
    assert bound.one_high_sector_frobenius_upper >= 2.0 / math.sqrt(3.0)
    assert bound.one_high_sector_frobenius_upper < 2.0 / math.sqrt(3.0) + 1e-14
