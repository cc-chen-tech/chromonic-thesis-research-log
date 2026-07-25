from fractions import Fraction
import math

import pytest

from chromonic.chapter5_wlc_quartic_reconstruction import (
    bound_chapter5_wlc_quartic_tensor_frobenius,
    bound_chapter5_wlc_quartic_unit_sphere,
    chapter5_wlc_quartic_direction_design,
    reconstruct_chapter5_wlc_quartic_coefficient_intervals,
    reconstruct_chapter5_wlc_quartic_coefficients,
)


def test_four_mode_quartic_design_is_square_and_exactly_invertible():
    design = chapter5_wlc_quartic_direction_design()

    assert design.dimension == 4
    assert design.degree == 4
    assert len(design.directions) == 35
    assert len(design.exponents) == 35
    assert len(design.design_matrix) == 35
    assert all(len(row) == 35 for row in design.design_matrix)
    assert design.exact_rank == 35
    assert design.exact_inverse_closed


def test_four_mode_quartic_design_reconstructs_synthetic_coefficients_exactly():
    design = chapter5_wlc_quartic_direction_design()
    coefficients = tuple(
        Fraction((-1) ** index * (index + 1), index + 2) for index in range(35)
    )
    values = tuple(
        sum(
            Fraction(entry) * coefficient
            for entry, coefficient in zip(row, coefficients)
        )
        for row in design.design_matrix
    )

    reconstructed = reconstruct_chapter5_wlc_quartic_coefficients(values)

    assert reconstructed == coefficients


def test_four_mode_quartic_reconstruction_fails_closed_on_missing_direction():
    with pytest.raises(ValueError, match="exactly 35"):
        reconstruct_chapter5_wlc_quartic_coefficients([Fraction(0)] * 34)


def test_four_mode_quartic_interval_reconstruction_contains_true_coefficients():
    design = chapter5_wlc_quartic_direction_design()
    coefficients = tuple(
        Fraction((-1) ** index * (index + 1), index + 2) for index in range(35)
    )
    values = tuple(
        sum(
            Fraction(entry) * coefficient
            for entry, coefficient in zip(row, coefficients)
        )
        for row in design.design_matrix
    )
    width = Fraction(1, 1000)

    enclosure = reconstruct_chapter5_wlc_quartic_coefficient_intervals(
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


def test_four_mode_quartic_interval_reconstruction_rejects_reversed_interval():
    intervals = [(Fraction(0), Fraction(0)) for _ in range(35)]
    intervals[7] = (Fraction(1), Fraction(-1))

    with pytest.raises(ValueError, match="lower endpoint"):
        reconstruct_chapter5_wlc_quartic_coefficient_intervals(intervals)


def test_quartic_unit_sphere_bound_uses_sharp_monomial_factor():
    design = chapter5_wlc_quartic_direction_design()
    target = design.exponents.index((2, 2, 0, 0))
    coefficients = [Fraction(0) for _ in range(35)]
    coefficients[target] = Fraction(1)
    values = tuple(
        sum(
            Fraction(entry) * coefficient
            for entry, coefficient in zip(row, coefficients)
        )
        for row in design.design_matrix
    )
    enclosure = reconstruct_chapter5_wlc_quartic_coefficient_intervals(
        tuple((value, value) for value in values)
    )

    bound = bound_chapter5_wlc_quartic_unit_sphere(enclosure)

    assert bound.directed_rounding_closed
    assert bound.monomial_sphere_factor_upper_bounds[target] >= 0.25
    assert bound.monomial_sphere_factor_upper_bounds[target] < 0.2500000001
    assert bound.unit_sphere_absolute_upper_bound >= 0.25
    assert bound.unit_sphere_absolute_upper_bound < 0.2500000001


def test_quartic_tensor_frobenius_restores_symmetric_multiplicity():
    design = chapter5_wlc_quartic_direction_design()
    target = design.exponents.index((2, 2, 0, 0))
    coefficients = [Fraction(0) for _ in range(35)]
    coefficients[target] = Fraction(1)
    values = tuple(
        sum(
            Fraction(entry) * coefficient
            for entry, coefficient in zip(row, coefficients)
        )
        for row in design.design_matrix
    )
    enclosure = reconstruct_chapter5_wlc_quartic_coefficient_intervals(
        tuple((value, value) for value in values)
    )

    bound = bound_chapter5_wlc_quartic_tensor_frobenius(enclosure)

    assert bound.directed_rounding_closed
    assert bound.tensor_entry_multiplicities[target] == 6
    assert bound.tensor_frobenius_upper >= 1.0 / math.sqrt(6.0)
    assert bound.tensor_frobenius_upper < 1.0 / math.sqrt(6.0) + 1e-14
