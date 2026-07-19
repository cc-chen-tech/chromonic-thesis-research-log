from fractions import Fraction

import pytest

from chromonic.chapter5_wlc_quartic_reconstruction import (
    chapter5_wlc_quartic_direction_design,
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
        Fraction((-1) ** index * (index + 1), index + 2)
        for index in range(35)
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
