from fractions import Fraction
import math

import pytest

from chromonic.chapter5_wlc_multihigh_reconstruction import (
    bound_chapter5_wlc_multihigh_sector_frobenius,
    chapter5_wlc_multihigh_direction_design,
    reconstruct_chapter5_wlc_multihigh_coefficient_intervals,
)
from chromonic.chapter5_wlc_one_high_reconstruction import (
    Chapter5WLCOneHighCubicCoefficientIntervals,
    chapter5_wlc_one_high_cubic_direction_design,
)
from chromonic.chapter5_wlc_quartic_reconstruction import (
    Chapter5WLCQuarticCoefficientIntervals,
    chapter5_wlc_quartic_direction_design,
)


def _point_interval(value):
    scalar = Fraction(value)
    return scalar, scalar


def _evaluate_polynomial(coefficients, coordinates):
    return sum(
        coefficient
        * math.prod(
            Fraction(coordinate) ** power
            for coordinate, power in zip(coordinates, exponent)
        )
        for exponent, coefficient in coefficients.items()
    )


def _synthetic_enclosures():
    low_design = chapter5_wlc_quartic_direction_design()
    one_high_design = chapter5_wlc_one_high_cubic_direction_design()
    low_coefficients = {
        exponent: Fraction(index + 1, 17)
        for index, exponent in enumerate(low_design.exponents)
    }
    one_high_coefficients = {
        exponent: Fraction((-1) ** index * (index + 2), 19)
        for index, exponent in enumerate(one_high_design.exponents)
    }
    low = Chapter5WLCQuarticCoefficientIntervals(
        direction_intervals=tuple(_point_interval(0) for _ in low_design.directions),
        coefficient_intervals=tuple(
            _point_interval(low_coefficients[exponent])
            for exponent in low_design.exponents
        ),
        direction_intervals_closed=True,
        coefficient_intervals_closed=True,
    )
    one_high = Chapter5WLCOneHighCubicCoefficientIntervals(
        direction_intervals=tuple(
            _point_interval(0) for _ in one_high_design.directions
        ),
        coefficient_intervals=tuple(
            _point_interval(one_high_coefficients[exponent])
            for exponent in one_high_design.exponents
        ),
        direction_intervals_closed=True,
        coefficient_intervals_closed=True,
    )
    multihigh_coefficients = {}
    index = 0
    for high_power in (2, 3, 4):
        low_power = 4 - high_power
        for first in range(low_power + 1):
            for second in range(low_power - first + 1):
                for third in range(low_power - first - second + 1):
                    fourth = low_power - first - second - third
                    exponent = (first, second, third, fourth, high_power)
                    multihigh_coefficients[exponent] = Fraction(
                        (-1) ** index * (index + 3),
                        23,
                    )
                    index += 1
    return (
        low,
        one_high,
        low_coefficients,
        one_high_coefficients,
        (multihigh_coefficients),
    )


def test_fifteen_direction_design_reconstructs_all_multihigh_components():
    (
        low,
        one_high,
        low_coefficients,
        one_high_coefficients,
        expected,
    ) = _synthetic_enclosures()
    design = chapter5_wlc_multihigh_direction_design()
    full_coefficients = {
        **{(*exponent, 0): value for exponent, value in low_coefficients.items()},
        **{
            (*exponent, 1): 4 * value
            for exponent, value in one_high_coefficients.items()
        },
        **expected,
    }
    direction_intervals = tuple(
        _point_interval(_evaluate_polynomial(full_coefficients, direction))
        for direction in design.directions
    )

    enclosure = reconstruct_chapter5_wlc_multihigh_coefficient_intervals(
        low,
        one_high,
        direction_intervals,
    )

    assert design.exact_reduction_closed
    assert len(design.directions) == 15
    assert enclosure.coefficient_intervals_closed
    assert dict(enclosure.coefficient_intervals) == {
        exponent: _point_interval(value) for exponent, value in expected.items()
    }


def test_multihigh_frobenius_restores_full_symmetric_multiplicity():
    low, one_high, low_coefficients, one_high_coefficients, expected = (
        _synthetic_enclosures()
    )
    design = chapter5_wlc_multihigh_direction_design()
    full_coefficients = {
        **{(*exponent, 0): value for exponent, value in low_coefficients.items()},
        **{
            (*exponent, 1): 4 * value
            for exponent, value in one_high_coefficients.items()
        },
        **expected,
    }
    enclosure = reconstruct_chapter5_wlc_multihigh_coefficient_intervals(
        low,
        one_high,
        tuple(
            _point_interval(_evaluate_polynomial(full_coefficients, direction))
            for direction in design.directions
        ),
    )

    bound = bound_chapter5_wlc_multihigh_sector_frobenius(enclosure)

    for high_power in (2, 3, 4):
        squared = sum(
            value
            * value
            / (
                math.factorial(4)
                // math.prod(math.factorial(power) for power in exponent)
            )
            for exponent, value in expected.items()
            if exponent[-1] == high_power
        )
        assert bound.sector_frobenius_upper[high_power] == pytest.approx(
            math.sqrt(float(squared))
        )
    assert bound.directed_rounding_closed


def test_multihigh_reconstruction_fails_closed_for_missing_direction():
    low, one_high, *_ = _synthetic_enclosures()

    with pytest.raises(ValueError, match="exactly 15"):
        reconstruct_chapter5_wlc_multihigh_coefficient_intervals(
            low,
            one_high,
            tuple(_point_interval(0) for _ in range(14)),
        )
