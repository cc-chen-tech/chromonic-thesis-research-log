from fractions import Fraction
from dataclasses import replace
import math

import pytest

from chromonic.chapter5_wlc_distinct_high_reconstruction import (
    Chapter5WLCDistinctTwoHighCoefficientIntervals,
    bound_chapter5_wlc_distinct_two_high_frobenius,
    chapter5_wlc_distinct_two_high_direction_design,
    reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals,
)
from chromonic.chapter5_wlc_multihigh_reconstruction import (
    Chapter5WLCMultiHighCoefficientIntervals,
    chapter5_wlc_multihigh_direction_design,
)
from chromonic.chapter5_wlc_one_high_reconstruction import (
    Chapter5WLCOneHighCubicCoefficientIntervals,
    chapter5_wlc_one_high_cubic_direction_design,
)
from chromonic.chapter5_wlc_quartic_reconstruction import (
    Chapter5WLCQuarticCoefficientIntervals,
    chapter5_wlc_quartic_direction_design,
)


def _point(value):
    scalar = Fraction(value)
    return scalar, scalar


def _evaluate(coefficients, direction):
    return sum(
        value
        * math.prod(
            Fraction(coordinate) ** power
            for coordinate, power in zip(direction, exponent)
        )
        for exponent, value in coefficients.items()
    )


def _synthetic_known_enclosures():
    low_design = chapter5_wlc_quartic_direction_design()
    one_design = chapter5_wlc_one_high_cubic_direction_design()
    multi_design = chapter5_wlc_multihigh_direction_design()
    low_values = {
        exponent: Fraction(index + 1, 17)
        for index, exponent in enumerate(low_design.exponents)
    }
    first_one_values = {
        exponent: Fraction((-1) ** index * (index + 2), 19)
        for index, exponent in enumerate(one_design.exponents)
    }
    second_one_values = {
        exponent: Fraction((-1) ** (index + 1) * (index + 3), 23)
        for index, exponent in enumerate(one_design.exponents)
    }
    first_multi_values = {
        exponent: Fraction((-1) ** index * (index + 4), 29)
        for index, exponent in enumerate(
            exponent
            for high_power in (2, 3, 4)
            for exponent in (
                tuple(low) + (high_power,)
                for low in _compositions(4 - high_power, 4)
            )
        )
    }
    second_multi_values = {
        exponent: Fraction((-1) ** (index + 1) * (index + 5), 31)
        for index, exponent in enumerate(first_multi_values)
    }
    low = Chapter5WLCQuarticCoefficientIntervals(
        direction_intervals=tuple(_point(0) for _ in low_design.directions),
        coefficient_intervals=tuple(
            _point(low_values[exponent]) for exponent in low_design.exponents
        ),
        direction_intervals_closed=True,
        coefficient_intervals_closed=True,
    )

    def one(values):
        return Chapter5WLCOneHighCubicCoefficientIntervals(
            direction_intervals=tuple(_point(0) for _ in one_design.directions),
            coefficient_intervals=tuple(
                _point(values[exponent]) for exponent in one_design.exponents
            ),
            direction_intervals_closed=True,
            coefficient_intervals_closed=True,
        )

    def multi(values):
        return Chapter5WLCMultiHighCoefficientIntervals(
            direction_intervals=tuple(_point(0) for _ in multi_design.directions),
            coefficient_intervals=tuple(
                (exponent, _point(value)) for exponent, value in values.items()
            ),
            direction_intervals_closed=True,
            coefficient_intervals_closed=True,
            exact_low_tensor_consumed=True,
            exact_one_high_tensor_consumed=True,
        )

    return (
        low,
        one(first_one_values),
        multi(first_multi_values),
        one(second_one_values),
        multi(second_multi_values),
        low_values,
        first_one_values,
        first_multi_values,
        second_one_values,
        second_multi_values,
    )


def _compositions(total, width):
    if width == 1:
        return ((total,),)
    return tuple(
        (first, *tail)
        for first in range(total + 1)
        for tail in _compositions(total - first, width - 1)
    )


def test_twenty_one_direction_design_reconstructs_every_cross_high_component():
    (
        low,
        first_one,
        first_multi,
        second_one,
        second_multi,
        low_values,
        first_one_values,
        first_multi_values,
        second_one_values,
        second_multi_values,
    ) = _synthetic_known_enclosures()
    design = chapter5_wlc_distinct_two_high_direction_design()
    cross_values = {
        exponent: Fraction((-1) ** index * (index + 7), 37)
        for index, exponent in enumerate(design.exponents)
    }
    full = {
        **{(*exponent, 0, 0): value for exponent, value in low_values.items()},
        **{
            (*exponent, 1, 0): 4 * value
            for exponent, value in first_one_values.items()
        },
        **{
            (*exponent[:-1], exponent[-1], 0): value
            for exponent, value in first_multi_values.items()
        },
        **{
            (*exponent, 0, 1): 4 * value
            for exponent, value in second_one_values.items()
        },
        **{
            (*exponent[:-1], 0, exponent[-1]): value
            for exponent, value in second_multi_values.items()
        },
        **cross_values,
    }
    directions = tuple(_point(_evaluate(full, row)) for row in design.directions)

    result = reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
        low,
        first_one,
        first_multi,
        second_one,
        second_multi,
        directions,
    )

    assert design.dimension == 6
    assert design.recovered_component_count == 21
    assert design.exact_inverse_closed
    assert result.coefficient_intervals_closed
    assert dict(result.coefficient_intervals) == {
        exponent: _point(value) for exponent, value in cross_values.items()
    }


def test_distinct_high_frobenius_restores_symmetric_multiplicity():
    known = _synthetic_known_enclosures()
    design = chapter5_wlc_distinct_two_high_direction_design()
    cross_values = {
        exponent: Fraction(index + 1, 41)
        for index, exponent in enumerate(design.exponents)
    }
    full = {
        **{(*exponent, 0, 0): value for exponent, value in known[5].items()},
        **{(*exponent, 1, 0): 4 * value for exponent, value in known[6].items()},
        **{
            (*exponent[:-1], exponent[-1], 0): value
            for exponent, value in known[7].items()
        },
        **{(*exponent, 0, 1): 4 * value for exponent, value in known[8].items()},
        **{
            (*exponent[:-1], 0, exponent[-1]): value
            for exponent, value in known[9].items()
        },
        **cross_values,
    }
    result = reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
        *known[:5],
        tuple(_point(_evaluate(full, row)) for row in design.directions),
    )

    bound = bound_chapter5_wlc_distinct_two_high_frobenius(result)
    expected_squared = sum(
        value * value
        / (
            math.factorial(4)
            // math.prod(math.factorial(power) for power in exponent)
        )
        for exponent, value in cross_values.items()
    )

    assert bound.tensor_frobenius_upper == pytest.approx(
        math.sqrt(float(expected_squared))
    )
    assert bound.directed_rounding_closed


def test_distinct_high_reconstruction_fails_closed_for_missing_direction():
    known = _synthetic_known_enclosures()
    with pytest.raises(ValueError, match="exactly 21"):
        reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
            *known[:5],
            tuple(_point(0) for _ in range(20)),
        )


def test_distinct_high_reconstruction_rejects_open_input_provenance():
    known = _synthetic_known_enclosures()
    directions = tuple(_point(0) for _ in range(21))

    with pytest.raises(ValueError, match="known coefficient enclosure"):
        reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
            replace(known[0], direction_intervals_closed=False),
            *known[1:5],
            directions,
        )
    with pytest.raises(ValueError, match="known coefficient enclosure"):
        reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
            known[0],
            known[1],
            replace(known[2], exact_one_high_tensor_consumed=False),
            known[3],
            known[4],
            directions,
        )


def test_distinct_high_reconstruction_rejects_noncanonical_multihigh_keys():
    known = _synthetic_known_enclosures()
    broken_entries = list(known[2].coefficient_intervals)
    broken_entries[0] = ((4, 0, 0, 0, 4), broken_entries[0][1])

    with pytest.raises(ValueError, match="canonical exponent"):
        reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
            known[0],
            known[1],
            replace(known[2], coefficient_intervals=tuple(broken_entries)),
            known[3],
            known[4],
            tuple(_point(0) for _ in range(21)),
        )


def test_distinct_high_frobenius_rejects_missing_or_open_provenance():
    empty = Chapter5WLCDistinctTwoHighCoefficientIntervals(
        direction_intervals=(),
        coefficient_intervals=(),
        direction_intervals_closed=True,
        coefficient_intervals_closed=True,
        exact_first_single_high_tensor_consumed=False,
        exact_second_single_high_tensor_consumed=False,
    )

    with pytest.raises(ValueError, match="complete exact provenance"):
        bound_chapter5_wlc_distinct_two_high_frobenius(empty)
