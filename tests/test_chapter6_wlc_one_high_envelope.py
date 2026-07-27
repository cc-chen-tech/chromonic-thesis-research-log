from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_one_high_envelope import (
    evaluate_chapter6_p12_plus_one_high_sector,
)


FINITE_DEGREES = tuple(range(12, 122, 2))


def test_p12_plus_one_high_sector_uses_orthogonal_degree_sum():
    finite = tuple(1.0 for _ in FINITE_DEGREES)
    tail = 4.0
    result = evaluate_chapter6_p12_plus_one_high_sector(
        finite_degrees=FINITE_DEGREES,
        matched_finite_band_frobenius_uppers=finite,
        insertion_degree_tail_frobenius_upper=tail,
        mixed_fourth_target=100.0,
        every_finite_degree_enclosed=True,
        insertion_degree_tail_enclosed=True,
    )

    exact_finite = math.sqrt(len(FINITE_DEGREES))
    exact_complete = math.sqrt(len(FINITE_DEGREES) + tail * tail)
    assert result.finite_band_frobenius_upper >= exact_finite
    assert result.complete_frobenius_upper >= exact_complete
    assert result.complete_frobenius_upper < exact_complete + 1e-12
    assert result.finite_degree_band_enclosed
    assert result.insertion_degree_tail_enclosed
    assert result.p12_plus_one_high_sector_enclosed
    assert not result.nonzero_high_base_enclosed
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity
    assert not result.full_sphere_enclosed


def test_p12_plus_one_high_sector_requires_exact_finite_band():
    with pytest.raises(ValueError, match="P12 through P120"):
        evaluate_chapter6_p12_plus_one_high_sector(
            finite_degrees=FINITE_DEGREES[:-1],
            matched_finite_band_frobenius_uppers=tuple(
                1.0 for _ in FINITE_DEGREES[:-1]
            ),
            insertion_degree_tail_frobenius_upper=1.0,
            mixed_fourth_target=100.0,
            every_finite_degree_enclosed=True,
            insertion_degree_tail_enclosed=True,
        )


def test_p12_plus_one_high_sector_fails_closed_without_tail_certificate():
    result = evaluate_chapter6_p12_plus_one_high_sector(
        finite_degrees=FINITE_DEGREES,
        matched_finite_band_frobenius_uppers=tuple(
            1.0 for _ in FINITE_DEGREES
        ),
        insertion_degree_tail_frobenius_upper=1.0,
        mixed_fourth_target=100.0,
        every_finite_degree_enclosed=True,
        insertion_degree_tail_enclosed=False,
    )

    assert result.finite_degree_band_enclosed
    assert not result.p12_plus_one_high_sector_enclosed
    assert result.status == "chapter6_p12_plus_one_high_sector_open"


def test_p12_plus_one_high_sector_fails_closed_above_target():
    result = evaluate_chapter6_p12_plus_one_high_sector(
        finite_degrees=FINITE_DEGREES,
        matched_finite_band_frobenius_uppers=tuple(
            20.0 for _ in FINITE_DEGREES
        ),
        insertion_degree_tail_frobenius_upper=20.0,
        mixed_fourth_target=100.0,
        every_finite_degree_enclosed=True,
        insertion_degree_tail_enclosed=True,
    )

    assert result.complete_frobenius_upper > result.mixed_fourth_target
    assert not result.p12_plus_one_high_sector_enclosed

