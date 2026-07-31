from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_finite_band_cross_taylor import (
    CHAPTER6_FINITE_BAND_TAYLOR_GROUPS,
    evaluate_chapter6_wlc_finite_band_cross_taylor,
)


def _closed():
    return evaluate_chapter6_wlc_finite_band_cross_taylor(
        support_groups=CHAPTER6_FINITE_BAND_TAYLOR_GROUPS,
        center_cross_upper=0.0179,
        third_tensor_upper=0.14,
        fourth_tensor_upper=2098.77,
        low_box_euclidean_radius=0.0005625,
        center_cross_certified=True,
        third_tensor_certified=True,
        fourth_tensor_certified=True,
        authoritative_source_evaluated=True,
    )


def test_taylor_cross_bound_closes_with_exact_group_cover():
    row = _closed()
    expected = 0.0179 + 0.14 * 0.0005625 + (
        0.5 * 2098.77 * 0.0005625**2
    )

    assert row.closed
    assert row.exact_finite_band_group_cover
    assert row.taylor_cross_upper >= expected
    assert math.isclose(row.taylor_cross_upper, expected, rel_tol=1e-14)
    assert not row.nonzero_high_correction_base
    assert not row.continuum_source
    assert not row.continuum_coercivity
    assert not row.full_sphere


def test_taylor_cross_bound_stays_open_without_authoritative_c4():
    row = evaluate_chapter6_wlc_finite_band_cross_taylor(
        support_groups=CHAPTER6_FINITE_BAND_TAYLOR_GROUPS,
        center_cross_upper=0.0179,
        third_tensor_upper=0.14,
        fourth_tensor_upper=2098.77,
        low_box_euclidean_radius=0.0005625,
        center_cross_certified=True,
        third_tensor_certified=True,
        fourth_tensor_certified=False,
        authoritative_source_evaluated=True,
    )

    assert not row.closed
    assert not row.finite_band_cross_taylor_certified


@pytest.mark.parametrize(
    "groups",
    (
        CHAPTER6_FINITE_BAND_TAYLOR_GROUPS[:-1],
        (
            CHAPTER6_FINITE_BAND_TAYLOR_GROUPS[0],
            CHAPTER6_FINITE_BAND_TAYLOR_GROUPS[0],
            *CHAPTER6_FINITE_BAND_TAYLOR_GROUPS[1:],
        ),
    ),
)
def test_taylor_cross_bound_rejects_missing_or_duplicate_degrees(groups):
    with pytest.raises(ValueError, match="P10 through P240 exactly"):
        evaluate_chapter6_wlc_finite_band_cross_taylor(
            support_groups=groups,
            center_cross_upper=0.0179,
            third_tensor_upper=0.14,
            fourth_tensor_upper=2098.77,
            low_box_euclidean_radius=0.0005625,
            center_cross_certified=True,
            third_tensor_certified=True,
            fourth_tensor_certified=True,
            authoritative_source_evaluated=True,
        )
