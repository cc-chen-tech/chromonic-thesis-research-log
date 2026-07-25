from __future__ import annotations

import math

from chromonic.chapter6_wlc_complete_high_degree_sector import (
    evaluate_chapter6_complete_high_degree_sector,
)


def test_complete_high_degree_sector_uses_minkowski_sum():
    result = evaluate_chapter6_complete_high_degree_sector(
        minimum_high_degree=16,
        finite_l120_frobenius_upper=3.0,
        exterior_frobenius_upper=4.0,
        mixed_fourth_target=100.0,
        finite_l120_sector_enclosed=True,
        finite_l120_tail_vanishes=True,
        exterior_sector_enclosed=True,
    )

    assert result.closed
    assert result.complete_frobenius_upper == math.nextafter(7.0, math.inf)
    assert result.complete_sector_certified
    assert not result.full_p2468_ball_enclosed
    assert not result.continuum_source_enclosed


def test_complete_high_degree_sector_requires_finite_tail_selection_rule():
    result = evaluate_chapter6_complete_high_degree_sector(
        minimum_high_degree=16,
        finite_l120_frobenius_upper=3.0,
        exterior_frobenius_upper=4.0,
        mixed_fourth_target=100.0,
        finite_l120_sector_enclosed=True,
        finite_l120_tail_vanishes=False,
        exterior_sector_enclosed=True,
    )

    assert not result.closed
    assert not result.complete_sector_certified
