from __future__ import annotations

import math

from chromonic.chapter6_wlc_high_degree_envelope import (
    evaluate_chapter6_high_degree_exterior_envelope,
)


def test_high_degree_exterior_envelope_uses_onsager_square_sum():
    result = evaluate_chapter6_high_degree_exterior_envelope(
        normalized_exterior_frobenius_constant=80.0,
        molecular_density=2.75,
        angular_excluded_scale=0.7,
        minimum_high_degree=16,
        mixed_fourth_target=2701.0,
        normalized_marker_enclosed=True,
        terminal_degree=400,
    )

    direct_squared = (
        2.0
        * result.angular_excluded_scale
        * result.molecular_density
        * result.onsager_weighted_tail.recurrence_tail_upper_bound
    )
    expected = math.nextafter(
        result.normalized_exterior_frobenius_constant
        * math.sqrt(result.high_generator_square_sum_upper),
        math.inf,
    )

    assert result.closed
    assert result.minimum_high_degree == 16
    assert result.high_generator_square_sum_upper >= direct_squared
    assert result.exterior_sector_frobenius_upper == expected
    assert result.exterior_sector_budget_positive
    assert not result.finite_l120_sector_enclosed
    assert not result.full_p2468_ball_enclosed
    assert not result.continuum_source_enclosed


def test_high_degree_exterior_envelope_requires_marker_certificate():
    result = evaluate_chapter6_high_degree_exterior_envelope(
        normalized_exterior_frobenius_constant=80.0,
        molecular_density=2.75,
        angular_excluded_scale=0.7,
        minimum_high_degree=16,
        mixed_fourth_target=2701.0,
        normalized_marker_enclosed=False,
        terminal_degree=400,
    )

    assert not result.closed
    assert not result.exterior_sector_certified
