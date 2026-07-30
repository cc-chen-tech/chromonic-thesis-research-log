from __future__ import annotations

import math

from chromonic.chapter6_wlc_p10_combined import (
    evaluate_chapter6_wlc_p10_combined_budget,
)


def test_combined_p10_budget_stays_open_when_projection_boundaries_mismatch():
    result = evaluate_chapter6_wlc_p10_combined_budget(
        finite_projection_frobenius_upper=8.71032855313857,
        projection_exterior_frobenius_upper=516.076697192882,
        mixed_fourth_target=2701.73608171408,
        finite_projection_enclosed=True,
        conditional_stationary_source_angular_tail_enclosed=True,
        structured_source_tail_coupling_enclosed=True,
        source_adjacent_p2468_box_enclosed=True,
        projection_exterior_matches_finite_projection=False,
    )

    assert not result.closed
    assert result.combined_frobenius_upper < result.mixed_fourth_target
    assert result.target_margin_factor > 5.0
    assert not result.combined_source_adjacent_budget_certified
    assert not result.projection_exterior_matches_finite_projection
    assert not result.full_p2468_ball_enclosed
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_combined_p10_budget_stays_open_when_exterior_is_not_enclosed():
    result = evaluate_chapter6_wlc_p10_combined_budget(
        finite_projection_frobenius_upper=8.71032855313857,
        projection_exterior_frobenius_upper=516.076697192882,
        mixed_fourth_target=2701.73608171408,
        finite_projection_enclosed=True,
        conditional_stationary_source_angular_tail_enclosed=False,
        structured_source_tail_coupling_enclosed=True,
        source_adjacent_p2468_box_enclosed=True,
        projection_exterior_matches_finite_projection=True,
    )

    assert not result.closed
    assert not result.combined_source_adjacent_budget_certified


def test_combined_p12_budget_stays_open_at_the_same_projection_mismatch():
    finite = 3.13318174834171
    exterior = 399.534980007842
    result = evaluate_chapter6_wlc_p10_combined_budget(
        high_degree=12,
        finite_projection_frobenius_upper=finite,
        projection_exterior_frobenius_upper=exterior,
        mixed_fourth_target=2701.73608171408,
        finite_projection_enclosed=True,
        conditional_stationary_source_angular_tail_enclosed=True,
        structured_source_tail_coupling_enclosed=True,
        source_adjacent_p2468_box_enclosed=True,
        projection_exterior_matches_finite_projection=False,
    )

    assert not result.closed
    assert result.high_degree == 12
    assert result.combined_frobenius_upper == math.nextafter(
        math.fsum((finite, exterior)),
        math.inf,
    )
    assert result.target_margin_factor > 6.7
    assert result.status == "chapter6_wlc_p12_combined_source_adjacent_budget_open"
    assert not result.full_p2468_ball_enclosed
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_combined_p14_budget_stays_open_at_the_same_projection_mismatch():
    result = evaluate_chapter6_wlc_p10_combined_budget(
        high_degree=14,
        finite_projection_frobenius_upper=2.0,
        projection_exterior_frobenius_upper=300.0,
        mixed_fourth_target=2701.73608171408,
        finite_projection_enclosed=True,
        conditional_stationary_source_angular_tail_enclosed=True,
        structured_source_tail_coupling_enclosed=True,
        source_adjacent_p2468_box_enclosed=True,
        projection_exterior_matches_finite_projection=False,
    )

    assert not result.closed
    assert result.high_degree == 14
    assert not result.combined_source_adjacent_budget_certified
    assert not result.full_p2468_ball_enclosed
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_combined_budget_can_close_only_when_projection_boundaries_match():
    result = evaluate_chapter6_wlc_p10_combined_budget(
        high_degree=10,
        finite_projection_frobenius_upper=8.0,
        projection_exterior_frobenius_upper=16.0,
        mixed_fourth_target=100.0,
        finite_projection_enclosed=True,
        conditional_stationary_source_angular_tail_enclosed=True,
        structured_source_tail_coupling_enclosed=True,
        source_adjacent_p2468_box_enclosed=True,
        projection_exterior_matches_finite_projection=True,
    )

    assert result.closed
    assert result.combined_source_adjacent_budget_certified


def test_combined_budget_accepts_every_direct_even_high_degree():
    result = evaluate_chapter6_wlc_p10_combined_budget(
        high_degree=120,
        finite_projection_frobenius_upper=1.0,
        projection_exterior_frobenius_upper=2.0,
        mixed_fourth_target=100.0,
        finite_projection_enclosed=True,
        conditional_stationary_source_angular_tail_enclosed=True,
        structured_source_tail_coupling_enclosed=True,
        source_adjacent_p2468_box_enclosed=True,
        projection_exterior_matches_finite_projection=True,
    )

    assert result.closed
    assert result.high_degree == 120
    assert result.status == (
        "chapter6_wlc_p120_combined_source_adjacent_budget_closed"
    )
