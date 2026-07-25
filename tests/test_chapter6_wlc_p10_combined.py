from __future__ import annotations

from chromonic.chapter6_wlc_p10_combined import (
    evaluate_chapter6_wlc_p10_combined_budget,
)


def test_combined_p10_source_adjacent_budget_closes_without_ball_promotion():
    result = evaluate_chapter6_wlc_p10_combined_budget(
        finite_projection_frobenius_upper=8.71032855313857,
        projection_exterior_frobenius_upper=516.076697192882,
        mixed_fourth_target=2701.73608171408,
        finite_projection_enclosed=True,
        conditional_stationary_source_angular_tail_enclosed=True,
        structured_source_tail_coupling_enclosed=True,
        source_adjacent_p2468_box_enclosed=True,
    )

    assert result.closed
    assert result.combined_frobenius_upper < result.mixed_fourth_target
    assert result.target_margin_factor > 5.0
    assert result.combined_source_adjacent_budget_certified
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
    )

    assert not result.closed
    assert not result.combined_source_adjacent_budget_certified
