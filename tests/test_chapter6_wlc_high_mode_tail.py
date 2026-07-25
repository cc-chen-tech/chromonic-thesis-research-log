from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_high_mode_tail import (
    evaluate_chapter6_finite_high_projection_sector,
)


def test_finite_high_projection_sector_uses_orthogonal_degree_sum():
    result = evaluate_chapter6_finite_high_projection_sector(
        high_degrees=(16, 18, 20),
        embedded_fourth_frobenius_uppers=(3.0, 4.0, 12.0),
        every_mode_enclosed=True,
        mixed_fourth_target=100.0,
    )

    assert result.closed
    assert result.high_degree_minimum == 16
    assert result.high_degree_maximum == 20
    assert result.high_degree_count == 3
    assert result.finite_projection_sector_frobenius_upper == math.nextafter(
        13.0,
        math.inf,
    )
    assert result.finite_projection_sector_budget_positive
    assert not result.projection_exterior_enclosed
    assert not result.full_p2468_ball_enclosed
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_finite_high_projection_sector_fails_closed_on_missing_mode():
    result = evaluate_chapter6_finite_high_projection_sector(
        high_degrees=(16, 18),
        embedded_fourth_frobenius_uppers=(3.0, 4.0),
        every_mode_enclosed=False,
        mixed_fourth_target=100.0,
    )

    assert not result.closed
    assert not result.finite_projection_sector_certified


def test_finite_high_projection_sector_can_include_p10_p12_p14():
    result = evaluate_chapter6_finite_high_projection_sector(
        high_degrees=(10, 12, 14, 16),
        embedded_fourth_frobenius_uppers=(
            8.71032855313857,
            3.13318174834171,
            1.23390303268436,
            0.715723328980909,
        ),
        every_mode_enclosed=True,
        mixed_fourth_target=2701.73608171408,
    )

    assert result.closed
    assert result.high_degree_minimum == 10
    assert result.finite_projection_sector_frobenius_upper == (
        9.365971810200898
    )
    assert result.target_margin_factor > 288.0


def test_finite_high_projection_sector_reaches_gaunt_selection_limit_p240():
    result = evaluate_chapter6_finite_high_projection_sector(
        high_degrees=(16, 120, 240),
        embedded_fourth_frobenius_uppers=(1.0, 0.1, 0.01),
        every_mode_enclosed=True,
        mixed_fourth_target=100.0,
    )

    assert result.closed
    assert result.high_degree_maximum == 240


def test_finite_high_projection_sector_rejects_above_gaunt_selection_limit():
    with pytest.raises(ValueError, match="between 10 and 240"):
        evaluate_chapter6_finite_high_projection_sector(
            high_degrees=(16, 242),
            embedded_fourth_frobenius_uppers=(1.0, 0.01),
            every_mode_enclosed=True,
            mixed_fourth_target=100.0,
        )
