from __future__ import annotations

from dataclasses import dataclass
import math

from chromonic.chapter6_wlc_arb_p2468_ball import (
    _box_intersects_closed_ball,
    chapter6_p2468_quadratic_tensor_eigenvalue,
    evaluate_chapter6_arb_p2468_ball_tube,
)


@dataclass(frozen=True)
class _FakeCell:
    coordinate_bounds: tuple[tuple[float, float], ...]
    total_frobenius_upper: float = 12.0
    pure_p246_frobenius_upper: float = 8.0
    mixed_p8_frobenius_upper: float = 5.0
    aggregate_length_tail_enclosed: bool = True
    infinite_length_sum_certified: bool = False
    length_cutoff_removed: bool = False
    closed: bool = True


def _closed_cell(bounds):
    return _FakeCell(tuple(bounds))


def test_four_dimensional_box_ball_intersection_is_exact_at_tangency():
    assert _box_intersects_closed_ball(
        ((1.0, 1.1), (0.0, 0.1), (0.0, 0.1), (0.0, 0.1)),
        1.0,
    )
    assert not _box_intersects_closed_ball(
        ((1.01, 1.1), (0.1, 0.2), (0.1, 0.2), (0.1, 0.2)),
        1.0,
    )


def test_injected_cover_closes_full_four_dimensional_ball():
    result = evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=_closed_cell,
        physical_energy_radius=1.0,
        mixed_fourth_tensor_target=10.0,
        quadratic_tensor_ceiling=20.0,
        initial_counts=(2, 2, 2, 2),
        maximum_depth=0,
        effect_scales=(1.0, 1.0, 1.0, 1.0),
    )

    assert result.initial_retained_box_count == 16
    assert result.retained_leaf_count == 16
    assert len(result.cells) == 16
    assert not result.failed_leaves
    assert result.cover_ledger_closed
    assert result.every_retained_leaf_enclosed
    assert result.aggregate_length_tail_enclosed
    assert result.mixed_p8_ball_budget_positive
    assert result.p2468_ball_tensor_tube_enclosed
    assert result.closed
    assert not result.finite_low_tensor_certified
    assert not result.continuum_source_enclosed


def test_failed_parent_is_split_on_largest_weighted_axis():
    def evaluator(bounds):
        width = bounds[0][1] - bounds[0][0]
        if width > 1.0:
            raise RuntimeError("split me")
        return _closed_cell(bounds)

    result = evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=evaluator,
        physical_energy_radius=1.0,
        mixed_fourth_tensor_target=10.0,
        quadratic_tensor_ceiling=20.0,
        initial_counts=(1, 1, 1, 1),
        maximum_depth=1,
        effect_scales=(2.0, 1.0, 1.0, 1.0),
    )

    assert result.initial_retained_box_count == 1
    assert result.retained_leaf_count == 2
    assert result.cell_depths == (1, 1)
    assert result.cell_ids == ("0.0.0.0/0", "0.0.0.0/1")
    assert result.closed


def test_failed_leaf_and_mixed_budget_cannot_be_promoted():
    def evaluator(bounds):
        return _FakeCell(
            tuple(bounds),
            mixed_p8_frobenius_upper=math.inf,
            closed=False,
        )

    result = evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=evaluator,
        physical_energy_radius=1.0,
        mixed_fourth_tensor_target=10.0,
        quadratic_tensor_ceiling=20.0,
        initial_counts=(1, 1, 1, 1),
        maximum_depth=0,
        effect_scales=(1.0, 1.0, 1.0, 1.0),
    )

    assert len(result.failed_leaves) == 1
    assert not result.every_retained_leaf_enclosed
    assert not result.mixed_p8_ball_budget_positive
    assert not result.p2468_ball_tensor_tube_enclosed
    assert not result.closed


def test_correlated_budget_rejects_small_mixed_block_with_large_pure_block():
    def evaluator(bounds):
        return _FakeCell(
            tuple(bounds),
            pure_p246_frobenius_upper=18.0,
            mixed_p8_frobenius_upper=9.0,
        )

    result = evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=evaluator,
        physical_energy_radius=1.0,
        mixed_fourth_tensor_target=10.0,
        quadratic_tensor_ceiling=20.0,
        initial_counts=(1, 1, 1, 1),
        maximum_depth=0,
        effect_scales=(1.0, 1.0, 1.0, 1.0),
    )

    assert 9.0 < 10.0
    assert chapter6_p2468_quadratic_tensor_eigenvalue(18.0, 9.0) > 20.0
    assert result.failed_leaves[0].failure_reason == "correlated_tensor_budget"
    assert not result.correlated_tensor_budget_positive
    assert not result.p2468_ball_tensor_tube_enclosed


def test_total_frobenius_budget_does_not_apply_correlated_sector_majorant():
    def evaluator(bounds):
        return _FakeCell(
            tuple(bounds),
            total_frobenius_upper=12.0,
            pure_p246_frobenius_upper=18.0,
            mixed_p8_frobenius_upper=9.0,
        )

    result = evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=evaluator,
        physical_energy_radius=1.0,
        mixed_fourth_tensor_target=10.0,
        quadratic_tensor_ceiling=13.0,
        initial_counts=(1, 1, 1, 1),
        maximum_depth=0,
        effect_scales=(1.0, 1.0, 1.0, 1.0),
        budget_metric="total_frobenius",
    )

    assert result.maximum_total_frobenius_upper == 12.0
    assert result.maximum_quadratic_tensor_eigenvalue > 13.0
    assert result.total_tensor_budget_positive
    assert not result.correlated_tensor_budget_positive
    assert result.p2468_ball_tensor_tube_enclosed
    assert result.closed
