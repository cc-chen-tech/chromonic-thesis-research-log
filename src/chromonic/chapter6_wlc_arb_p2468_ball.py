"""Adaptive cover ledger for the physical Chapter 6 P2468 ball."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
from typing import Any

from chromonic.chapter6_wlc_arb_p2468_box import Chapter6ArbP2468BoxCell


@dataclass(frozen=True)
class Chapter6ArbP2468FailedLeaf:
    """One retained four-dimensional cover leaf that did not close."""

    leaf_id: str
    depth: int
    coordinate_bounds: tuple[tuple[float, float], ...]
    failure_reason: str


@dataclass(frozen=True)
class Chapter6ArbP2468BallTube:
    """Adaptive interval cover of one closed physical P2468 energy ball."""

    physical_energy_radius: float
    mixed_fourth_tensor_target: float
    quadratic_tensor_ceiling: float
    budget_metric: str
    initial_counts: tuple[int, int, int, int]
    maximum_depth: int
    effect_scales: tuple[float, float, float, float]
    initial_retained_box_count: int
    retained_leaf_count: int
    cell_ids: tuple[str, ...]
    cell_depths: tuple[int, ...]
    cells: tuple[Chapter6ArbP2468BoxCell, ...]
    failed_leaves: tuple[Chapter6ArbP2468FailedLeaf, ...]
    maximum_total_frobenius_upper: float
    maximum_pure_p246_frobenius_upper: float
    maximum_mixed_p8_frobenius_upper: float
    maximum_quadratic_tensor_eigenvalue: float
    maximum_selected_budget_value: float
    mixed_target_margin_factor: float
    quadratic_tensor_margin_factor: float
    cover_ledger_closed: bool
    every_retained_leaf_enclosed: bool
    aggregate_length_tail_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    mixed_p8_ball_budget_positive: bool
    correlated_tensor_budget_positive: bool
    total_tensor_budget_positive: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.cover_ledger_closed
            and self.every_retained_leaf_enclosed
            and self.aggregate_length_tail_enclosed
            and (
                self.infinite_length_sum_certified
                == self.length_cutoff_removed
            )
            and (
                (
                    self.budget_metric == "correlated_sector"
                    and self.mixed_p8_ball_budget_positive
                    and self.correlated_tensor_budget_positive
                    and not self.total_tensor_budget_positive
                )
                or (
                    self.budget_metric == "total_frobenius"
                    and not self.mixed_p8_ball_budget_positive
                    and not self.correlated_tensor_budget_positive
                    and self.total_tensor_budget_positive
                )
            )
            and self.p2468_ball_tensor_tube_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p2468_ball_tube_enclosed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _validated_bounds(
    coordinate_bounds: object,
) -> tuple[tuple[float, float], ...]:
    try:
        raw_bounds = tuple(coordinate_bounds)
    except TypeError as error:
        raise TypeError("coordinate_bounds must be a sequence") from error
    if len(raw_bounds) != 4:
        raise ValueError("coordinate_bounds must contain four boxes")
    bounds = []
    for raw_bound in raw_bounds:
        try:
            lower_value, upper_value = tuple(raw_bound)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "coordinate_bounds must contain four boxes"
            ) from error
        lower = float(lower_value)
        upper = float(upper_value)
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError("every coordinate box must have positive width")
        bounds.append((lower, upper))
    return tuple(bounds)


def _box_intersects_closed_ball(
    coordinate_bounds: object,
    radius: float,
) -> bool:
    """Decide four-box intersection with a closed ball exactly at input floats."""

    bounds = _validated_bounds(coordinate_bounds)
    ball_radius = _positive_real(radius, "radius")
    squared_distance = Fraction(0)
    for lower, upper in bounds:
        if lower <= 0.0 <= upper:
            minimum_absolute = 0.0
        else:
            minimum_absolute = min(abs(lower), abs(upper))
        exact = Fraction.from_float(minimum_absolute)
        squared_distance += exact * exact
    exact_radius = Fraction.from_float(ball_radius)
    return bool(squared_distance <= exact_radius * exact_radius)


def _partition_axis(radius: float, count: int) -> tuple[float, ...]:
    return tuple(
        -radius + (2.0 * radius * index) / count
        for index in range(count + 1)
    )


def _split_bounds(
    bounds: tuple[tuple[float, float], ...],
    axis: int,
) -> tuple[
    tuple[tuple[float, float], ...],
    tuple[tuple[float, float], ...],
]:
    lower, upper = bounds[axis]
    midpoint = 0.5 * (lower + upper)
    left = list(bounds)
    right = list(bounds)
    left[axis] = (lower, midpoint)
    right[axis] = (midpoint, upper)
    return tuple(left), tuple(right)


def _validated_counts(
    initial_counts: object,
) -> tuple[int, int, int, int]:
    try:
        raw_counts = tuple(initial_counts)
    except TypeError as error:
        raise TypeError("initial_counts must be a sequence") from error
    if (
        len(raw_counts) != 4
        or any(
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or int(value) <= 0
            for value in raw_counts
        )
    ):
        raise ValueError("initial_counts must contain four positive integers")
    return tuple(int(value) for value in raw_counts)  # type: ignore[return-value]


def _validated_effect_scales(
    effect_scales: object,
) -> tuple[float, float, float, float]:
    try:
        raw_scales = tuple(effect_scales)
    except TypeError as error:
        raise TypeError("effect_scales must be a sequence") from error
    if len(raw_scales) != 4:
        raise ValueError("effect_scales must contain four positive values")
    scales = tuple(
        _positive_real(value, f"effect_scales[{index}]")
        for index, value in enumerate(raw_scales)
    )
    return scales  # type: ignore[return-value]


def chapter6_p2468_quadratic_tensor_eigenvalue(
    pure_p246_frobenius_upper: float,
    mixed_p8_frobenius_upper: float,
) -> float:
    """Outward-round the correlated low/high quadratic tensor majorant."""

    pure = _positive_real(
        pure_p246_frobenius_upper,
        "pure_p246_frobenius_upper",
    )
    mixed = _positive_real(
        mixed_p8_frobenius_upper,
        "mixed_p8_frobenius_upper",
    )
    eigenvalue = 0.5 * (
        pure
        + mixed
        + math.sqrt((pure - mixed) ** 2 + 4.0 * mixed**2)
    )
    return math.nextafter(eigenvalue, math.inf)


def evaluate_chapter6_arb_p2468_ball_tube(
    *,
    cell_evaluator: Callable[
        [tuple[tuple[float, float], ...]],
        Chapter6ArbP2468BoxCell,
    ],
    physical_energy_radius: float,
    mixed_fourth_tensor_target: float,
    quadratic_tensor_ceiling: float,
    initial_counts: tuple[int, int, int, int] = (16, 4, 2, 2),
    maximum_depth: int = 2,
    effect_scales: tuple[float, float, float, float] = (
        1.0,
        1.0,
        1.0,
        1.0,
    ),
    budget_metric: str = "correlated_sector",
) -> Chapter6ArbP2468BallTube:
    """Adaptively cover the physical P2468 ball with certified box cells."""

    if not callable(cell_evaluator):
        raise TypeError("cell_evaluator must be callable")
    radius = _positive_real(
        physical_energy_radius,
        "physical_energy_radius",
    )
    target = _positive_real(
        mixed_fourth_tensor_target,
        "mixed_fourth_tensor_target",
    )
    ceiling = _positive_real(
        quadratic_tensor_ceiling,
        "quadratic_tensor_ceiling",
    )
    counts = _validated_counts(initial_counts)
    scales = _validated_effect_scales(effect_scales)
    if budget_metric not in {"correlated_sector", "total_frobenius"}:
        raise ValueError(
            "budget_metric must be correlated_sector or total_frobenius"
        )
    if (
        isinstance(maximum_depth, bool)
        or not isinstance(maximum_depth, Integral)
        or int(maximum_depth) < 0
    ):
        raise ValueError("maximum_depth must be a nonnegative integer")
    depth_limit = int(maximum_depth)

    axes = tuple(_partition_axis(radius, count) for count in counts)
    initial_leaves = []
    for i in range(counts[0]):
        for j in range(counts[1]):
            for k in range(counts[2]):
                for ell in range(counts[3]):
                    bounds = (
                        (axes[0][i], axes[0][i + 1]),
                        (axes[1][j], axes[1][j + 1]),
                        (axes[2][k], axes[2][k + 1]),
                        (axes[3][ell], axes[3][ell + 1]),
                    )
                    if _box_intersects_closed_ball(bounds, radius):
                        initial_leaves.append(
                            (f"{i}.{j}.{k}.{ell}", 0, bounds)
                        )

    queue = list(initial_leaves)
    cells = []
    cell_ids = []
    cell_depths = []
    failed_leaves = []
    cover_ledger_closed = True
    while queue:
        leaf_id, depth, bounds = queue.pop(0)
        cell = None
        failure_reason = None
        try:
            cell = cell_evaluator(bounds)
            if not getattr(cell, "closed", False):
                failure_reason = "cell_not_closed"
            else:
                cell_budget = (
                    cell.total_frobenius_upper
                    if budget_metric == "total_frobenius"
                    else chapter6_p2468_quadratic_tensor_eigenvalue(
                        cell.pure_p246_frobenius_upper,
                        cell.mixed_p8_frobenius_upper,
                    )
                )
                if cell_budget >= ceiling:
                    failure_reason = (
                        "total_frobenius_budget"
                        if budget_metric == "total_frobenius"
                        else "correlated_tensor_budget"
                    )
        except (RuntimeError, ValueError) as error:
            failure_reason = f"{type(error).__name__}:{error}"

        if failure_reason is None and cell is not None:
            cells.append(cell)
            cell_ids.append(leaf_id)
            cell_depths.append(depth)
            continue
        if depth >= depth_limit:
            failed_leaves.append(
                Chapter6ArbP2468FailedLeaf(
                    leaf_id=leaf_id,
                    depth=depth,
                    coordinate_bounds=bounds,
                    failure_reason=str(failure_reason),
                )
            )
            continue

        widths = tuple(upper - lower for lower, upper in bounds)
        split_axis = max(
            range(4),
            key=lambda axis: scales[axis] * widths[axis],
        )
        retained_children = tuple(
            child
            for child in _split_bounds(bounds, split_axis)
            if _box_intersects_closed_ball(child, radius)
        )
        if not retained_children:
            cover_ledger_closed = False
            failed_leaves.append(
                Chapter6ArbP2468FailedLeaf(
                    leaf_id=leaf_id,
                    depth=depth,
                    coordinate_bounds=bounds,
                    failure_reason="geometry:no retained child",
                )
            )
            continue
        for child_index, child in enumerate(retained_children):
            queue.append((f"{leaf_id}/{child_index}", depth + 1, child))

    retained_leaf_count = len(cells) + len(failed_leaves)
    every_leaf = bool(
        retained_leaf_count > 0
        and not failed_leaves
        and all(cell.closed for cell in cells)
    )
    aggregate_tail = bool(
        every_leaf
        and all(cell.aggregate_length_tail_enclosed for cell in cells)
    )
    infinite_length = bool(
        every_leaf
        and all(cell.infinite_length_sum_certified for cell in cells)
    )
    cutoff_removed = bool(
        every_leaf
        and all(cell.length_cutoff_removed for cell in cells)
    )
    if cells:
        maximum_total = max(cell.total_frobenius_upper for cell in cells)
        maximum_pure = max(
            cell.pure_p246_frobenius_upper for cell in cells
        )
        maximum_mixed = max(
            cell.mixed_p8_frobenius_upper for cell in cells
        )
        maximum_quadratic = max(
            chapter6_p2468_quadratic_tensor_eigenvalue(
                cell.pure_p246_frobenius_upper,
                cell.mixed_p8_frobenius_upper,
            )
            for cell in cells
        )
        maximum_selected = (
            maximum_total
            if budget_metric == "total_frobenius"
            else maximum_quadratic
        )
        margin = (
            target / maximum_mixed
            if math.isfinite(maximum_mixed) and maximum_mixed > 0.0
            else 0.0
        )
        quadratic_margin = (
            ceiling / maximum_quadratic
            if math.isfinite(maximum_quadratic)
            and maximum_quadratic > 0.0
            else 0.0
        )
    else:
        maximum_total = math.inf
        maximum_pure = math.inf
        maximum_mixed = math.inf
        maximum_quadratic = math.inf
        maximum_selected = math.inf
        margin = 0.0
        quadratic_margin = 0.0
    budget = bool(
        every_leaf
        and math.isfinite(maximum_selected)
        and maximum_selected < ceiling
    )
    tube_enclosed = bool(
        cover_ledger_closed
        and every_leaf
        and aggregate_tail
        and infinite_length == cutoff_removed
        and budget
    )
    return Chapter6ArbP2468BallTube(
        physical_energy_radius=radius,
        mixed_fourth_tensor_target=target,
        quadratic_tensor_ceiling=ceiling,
        budget_metric=budget_metric,
        initial_counts=counts,
        maximum_depth=depth_limit,
        effect_scales=scales,
        initial_retained_box_count=len(initial_leaves),
        retained_leaf_count=retained_leaf_count,
        cell_ids=tuple(cell_ids),
        cell_depths=tuple(cell_depths),
        cells=tuple(cells),
        failed_leaves=tuple(failed_leaves),
        maximum_total_frobenius_upper=maximum_total,
        maximum_pure_p246_frobenius_upper=maximum_pure,
        maximum_mixed_p8_frobenius_upper=maximum_mixed,
        maximum_quadratic_tensor_eigenvalue=maximum_quadratic,
        maximum_selected_budget_value=maximum_selected,
        mixed_target_margin_factor=float(margin),
        quadratic_tensor_margin_factor=float(quadratic_margin),
        cover_ledger_closed=cover_ledger_closed,
        every_retained_leaf_enclosed=every_leaf,
        aggregate_length_tail_enclosed=aggregate_tail,
        infinite_length_sum_certified=infinite_length,
        length_cutoff_removed=cutoff_removed,
        mixed_p8_ball_budget_positive=bool(
            budget and budget_metric == "correlated_sector"
        ),
        correlated_tensor_budget_positive=bool(
            budget and budget_metric == "correlated_sector"
        ),
        total_tensor_budget_positive=bool(
            budget and budget_metric == "total_frobenius"
        ),
        p2468_ball_tensor_tube_enclosed=tube_enclosed,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p2468_ball_tube_enclosed"
            if tube_enclosed
            else "chapter6_arb_p2468_ball_tube_not_enclosed"
        ),
    )
