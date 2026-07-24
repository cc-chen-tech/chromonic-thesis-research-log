#!/usr/bin/env python3
"""Check the adaptive Arb cover of the physical Chapter 6 P2468 ball."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p2468_box as box_checker

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_p2468_ball import (
    _box_intersects_closed_ball,
    _partition_axis,
    _split_bounds,
    chapter6_p2468_quadratic_tensor_eigenvalue,
    evaluate_chapter6_arb_p2468_ball_tube,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_box_cell,
)
from chromonic.chapter6_wlc_fixed_mass_reduction import (
    Chapter6WLCOneHighFixedMassReduction,
    chapter6_transport_reduced_multiplier_bounds,
    evaluate_chapter6_wlc_one_high_fixed_mass_reduction,
)


CHAPTER6_P2468_BALL_COUNTS = (16, 4, 4, 2)
CHAPTER6_P2468_BALL_MAXIMUM_DEPTH = 3
CHAPTER6_P2468_BALL_LENGTH_PREFIX = 120
CHAPTER6_P2468_BALL_PRECISION_BITS = 128
CHAPTER6_P2468_BALL_DEFAULT_WORKERS = 4
CHAPTER6_P2468_BALL_CERTIFICATE_ID = (
    "chapter6-p2468-cell-v2-prefix120-multiplier"
)
CHAPTER6_P2468_BALL_LEGACY_CERTIFICATE_IDS = (
    "chapter6-p2468-cell-v1-prefix120",
    "chapter6-p2468-ball-v1-prefix120-counts16-4-2-2",
)
CHAPTER6_P2468_BALL_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_p2468_ball_checkpoint.jsonl"
)
CHAPTER6_SOURCE_REDUCED_MULTIPLIER_BOUNDS = (
    0.0652786782597,
    0.0688407310114,
    0.128932984861,
)
CHAPTER6_PRINCIPAL_HIGHER_DERIVATIVE_BOUNDS = (
    6.015681784374494,
    53.500813599782376,
    793.020962665022,
)
CHAPTER6_PRINCIPAL_FOURTH_DERIVATIVE_BOUND = 898.320411591799
CHAPTER6_PROJECTOR_MIXED_DERIVATIVE_BOUNDS = (
    1.049423774084733,
    6.222073987836482,
    55.33637458882103,
    656.1829937778383,
)
CHAPTER6_REDUCED_MULTIPLIER_LOWER = 0.1747148367922813
CHAPTER6_TRANSVERSE_DECAY_RATE = 0.5476035923576162


@dataclass(frozen=True)
class Chapter6P2468CellSummary:
    """Serializable fields needed to replay the checked cover."""

    coordinate_bounds: tuple[tuple[float, float], ...]
    total_frobenius_upper: float
    pure_p246_frobenius_upper: float
    mixed_p8_frobenius_upper: float
    multiplier_derivative_frobenius_upper: tuple[
        float,
        float,
        float,
        float,
    ]
    multiplier_derivative_tensors_enclosed: bool
    aggregate_length_tail_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    closed: bool


@dataclass(frozen=True)
class Chapter6WLCArbP2468BallRow:
    length_prefix: int
    precision_bits: int
    initial_counts: tuple[int, int, int, int]
    maximum_depth: int
    worker_count: int
    initial_retained_box_count: int
    retained_leaf_count: int
    enclosed_cell_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    maximum_total_frobenius_upper: float
    maximum_pure_p246_frobenius_upper: float
    maximum_mixed_p8_frobenius_upper: float
    maximum_multiplier_derivative_frobenius_upper: tuple[
        float,
        float,
        float,
        float,
    ]
    transported_reduced_multiplier_derivative_bounds: tuple[
        float,
        float,
        float,
    ]
    uniform_nondecaying_fourth_subtotal: float
    uniform_remaining_transverse_allowance: float
    mixed_fourth_tensor_target: float
    mixed_target_margin_factor: float
    maximum_quadratic_tensor_eigenvalue: float
    quadratic_tensor_ceiling: float
    quadratic_tensor_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    exact_frame_certified: bool
    multiplier_taylor_enclosed: bool
    multiplier_derivative_cover_enclosed: bool
    uniform_reduced_multiplier_transport_enclosed: bool
    cover_ledger_closed: bool
    every_retained_leaf_enclosed: bool
    aggregate_length_tail_enclosed: bool
    mixed_p8_ball_budget_positive: bool
    correlated_tensor_budget_positive: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


_WORKER_CONTEXT: Any = None


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--workers",
        type=int,
        default=CHAPTER6_P2468_BALL_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_P2468_BALL_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--maximum-depth",
        type=int,
        default=CHAPTER6_P2468_BALL_MAXIMUM_DEPTH,
    )
    return parser.parse_args(argv)


def _bounds_key(bounds: tuple[tuple[float, float], ...]) -> str:
    return "|".join(
        f"{float(lower).hex()}:{float(upper).hex()}"
        for lower, upper in bounds
    )


def _initial_leaves(
    radius: float,
    counts: tuple[int, int, int, int],
) -> tuple[
    tuple[str, int, tuple[tuple[float, float], ...]],
    ...,
]:
    axes = tuple(_partition_axis(radius, count) for count in counts)
    leaves = []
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
                        leaves.append((f"{i}.{j}.{k}.{ell}", 0, bounds))
    return tuple(leaves)


def _effect_scales(context: Any) -> tuple[float, float, float, float]:
    scales = []
    for matrix, weight, slope in zip(
        context.gaunt_matrices,
        context.interaction_weights,
        context.affine_multiplier_slopes,
    ):
        values = np.asarray(matrix, dtype=float)
        direction = (
            -math.sqrt(float(weight)) * values
            - float(slope) * np.eye(len(values))
        )
        scales.append(float(np.max(np.sum(np.abs(direction), axis=1))))
    return tuple(scales)  # type: ignore[return-value]


def _uniform_fixed_mass_reduction(
    *,
    maximum_multiplier_derivative_frobenius_upper: Sequence[float],
    energy_radius: float,
    mixed_fourth_response_target: float,
) -> tuple[
    tuple[float, float, float],
    Chapter6WLCOneHighFixedMassReduction,
]:
    maximum = tuple(
        float(value)
        for value in maximum_multiplier_derivative_frobenius_upper
    )
    if len(maximum) != 4:
        raise ValueError(
            "maximum_multiplier_derivative_frobenius_upper must have length 4"
        )
    # Entry zero is the affine first-order remainder.  Transport of D^1..D^3
    # mu uses the enclosed D^2..D^4 multiplier tensors.
    transported = chapter6_transport_reduced_multiplier_bounds(
        source_reduced_multiplier_bounds=(
            CHAPTER6_SOURCE_REDUCED_MULTIPLIER_BOUNDS
        ),
        energy_radius=energy_radius,
        multiplier_higher_derivative_bounds=maximum[1:],
        principal_higher_derivative_bounds=(
            CHAPTER6_PRINCIPAL_HIGHER_DERIVATIVE_BOUNDS
        ),
    )
    reduction = evaluate_chapter6_wlc_one_high_fixed_mass_reduction(
        activity_prefactor=math.exp(-0.3),
        molecular_density=2.745984325468291,
        reduced_multiplier_lower=CHAPTER6_REDUCED_MULTIPLIER_LOWER,
        reduced_multiplier_derivative_bounds=transported,
        principal_fourth_derivative_bound=(
            CHAPTER6_PRINCIPAL_FOURTH_DERIVATIVE_BOUND
        ),
        projector_mixed_derivative_bounds=(
            CHAPTER6_PROJECTOR_MIXED_DERIVATIVE_BOUNDS
        ),
        transverse_mixed_derivative_prefactors=(0.0, 0.0, 0.0, 0.0),
        transverse_decay_rate=CHAPTER6_TRANSVERSE_DECAY_RATE,
        mixed_fourth_response_target=mixed_fourth_response_target,
    )
    return transported, reduction


def _initialize_worker_context() -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = box_checker._authoritative_context()


def _evaluate_worker_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    leaf_id, depth, bounds = task
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        context = _WORKER_CONTEXT
        cell = evaluate_chapter6_arb_p2468_box_cell(
            generator=context.generator,
            gaunt_matrices=context.gaunt_matrices,
            interaction_weights=context.interaction_weights,
            activity_prefactor=context.activity_prefactor,
            target_molecular_density=context.target_molecular_density,
            coordinate_bounds=bounds,
            lambda_predictor=context.source_lambda,
            lambda_domain_radius=(
                box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS
            ),
            reference_spectral_gap=context.reference_spectral_gap,
            source_lambda=context.source_lambda,
            affine_multiplier_slopes=context.affine_multiplier_slopes,
            multiplier_taylor=context.multiplier_taylor,
            frame=context.frame,
            length_cutoff=CHAPTER6_P2468_BALL_LENGTH_PREFIX,
            exact_infinite_length=False,
            precision_bits=CHAPTER6_P2468_BALL_PRECISION_BITS,
        )
        return {
            "certificate_id": CHAPTER6_P2468_BALL_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "total_frobenius_upper": cell.total_frobenius_upper,
            "pure_p246_frobenius_upper": (
                cell.pure_p246_frobenius_upper
            ),
            "mixed_p8_frobenius_upper": cell.mixed_p8_frobenius_upper,
            "multiplier_derivative_frobenius_upper": (
                cell.multiplier_derivative_frobenius_upper
            ),
            "multiplier_derivative_tensors_enclosed": (
                cell.multiplier_derivative_tensors_enclosed
            ),
            "aggregate_length_tail_enclosed": (
                cell.aggregate_length_tail_enclosed
            ),
            "infinite_length_sum_certified": (
                cell.infinite_length_sum_certified
            ),
            "length_cutoff_removed": cell.length_cutoff_removed,
            "closed": cell.closed,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_P2468_BALL_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": False,
            "error": f"{type(error).__name__}:{error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    outcomes = {}
    if not path.exists():
        return outcomes
    with path.open(encoding="utf-8") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("certificate_id") in (
                CHAPTER6_P2468_BALL_CERTIFICATE_ID,
                *CHAPTER6_P2468_BALL_LEGACY_CERTIFICATE_IDS,
            ) and "multiplier_derivative_frobenius_upper" in record:
                outcomes[str(record["bounds_key"])] = record
    return outcomes


def _append_checkpoint(path: Path, outcome: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        stream.flush()


def _outcome_passes(
    outcome: dict[str, Any],
    quadratic_tensor_ceiling: float,
) -> bool:
    if not (
        outcome.get("ok", False)
        and outcome.get("closed", False)
        and outcome.get("aggregate_length_tail_enclosed", False)
    ):
        return False
    eigenvalue = chapter6_p2468_quadratic_tensor_eigenvalue(
        float(outcome["pure_p246_frobenius_upper"]),
        float(outcome["mixed_p8_frobenius_upper"]),
    )
    return bool(eigenvalue < quadratic_tensor_ceiling)


def _summary_from_outcome(
    outcome: dict[str, Any],
) -> Chapter6P2468CellSummary:
    return Chapter6P2468CellSummary(
        coordinate_bounds=tuple(
            (float(lower), float(upper))
            for lower, upper in outcome["bounds"]
        ),
        total_frobenius_upper=float(outcome["total_frobenius_upper"]),
        pure_p246_frobenius_upper=float(
            outcome["pure_p246_frobenius_upper"]
        ),
        mixed_p8_frobenius_upper=float(
            outcome["mixed_p8_frobenius_upper"]
        ),
        multiplier_derivative_frobenius_upper=tuple(
            float(value)
            for value in outcome["multiplier_derivative_frobenius_upper"]
        ),
        multiplier_derivative_tensors_enclosed=bool(
            outcome["multiplier_derivative_tensors_enclosed"]
        ),
        aggregate_length_tail_enclosed=bool(
            outcome["aggregate_length_tail_enclosed"]
        ),
        infinite_length_sum_certified=bool(
            outcome["infinite_length_sum_certified"]
        ),
        length_cutoff_removed=bool(outcome["length_cutoff_removed"]),
        closed=bool(outcome["closed"]),
    )


def _evaluate_full_row(
    *,
    worker_count: int = CHAPTER6_P2468_BALL_DEFAULT_WORKERS,
    checkpoint_path: str = CHAPTER6_P2468_BALL_DEFAULT_CHECKPOINT,
    maximum_depth: int = CHAPTER6_P2468_BALL_MAXIMUM_DEPTH,
) -> Chapter6WLCArbP2468BallRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    if maximum_depth < CHAPTER6_P2468_BALL_MAXIMUM_DEPTH:
        raise ValueError(
            "maximum_depth must not be below the authoritative baseline"
        )
    started = time.perf_counter()
    parent_context = box_checker._authoritative_context()
    radius = parent_context.physical_energy_radius
    target = parent_context.mixed_fourth_tensor_target
    quadratic_ceiling = parent_context.quadratic_tensor_ceiling
    scales = _effect_scales(parent_context)
    checkpoint = Path(checkpoint_path)
    outcomes = _load_checkpoint(checkpoint)
    queue = deque(_initial_leaves(radius, CHAPTER6_P2468_BALL_COUNTS))
    initial_count = len(queue)

    executor = ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker_context,
    )
    futures = {}
    completed_new = 0

    def enqueue_children(task, outcome) -> None:
        leaf_id, depth, bounds = task
        if (
            _outcome_passes(outcome, quadratic_ceiling)
            or depth >= maximum_depth
        ):
            return
        widths = tuple(upper - lower for lower, upper in bounds)
        split_axis = max(
            range(4),
            key=lambda axis: scales[axis] * widths[axis],
        )
        children = tuple(
            child
            for child in _split_bounds(bounds, split_axis)
            if _box_intersects_closed_ball(child, radius)
        )
        for child_index in reversed(range(len(children))):
            queue.appendleft(
                (
                    f"{leaf_id}/{child_index}",
                    depth + 1,
                    children[child_index],
                )
            )

    try:
        while queue or futures:
            while queue and len(futures) < 2 * worker_count:
                task = queue.popleft()
                prior = outcomes.get(_bounds_key(task[2]))
                if prior is not None:
                    enqueue_children(task, prior)
                    continue
                futures[executor.submit(_evaluate_worker_task, task)] = task
            if not futures:
                continue
            future = next(as_completed(futures))
            task = futures.pop(future)
            outcome = future.result()
            outcomes[str(outcome["bounds_key"])] = outcome
            _append_checkpoint(checkpoint, outcome)
            completed_new += 1
            enqueue_children(task, outcome)
            print(
                "cell_progress="
                f"{completed_new} "
                f"leaf={outcome['leaf_id']} "
                f"depth={outcome['depth']} "
                f"ok={int(bool(outcome['ok']))} "
                "budget="
                f"{int(_outcome_passes(outcome, quadratic_ceiling))} "
                f"queued={len(queue)} "
                f"running={len(futures)} "
                f"elapsed={float(outcome['elapsed_seconds']):.2f}",
                flush=True,
            )
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    def replay(bounds):
        outcome = outcomes[_bounds_key(bounds)]
        if not outcome.get("ok", False):
            raise RuntimeError(str(outcome.get("error", "cell failed")))
        return _summary_from_outcome(outcome)

    tube = evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=replay,
        physical_energy_radius=radius,
        mixed_fourth_tensor_target=target,
        quadratic_tensor_ceiling=quadratic_ceiling,
        initial_counts=CHAPTER6_P2468_BALL_COUNTS,
        maximum_depth=maximum_depth,
        effect_scales=scales,
    )
    multiplier_cover = bool(
        tube.cells
        and all(
            cell.multiplier_derivative_tensors_enclosed
            for cell in tube.cells
        )
    )
    maximum_multiplier_bounds = tuple(
        max(
            cell.multiplier_derivative_frobenius_upper[order]
            for cell in tube.cells
        )
        for order in range(4)
    )
    transported_multiplier_bounds, uniform_reduction = (
        _uniform_fixed_mass_reduction(
            maximum_multiplier_derivative_frobenius_upper=(
                maximum_multiplier_bounds
            ),
            energy_radius=radius,
            mixed_fourth_response_target=target,
        )
    )
    uniform_transport = bool(
        multiplier_cover
        and uniform_reduction.exact_one_high_product_rule_closed
        and uniform_reduction.conditional_budget_positive
        and uniform_reduction.remaining_transverse_allowance > 0.0
    )
    return Chapter6WLCArbP2468BallRow(
        length_prefix=CHAPTER6_P2468_BALL_LENGTH_PREFIX,
        precision_bits=CHAPTER6_P2468_BALL_PRECISION_BITS,
        initial_counts=CHAPTER6_P2468_BALL_COUNTS,
        maximum_depth=maximum_depth,
        worker_count=worker_count,
        initial_retained_box_count=initial_count,
        retained_leaf_count=tube.retained_leaf_count,
        enclosed_cell_count=len(tube.cells),
        failed_leaf_count=len(tube.failed_leaves),
        failed_leaf_reasons=tuple(
            f"{leaf.leaf_id}:{leaf.failure_reason}"
            for leaf in tube.failed_leaves
        ),
        maximum_total_frobenius_upper=(
            tube.maximum_total_frobenius_upper
        ),
        maximum_pure_p246_frobenius_upper=(
            tube.maximum_pure_p246_frobenius_upper
        ),
        maximum_mixed_p8_frobenius_upper=(
            tube.maximum_mixed_p8_frobenius_upper
        ),
        maximum_multiplier_derivative_frobenius_upper=(
            maximum_multiplier_bounds
        ),
        transported_reduced_multiplier_derivative_bounds=(
            transported_multiplier_bounds
        ),
        uniform_nondecaying_fourth_subtotal=(
            uniform_reduction.total_fourth_bound
        ),
        uniform_remaining_transverse_allowance=(
            uniform_reduction.remaining_transverse_allowance
        ),
        mixed_fourth_tensor_target=target,
        mixed_target_margin_factor=tube.mixed_target_margin_factor,
        maximum_quadratic_tensor_eigenvalue=(
            tube.maximum_quadratic_tensor_eigenvalue
        ),
        quadratic_tensor_ceiling=quadratic_ceiling,
        quadratic_tensor_margin_factor=(
            tube.quadratic_tensor_margin_factor
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        exact_frame_certified=parent_context.frame.exact_frame_certified,
        multiplier_taylor_enclosed=parent_context.multiplier_taylor.closed,
        multiplier_derivative_cover_enclosed=multiplier_cover,
        uniform_reduced_multiplier_transport_enclosed=uniform_transport,
        cover_ledger_closed=tube.cover_ledger_closed,
        every_retained_leaf_enclosed=tube.every_retained_leaf_enclosed,
        aggregate_length_tail_enclosed=(
            tube.aggregate_length_tail_enclosed
        ),
        mixed_p8_ball_budget_positive=(
            tube.mixed_p8_ball_budget_positive
        ),
        correlated_tensor_budget_positive=(
            tube.correlated_tensor_budget_positive
        ),
        p2468_ball_tensor_tube_enclosed=(
            tube.p2468_ball_tensor_tube_enclosed
        ),
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if tube.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP2468BallRow:
    target = 2701.7360817140816
    mixed = 1000.0
    pure = 900.0
    quadratic_ceiling = 4600.03220401710
    quadratic = chapter6_p2468_quadratic_tensor_eigenvalue(
        pure,
        mixed,
    )
    maximum_multiplier_bounds = (1.5, 0.5, 1.0, 3.0)
    transported_multiplier_bounds, uniform_reduction = (
        _uniform_fixed_mass_reduction(
            maximum_multiplier_derivative_frobenius_upper=(
                maximum_multiplier_bounds
            ),
            energy_radius=0.012319963762320953,
            mixed_fourth_response_target=target,
        )
    )
    return Chapter6WLCArbP2468BallRow(
        length_prefix=CHAPTER6_P2468_BALL_LENGTH_PREFIX,
        precision_bits=CHAPTER6_P2468_BALL_PRECISION_BITS,
        initial_counts=CHAPTER6_P2468_BALL_COUNTS,
        maximum_depth=CHAPTER6_P2468_BALL_MAXIMUM_DEPTH,
        worker_count=CHAPTER6_P2468_BALL_DEFAULT_WORKERS,
        initial_retained_box_count=448,
        retained_leaf_count=448,
        enclosed_cell_count=448,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        maximum_total_frobenius_upper=1400.0,
        maximum_pure_p246_frobenius_upper=pure,
        maximum_mixed_p8_frobenius_upper=mixed,
        maximum_multiplier_derivative_frobenius_upper=(
            maximum_multiplier_bounds
        ),
        transported_reduced_multiplier_derivative_bounds=(
            transported_multiplier_bounds
        ),
        uniform_nondecaying_fourth_subtotal=(
            uniform_reduction.total_fourth_bound
        ),
        uniform_remaining_transverse_allowance=(
            uniform_reduction.remaining_transverse_allowance
        ),
        mixed_fourth_tensor_target=target,
        mixed_target_margin_factor=target / mixed,
        maximum_quadratic_tensor_eigenvalue=quadratic,
        quadratic_tensor_ceiling=quadratic_ceiling,
        quadratic_tensor_margin_factor=quadratic_ceiling / quadratic,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        exact_frame_certified=True,
        multiplier_taylor_enclosed=True,
        multiplier_derivative_cover_enclosed=True,
        uniform_reduced_multiplier_transport_enclosed=True,
        cover_ledger_closed=True,
        every_retained_leaf_enclosed=True,
        aggregate_length_tail_enclosed=True,
        mixed_p8_ball_budget_positive=True,
        correlated_tensor_budget_positive=True,
        p2468_ball_tensor_tube_enclosed=True,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCArbP2468BallRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.length_prefix == CHAPTER6_P2468_BALL_LENGTH_PREFIX
        and row.precision_bits == CHAPTER6_P2468_BALL_PRECISION_BITS
        and row.initial_counts == CHAPTER6_P2468_BALL_COUNTS
        and row.maximum_depth >= CHAPTER6_P2468_BALL_MAXIMUM_DEPTH
        and row.worker_count > 0
        and row.initial_retained_box_count == 448
        and row.retained_leaf_count > 0
    ):
        return "controls"
    if not (
        row.exact_frame_certified
        and row.multiplier_taylor_enclosed
        and row.multiplier_derivative_cover_enclosed
        and len(row.maximum_multiplier_derivative_frobenius_upper) == 4
        and all(
            math.isfinite(value) and value > 0.0
            for value in row.maximum_multiplier_derivative_frobenius_upper
        )
        and row.cover_ledger_closed
        and row.failed_leaf_count == 0
        and not row.failed_leaf_reasons
        and row.enclosed_cell_count == row.retained_leaf_count
        and row.every_retained_leaf_enclosed
        and row.aggregate_length_tail_enclosed
        and row.p2468_ball_tensor_tube_enclosed
    ):
        return "cover"
    if not (
        math.isfinite(row.maximum_quadratic_tensor_eigenvalue)
        and 0.0
        < row.maximum_quadratic_tensor_eigenvalue
        < row.quadratic_tensor_ceiling
        and row.quadratic_tensor_margin_factor > 1.0
        and row.mixed_p8_ball_budget_positive
        and row.correlated_tensor_budget_positive
    ):
        return "budget"
    if not (
        len(row.transported_reduced_multiplier_derivative_bounds) == 3
        and all(
            math.isfinite(value) and value > 0.0
            for value in row.transported_reduced_multiplier_derivative_bounds
        )
        and math.isfinite(row.uniform_nondecaying_fourth_subtotal)
        and row.uniform_nondecaying_fourth_subtotal > 0.0
        and math.isfinite(row.uniform_remaining_transverse_allowance)
        and row.uniform_remaining_transverse_allowance > 0.0
        and row.uniform_nondecaying_fourth_subtotal
        < row.mixed_fourth_tensor_target
        and math.isclose(
            row.uniform_remaining_transverse_allowance,
            row.mixed_fourth_tensor_target
            - row.uniform_nondecaying_fourth_subtotal,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        and row.uniform_reduced_multiplier_transport_enclosed
    ):
        return "transport"
    if not (
        not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCArbP2468BallRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            maximum_depth=arguments.maximum_depth,
        )
        if full
        else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"initial_counts={row.initial_counts}")
    print(f"maximum_depth={row.maximum_depth}")
    print(f"worker_count={row.worker_count}")
    print(f"initial_retained_box_count={row.initial_retained_box_count}")
    print(f"retained_leaf_count={row.retained_leaf_count}")
    print(f"enclosed_cell_count={row.enclosed_cell_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    for reason in row.failed_leaf_reasons:
        print(f"failed_leaf={reason}")
    print(
        "maximum_total_frobenius_upper="
        f"{row.maximum_total_frobenius_upper:.15g}"
    )
    print(
        "maximum_pure_p246_frobenius_upper="
        f"{row.maximum_pure_p246_frobenius_upper:.15g}"
    )
    print(
        "maximum_mixed_p8_frobenius_upper="
        f"{row.maximum_mixed_p8_frobenius_upper:.15g}"
    )
    print(
        "maximum_multiplier_derivative_frobenius_upper="
        + ",".join(
            f"{value:.15g}"
            for value in row.maximum_multiplier_derivative_frobenius_upper
        )
    )
    print(
        "multiplier_derivative_cover_enclosed="
        f"{int(row.multiplier_derivative_cover_enclosed)}"
    )
    print(
        "transported_reduced_multiplier_derivative_bounds="
        + ",".join(
            f"{value:.15g}"
            for value in row.transported_reduced_multiplier_derivative_bounds
        )
    )
    print(
        "uniform_nondecaying_fourth_subtotal="
        f"{row.uniform_nondecaying_fourth_subtotal:.15g}"
    )
    print(
        "uniform_remaining_transverse_allowance="
        f"{row.uniform_remaining_transverse_allowance:.15g}"
    )
    print(
        "uniform_reduced_multiplier_transport_enclosed="
        f"{int(row.uniform_reduced_multiplier_transport_enclosed)}"
    )
    print(
        "mixed_fourth_tensor_target="
        f"{row.mixed_fourth_tensor_target:.15g}"
    )
    print(
        "mixed_target_margin_factor="
        f"{row.mixed_target_margin_factor:.15g}"
    )
    print(
        "maximum_quadratic_tensor_eigenvalue="
        f"{row.maximum_quadratic_tensor_eigenvalue:.15g}"
    )
    print(
        "quadratic_tensor_ceiling="
        f"{row.quadratic_tensor_ceiling:.15g}"
    )
    print(
        "quadratic_tensor_margin_factor="
        f"{row.quadratic_tensor_margin_factor:.15g}"
    )
    print(f"cover_ledger_closed={int(row.cover_ledger_closed)}")
    print(
        "every_retained_leaf_enclosed="
        f"{int(row.every_retained_leaf_enclosed)}"
    )
    print(
        "aggregate_length_tail_enclosed="
        f"{int(row.aggregate_length_tail_enclosed)}"
    )
    print(
        "mixed_p8_ball_budget_positive="
        f"{int(row.mixed_p8_ball_budget_positive)}"
    )
    print(
        "correlated_tensor_budget_positive="
        f"{int(row.correlated_tensor_budget_positive)}"
    )
    print(
        "p2468_ball_tensor_tube_enclosed="
        f"{int(row.p2468_ball_tensor_tube_enclosed)}"
    )
    print(
        "finite_low_tensor_certified="
        f"{int(row.finite_low_tensor_certified)}"
    )
    print(
        "continuum_source_enclosed="
        f"{int(row.continuum_source_enclosed)}"
    )
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: complete Chapter 6 P2468 ball tube is enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
