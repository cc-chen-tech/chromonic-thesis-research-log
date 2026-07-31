#!/usr/bin/env python3
"""Check a source-bound interval cover of the Chapter 5 P2--P8 ball."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_arb_low_ball import (
    _evaluate_chapter5_wlc_arb_low_ball_cell_with_radius_limit,
    certify_chapter5_wlc_hessian_variation,
    evaluate_chapter5_wlc_arb_low_ball_projection_cell,
    evaluate_chapter5_wlc_arb_low_ball_tube,
    evaluate_chapter5_wlc_hessian_fourth_ceiling,
    evaluate_chapter5_wlc_low_ball_variation_target,
)
from chromonic.chapter6_wlc_arb_p2468_ball import (
    _box_intersects_closed_ball,
    _partition_axis,
    _split_bounds,
    evaluate_chapter6_arb_p2468_ball_tube,
)

try:
    from scripts.chapter5_continuum_checkpoint_bundle import (
        BUNDLE_DIRECTORY,
        REQUIRED_ARTIFACT_FILENAMES,
        load_chapter5_continuum_checkpoint_bundle,
    )
    from scripts.check_chapter5_wlc_arb_low_ball import (
        load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    )
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        LOW_VARIATION_TRIAL,
        WORKING_ENERGY_RADIUS,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from chapter5_continuum_checkpoint_bundle import (  # type: ignore[no-redef]
        BUNDLE_DIRECTORY,
        REQUIRED_ARTIFACT_FILENAMES,
        load_chapter5_continuum_checkpoint_bundle,
    )
    from check_chapter5_wlc_arb_low_ball import (  # type: ignore[no-redef]
        load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    )
    from check_chapter5_wlc_arb_p2_l400 import (  # type: ignore[no-redef]
        LOW_VARIATION_TRIAL,
        WORKING_ENERGY_RADIUS,
    )


CHAPTER5_LOW_BALL_DEFAULT_COUNTS = (3, 3, 3, 3)
CHAPTER5_LOW_BALL_DEFAULT_MAXIMUM_DEPTH = 2
CHAPTER5_LOW_BALL_DEFAULT_WORKERS = 4
CHAPTER5_LOW_BALL_PROJECTED_MAXIMUM_DEGREE = 100
CHAPTER5_LOW_BALL_PRECISION_BITS = 128
CHAPTER5_LOW_BALL_LAMBDA_DOMAIN_RADIUS = 0.006
CHAPTER5_LOW_BALL_CENTER_CUBIC_FROBENIUS_UPPER = 2.15062450208
CHAPTER5_LOW_BALL_CERTIFICATE_ID = (
    "chapter5-low-ball-l400-signed-projection-v1"
)
CHAPTER5_LOW_BALL_DEFAULT_CHECKPOINT = str(
    BUNDLE_DIRECTORY / REQUIRED_ARTIFACT_FILENAMES["low_ball_atlas"]
)


@dataclass(frozen=True)
class Chapter5ProjectedCellSummary:
    """Serializable finite-L400 fields consumed by the cover replay."""

    coordinate_bounds: tuple[tuple[float, float], ...]
    total_frobenius_upper: float
    pure_p246_frobenius_upper: float
    mixed_p8_frobenius_upper: float
    aggregate_length_tail_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    closed: bool


_WORKER_CONTEXT: Any = None
_WORKER_PROJECTED_CONTEXT: Any = None


@dataclass(frozen=True)
class Chapter5WLCArbLowBallTubeReport:
    target_molecular_density: float
    physical_energy_radius: float
    low_response_variation_budget: float
    maximum_uniform_fourth_response: float
    initial_counts: tuple[int, int, int, int]
    maximum_depth: int
    initial_retained_box_count: int
    retained_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    maximum_total_frobenius_upper: float
    maximum_quadratic_tensor_eigenvalue: float
    maximum_selected_budget_value: float
    budget_metric: str
    center_cubic_frobenius_upper: float
    center_cubic_certified: bool
    total_hessian_variation_upper: float
    remaining_variation_margin_lower: float
    hessian_variation_certified: bool
    source_context_closed: bool
    target_directed_rounding_closed: bool
    cover_ledger_closed: bool
    every_retained_leaf_enclosed: bool
    aggregate_length_tail_enclosed: bool
    finite_p2468_ball_certified: bool
    authoritative_source_evaluated: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.source_context_closed
            and self.target_directed_rounding_closed
            and self.cover_ledger_closed
            and self.every_retained_leaf_enclosed
            and self.aggregate_length_tail_enclosed
            and self.failed_leaf_count == 0
            and self.budget_metric == "total_frobenius"
            and self.maximum_selected_budget_value
            < self.maximum_uniform_fourth_response
            and self.finite_p2468_ball_certified
            and self.hessian_variation_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter5_wlc_arb_low_ball_tube_closed"
        )


def assemble_chapter5_wlc_arb_low_ball_tube_report(
    *,
    target_molecular_density: float,
    source_context_closed: bool,
    maximum_uniform_fourth_response: float,
    low_response_variation_budget: float,
    center_cubic_certified: bool,
    target_directed_rounding_closed: bool,
    tube: Any,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCArbLowBallTubeReport:
    """Promote only a complete source-bound cover, preserving claim limits."""

    finite = bool(
        source_context_closed
        and target_directed_rounding_closed
        and getattr(tube, "closed", False)
        and getattr(tube, "p2468_ball_tensor_tube_enclosed", False)
        and getattr(tube, "budget_metric", "") == "total_frobenius"
        and getattr(tube, "total_tensor_budget_positive", False)
        and not getattr(tube, "failed_leaves", ())
        and getattr(tube, "maximum_selected_budget_value", math.inf)
        < maximum_uniform_fourth_response
    )
    variation = certify_chapter5_wlc_hessian_variation(
        physical_energy_radius=float(tube.physical_energy_radius),
        low_response_variation_budget=low_response_variation_budget,
        center_cubic_frobenius_upper=(
            CHAPTER5_LOW_BALL_CENTER_CUBIC_FROBENIUS_UPPER
        ),
        uniform_fourth_frobenius_upper=float(
            tube.maximum_selected_budget_value
        ),
        center_cubic_certified=bool(center_cubic_certified),
        uniform_fourth_certified=finite,
    )
    return Chapter5WLCArbLowBallTubeReport(
        target_molecular_density=float(target_molecular_density),
        physical_energy_radius=float(tube.physical_energy_radius),
        low_response_variation_budget=float(low_response_variation_budget),
        maximum_uniform_fourth_response=float(maximum_uniform_fourth_response),
        initial_counts=tuple(tube.initial_counts),
        maximum_depth=int(tube.maximum_depth),
        initial_retained_box_count=int(tube.initial_retained_box_count),
        retained_leaf_count=int(tube.retained_leaf_count),
        failed_leaf_count=len(tube.failed_leaves),
        failed_leaf_reasons=tuple(
            str(leaf.failure_reason) for leaf in tube.failed_leaves
        ),
        maximum_total_frobenius_upper=float(tube.maximum_total_frobenius_upper),
        maximum_quadratic_tensor_eigenvalue=float(
            tube.maximum_quadratic_tensor_eigenvalue
        ),
        maximum_selected_budget_value=float(
            tube.maximum_selected_budget_value
        ),
        budget_metric=str(tube.budget_metric),
        center_cubic_frobenius_upper=(
            CHAPTER5_LOW_BALL_CENTER_CUBIC_FROBENIUS_UPPER
        ),
        center_cubic_certified=bool(center_cubic_certified),
        total_hessian_variation_upper=(
            variation.total_hessian_variation_upper
        ),
        remaining_variation_margin_lower=(
            variation.remaining_variation_margin_lower
        ),
        hessian_variation_certified=(
            variation.hessian_variation_certified
        ),
        source_context_closed=bool(source_context_closed),
        target_directed_rounding_closed=bool(target_directed_rounding_closed),
        cover_ledger_closed=bool(tube.cover_ledger_closed),
        every_retained_leaf_enclosed=bool(tube.every_retained_leaf_enclosed),
        aggregate_length_tail_enclosed=bool(tube.aggregate_length_tail_enclosed),
        finite_p2468_ball_certified=finite,
        authoritative_source_evaluated=bool(authoritative_source_evaluated),
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_arb_low_ball_tube_closed"
            if finite and variation.hessian_variation_certified
            else "chapter5_wlc_arb_low_ball_tube_open"
        ),
    )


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


def _initialize_worker_context() -> None:
    global _WORKER_CONTEXT, _WORKER_PROJECTED_CONTEXT
    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        exact_infinite_length=True,
    )
    dimension = CHAPTER5_LOW_BALL_PROJECTED_MAXIMUM_DEGREE // 2 + 1
    _WORKER_CONTEXT = context
    _WORKER_PROJECTED_CONTEXT = replace(
        context,
        generator=context.generator[:dimension, :dimension],
        gaunt_matrices=context.gaunt_matrices[:, :dimension, :dimension],
    )


def _evaluate_worker_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    leaf_id, depth, bounds = task
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None or _WORKER_PROJECTED_CONTEXT is None:
            raise RuntimeError("worker contexts were not initialized")
        projected_cell = (
            _evaluate_chapter5_wlc_arb_low_ball_cell_with_radius_limit(
                _WORKER_PROJECTED_CONTEXT,
                coordinate_bounds=bounds,
                coordinate_radius_limit=math.nextafter(
                    2.0 * WORKING_ENERGY_RADIUS,
                    math.inf,
                ),
                lambda_domain_radius=(
                    CHAPTER5_LOW_BALL_LAMBDA_DOMAIN_RADIUS
                ),
                length_cutoff=1,
                precision_bits=CHAPTER5_LOW_BALL_PRECISION_BITS,
                exact_infinite_length=True,
            )
        )
        lifted_cell = evaluate_chapter5_wlc_arb_low_ball_projection_cell(
            _WORKER_CONTEXT,
            projected_cell,
            precision_bits=CHAPTER5_LOW_BALL_PRECISION_BITS,
            evaluate_positive_full_majorant=False,
        )
        return {
            "certificate_id": CHAPTER5_LOW_BALL_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "total_frobenius_upper": lifted_cell.total_frobenius_upper,
            "pure_p246_frobenius_upper": (
                lifted_cell.pure_p246_frobenius_upper
            ),
            "mixed_p8_frobenius_upper": (
                lifted_cell.mixed_p8_frobenius_upper
            ),
            "aggregate_length_tail_enclosed": (
                lifted_cell.aggregate_length_tail_enclosed
            ),
            "infinite_length_sum_certified": (
                lifted_cell.infinite_length_sum_certified
            ),
            "length_cutoff_removed": lifted_cell.length_cutoff_removed,
            "closed": lifted_cell.closed,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER5_LOW_BALL_CERTIFICATE_ID,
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
            if record.get("certificate_id") == CHAPTER5_LOW_BALL_CERTIFICATE_ID:
                outcomes[str(record["bounds_key"])] = record
    return outcomes


def _append_checkpoint(path: Path, outcome: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        stream.flush()


def _outcome_passes(
    outcome: dict[str, Any],
    fourth_tensor_ceiling: float,
) -> bool:
    return bool(
        outcome.get("ok", False)
        and outcome.get("closed", False)
        and outcome.get("aggregate_length_tail_enclosed", False)
        and float(outcome.get("total_frobenius_upper", math.inf))
        < fourth_tensor_ceiling
    )


def _summary_from_outcome(
    outcome: dict[str, Any],
) -> Chapter5ProjectedCellSummary:
    return Chapter5ProjectedCellSummary(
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
        aggregate_length_tail_enclosed=bool(
            outcome["aggregate_length_tail_enclosed"]
        ),
        infinite_length_sum_certified=bool(
            outcome["infinite_length_sum_certified"]
        ),
        length_cutoff_removed=bool(outcome["length_cutoff_removed"]),
        closed=bool(outcome["closed"]),
    )


def _evaluate_parallel_tube(
    *,
    initial_counts: tuple[int, int, int, int],
    maximum_depth: int,
    worker_count: int,
    checkpoint_path: str,
    fourth_tensor_ceiling: float,
) -> Any:
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        exact_infinite_length=True,
    )
    radius = context.physical_energy_radius
    scales = _effect_scales(context)
    checkpoint = Path(checkpoint_path)
    outcomes = _load_checkpoint(checkpoint)
    queue = deque(_initial_leaves(radius, initial_counts))
    completed_new = 0

    def enqueue_children(task: Any, outcome: dict[str, Any]) -> None:
        leaf_id, depth, bounds = task
        if (
            _outcome_passes(outcome, fourth_tensor_ceiling)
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

    if worker_count == 1:
        _initialize_worker_context()
        while queue:
            task = queue.popleft()
            prior = outcomes.get(_bounds_key(task[2]))
            if prior is not None:
                enqueue_children(task, prior)
                continue
            outcome = _evaluate_worker_task(task)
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
                f"{int(_outcome_passes(outcome, fourth_tensor_ceiling))} "
                f"queued={len(queue)} "
                "running=0 "
                f"elapsed={float(outcome['elapsed_seconds']):.2f}",
                flush=True,
            )
    else:
        executor = ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_initialize_worker_context,
        )
        futures = {}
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
                    f"{int(_outcome_passes(outcome, fourth_tensor_ceiling))} "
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

    def replay(bounds: tuple[tuple[float, float], ...]) -> Any:
        outcome = outcomes[_bounds_key(bounds)]
        if not outcome.get("ok", False):
            raise RuntimeError(str(outcome.get("error", "cell failed")))
        return _summary_from_outcome(outcome)

    return evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=replay,
        physical_energy_radius=radius,
        mixed_fourth_tensor_target=fourth_tensor_ceiling,
        quadratic_tensor_ceiling=fourth_tensor_ceiling,
        initial_counts=initial_counts,
        maximum_depth=maximum_depth,
        effect_scales=scales,
        budget_metric="total_frobenius",
    )


def _evaluate_full_report(
    *,
    exact_infinite_length: bool = True,
    initial_counts: tuple[int, int, int, int] = (
        CHAPTER5_LOW_BALL_DEFAULT_COUNTS
    ),
    maximum_depth: int = CHAPTER5_LOW_BALL_DEFAULT_MAXIMUM_DEPTH,
    lambda_domain_radius: float = CHAPTER5_LOW_BALL_LAMBDA_DOMAIN_RADIUS,
    worker_count: int = CHAPTER5_LOW_BALL_DEFAULT_WORKERS,
    checkpoint_path: str = CHAPTER5_LOW_BALL_DEFAULT_CHECKPOINT,
) -> Chapter5WLCArbLowBallTubeReport:
    if not exact_infinite_length:
        raise ValueError("the production projected atlas requires exact length")
    if checkpoint_path == CHAPTER5_LOW_BALL_DEFAULT_CHECKPOINT:
        load_chapter5_continuum_checkpoint_bundle()
    if lambda_domain_radius != CHAPTER5_LOW_BALL_LAMBDA_DOMAIN_RADIUS:
        raise ValueError(
            "lambda_domain_radius must match the certificate identifier"
        )
    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        exact_infinite_length=True,
    )
    target = evaluate_chapter5_wlc_hessian_fourth_ceiling(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
        center_cubic_frobenius_upper=(
            CHAPTER5_LOW_BALL_CENTER_CUBIC_FROBENIUS_UPPER
        ),
    )
    tube = _evaluate_parallel_tube(
        initial_counts=initial_counts,
        maximum_depth=maximum_depth,
        worker_count=worker_count,
        checkpoint_path=checkpoint_path,
        fourth_tensor_ceiling=target.maximum_uniform_fourth_response,
    )
    return assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=context.target_molecular_density,
        source_context_closed=context.closed,
        maximum_uniform_fourth_response=(target.maximum_uniform_fourth_response),
        low_response_variation_budget=target.low_response_variation_budget,
        center_cubic_certified=True,
        target_directed_rounding_closed=target.directed_rounding_closed,
        tube=tube,
        authoritative_source_evaluated=True,
    )


def _evaluate_smoke_report() -> Chapter5WLCArbLowBallTubeReport:
    tube = SimpleNamespace(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        initial_counts=(1, 1, 1, 1),
        maximum_depth=0,
        initial_retained_box_count=1,
        retained_leaf_count=1,
        failed_leaves=(),
        maximum_total_frobenius_upper=4.0,
        maximum_quadratic_tensor_eigenvalue=5.0,
        maximum_selected_budget_value=4.0,
        budget_metric="total_frobenius",
        total_tensor_budget_positive=True,
        cover_ledger_closed=True,
        every_retained_leaf_enclosed=True,
        aggregate_length_tail_enclosed=True,
        p2468_ball_tensor_tube_enclosed=True,
        closed=True,
    )
    target = evaluate_chapter5_wlc_hessian_fourth_ceiling(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
        center_cubic_frobenius_upper=(
            CHAPTER5_LOW_BALL_CENTER_CUBIC_FROBENIUS_UPPER
        ),
    )
    return assemble_chapter5_wlc_arb_low_ball_tube_report(
        target_molecular_density=2.365513476625477,
        source_context_closed=True,
        maximum_uniform_fourth_response=(target.maximum_uniform_fourth_response),
        low_response_variation_budget=target.low_response_variation_budget,
        center_cubic_certified=True,
        target_directed_rounding_closed=target.directed_rounding_closed,
        tube=tube,
        authoritative_source_evaluated=False,
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    def counts(value: str) -> tuple[int, int, int, int]:
        try:
            parsed = tuple(int(item) for item in value.split(","))
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "initial counts must be four comma-separated integers"
            ) from error
        if len(parsed) != 4 or any(item <= 0 for item in parsed):
            raise argparse.ArgumentTypeError(
                "initial counts must be four positive integers"
            )
        return parsed  # type: ignore[return-value]

    def nonnegative_integer(value: str) -> int:
        parsed = int(value)
        if parsed < 0:
            raise argparse.ArgumentTypeError(
                "maximum depth must be nonnegative"
            )
        return parsed

    def positive_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed) or parsed <= 0.0:
            raise argparse.ArgumentTypeError(
                "lambda domain radius must be positive"
            )
        return parsed

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--exact-infinite-length", action="store_true")
    parser.add_argument(
        "--initial-counts",
        type=counts,
        default=CHAPTER5_LOW_BALL_DEFAULT_COUNTS,
    )
    parser.add_argument(
        "--maximum-depth",
        type=nonnegative_integer,
        default=CHAPTER5_LOW_BALL_DEFAULT_MAXIMUM_DEPTH,
    )
    parser.add_argument(
        "--lambda-domain-radius",
        type=positive_float,
        default=CHAPTER5_LOW_BALL_LAMBDA_DOMAIN_RADIUS,
    )
    parser.add_argument(
        "--workers",
        type=nonnegative_integer,
        default=CHAPTER5_LOW_BALL_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER5_LOW_BALL_DEFAULT_CHECKPOINT,
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter5WLCArbLowBallTubeReport] | None = None,
) -> int:
    arguments = _arguments(argv)
    try:
        if evaluator is not None:
            report = evaluator()
        elif arguments.mode == "full":
            report = _evaluate_full_report(
                exact_infinite_length=arguments.exact_infinite_length,
                initial_counts=arguments.initial_counts,
                maximum_depth=arguments.maximum_depth,
                lambda_domain_radius=arguments.lambda_domain_radius,
                worker_count=arguments.workers,
                checkpoint_path=arguments.checkpoint,
            )
        else:
            report = _evaluate_smoke_report()
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"check=failed: {error}")
        return 1
    expected_authoritative = arguments.mode == "full" and evaluator is None
    print(f"mode={arguments.mode}")
    print(
        "exact_infinite_length="
        f"{str(arguments.exact_infinite_length).lower()}"
    )
    print(
        "initial_counts="
        + ",".join(str(value) for value in report.initial_counts)
    )
    print(f"maximum_depth={report.maximum_depth}")
    print(f"target_molecular_density={report.target_molecular_density:.15g}")
    print(f"physical_energy_radius={report.physical_energy_radius:.15g}")
    print(
        "maximum_uniform_fourth_response="
        f"{report.maximum_uniform_fourth_response:.15g}"
    )
    print(f"retained_leaf_count={report.retained_leaf_count}")
    print(f"failed_leaf_count={report.failed_leaf_count}")
    for index, reason in enumerate(report.failed_leaf_reasons):
        print(f"failed_leaf_{index}_reason={reason}")
    print(
        "maximum_quadratic_tensor_eigenvalue="
        f"{report.maximum_quadratic_tensor_eigenvalue:.15g}"
    )
    print(f"budget_metric={report.budget_metric}")
    print(
        "maximum_selected_budget_value="
        f"{report.maximum_selected_budget_value:.15g}"
    )
    print(
        "center_cubic_certified="
        f"{str(report.center_cubic_certified).lower()}"
    )
    print(
        "total_hessian_variation_upper="
        f"{report.total_hessian_variation_upper:.15g}"
    )
    print(
        "remaining_variation_margin_lower="
        f"{report.remaining_variation_margin_lower:.15g}"
    )
    print(
        "hessian_variation_certified="
        f"{str(report.hessian_variation_certified).lower()}"
    )
    print(
        "finite_p2468_ball_certified="
        f"{str(report.finite_p2468_ball_certified).lower()}"
    )
    print(
        "authoritative_source_evaluated="
        f"{str(report.authoritative_source_evaluated).lower()}"
    )
    print(
        "continuum_source_enclosed=" f"{str(report.continuum_source_enclosed).lower()}"
    )
    print("continuum_coercivity=" f"{str(report.continuum_coercivity).lower()}")
    if not report.closed or (
        expected_authoritative and not report.authoritative_source_evaluated
    ):
        print(f"check=failed: {report.status}")
        return 1
    print("check=passed: Chapter 5 P2--P8 ball tube enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
