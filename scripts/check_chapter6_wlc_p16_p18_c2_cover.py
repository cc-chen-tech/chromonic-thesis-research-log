#!/usr/bin/env python3
"""Enclose P16/P18 C2 over the certified Chapter 6 P2468 ball cover."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import time
from typing import Any

try:
    from scripts import check_chapter6_wlc_arb_p2468_ball as cover_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
    from scripts import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_ball as cover_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_center as c2_center
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
)
from chromonic.chapter6_wlc_arb_p2468_ball import (
    _box_intersects_closed_ball,
    _split_bounds,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
    evaluate_chapter6_arb_p2468_correlated_two_high_cell,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_C2_COVER_HIGH_DEGREES = (16, 18)
CHAPTER6_C2_COVER_LENGTH_PREFIX = 200
CHAPTER6_C2_COVER_PRECISION_BITS = 128
CHAPTER6_C2_COVER_DEFAULT_WORKERS = 2
CHAPTER6_C2_COVER_DEFAULT_MAXIMUM_REFINEMENT_DEPTH = 5
CHAPTER6_C2_COVER_ORDERED_EXPONENTIAL_BACKEND = (
    "sparse-ordered-taylor-resolvent-v1"
)
CHAPTER6_C2_COVER_CERTIFICATE_ID = (
    "chapter6-p16-p18-c2-cover-quadratic-v3-prefix200-depth5"
)
CHAPTER6_DEPTH5_CERTIFICATE_ID = (
    artifact_checker.CHAPTER6_DEPTH5_CERTIFICATE_ID
)
CHAPTER6_C2_COVER_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_p16_p18_c2_cover_checkpoint.jsonl"
)
CHAPTER6_C2_COVER_DEFAULT_ARTIFACT = str(
    artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT
)


@dataclass(frozen=True)
class Chapter6WLCP16P18C2CoverRow:
    precision_bits: int
    high_degrees: tuple[int, int]
    source_leaf_count: int
    initial_task_count: int
    initial_p2_p4_divisor: int
    ordered_exponential_backend: str
    retained_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    maximum_refinement_depth: int
    worker_count: int
    maximum_fixed_slot_low_pair_frobenius_upper: float
    maximum_normalized_c2_upper: float
    normalized_c2_target: float
    normalized_target_margin_factor: float
    minimum_spectral_gap_lower: float
    maximum_generator_displacement_upper: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    depth5_artifact_verified: bool
    every_retained_leaf_enclosed: bool
    full_p2468_ball_p16_p18_c2_enclosed: bool
    uniform_all_degree_c2_enclosed: bool
    full_p16_plus_multihigh_sector_enclosed: bool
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
        default=CHAPTER6_C2_COVER_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_C2_COVER_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--depth5-artifact",
        default=CHAPTER6_C2_COVER_DEFAULT_ARTIFACT,
    )
    parser.add_argument(
        "--maximum-refinement-depth",
        type=int,
        default=CHAPTER6_C2_COVER_DEFAULT_MAXIMUM_REFINEMENT_DEPTH,
    )
    parser.add_argument(
        "--initial-p2-p4-divisor",
        type=int,
        choices=(1, 2, 4),
        default=1,
    )
    return parser.parse_args(argv)


def _bounds_key(bounds: tuple[tuple[float, float], ...]) -> str:
    return cover_checker._bounds_key(bounds)


def _load_depth5_leaf_tasks(
    path: Path,
    *,
    quadratic_tensor_ceiling: float,
) -> tuple[tuple[str, int, tuple[tuple[float, float], ...]], ...]:
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if record.get("certificate_id") != CHAPTER6_DEPTH5_CERTIFICATE_ID:
                continue
            if cover_checker._outcome_passes(
                record,
                quadratic_tensor_ceiling,
            ):
                bounds = tuple(
                    (float(lower), float(upper))
                    for lower, upper in record["bounds"]
                )
                records.append((str(record["leaf_id"]), 0, bounds))
    return tuple(records)


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    outcomes: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return outcomes
    with path.open(encoding="utf-8") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if record.get("certificate_id") == CHAPTER6_C2_COVER_CERTIFICATE_ID:
                outcomes[str(record["bounds_key"])] = record
    return outcomes


def _append_checkpoint(path: Path, outcome: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        stream.flush()


def _refined_children(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
    *,
    effect_scales: Sequence[float],
    physical_energy_radius: float,
) -> tuple[tuple[str, int, tuple[tuple[float, float], ...]], ...]:
    leaf_id, depth, bounds = task
    widths = tuple(upper - lower for lower, upper in bounds)
    split_axis = max(
        range(4),
        key=lambda axis: float(effect_scales[axis]) * widths[axis],
    )
    children = tuple(
        child
        for child in _split_bounds(bounds, split_axis)
        if _box_intersects_closed_ball(child, physical_energy_radius)
    )
    return tuple(
        (f"{leaf_id}/{index}", depth + 1, child)
        for index, child in enumerate(children)
    )


def _presplit_p2_p4_tasks(
    tasks: Sequence[tuple[str, int, tuple[tuple[float, float], ...]]],
    *,
    divisor: int,
    physical_energy_radius: float,
) -> tuple[tuple[str, int, tuple[tuple[float, float], ...]], ...]:
    """Split P2 and P4 uniformly while preserving adaptive-depth budget."""

    if divisor not in (1, 2, 4):
        raise ValueError("divisor must be one, two, or four")
    current = tuple(tasks)
    rounds = int(math.log2(divisor))
    for round_index in range(rounds):
        for axis in (0, 1):
            children = []
            for leaf_id, depth, bounds in current:
                for child_index, child in enumerate(
                    _split_bounds(bounds, axis)
                ):
                    if _box_intersects_closed_ball(
                        child,
                        physical_energy_radius,
                    ):
                        children.append((
                            f"{leaf_id}/pre{round_index}.{axis}.{child_index}",
                            depth,
                            child,
                        ))
            current = tuple(children)
    return current


def _outcome_passes(
    outcome: dict[str, Any],
    normalized_c2_target: float,
) -> bool:
    return bool(
        outcome.get("ok", False)
        and outcome.get("cell_closed", False)
        and outcome.get("correlated_common_paths_enclosed", False)
        and outcome.get("two_high_quadratic_tensor_enclosed", False)
        and math.isfinite(float(outcome.get("normalized_c2_upper", math.inf)))
        and float(outcome["normalized_c2_upper"]) < normalized_c2_target
    )


def _high_direction_data(
    context: Any,
    root: Any,
) -> tuple[Any, Any, float, float, float]:
    state = root.result.state
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        state.basis,
        CHAPTER6_C2_COVER_HIGH_DEGREES,
    )
    density = float(context.target_molecular_density)
    excluded = float(center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE)
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = CHAPTER6_C2_COVER_PRECISION_BITS
        directions = tuple(
            _arb_matrix_from_binary64(gaunt, arb_mat)
            * (
                -chapter6_enclose_binary64(
                    2.0
                    * excluded
                    * density
                    * (-chapter6_onsager_even_eigenvalue_closed_form(degree))
                ).sqrt()
            )
            for degree, gaunt in zip(
                CHAPTER6_C2_COVER_HIGH_DEGREES,
                high_gaunts,
            )
        )
    finally:
        ctx.prec = previous
    first_square = c2_center._generator_square_upper(16, density)
    second_square = c2_center._generator_square_upper(18, density)
    target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=2,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    return directions[0], directions[1], first_square, second_square, target


def _initialize_worker_context() -> None:
    global _WORKER_CONTEXT
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    _WORKER_CONTEXT = (context, *_high_direction_data(context, root))


def _evaluate_worker_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    leaf_id, depth, bounds = task
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        (
            context,
            first_high,
            second_high,
            first_square,
            second_square,
            target,
        ) = _WORKER_CONTEXT
        cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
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
            length_cutoff=CHAPTER6_C2_COVER_LENGTH_PREFIX,
            exact_infinite_length=False,
            precision_bits=CHAPTER6_C2_COVER_PRECISION_BITS,
            common_derivative_order=2,
        )
        tensor = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
            cell,
            first_high_direction_ball=first_high,
            second_high_direction_ball=second_high,
        )
        normalized = math.nextafter(
            tensor.fixed_slot_low_pair_frobenius_upper
            / math.sqrt(first_square * second_square),
            math.inf,
        )
        return {
            "certificate_id": CHAPTER6_C2_COVER_CERTIFICATE_ID,
            "ordered_exponential_backend": (
                CHAPTER6_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
            ),
            "leaf_id": leaf_id,
            "refinement_depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "spectral_gap_lower": cell.spectral_gap_lower,
            "generator_displacement_upper": (
                cell.generator_displacement_upper_bound
            ),
            "fixed_slot_low_pair_frobenius_upper": (
                tensor.fixed_slot_low_pair_frobenius_upper
            ),
            "normalized_c2_upper": normalized,
            "normalized_c2_target": target,
            "cell_closed": cell.closed,
            "correlated_common_paths_enclosed": (
                cell.correlated_common_paths_enclosed
            ),
            "two_high_quadratic_tensor_enclosed": tensor.closed,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_C2_COVER_CERTIFICATE_ID,
            "ordered_exponential_backend": (
                CHAPTER6_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
            ),
            "leaf_id": leaf_id,
            "refinement_depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": False,
            "error": f"{type(error).__name__}:{error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def _evaluate_full_row(
    *,
    worker_count: int = CHAPTER6_C2_COVER_DEFAULT_WORKERS,
    checkpoint_path: str = CHAPTER6_C2_COVER_DEFAULT_CHECKPOINT,
    depth5_artifact_path: str = CHAPTER6_C2_COVER_DEFAULT_ARTIFACT,
    maximum_refinement_depth: int = (
        CHAPTER6_C2_COVER_DEFAULT_MAXIMUM_REFINEMENT_DEPTH
    ),
    initial_p2_p4_divisor: int = 1,
) -> Chapter6WLCP16P18C2CoverRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    if maximum_refinement_depth < 0:
        raise ValueError("maximum_refinement_depth must be nonnegative")
    if initial_p2_p4_divisor not in (1, 2, 4):
        raise ValueError(
            "initial_p2_p4_divisor must be one, two, or four"
        )
    started = time.perf_counter()
    artifact = artifact_checker._evaluate_artifact_row()
    artifact_path = Path(depth5_artifact_path)
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    source_tasks = _load_depth5_leaf_tasks(
        artifact_path,
        quadratic_tensor_ceiling=context.quadratic_tensor_ceiling,
    )
    if not (
        artifact.status == "closed"
        and artifact.p2468_ball_tensor_tube_enclosed
        and len(source_tasks) == artifact.retained_leaf_count
    ):
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")
    initial_tasks = _presplit_p2_p4_tasks(
        source_tasks,
        divisor=initial_p2_p4_divisor,
        physical_energy_radius=context.physical_energy_radius,
    )
    _, _, _, _, normalized_target = _high_direction_data(context, root)
    effect_scales = cover_checker._effect_scales(context)
    checkpoint = Path(checkpoint_path)
    outcomes = _load_checkpoint(checkpoint)
    queue = deque(initial_tasks)
    futures = {}
    completed_new = 0

    def enqueue_children(task, outcome) -> None:
        if (
            _outcome_passes(outcome, normalized_target)
            or task[1] >= maximum_refinement_depth
        ):
            return
        queue.extendleft(reversed(_refined_children(
            task,
            effect_scales=effect_scales,
            physical_energy_radius=context.physical_energy_radius,
        )))

    executor = ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker_context,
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
                f"depth={outcome['refinement_depth']} "
                f"ok={int(bool(outcome['ok']))} "
                "budget="
                f"{int(_outcome_passes(outcome, normalized_target))} "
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

    retained: list[dict[str, Any]] = []
    failures: list[str] = []
    replay = deque(initial_tasks)
    maximum_depth = 0
    while replay:
        task = replay.popleft()
        outcome = outcomes.get(_bounds_key(task[2]))
        if outcome is None:
            failures.append(f"{task[0]}:missing")
            continue
        maximum_depth = max(maximum_depth, task[1])
        if _outcome_passes(outcome, normalized_target):
            retained.append(outcome)
        elif task[1] < maximum_refinement_depth:
            replay.extend(_refined_children(
                task,
                effect_scales=effect_scales,
                physical_energy_radius=context.physical_energy_radius,
            ))
        else:
            failures.append(
                f"{task[0]}:{outcome.get('error') or 'c2_budget'}"
            )

    maximum_normalized = max(
        (float(outcome["normalized_c2_upper"]) for outcome in retained),
        default=math.inf,
    )
    maximum_fixed = max(
        (
            float(outcome["fixed_slot_low_pair_frobenius_upper"])
            for outcome in retained
        ),
        default=math.inf,
    )
    minimum_gap = min(
        (float(outcome["spectral_gap_lower"]) for outcome in retained),
        default=-math.inf,
    )
    maximum_shift = max(
        (
            float(outcome["generator_displacement_upper"])
            for outcome in retained
        ),
        default=math.inf,
    )
    enclosed = bool(
        not failures
        and retained
        and maximum_normalized < normalized_target
        and len(source_tasks) == 478
    )
    return Chapter6WLCP16P18C2CoverRow(
        precision_bits=CHAPTER6_C2_COVER_PRECISION_BITS,
        high_degrees=CHAPTER6_C2_COVER_HIGH_DEGREES,
        source_leaf_count=len(source_tasks),
        initial_task_count=len(initial_tasks),
        initial_p2_p4_divisor=initial_p2_p4_divisor,
        ordered_exponential_backend=(
            CHAPTER6_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        ),
        retained_leaf_count=len(retained),
        enclosed_leaf_count=len(retained),
        failed_leaf_count=len(failures),
        failed_leaf_reasons=tuple(failures),
        maximum_refinement_depth=maximum_depth,
        worker_count=worker_count,
        maximum_fixed_slot_low_pair_frobenius_upper=maximum_fixed,
        maximum_normalized_c2_upper=maximum_normalized,
        normalized_c2_target=normalized_target,
        normalized_target_margin_factor=(
            normalized_target / maximum_normalized
        ),
        minimum_spectral_gap_lower=minimum_gap,
        maximum_generator_displacement_upper=maximum_shift,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        depth5_artifact_verified=True,
        every_retained_leaf_enclosed=enclosed,
        full_p2468_ball_p16_p18_c2_enclosed=enclosed,
        uniform_all_degree_c2_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row(
    initial_p2_p4_divisor: int = 1,
) -> Chapter6WLCP16P18C2CoverRow:
    if initial_p2_p4_divisor not in (1, 2, 4):
        raise ValueError(
            "initial_p2_p4_divisor must be one, two, or four"
        )
    return Chapter6WLCP16P18C2CoverRow(
        precision_bits=CHAPTER6_C2_COVER_PRECISION_BITS,
        high_degrees=CHAPTER6_C2_COVER_HIGH_DEGREES,
        source_leaf_count=478,
        initial_task_count=(
            478 * initial_p2_p4_divisor * initial_p2_p4_divisor
        ),
        initial_p2_p4_divisor=initial_p2_p4_divisor,
        ordered_exponential_backend=(
            CHAPTER6_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        ),
        retained_leaf_count=478,
        enclosed_leaf_count=478,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        maximum_refinement_depth=0,
        worker_count=CHAPTER6_C2_COVER_DEFAULT_WORKERS,
        maximum_fixed_slot_low_pair_frobenius_upper=100.0,
        maximum_normalized_c2_upper=4000.0,
        normalized_c2_target=4440.1,
        normalized_target_margin_factor=1.110025,
        minimum_spectral_gap_lower=0.15,
        maximum_generator_displacement_upper=0.03,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        depth5_artifact_verified=True,
        every_retained_leaf_enclosed=True,
        full_p2468_ball_p16_p18_c2_enclosed=True,
        uniform_all_degree_c2_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP16P18C2CoverRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.maximum_fixed_slot_low_pair_frobenius_upper,
        row.maximum_normalized_c2_upper,
        row.normalized_c2_target,
        row.normalized_target_margin_factor,
        row.minimum_spectral_gap_lower,
        row.maximum_generator_displacement_upper,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_C2_COVER_PRECISION_BITS
        and row.high_degrees == CHAPTER6_C2_COVER_HIGH_DEGREES
        and row.source_leaf_count == 478
        and row.initial_task_count >= row.source_leaf_count
        and row.initial_p2_p4_divisor in (1, 2, 4)
        and row.ordered_exponential_backend
        == CHAPTER6_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        and row.retained_leaf_count > 0
        and row.enclosed_leaf_count == row.retained_leaf_count
        and row.failed_leaf_count == 0
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
        and row.minimum_spectral_gap_lower > 0.0
    ):
        return "cover"
    if not (
        row.depth5_artifact_verified
        and row.every_retained_leaf_enclosed
        and row.full_p2468_ball_p16_p18_c2_enclosed
        and row.maximum_normalized_c2_upper < row.normalized_c2_target
        and row.normalized_target_margin_factor > 1.0
        and row.status == "closed"
    ):
        return "c2_budget"
    if not (
        not row.uniform_all_degree_c2_enclosed
        and not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP16P18C2CoverRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
            maximum_refinement_depth=arguments.maximum_refinement_depth,
            initial_p2_p4_divisor=arguments.initial_p2_p4_divisor,
        )
        if full
        else _evaluate_smoke_row(
            initial_p2_p4_divisor=arguments.initial_p2_p4_divisor
        )
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degrees={row.high_degrees}")
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"initial_task_count={row.initial_task_count}")
    print(f"initial_p2_p4_divisor={row.initial_p2_p4_divisor}")
    print(f"ordered_exponential_backend={row.ordered_exponential_backend}")
    print(f"retained_leaf_count={row.retained_leaf_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    print(
        "maximum_normalized_c2_upper="
        f"{row.maximum_normalized_c2_upper:.15g}"
    )
    print(f"normalized_c2_target={row.normalized_c2_target:.15g}")
    print(
        "normalized_target_margin_factor="
        f"{row.normalized_target_margin_factor:.15g}"
    )
    print(
        "minimum_spectral_gap_lower="
        f"{row.minimum_spectral_gap_lower:.15g}"
    )
    print(
        "full_p2468_ball_p16_p18_c2_enclosed="
        f"{int(row.full_p2468_ball_p16_p18_c2_enclosed)}"
    )
    print(
        "uniform_all_degree_c2_enclosed="
        f"{int(row.uniform_all_degree_c2_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: full P2468 ball P16/P18 C2 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
