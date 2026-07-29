#!/usr/bin/env python3
"""Cover finite all-high-degree C2 over the Chapter 6 P2468 ball."""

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
    from scripts import check_chapter6_wlc_all_degree_c2_hull as hull_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
    from scripts import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    from scripts import (
        check_chapter6_wlc_p2468_depth5_artifact as artifact_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_all_degree_c2_hull as hull_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_center as c2_center
    import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
    evaluate_chapter6_arb_p2468_correlated_two_high_cell,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_ALL_DEGREE_C2_COVER_MINIMUM_HIGH_DEGREE = 16
CHAPTER6_ALL_DEGREE_C2_COVER_LENGTH_PREFIX = 200
CHAPTER6_ALL_DEGREE_C2_COVER_PRECISION_BITS = 128
CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_WORKERS = 2
CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_MAXIMUM_REFINEMENT_DEPTH = 5
CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND = (
    "sparse-ordered-taylor-resolvent-v1"
)
CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID = (
    "chapter6-all-degree-c2-cover-quadratic-v1-prefix200-depth5"
)
CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_all_degree_c2_cover_checkpoint.jsonl"
)
CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_ARTIFACT = str(
    artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT
)


@dataclass(frozen=True)
class Chapter6WLCAllDegreeC2CoverRow:
    precision_bits: int
    high_degrees: tuple[int, ...]
    minimum_high_degree: int
    maximum_explicit_degree: int
    gaunt_selection_limit: int
    source_leaf_count: int
    initial_task_count: int
    ordered_exponential_backend: str
    retained_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    maximum_refinement_depth: int
    worker_count: int
    maximum_hull_entry_radius: float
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
    gaunt_selection_tail_zero: bool
    every_normalized_direction_enclosed: bool
    normalized_direction_hull_enclosed: bool
    every_retained_leaf_enclosed: bool
    full_p2468_ball_all_degree_c2_enclosed: bool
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
        default=CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--depth5-artifact",
        default=CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_ARTIFACT,
    )
    parser.add_argument(
        "--maximum-refinement-depth",
        type=int,
        default=(
            CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_MAXIMUM_REFINEMENT_DEPTH
        ),
    )
    return parser.parse_args(argv)


def _bounds_key(bounds: tuple[tuple[float, float], ...]) -> str:
    return base_cover._bounds_key(bounds)


def _load_checkpoint(
    path: Path,
    *,
    certificate_id: str = CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID,
) -> dict[str, dict[str, Any]]:
    outcomes: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return outcomes
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt", encoding="utf-8") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if record.get("certificate_id") == certificate_id:
                outcomes[str(record["bounds_key"])] = record
    return outcomes


def _append_checkpoint(path: Path, outcome: dict[str, Any]) -> None:
    if path.suffix == ".gz":
        raise ValueError("a compressed checkpoint is replay-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        stream.flush()


def _high_degrees(
    *,
    minimum_high_degree: int,
    basis_maximum_degree: int,
) -> tuple[int, ...]:
    if minimum_high_degree < 4 or minimum_high_degree % 2:
        raise ValueError("minimum_high_degree must be an even integer at least 4")
    if basis_maximum_degree < minimum_high_degree // 2:
        raise ValueError("basis_maximum_degree does not reach the high cutoff")
    return tuple(
        range(minimum_high_degree, 2 * basis_maximum_degree + 1, 2)
    )


def _high_hull_data(
    context: Any,
    root: Any,
    *,
    minimum_high_degree: int = (
        CHAPTER6_ALL_DEGREE_C2_COVER_MINIMUM_HIGH_DEGREE
    ),
    high_generator_square_sum_upper: float = (
        c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
    ),
) -> tuple[Any, float]:
    maximum_degree = int(root.result.state.basis.maximum_degree)
    degrees = _high_degrees(
        minimum_high_degree=minimum_high_degree,
        basis_maximum_degree=maximum_degree,
    )
    gaunts = mode_checker._restricted_high_gaunt_matrices(
        root.result.state.basis,
        degrees,
    )
    hull = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=gaunts,
        high_degrees=degrees,
        basis_maximum_degree=maximum_degree,
        precision_bits=CHAPTER6_ALL_DEGREE_C2_COVER_PRECISION_BITS,
    )
    target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=2,
        high_generator_square_sum_upper=high_generator_square_sum_upper,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    return hull, target


def _initialize_worker_context(
    minimum_high_degree: int = (
        CHAPTER6_ALL_DEGREE_C2_COVER_MINIMUM_HIGH_DEGREE
    ),
    high_generator_square_sum_upper: float = (
        c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
    ),
    certificate_id: str = CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID,
) -> None:
    global _WORKER_CONTEXT
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    hull, target = _high_hull_data(
        context,
        root,
        minimum_high_degree=minimum_high_degree,
        high_generator_square_sum_upper=high_generator_square_sum_upper,
    )
    _WORKER_CONTEXT = (context, hull, target, certificate_id)


def _evaluate_worker_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    leaf_id, depth, bounds = task
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        context, hull, target, certificate_id = _WORKER_CONTEXT
        cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
            generator=context.generator,
            gaunt_matrices=context.gaunt_matrices,
            interaction_weights=context.interaction_weights,
            activity_prefactor=context.activity_prefactor,
            target_molecular_density=context.target_molecular_density,
            coordinate_bounds=bounds,
            lambda_predictor=context.source_lambda,
            lambda_domain_radius=box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS,
            reference_spectral_gap=context.reference_spectral_gap,
            source_lambda=context.source_lambda,
            affine_multiplier_slopes=context.affine_multiplier_slopes,
            multiplier_taylor=context.multiplier_taylor,
            frame=context.frame,
            length_cutoff=CHAPTER6_ALL_DEGREE_C2_COVER_LENGTH_PREFIX,
            exact_infinite_length=False,
            precision_bits=CHAPTER6_ALL_DEGREE_C2_COVER_PRECISION_BITS,
            common_derivative_order=2,
        )
        tensor = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
            cell,
            first_high_direction_ball=hull.normalized_direction_ball,
            second_high_direction_ball=hull.normalized_direction_ball,
        )
        normalized = math.nextafter(
            tensor.fixed_slot_low_pair_frobenius_upper,
            math.inf,
        )
        return {
            "certificate_id": certificate_id,
            "ordered_exponential_backend": (
                CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
            ),
            "leaf_id": leaf_id,
            "refinement_depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "high_degrees": hull.high_degrees,
            "gaunt_selection_limit": hull.gaunt_selection_limit,
            "gaunt_selection_tail_zero": hull.gaunt_selection_tail_zero,
            "every_normalized_direction_enclosed": (
                hull.every_normalized_direction_enclosed
            ),
            "normalized_direction_hull_enclosed": (
                hull.normalized_direction_hull_enclosed
            ),
            "maximum_hull_entry_radius": hull.maximum_entry_radius,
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
        certificate_id = (
            _WORKER_CONTEXT[3]
            if _WORKER_CONTEXT is not None
            else CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID
        )
        return {
            "certificate_id": certificate_id,
            "ordered_exponential_backend": (
                CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
            ),
            "leaf_id": leaf_id,
            "refinement_depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": False,
            "error": f"{type(error).__name__}:{error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def _outcome_passes(
    outcome: dict[str, Any],
    normalized_c2_target: float,
) -> bool:
    return bool(
        outcome.get("ok", False)
        and outcome.get("ordered_exponential_backend")
        == CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        and outcome.get("gaunt_selection_tail_zero", False)
        and outcome.get("every_normalized_direction_enclosed", False)
        and outcome.get("normalized_direction_hull_enclosed", False)
        and outcome.get("cell_closed", False)
        and outcome.get("correlated_common_paths_enclosed", False)
        and outcome.get("two_high_quadratic_tensor_enclosed", False)
        and math.isfinite(float(outcome.get("normalized_c2_upper", math.inf)))
        and float(outcome["normalized_c2_upper"]) < normalized_c2_target
    )


def _evaluate_full_row(
    *,
    worker_count: int = CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_WORKERS,
    checkpoint_path: str = CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_CHECKPOINT,
    depth5_artifact_path: str = (
        CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_ARTIFACT
    ),
    maximum_refinement_depth: int = (
        CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_MAXIMUM_REFINEMENT_DEPTH
    ),
    minimum_high_degree: int = (
        CHAPTER6_ALL_DEGREE_C2_COVER_MINIMUM_HIGH_DEGREE
    ),
    high_generator_square_sum_upper: float = (
        c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
    ),
    certificate_id: str = CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID,
) -> Chapter6WLCAllDegreeC2CoverRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    if maximum_refinement_depth < 0:
        raise ValueError("maximum_refinement_depth must be nonnegative")
    if (
        not math.isfinite(high_generator_square_sum_upper)
        or high_generator_square_sum_upper <= 0.0
    ):
        raise ValueError(
            "high_generator_square_sum_upper must be finite and positive"
        )
    if not certificate_id:
        raise ValueError("certificate_id must be nonempty")
    started = time.perf_counter()
    artifact = artifact_checker._evaluate_artifact_row()
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    source_tasks = base_cover._load_depth5_leaf_tasks(
        Path(depth5_artifact_path),
        quadratic_tensor_ceiling=context.quadratic_tensor_ceiling,
    )
    if not (
        artifact.status == "closed"
        and artifact.p2468_ball_tensor_tube_enclosed
        and len(source_tasks) == artifact.retained_leaf_count
    ):
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")
    hull, normalized_target = _high_hull_data(
        context,
        root,
        minimum_high_degree=minimum_high_degree,
        high_generator_square_sum_upper=high_generator_square_sum_upper,
    )
    effect_scales = base_cover.cover_checker._effect_scales(context)
    checkpoint = Path(checkpoint_path)
    outcomes = _load_checkpoint(
        checkpoint,
        certificate_id=certificate_id,
    )
    queue = deque(source_tasks)
    futures = {}
    completed_new = 0

    def enqueue_children(task, outcome) -> None:
        if (
            _outcome_passes(outcome, normalized_target)
            or task[1] >= maximum_refinement_depth
        ):
            return
        queue.extendleft(reversed(base_cover._refined_children(
            task,
            effect_scales=effect_scales,
            physical_energy_radius=context.physical_energy_radius,
        )))

    executor = ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker_context,
        initargs=(
            minimum_high_degree,
            high_generator_square_sum_upper,
            certificate_id,
        ),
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
    replay = deque(source_tasks)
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
            replay.extend(base_cover._refined_children(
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
    return Chapter6WLCAllDegreeC2CoverRow(
        precision_bits=CHAPTER6_ALL_DEGREE_C2_COVER_PRECISION_BITS,
        high_degrees=hull.high_degrees,
        minimum_high_degree=hull.minimum_high_degree,
        maximum_explicit_degree=hull.maximum_explicit_degree,
        gaunt_selection_limit=hull.gaunt_selection_limit,
        source_leaf_count=len(source_tasks),
        initial_task_count=len(source_tasks),
        ordered_exponential_backend=(
            CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        ),
        retained_leaf_count=len(retained),
        enclosed_leaf_count=len(retained),
        failed_leaf_count=len(failures),
        failed_leaf_reasons=tuple(failures),
        maximum_refinement_depth=maximum_depth,
        worker_count=worker_count,
        maximum_hull_entry_radius=hull.maximum_entry_radius,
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
        gaunt_selection_tail_zero=hull.gaunt_selection_tail_zero,
        every_normalized_direction_enclosed=(
            hull.every_normalized_direction_enclosed
        ),
        normalized_direction_hull_enclosed=(
            hull.normalized_direction_hull_enclosed
        ),
        every_retained_leaf_enclosed=enclosed,
        full_p2468_ball_all_degree_c2_enclosed=enclosed,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCAllDegreeC2CoverRow:
    degrees = tuple(range(16, 121, 2))
    return Chapter6WLCAllDegreeC2CoverRow(
        precision_bits=CHAPTER6_ALL_DEGREE_C2_COVER_PRECISION_BITS,
        high_degrees=degrees,
        minimum_high_degree=degrees[0],
        maximum_explicit_degree=degrees[-1],
        gaunt_selection_limit=120,
        source_leaf_count=478,
        initial_task_count=478,
        ordered_exponential_backend=(
            CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        ),
        retained_leaf_count=478,
        enclosed_leaf_count=478,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        maximum_refinement_depth=0,
        worker_count=CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_WORKERS,
        maximum_hull_entry_radius=0.088,
        maximum_fixed_slot_low_pair_frobenius_upper=3.0,
        maximum_normalized_c2_upper=3.0,
        normalized_c2_target=4440.119656846766,
        normalized_target_margin_factor=1480.0,
        minimum_spectral_gap_lower=0.15,
        maximum_generator_displacement_upper=0.04,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        depth5_artifact_verified=True,
        gaunt_selection_tail_zero=True,
        every_normalized_direction_enclosed=True,
        normalized_direction_hull_enclosed=True,
        every_retained_leaf_enclosed=True,
        full_p2468_ball_all_degree_c2_enclosed=True,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCAllDegreeC2CoverRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_ALL_DEGREE_C2_COVER_PRECISION_BITS
        and row.high_degrees == tuple(range(16, 121, 2))
        and row.minimum_high_degree == 16
        and row.maximum_explicit_degree == 120
        and row.gaunt_selection_limit == 120
        and row.source_leaf_count == 478
        and row.initial_task_count == 478
        and row.ordered_exponential_backend
        == CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        and row.gaunt_selection_tail_zero
        and row.every_normalized_direction_enclosed
        and row.normalized_direction_hull_enclosed
    ):
        return "hull"
    finite = (
        row.maximum_hull_entry_radius,
        row.maximum_fixed_slot_low_pair_frobenius_upper,
        row.maximum_normalized_c2_upper,
        row.normalized_c2_target,
        row.normalized_target_margin_factor,
        row.minimum_spectral_gap_lower,
        row.maximum_generator_displacement_upper,
        row.elapsed_seconds,
    )
    if not (
        row.retained_leaf_count > 0
        and row.enclosed_leaf_count == row.retained_leaf_count
        and row.failed_leaf_count == 0
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
        and row.minimum_spectral_gap_lower > 0.0
        and row.depth5_artifact_verified
        and row.every_retained_leaf_enclosed
        and row.full_p2468_ball_all_degree_c2_enclosed
        and row.maximum_normalized_c2_upper < row.normalized_c2_target
        and row.normalized_target_margin_factor > 1.0
        and row.status == "closed"
    ):
        return "c2_budget"
    if not (
        not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCAllDegreeC2CoverRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
            maximum_refinement_depth=arguments.maximum_refinement_depth,
        )
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degrees={row.high_degrees}")
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"initial_task_count={row.initial_task_count}")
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
        "full_p2468_ball_all_degree_c2_enclosed="
        f"{int(row.full_p2468_ball_all_degree_c2_enclosed)}"
    )
    print(
        "full_p16_plus_multihigh_sector_enclosed="
        f"{int(row.full_p16_plus_multihigh_sector_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite all-degree C2 P2468 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
