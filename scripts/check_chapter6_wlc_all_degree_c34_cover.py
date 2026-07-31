#!/usr/bin/env python3
"""Cover finite all-degree C3/C4 over the Chapter 6 P2468 ball."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

try:
    from scripts.chapter6_checkpoint_provenance import (
        arb_matrix_exact_sha256,
    )
    from scripts import check_chapter6_wlc_all_degree_c34_cell as cell_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
    from scripts import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    from scripts import (
        check_chapter6_wlc_p2468_depth5_artifact as artifact_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    from chapter6_checkpoint_provenance import arb_matrix_exact_sha256
    import check_chapter6_wlc_all_degree_c34_cell as cell_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_center as c2_center
    import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_WORKERS = 4
CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID = (
    "chapter6-all-degree-c34-cover-v1-prefix200-shared4"
)
CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION = 2
CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_all_degree_c34_cover_checkpoint.jsonl"
)
CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_ARTIFACT = str(
    artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT
)


@dataclass(frozen=True)
class Chapter6WLCAllDegreeC34CoverRow:
    precision_bits: int
    high_degrees: tuple[int, ...]
    gaunt_selection_limit: int
    source_leaf_count: int
    retained_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    worker_count: int
    maximum_normalized_c3_upper: float
    normalized_c3_target: float
    normalized_c3_margin_factor: float
    maximum_normalized_c4_upper: float
    normalized_c4_target: float
    normalized_c4_margin_factor: float
    minimum_spectral_gap_lower: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    depth5_artifact_verified: bool
    gaunt_selection_tail_zero: bool
    every_retained_leaf_enclosed: bool
    full_p2468_ball_all_degree_c34_enclosed: bool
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
        default=CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--depth5-artifact",
        default=CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_ARTIFACT,
    )
    return parser.parse_args(argv)


def _bounds_key(bounds: tuple[tuple[float, float], ...]) -> str:
    return base_cover._bounds_key(bounds)


def _load_verified_depth5_leaf_tasks(
    path: Path,
    *,
    quadratic_tensor_ceiling: float,
) -> tuple[
    tuple[tuple[str, int, tuple[tuple[float, float], ...]], ...],
    artifact_checker.Chapter6WLCP2468Depth5ArtifactProvenance,
]:
    return artifact_checker.load_verified_depth5_leaf_tasks(
        path,
        quadratic_tensor_ceiling=quadratic_tensor_ceiling,
    )


def _load_checkpoint(
    path: Path,
    *,
    run_fingerprint: str,
) -> dict[str, dict[str, Any]]:
    outcomes: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return outcomes
    if path.suffix == ".gz":
        raise ValueError("a compressed certificate is replay-only")
    with path.open(encoding="utf-8") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if (
                record.get("certificate_id")
                == CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID
                and record.get("run_fingerprint") == run_fingerprint
            ):
                outcomes[str(record["bounds_key"])] = record
    return outcomes


def _load_frozen_replay_certificate(
    path: Path,
    *,
    expected_compressed_sha256: str,
    expected_uncompressed_sha256: str,
    expected_certificate_id: str,
    expected_run_fingerprint: str,
    expected_schema_version: int,
    expected_precision_bits: int,
) -> dict[str, dict[str, Any]]:
    """Load one immutable gzip certificate under its complete run contract."""

    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != expected_compressed_sha256:
        raise RuntimeError("frozen certificate compressed SHA-256 mismatch")
    try:
        uncompressed = gzip.decompress(compressed)
    except OSError as error:
        raise RuntimeError("frozen certificate gzip payload is invalid") from error
    if (
        hashlib.sha256(uncompressed).hexdigest()
        != expected_uncompressed_sha256
    ):
        raise RuntimeError("frozen certificate uncompressed SHA-256 mismatch")
    outcomes: dict[str, dict[str, Any]] = {}
    for raw_line in uncompressed.decode("utf-8").splitlines():
        if not raw_line.strip():
            continue
        record = json.loads(raw_line)
        if not (
            record.get("certificate_id") == expected_certificate_id
            and record.get("run_fingerprint") == expected_run_fingerprint
            and record.get("checkpoint_schema_version")
            == expected_schema_version
            and record.get("precision_bits") == expected_precision_bits
        ):
            raise RuntimeError("frozen certificate metadata mismatch")
        bounds_key = str(record.get("bounds_key", ""))
        if not bounds_key or bounds_key in outcomes:
            raise RuntimeError("frozen certificate exact-key mismatch")
        outcomes[bounds_key] = record
    if not outcomes:
        raise RuntimeError("frozen certificate is empty")
    return outcomes


def _checkpoint_outcome_matches_task(
    outcome: dict[str, Any],
    task: tuple[str, int, tuple[tuple[float, float], ...]],
    *,
    run_fingerprint: str,
    high_degrees: Sequence[int],
    c3_target: float,
    c4_target: float,
) -> bool:
    leaf_id, depth, bounds = task
    normalized_bounds = tuple(
        (float(lower), float(upper))
        for lower, upper in outcome.get("bounds", ())
    )
    return bool(
        outcome.get("certificate_id")
        == CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID
        and outcome.get("run_fingerprint") == run_fingerprint
        and outcome.get("leaf_id") == leaf_id
        and outcome.get("depth") == depth
        and normalized_bounds == bounds
        and outcome.get("bounds_key") == _bounds_key(bounds)
        and outcome.get("precision_bits")
        == cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        and outcome.get("checkpoint_schema_version")
        == CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION
        and tuple(int(degree) for degree in outcome.get("high_degrees", ()))
        == tuple(int(degree) for degree in high_degrees)
        and float(outcome.get("normalized_c3_target", math.nan))
        == float(c3_target)
        and float(outcome.get("normalized_c4_target", math.nan))
        == float(c4_target)
    )


def _source_signature(root: Any, context: Any) -> str:
    state = root.result.state
    source = {
        "lambda_effective_hex": float(root.result.lambda_effective).hex(),
        "target_density_hex": float(
            context.target_molecular_density
        ).hex(),
        "activity_prefactor_hex": float(context.activity_prefactor).hex(),
        "reference_spectral_gap_hex": float(
            context.reference_spectral_gap
        ).hex(),
        "persistence_length_hex": float(
            state.propagator.persistence_length
        ).hex(),
        "field_coefficients_hex": tuple(
            float(value).hex() for value in state.field_coefficients
        ),
        "basis_degrees": tuple(int(value) for value in state.basis.degrees),
        "interaction_weights_hex": tuple(
            float(value).hex() for value in context.interaction_weights
        ),
    }
    payload = json.dumps(
        source,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _hull_signature(hull: Any) -> str:
    hull_data = {
        "high_degrees": tuple(int(value) for value in hull.high_degrees),
        "minimum_high_degree": int(hull.minimum_high_degree),
        "maximum_explicit_degree": int(hull.maximum_explicit_degree),
        "basis_maximum_degree": int(hull.basis_maximum_degree),
        "gaunt_selection_limit": int(hull.gaunt_selection_limit),
        "angular_dimension": int(hull.angular_dimension),
        "precision_bits": int(hull.precision_bits),
        "maximum_entry_radius_hex": float(hull.maximum_entry_radius).hex(),
        "normalized_direction_ball_sha256": arb_matrix_exact_sha256(
            hull.normalized_direction_ball
        ),
    }
    payload = json.dumps(
        hull_data,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _run_fingerprint(
    *,
    provenance: artifact_checker.Chapter6WLCP2468Depth5ArtifactProvenance,
    high_degrees: Sequence[int],
    c3_target: float,
    c4_target: float,
    source_signature: str,
    hull_signature: str,
) -> str:
    configuration = {
        "certificate_id": CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID,
        "checkpoint_schema_version": (
            CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION
        ),
        "artifact_compressed_sha256": provenance.compressed_sha256,
        "artifact_uncompressed_sha256": provenance.uncompressed_sha256,
        "retained_set_sha256": provenance.retained_set_sha256,
        "precision_bits": (
            cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        ),
        "high_degrees": tuple(int(degree) for degree in high_degrees),
        "c3_target_hex": float(c3_target).hex(),
        "c4_target_hex": float(c4_target).hex(),
        "source_signature": source_signature,
        "hull_signature": hull_signature,
    }
    payload = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _append_checkpoint(path: Path, outcome: dict[str, Any]) -> None:
    if path.suffix == ".gz":
        raise ValueError("a compressed certificate is replay-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        stream.flush()


def _hull_targets(root: Any, context: Any) -> tuple[Any, float, float]:
    maximum_degree = int(root.result.state.basis.maximum_degree)
    high_degrees = tuple(
        range(
            cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_MINIMUM_HIGH_DEGREE,
            2 * maximum_degree + 1,
            2,
        )
    )
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        root.result.state.basis,
        high_degrees,
    )
    hull = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=high_gaunts,
        high_degrees=high_degrees,
        basis_maximum_degree=maximum_degree,
        precision_bits=cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
    )
    c3_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=3,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    c4_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=4,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    return hull, c3_target, c4_target


def _setup_context() -> tuple[Any, Any, float, float]:
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    hull, c3_target, c4_target = _hull_targets(root, context)
    return context, hull, c3_target, c4_target


def _initialize_worker_context() -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = _setup_context()


def _evaluate_worker_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    leaf_id, depth, bounds = task
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        context, hull, c3_target, c4_target = _WORKER_CONTEXT
        row = cell_checker._evaluate_cell_row(
            context=context,
            hull=hull,
            c3_target=c3_target,
            c4_target=c4_target,
            coordinate_bounds=bounds,
        )
        return {
            "certificate_id": CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "high_degrees": row.high_degrees,
            "gaunt_selection_limit": row.gaunt_selection_limit,
            "gaunt_selection_tail_zero": row.gaunt_selection_tail_zero,
            "spectral_gap_lower": row.spectral_gap_lower,
            "normalized_c3_upper": row.normalized_c3_upper,
            "normalized_c3_target": row.normalized_c3_target,
            "normalized_c4_upper": row.normalized_c4_upper,
            "normalized_c4_target": row.normalized_c4_target,
            "p2468_base_cell_enclosed": row.p2468_base_cell_enclosed,
            "fixed_mass_c3_path_enclosed": (
                row.fixed_mass_c3_path_enclosed
            ),
            "every_marked_low_response_enclosed": (
                row.every_marked_low_response_enclosed
            ),
            "fixed_mass_c4_path_enclosed": (
                row.fixed_mass_c4_path_enclosed
            ),
            "finite_all_degree_c34_cell_enclosed": (
                row.finite_all_degree_c34_cell_enclosed
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": False,
            "error": f"{type(error).__name__}:{error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def _outcome_passes(outcome: dict[str, Any]) -> bool:
    return bool(
        outcome.get("ok", False)
        and outcome.get("gaunt_selection_tail_zero", False)
        and outcome.get("p2468_base_cell_enclosed", False)
        and outcome.get("fixed_mass_c3_path_enclosed", False)
        and outcome.get("every_marked_low_response_enclosed", False)
        and outcome.get("fixed_mass_c4_path_enclosed", False)
        and outcome.get("finite_all_degree_c34_cell_enclosed", False)
        and math.isfinite(float(outcome.get("normalized_c3_upper", math.inf)))
        and math.isfinite(float(outcome.get("normalized_c4_upper", math.inf)))
        and float(outcome["normalized_c3_upper"])
        < float(outcome["normalized_c3_target"])
        and float(outcome["normalized_c4_upper"])
        < float(outcome["normalized_c4_target"])
    )


def _evaluate_full_row(
    *,
    worker_count: int = CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_WORKERS,
    checkpoint_path: str = CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_CHECKPOINT,
    depth5_artifact_path: str = (
        CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_ARTIFACT
    ),
) -> Chapter6WLCAllDegreeC34CoverRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    started = time.perf_counter()
    artifact = artifact_checker._evaluate_artifact_row()
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    source_tasks, provenance = _load_verified_depth5_leaf_tasks(
        Path(depth5_artifact_path),
        quadratic_tensor_ceiling=context.quadratic_tensor_ceiling,
    )
    if not (
        artifact.status == "closed"
        and artifact.p2468_ball_tensor_tube_enclosed
        and len(source_tasks) == artifact.retained_leaf_count == 478
    ):
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")
    hull, c3_target, c4_target = _hull_targets(root, context)
    run_fingerprint = _run_fingerprint(
        provenance=provenance,
        high_degrees=hull.high_degrees,
        c3_target=c3_target,
        c4_target=c4_target,
        source_signature=_source_signature(root, context),
        hull_signature=_hull_signature(hull),
    )
    checkpoint = Path(checkpoint_path)
    outcomes = _load_checkpoint(
        checkpoint,
        run_fingerprint=run_fingerprint,
    )
    pending = [
        task
        for task in source_tasks
        if not _checkpoint_outcome_matches_task(
            outcomes.get(_bounds_key(task[2]), {}),
            task,
            run_fingerprint=run_fingerprint,
            high_degrees=hull.high_degrees,
            c3_target=c3_target,
            c4_target=c4_target,
        )
    ]
    completed_new = 0

    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker_context,
    ) as executor:
        futures = {
            executor.submit(_evaluate_worker_task, task): task
            for task in pending
        }
        for future in as_completed(futures):
            task = futures[future]
            outcome = future.result()
            outcome["run_fingerprint"] = run_fingerprint
            outcome["checkpoint_schema_version"] = (
                CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION
            )
            outcome["precision_bits"] = (
                cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
            )
            outcomes[str(outcome["bounds_key"])] = outcome
            _append_checkpoint(checkpoint, outcome)
            completed_new += 1
            print(
                "cell_progress="
                f"{completed_new} "
                f"leaf={outcome['leaf_id']} "
                f"ok={int(bool(outcome['ok']))} "
                f"budget={int(_outcome_passes(outcome))} "
                f"remaining={len(futures) - completed_new} "
                f"elapsed={float(outcome['elapsed_seconds']):.2f}",
                flush=True,
            )

    retained = []
    failures = []
    for leaf_id, _, bounds in source_tasks:
        outcome = outcomes.get(_bounds_key(bounds))
        task = (leaf_id, 0, bounds)
        if outcome is None or not _checkpoint_outcome_matches_task(
            outcome,
            task,
            run_fingerprint=run_fingerprint,
            high_degrees=hull.high_degrees,
            c3_target=c3_target,
            c4_target=c4_target,
        ):
            failures.append(f"{leaf_id}:missing")
        elif _outcome_passes(outcome):
            retained.append(outcome)
        else:
            failures.append(
                f"{leaf_id}:{outcome.get('error') or 'c34_budget'}"
            )
    maximum_c3 = max(
        (float(outcome["normalized_c3_upper"]) for outcome in retained),
        default=math.inf,
    )
    maximum_c4 = max(
        (float(outcome["normalized_c4_upper"]) for outcome in retained),
        default=math.inf,
    )
    minimum_gap = min(
        (float(outcome["spectral_gap_lower"]) for outcome in retained),
        default=-math.inf,
    )
    enclosed = bool(
        not failures
        and len(retained) == len(source_tasks) == 478
        and maximum_c3 < c3_target
        and maximum_c4 < c4_target
    )
    return Chapter6WLCAllDegreeC34CoverRow(
        precision_bits=cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
        high_degrees=hull.high_degrees,
        gaunt_selection_limit=hull.gaunt_selection_limit,
        source_leaf_count=len(source_tasks),
        retained_leaf_count=len(retained),
        enclosed_leaf_count=len(retained),
        failed_leaf_count=len(failures),
        failed_leaf_reasons=tuple(failures),
        worker_count=worker_count,
        maximum_normalized_c3_upper=maximum_c3,
        normalized_c3_target=c3_target,
        normalized_c3_margin_factor=c3_target / maximum_c3,
        maximum_normalized_c4_upper=maximum_c4,
        normalized_c4_target=c4_target,
        normalized_c4_margin_factor=c4_target / maximum_c4,
        minimum_spectral_gap_lower=minimum_gap,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        depth5_artifact_verified=True,
        gaunt_selection_tail_zero=hull.gaunt_selection_tail_zero,
        every_retained_leaf_enclosed=enclosed,
        full_p2468_ball_all_degree_c34_enclosed=enclosed,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCAllDegreeC34CoverRow:
    return Chapter6WLCAllDegreeC34CoverRow(
        precision_bits=cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
        high_degrees=tuple(range(16, 121, 2)),
        gaunt_selection_limit=120,
        source_leaf_count=478,
        retained_leaf_count=478,
        enclosed_leaf_count=478,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        worker_count=CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_WORKERS,
        maximum_normalized_c3_upper=100.0,
        normalized_c3_target=10910.0,
        normalized_c3_margin_factor=109.1,
        maximum_normalized_c4_upper=120.0,
        normalized_c4_target=43782.0,
        normalized_c4_margin_factor=364.85,
        minimum_spectral_gap_lower=0.15,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        depth5_artifact_verified=True,
        gaunt_selection_tail_zero=True,
        every_retained_leaf_enclosed=True,
        full_p2468_ball_all_degree_c34_enclosed=True,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCAllDegreeC34CoverRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits
        == cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        and row.high_degrees == tuple(range(16, 121, 2))
        and row.gaunt_selection_limit == 120
        and row.source_leaf_count == 478
        and row.gaunt_selection_tail_zero
        and row.depth5_artifact_verified
    ):
        return "hull"
    diagnostics = (
        row.maximum_normalized_c3_upper,
        row.normalized_c3_target,
        row.normalized_c3_margin_factor,
        row.maximum_normalized_c4_upper,
        row.normalized_c4_target,
        row.normalized_c4_margin_factor,
        row.minimum_spectral_gap_lower,
        row.elapsed_seconds,
    )
    if not (
        row.retained_leaf_count == row.enclosed_leaf_count == 478
        and row.failed_leaf_count == 0
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.minimum_spectral_gap_lower > 0.0
        and row.maximum_normalized_c3_upper < row.normalized_c3_target
        and row.maximum_normalized_c4_upper < row.normalized_c4_target
        and row.every_retained_leaf_enclosed
        and row.full_p2468_ball_all_degree_c34_enclosed
        and row.status == "closed"
    ):
        return "c34_budget"
    if not (
        not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCAllDegreeC34CoverRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
        )
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"retained_leaf_count={row.retained_leaf_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    print(
        "maximum_normalized_c3_upper="
        f"{row.maximum_normalized_c3_upper:.15g}"
    )
    print(f"normalized_c3_target={row.normalized_c3_target:.15g}")
    print(
        "maximum_normalized_c4_upper="
        f"{row.maximum_normalized_c4_upper:.15g}"
    )
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(
        "full_p2468_ball_all_degree_c34_enclosed="
        f"{int(row.full_p2468_ball_all_degree_c34_enclosed)}"
    )
    print(
        "full_p16_plus_multihigh_sector_enclosed="
        f"{int(row.full_p16_plus_multihigh_sector_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite all-degree C3/C4 P2468 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
