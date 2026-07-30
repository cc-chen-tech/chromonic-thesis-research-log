#!/usr/bin/env python3
"""Durable 35-direction Arb runner for the Chapter 5 L400 source."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
import fcntl
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import platform

import numpy as np

from chromonic.chapter5_wlc_quartic_reconstruction import (
    bound_chapter5_wlc_quartic_tensor_frobenius,
    bound_chapter5_wlc_quartic_unit_sphere,
    chapter5_wlc_quartic_direction_design,
    reconstruct_chapter5_wlc_quartic_coefficient_intervals,
)
from chromonic.chapter5_wlc_arb_low_ball import (
    evaluate_chapter5_wlc_low_ball_variation_target,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
    evaluate_chapter6_arb_fixed_mass_p2_jet,
    evaluate_chapter6_arb_p2_center_fourth_response,
)
from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    evaluate_chapter6_arb_polynomial_direction_expansion_nd,
    evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls,
)
from chromonic.chapter6_wlc_arb_p2_segment import _closed_float_ball
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_p2468_anchored_fourth_frame,
    chapter6_symmetric_fourth_frame_from_directions,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)

try:
    from scripts.check_chapter5_wlc_arb_low_directions_l400 import (
        _authoritative_source,
    )
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        BARTA_GRID_POINTS,
        LENGTH_CUTOFF,
        LOW_VARIATION_TRIAL,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
        WORKING_ENERGY_RADIUS,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_low_directions_l400 import (
        _authoritative_source,
    )
    from check_chapter5_wlc_arb_p2_l400 import (
        BARTA_GRID_POINTS,
        LENGTH_CUTOFF,
        LOW_VARIATION_TRIAL,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
        WORKING_ENERGY_RADIUS,
    )


SCHEMA_VERSION = 1
EVALUATOR_REVISION = 2
LEGACY_V2_CHECKPOINT = Path(".chapter5-checkpoints/chapter5-wlc-quartic-l400-v2.json")
DEFAULT_CHECKPOINT = Path(".chapter5-checkpoints/chapter5-wlc-quartic-l400-v3.json")
EXACT_INFINITE_CHECKPOINT = Path(
    ".chapter5-checkpoints/chapter5-wlc-quartic-l400-exact-infinite.json"
)
DEFAULT_SOURCE_CACHE = Path(".chapter5-checkpoints/chapter5-wlc-source-l400.npz")


@dataclass(frozen=True)
class Chapter5WLCQuarticDirectionResult:
    index: int
    direction: tuple[int, ...]
    lower: float
    upper: float
    multiplier_coefficient_intervals: (
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ]
        | None
    )
    jet_closed: bool
    elapsed_seconds: float


@dataclass(frozen=True)
class Chapter5WLCQuarticRunnerState:
    checkpoint_path: Path
    source_signature: str
    design_signature: str
    total_directions: int
    completed_directions: int
    results: tuple[Chapter5WLCQuarticDirectionResult | None, ...]
    complete: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCQuarticSourceData:
    generator: np.ndarray
    gaunt_top4: np.ndarray
    interaction_weights: np.ndarray
    lambda_effective: float
    molecular_density: float
    spectral_gap_lower: float
    root_max_abs_residual: float


def _direction_signature(directions: tuple[tuple[int, ...], ...]) -> str:
    payload = json.dumps(
        directions,
        separators=(",", ":"),
        sort_keys=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validated_direction_design(
    directions: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], ...]:
    normalized = tuple(
        tuple(int(component) for component in direction) for direction in directions
    )
    if not normalized:
        raise ValueError("direction design must be nonempty")
    dimension = len(normalized[0])
    if dimension <= 0 or any(len(direction) != dimension for direction in normalized):
        raise ValueError(
            "direction design must contain nonempty vectors of one dimension"
        )
    return normalized


def _runtime_versions() -> dict[str, str]:
    try:
        flint_version = metadata.version("python-flint")
    except metadata.PackageNotFoundError:
        flint_version = "unavailable"
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "python_flint": flint_version,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _validated_result(
    index: int,
    direction: tuple[int, ...],
    raw: dict[str, Any],
    *,
    require_multiplier_coefficients: bool = False,
) -> Chapter5WLCQuarticDirectionResult:
    base_fields = {
        "lower",
        "upper",
        "jet_closed",
        "elapsed_seconds",
    }
    if (
        require_multiplier_coefficients
        and "multiplier_coefficient_intervals" not in raw
    ):
        raise ValueError("direction result is missing multiplier coefficient intervals")
    allowed_fields = base_fields | {"multiplier_coefficient_intervals"}
    if not base_fields.issubset(raw) or not set(raw).issubset(allowed_fields):
        raise ValueError("direction result fields do not match the schema")
    lower = float(raw["lower"])
    upper = float(raw["upper"])
    elapsed = float(raw["elapsed_seconds"])
    if not all(math.isfinite(value) for value in (lower, upper, elapsed)):
        raise ValueError("direction result must be finite")
    if lower > upper:
        raise ValueError("direction result interval is reversed")
    if elapsed < 0.0:
        raise ValueError("direction elapsed time must be nonnegative")
    if not isinstance(raw["jet_closed"], bool):
        raise TypeError("direction jet_closed flag must be boolean")
    raw_multiplier_value = raw.get("multiplier_coefficient_intervals")
    multiplier_intervals = None
    if raw_multiplier_value is not None:
        try:
            raw_multiplier = tuple(raw_multiplier_value)
        except TypeError as error:
            raise ValueError(
                "multiplier coefficient intervals must contain four intervals"
            ) from error
        if len(raw_multiplier) != 4:
            raise ValueError(
                "multiplier coefficient intervals must contain four intervals"
            )
        normalized_intervals = []
        for interval in raw_multiplier:
            try:
                interval_lower, interval_upper = tuple(interval)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "multiplier coefficient intervals must contain four intervals"
                ) from error
            interval_lower = float(interval_lower)
            interval_upper = float(interval_upper)
            if (
                not math.isfinite(interval_lower)
                or not math.isfinite(interval_upper)
                or interval_lower > interval_upper
            ):
                raise ValueError("multiplier coefficient interval is invalid")
            normalized_intervals.append((interval_lower, interval_upper))
        multiplier_intervals = tuple(normalized_intervals)
    return Chapter5WLCQuarticDirectionResult(
        index=index,
        direction=direction,
        lower=lower,
        upper=upper,
        multiplier_coefficient_intervals=multiplier_intervals,
        jet_closed=raw["jet_closed"],
        elapsed_seconds=elapsed,
    )


def _outward_binary64_interval(
    lower_endpoint: Any,
    upper_endpoint: Any,
) -> tuple[float, float]:
    """Convert exact/Arb endpoints to a containing binary64 interval."""

    lower = math.nextafter(float(lower_endpoint), -math.inf)
    upper = math.nextafter(float(upper_endpoint), math.inf)
    if not all(math.isfinite(value) for value in (lower, upper)):
        raise ValueError("Arb direction interval must be finite")
    if lower > upper:
        raise ValueError("Arb direction interval is reversed")
    return lower, upper


def _outward_rescale_interval(
    lower_endpoint: Any,
    upper_endpoint: Any,
    positive_factor: float,
) -> tuple[float, float]:
    """Scale one interval by a positive computed factor with containment."""

    lower, upper = _outward_binary64_interval(
        lower_endpoint,
        upper_endpoint,
    )
    factor = float(positive_factor)
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("interval rescaling factor must be finite and positive")
    factor_lower = math.nextafter(factor, -math.inf)
    factor_upper = math.nextafter(factor, math.inf)
    products = (
        lower * factor_lower,
        lower * factor_upper,
        upper * factor_lower,
        upper * factor_upper,
    )
    return (
        math.nextafter(min(products), -math.inf),
        math.nextafter(max(products), math.inf),
    )


def _result_payload(result: Chapter5WLCQuarticDirectionResult) -> dict[str, Any]:
    payload = {
        "direction": list(result.direction),
        "elapsed_seconds": result.elapsed_seconds,
        "jet_closed": result.jet_closed,
        "lower": result.lower,
        "upper": result.upper,
    }
    if result.multiplier_coefficient_intervals is not None:
        payload["multiplier_coefficient_intervals"] = [
            [lower, upper] for lower, upper in result.multiplier_coefficient_intervals
        ]
    return payload


def _load_results(
    payload: dict[str, Any],
    directions: tuple[tuple[int, ...], ...],
    *,
    require_multiplier_coefficients: bool = False,
) -> list[Chapter5WLCQuarticDirectionResult | None]:
    raw_results = payload.get("results")
    if not isinstance(raw_results, dict):
        raise ValueError("checkpoint results must be an object")
    results: list[Chapter5WLCQuarticDirectionResult | None] = [None for _ in directions]
    for key, raw in raw_results.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as error:
            raise ValueError("checkpoint result index is invalid") from error
        if str(index) != key or not 0 <= index < len(directions):
            raise ValueError("checkpoint result index is outside the design")
        if not isinstance(raw, dict):
            raise ValueError("checkpoint direction result must be an object")
        raw_direction = raw.get("direction")
        if (
            not isinstance(raw_direction, list)
            or tuple(raw_direction) != directions[index]
        ):
            raise ValueError("checkpoint direction does not match the design")
        result_fields = {
            field: raw[field]
            for field in (
                "lower",
                "upper",
                "multiplier_coefficient_intervals",
                "jet_closed",
                "elapsed_seconds",
            )
            if field in raw
        }
        results[index] = _validated_result(
            index,
            directions[index],
            result_fields,
            require_multiplier_coefficients=require_multiplier_coefficients,
        )
    return results


def load_chapter5_wlc_quartic_runner_state(
    *,
    checkpoint_path: Path,
    source_signature: str,
    directions: Sequence[Sequence[int]],
    runtime_versions: dict[str, str] | None = None,
    require_complete: bool = False,
    require_multiplier_coefficients: bool = False,
) -> Chapter5WLCQuarticRunnerState:
    """Load and validate one durable direction sweep without evaluating work."""

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not isinstance(source_signature, str) or not source_signature:
        raise ValueError("source_signature must be a nonempty string")
    normalized_directions = _validated_direction_design(directions)
    versions = dict(
        _runtime_versions() if runtime_versions is None else runtime_versions
    )
    if set(versions) != {"python", "numpy", "python_flint"} or any(
        not isinstance(value, str) or not value for value in versions.values()
    ):
        raise ValueError("runtime_versions must name Python, NumPy, and python-flint")
    design_signature = _direction_signature(normalized_directions)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("checkpoint schema version does not match")
    if payload.get("source_signature") != source_signature:
        raise ValueError("checkpoint source signature does not match")
    if payload.get("design_signature") != design_signature:
        raise ValueError("checkpoint direction design does not match")
    if payload.get("runtime_versions") != versions:
        raise ValueError("checkpoint runtime versions do not match")
    if payload.get("total_directions") != len(normalized_directions):
        raise ValueError("checkpoint total direction count does not match")
    results = tuple(
        _load_results(
            payload,
            normalized_directions,
            require_multiplier_coefficients=require_multiplier_coefficients,
        )
    )
    completed = sum(result is not None for result in results)
    complete = completed == len(results)
    if require_complete and not complete:
        raise ValueError(
            "checkpoint is incomplete: "
            f"{completed}/{len(normalized_directions)} directions"
        )
    return Chapter5WLCQuarticRunnerState(
        checkpoint_path=path,
        source_signature=source_signature,
        design_signature=design_signature,
        total_directions=len(results),
        completed_directions=completed,
        results=results,
        complete=complete,
        status=(
            "chapter5_wlc_quartic_direction_run_complete"
            if complete
            else "chapter5_wlc_quartic_direction_run_checkpointed"
        ),
    )


def run_direction_jobs(
    *,
    checkpoint_path: Path,
    source_signature: str,
    directions: Sequence[Sequence[int]],
    evaluator: Callable[[int, tuple[int, ...]], dict[str, Any]],
    maximum_new_directions: int | None = None,
    runtime_versions: dict[str, str] | None = None,
    require_multiplier_coefficients: bool = False,
) -> Chapter5WLCQuarticRunnerState:
    """Evaluate missing directions and atomically checkpoint every result."""

    path = Path(checkpoint_path)
    if not isinstance(source_signature, str) or not source_signature:
        raise ValueError("source_signature must be a nonempty string")
    if maximum_new_directions is not None:
        if isinstance(maximum_new_directions, (bool, np.bool_)) or not isinstance(
            maximum_new_directions,
            (int, np.integer),
        ):
            raise TypeError("maximum_new_directions must be a positive integer")
        if int(maximum_new_directions) <= 0:
            raise ValueError("maximum_new_directions must be a positive integer")
        maximum_new = int(maximum_new_directions)
    else:
        maximum_new = None
    normalized_directions = _validated_direction_design(directions)
    design_signature = _direction_signature(normalized_directions)
    versions = dict(
        _runtime_versions() if runtime_versions is None else runtime_versions
    )
    if set(versions) != {"python", "numpy", "python_flint"} or any(
        not isinstance(value, str) or not value for value in versions.values()
    ):
        raise ValueError("runtime_versions must name Python, NumPy, and python-flint")

    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("checkpoint schema version does not match")
        if payload.get("source_signature") != source_signature:
            raise ValueError("checkpoint source signature does not match")
        if payload.get("design_signature") != design_signature:
            raise ValueError("checkpoint direction design does not match")
        if payload.get("runtime_versions") != versions:
            raise ValueError("checkpoint runtime versions do not match")
        results = _load_results(
            payload,
            normalized_directions,
            require_multiplier_coefficients=require_multiplier_coefficients,
        )
    else:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "source_signature": source_signature,
            "design_signature": design_signature,
            "runtime_versions": versions,
            "total_directions": len(normalized_directions),
            "results": {},
        }
        results = [None for _ in normalized_directions]
        _atomic_write_json(path, payload)

    evaluated = 0
    for index, direction in enumerate(normalized_directions):
        if results[index] is not None:
            continue
        if maximum_new is not None and evaluated >= maximum_new:
            break
        result = _validated_result(
            index,
            direction,
            evaluator(index, direction),
            require_multiplier_coefficients=require_multiplier_coefficients,
        )
        results[index] = result
        payload["results"][str(index)] = _result_payload(result)
        _atomic_write_json(path, payload)
        evaluated += 1

    completed = sum(result is not None for result in results)
    complete = completed == len(results)
    return Chapter5WLCQuarticRunnerState(
        checkpoint_path=path,
        source_signature=source_signature,
        design_signature=design_signature,
        total_directions=len(results),
        completed_directions=completed,
        results=tuple(results),
        complete=complete,
        status=(
            "chapter5_wlc_quartic_direction_run_complete"
            if complete
            else "chapter5_wlc_quartic_direction_run_checkpointed"
        ),
    )


def run_selected_direction_job(
    *,
    checkpoint_path: Path,
    source_signature: str,
    directions: Sequence[Sequence[int]],
    direction_index: int,
    evaluator: Callable[[int, tuple[int, ...]], dict[str, Any]],
    runtime_versions: dict[str, str] | None = None,
    require_multiplier_coefficients: bool = False,
    replace_open_result: bool = False,
) -> Chapter5WLCQuarticRunnerState:
    """Evaluate one declared direction and merge it under a file lock.

    The expensive evaluation happens outside the lock.  Distinct worker
    processes may therefore compute different indices concurrently; each
    result is merged only after the checkpoint metadata is revalidated.
    """

    path = Path(checkpoint_path)
    if not isinstance(source_signature, str) or not source_signature:
        raise ValueError("source_signature must be a nonempty string")
    if not isinstance(replace_open_result, (bool, np.bool_)):
        raise TypeError("replace_open_result must be boolean")
    replace_open = bool(replace_open_result)
    normalized_directions = _validated_direction_design(directions)
    if (
        isinstance(direction_index, (bool, np.bool_))
        or not isinstance(direction_index, (int, np.integer))
        or not 0 <= int(direction_index) < len(normalized_directions)
    ):
        raise ValueError("direction_index must select one declared direction")
    selected_index = int(direction_index)
    design_signature = _direction_signature(normalized_directions)
    versions = dict(
        _runtime_versions() if runtime_versions is None else runtime_versions
    )
    if set(versions) != {"python", "numpy", "python_flint"} or any(
        not isinstance(value, str) or not value for value in versions.values()
    ):
        raise ValueError("runtime_versions must name Python, NumPy, and python-flint")

    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    def load_or_create_locked() -> tuple[
        dict[str, Any],
        list[Chapter5WLCQuarticDirectionResult | None],
    ]:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("checkpoint schema version does not match")
            if payload.get("source_signature") != source_signature:
                raise ValueError("checkpoint source signature does not match")
            if payload.get("design_signature") != design_signature:
                raise ValueError("checkpoint direction design does not match")
            if payload.get("runtime_versions") != versions:
                raise ValueError("checkpoint runtime versions do not match")
        else:
            payload = {
                "schema_version": SCHEMA_VERSION,
                "source_signature": source_signature,
                "design_signature": design_signature,
                "runtime_versions": versions,
                "total_directions": len(normalized_directions),
                "results": {},
            }
            _atomic_write_json(path, payload)
        return (
            payload,
            _load_results(
                payload,
                normalized_directions,
                require_multiplier_coefficients=(require_multiplier_coefficients),
            ),
        )

    with lock_path.open("a+", encoding="utf-8") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        payload, results = load_or_create_locked()
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)

    if results[selected_index] is None or (
        replace_open and not results[selected_index].jet_closed
    ):
        evaluated = _validated_result(
            selected_index,
            normalized_directions[selected_index],
            evaluator(
                selected_index,
                normalized_directions[selected_index],
            ),
            require_multiplier_coefficients=require_multiplier_coefficients,
        )
        with lock_path.open("a+", encoding="utf-8") as lock_stream:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            payload, results = load_or_create_locked()
            if results[selected_index] is None or (
                replace_open and not results[selected_index].jet_closed
            ):
                results[selected_index] = evaluated
                payload["results"][str(selected_index)] = _result_payload(evaluated)
                _atomic_write_json(path, payload)
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)

    completed = sum(result is not None for result in results)
    complete = completed == len(results)
    return Chapter5WLCQuarticRunnerState(
        checkpoint_path=path,
        source_signature=source_signature,
        design_signature=design_signature,
        total_directions=len(results),
        completed_directions=completed,
        results=tuple(results),
        complete=complete,
        status=(
            "chapter5_wlc_quartic_direction_run_complete"
            if complete
            else "chapter5_wlc_quartic_direction_run_checkpointed"
        ),
    )


def run_direction_index_queue(
    *,
    checkpoint_path: Path,
    source_signature: str,
    directions: Sequence[Sequence[int]],
    direction_indices: Sequence[int],
    evaluator: Callable[[int, tuple[int, ...]], dict[str, Any]],
    runtime_versions: dict[str, str] | None = None,
    require_multiplier_coefficients: bool = False,
    replace_open_result: bool = False,
) -> Chapter5WLCQuarticRunnerState:
    """Run one explicit queue so multiple processes can use disjoint indices."""

    normalized_directions = tuple(
        tuple(int(component) for component in direction) for direction in directions
    )
    try:
        raw_indices = tuple(direction_indices)
    except TypeError as error:
        raise TypeError("direction_indices must be a nonempty sequence") from error
    if not raw_indices:
        raise ValueError("direction_indices must be a nonempty sequence")
    if any(
        isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
        for index in raw_indices
    ):
        raise TypeError("direction_indices must contain integers")
    indices = tuple(int(index) for index in raw_indices)
    if len(set(indices)) != len(indices):
        raise ValueError("direction_indices must be unique")
    if any(not 0 <= index < len(normalized_directions) for index in indices):
        raise ValueError("direction_indices contain an index outside the design")

    state = None
    for index in indices:
        state = run_selected_direction_job(
            checkpoint_path=checkpoint_path,
            source_signature=source_signature,
            directions=normalized_directions,
            direction_index=index,
            evaluator=evaluator,
            runtime_versions=runtime_versions,
            require_multiplier_coefficients=require_multiplier_coefficients,
            replace_open_result=replace_open_result,
        )
    if state is None:  # pragma: no cover - guarded by nonempty validation
        raise RuntimeError("direction queue did not run")
    return state


def reconstruct_legacy_multiplier_predictor_from_runner_state(
    state: Chapter5WLCQuarticRunnerState,
):
    """Reproduce the v3 cover's historical, direction-indexed predictor.

    This function exists only to replay the already certified v3 low-ball
    cover.  The predictor was used inside a separate interval-Newton mass
    solve, so it need not equal the physical multiplier Taylor polynomial.
    It must not be used as multiplier-transfer evidence.
    """

    if not isinstance(state, Chapter5WLCQuarticRunnerState):
        raise TypeError("state must be a Chapter5WLCQuarticRunnerState")
    if not state.complete or any(result is None for result in state.results):
        raise ValueError("runner state must contain every direction")
    frame = chapter6_p2468_anchored_fourth_frame()
    if state.total_directions != frame.component_count:
        raise ValueError("runner direction count does not match the exact frame")
    complete_results = tuple(
        result for result in state.results if result is not None
    )
    if any(
        result.multiplier_coefficient_intervals is None
        for result in complete_results
    ):
        raise ValueError(
            "runner state is missing multiplier coefficient intervals"
        )
    arb, _, _ = _load_flint()
    directional_by_order = tuple(
        tuple(
            _closed_float_ball(
                result.multiplier_coefficient_intervals[order][0],
                result.multiplier_coefficient_intervals[order][1],
                arb,
            )
            for result in complete_results
        )
        for order in range(4)
    )
    return evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls(
        directional_by_order,
        frame,
    )


def reconstruct_multiplier_taylor_from_runner_state(
    state: Chapter5WLCQuarticRunnerState,
):
    """Replay multiplier tensors and transport them to the anchored frame.

    The durable Chapter 5 sweep predates the anchored P2468 direction order.
    Both direction sets are exact 35-ray fourth-order frames, but they are not
    the same ordered frame.  Direction intervals must first be reconstructed
    in the checkpoint's own frame and only then evaluated on the anchored
    frame.  Treating equal direction counts as equal direction provenance
    corrupts, in particular, the linear P8 multiplier coefficient.
    """

    if not isinstance(state, Chapter5WLCQuarticRunnerState):
        raise TypeError("state must be a Chapter5WLCQuarticRunnerState")
    if not state.complete or any(result is None for result in state.results):
        raise ValueError("runner state must contain every direction")
    target_frame = chapter6_p2468_anchored_fourth_frame()
    if state.total_directions != target_frame.component_count:
        raise ValueError("runner direction count does not match the exact frame")
    complete_results = tuple(result for result in state.results if result is not None)
    if any(
        result.multiplier_coefficient_intervals is None for result in complete_results
    ):
        raise ValueError("runner state is missing multiplier coefficient intervals")
    arb, _, _ = _load_flint()
    directional_by_order = tuple(
        tuple(
            _closed_float_ball(
                result.multiplier_coefficient_intervals[order][0],
                result.multiplier_coefficient_intervals[order][1],
                arb,
            )
            for result in complete_results
        )
        for order in range(4)
    )
    source_directions = tuple(result.direction for result in complete_results)
    source_frame = chapter6_symmetric_fourth_frame_from_directions(
        source_directions
    )
    source_taylor = (
        evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls(
            directional_by_order,
            source_frame,
        )
    )
    zero = (arb(0),) * target_frame.dimension
    target_directional_by_order = []
    for order, polynomial in enumerate(
        source_taylor.homogeneous_polynomials,
        start=1,
    ):
        values = []
        for direction in target_frame.directions:
            norm = arb(sum(entry * entry for entry in direction)).sqrt()
            normalized = tuple(arb(entry) / norm for entry in direction)
            expansion = (
                evaluate_chapter6_arb_polynomial_direction_expansion_nd(
                    polynomial,
                    zero,
                    normalized,
                )
            )
            values.append(expansion[order])
        target_directional_by_order.append(tuple(values))
    return evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls(
        tuple(target_directional_by_order),
        target_frame,
    )


def _source_signature(source: Chapter5WLCQuarticSourceData) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(source.generator, dtype=float).tobytes())
    digest.update(np.asarray(source.gaunt_top4, dtype=float).tobytes())
    digest.update(np.asarray(source.interaction_weights, dtype=float).tobytes())
    metadata = (
        MAXIMUM_DEGREE,
        LENGTH_CUTOFF,
        PRECISION_BITS,
        float(source.lambda_effective).hex(),
        float(source.molecular_density).hex(),
        float(source.spectral_gap_lower).hex(),
        float(source.root_max_abs_residual).hex(),
    )
    digest.update(repr(metadata).encode("ascii"))
    return digest.hexdigest()


def _quartic_source_signature(
    source: Chapter5WLCQuarticSourceData,
    *,
    exact_infinite_length: bool = False,
) -> str:
    """Bind a checkpoint to the normalized-ray evaluator semantics."""

    digest = hashlib.sha256()
    digest.update(_source_signature(source).encode("ascii"))
    revision = (
        "quartic-evaluator-revision=3-exact-infinite"
        if exact_infinite_length
        else f"quartic-evaluator-revision={EVALUATOR_REVISION}"
    )
    digest.update(revision.encode("ascii"))
    return digest.hexdigest()


def _source_data_from_phase(
    phase: Any,
    occupation: Any,
) -> Chapter5WLCQuarticSourceData:
    state = phase.result.state
    density = float(state.target_molecular_density)
    weights = np.asarray(
        [
            -2.0 * density * state.basis.onsager_eigenvalues[index]
            for index in range(1, 5)
        ],
        dtype=float,
    )
    return Chapter5WLCQuarticSourceData(
        generator=np.asarray(state.propagator.generator, dtype=float),
        gaunt_top4=np.asarray(state.basis.gaunt_tensors[1:5], dtype=float),
        interaction_weights=weights,
        lambda_effective=float(phase.result.lambda_effective),
        molecular_density=density,
        spectral_gap_lower=float(occupation.spectral_decay_rate),
        root_max_abs_residual=float(phase.result.max_abs_residual),
    )


def _save_source_cache(
    path: Path,
    source: Chapter5WLCQuarticSourceData,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".npz",
        dir=path.parent,
    )
    os.close(descriptor)
    try:
        np.savez_compressed(
            temporary_name,
            generator=source.generator,
            gaunt_top4=source.gaunt_top4,
            interaction_weights=source.interaction_weights,
            lambda_effective=np.asarray(source.lambda_effective),
            molecular_density=np.asarray(source.molecular_density),
            spectral_gap_lower=np.asarray(source.spectral_gap_lower),
            root_max_abs_residual=np.asarray(source.root_max_abs_residual),
        )
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _load_source_cache(path: Path) -> Chapter5WLCQuarticSourceData:
    with np.load(path, allow_pickle=False) as payload:
        required = {
            "generator",
            "gaunt_top4",
            "interaction_weights",
            "lambda_effective",
            "molecular_density",
            "spectral_gap_lower",
            "root_max_abs_residual",
        }
        if set(payload.files) != required:
            raise ValueError("source cache fields do not match the schema")
        source = Chapter5WLCQuarticSourceData(
            generator=np.asarray(payload["generator"], dtype=float),
            gaunt_top4=np.asarray(payload["gaunt_top4"], dtype=float),
            interaction_weights=np.asarray(
                payload["interaction_weights"],
                dtype=float,
            ),
            lambda_effective=float(payload["lambda_effective"]),
            molecular_density=float(payload["molecular_density"]),
            spectral_gap_lower=float(payload["spectral_gap_lower"]),
            root_max_abs_residual=float(payload["root_max_abs_residual"]),
        )
    dimension = MAXIMUM_DEGREE // 2 + 1
    if (
        source.generator.shape != (dimension, dimension)
        or source.gaunt_top4.shape != (4, dimension, dimension)
        or source.interaction_weights.shape != (4,)
        or any(
            np.any(~np.isfinite(values))
            for values in (
                source.generator,
                source.gaunt_top4,
                source.interaction_weights,
            )
        )
        or not all(
            math.isfinite(value)
            for value in (
                source.lambda_effective,
                source.molecular_density,
                source.spectral_gap_lower,
                source.root_max_abs_residual,
            )
        )
        or np.any(source.interaction_weights <= 0.0)
        or source.molecular_density <= 0.0
        or source.spectral_gap_lower <= 0.0
        or not 0.0 <= source.root_max_abs_residual < 1e-8
    ):
        raise ValueError("source cache contains invalid L400 data")
    return source


def migrate_chapter5_wlc_quartic_unit_axes(
    *,
    legacy_checkpoint_path: Path,
    revised_checkpoint_path: Path,
    source: Chapter5WLCQuarticSourceData,
) -> Chapter5WLCQuarticRunnerState:
    """Copy only norm-one directions unchanged by evaluator revision 2."""

    if not isinstance(source, Chapter5WLCQuarticSourceData):
        raise TypeError("source has the wrong type")
    design = chapter5_wlc_quartic_direction_design()
    legacy = load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=legacy_checkpoint_path,
        source_signature=_source_signature(source),
        directions=design.directions,
        require_multiplier_coefficients=True,
    )
    unit_indices = tuple(
        index
        for index, direction in enumerate(design.directions)
        if sum(component * component for component in direction) == 1
    )
    if unit_indices != (0, 1, 2, 3):
        raise RuntimeError("quartic design unit axes changed unexpectedly")
    if any(legacy.results[index] is None for index in unit_indices):
        raise ValueError("legacy checkpoint is missing a unit-axis result")

    def copy_axis(index: int, direction: tuple[int, ...]) -> dict[str, Any]:
        if index not in unit_indices:
            raise RuntimeError("migration attempted to copy a mixed direction")
        result = legacy.results[index]
        if result is None or result.direction != direction:
            raise RuntimeError("legacy unit-axis result is inconsistent")
        payload = _result_payload(result)
        payload.pop("direction")
        return payload

    return run_direction_jobs(
        checkpoint_path=revised_checkpoint_path,
        source_signature=_quartic_source_signature(source),
        directions=design.directions,
        evaluator=copy_axis,
        maximum_new_directions=len(unit_indices),
        require_multiplier_coefficients=True,
    )


def _production_evaluator(source: Chapter5WLCQuarticSourceData):
    density = source.molecular_density
    weights = source.interaction_weights

    def evaluate(index: int, direction: tuple[int, ...]) -> dict[str, Any]:
        del index
        started = time.monotonic()
        squared_norm = sum(component * component for component in direction)
        if squared_norm <= 0:
            raise ValueError("production direction must be nonzero")
        normalization_weight = 1.0 / float(squared_norm)
        gaunt = sum(
            float(direction[mode])
            * math.sqrt(float(weights[mode]))
            * source.gaunt_top4[mode]
            for mode in range(4)
        )
        jet = evaluate_chapter6_arb_fixed_mass_p2_jet(
            generator=source.generator,
            p2_gaunt_matrix=np.asarray(gaunt, dtype=float),
            interaction_weight=normalization_weight,
            lambda_effective=source.lambda_effective,
            activity_prefactor=1.0,
            target_molecular_density=density,
            spectral_gap_lower=source.spectral_gap_lower,
            length_cutoff=LENGTH_CUTOFF,
            precision_bits=PRECISION_BITS,
        )
        response = evaluate_chapter6_arb_p2_center_fourth_response(
            jet,
            working_energy_radius=WORKING_ENERGY_RADIUS,
            outward_tensor_variation_allowance=LOW_VARIATION_TRIAL,
        )
        fourth_rescaling = normalization_weight ** (-2.0)
        lower, upper = _outward_rescale_interval(
            response.normalized_fourth_derivative_ball.lower(),
            response.normalized_fourth_derivative_ball.upper(),
            fourth_rescaling,
        )
        multiplier_intervals = tuple(
            _outward_rescale_interval(
                jet.multiplier_coefficient_balls[order].lower(),
                jet.multiplier_coefficient_balls[order].upper(),
                normalization_weight ** (-0.5 * order),
            )
            for order in range(1, 5)
        )
        return {
            "lower": lower,
            "upper": upper,
            "multiplier_coefficient_intervals": multiplier_intervals,
            "jet_closed": bool(
                jet.closed and response.p2_center_fourth_response_enclosed
            ),
            "elapsed_seconds": time.monotonic() - started,
        }

    return evaluate


def _exact_infinite_production_evaluator(
    source: Chapter5WLCQuarticSourceData,
):
    density = source.molecular_density
    weights = tuple(float(value) for value in source.interaction_weights)
    gaunts = tuple(np.asarray(value, dtype=float) for value in source.gaunt_top4)

    def evaluate(index: int, direction: tuple[int, ...]) -> dict[str, Any]:
        del index
        started = time.monotonic()
        squared_norm = sum(component * component for component in direction)
        if squared_norm <= 0:
            raise ValueError("production direction must be nonzero")
        jet = evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=source.generator,
            gaunt_matrices=gaunts,
            interaction_weights=weights,
            direction_coordinates=direction,
            lambda_effective=source.lambda_effective,
            activity_prefactor=1.0,
            target_molecular_density=density,
            spectral_gap_lower=source.spectral_gap_lower,
            length_cutoff=1,
            precision_bits=PRECISION_BITS,
            normalize_direction_coordinates=True,
            exact_infinite_length=True,
            maximum_order=4,
        )
        fourth = jet.normalized_fourth_derivative_ball
        if fourth is None:
            raise RuntimeError("exact infinite fourth derivative was not evaluated")
        norm = math.sqrt(float(squared_norm))
        lower, upper = _outward_rescale_interval(
            fourth.lower(),
            fourth.upper(),
            norm**4,
        )
        multiplier_intervals = tuple(
            _outward_rescale_interval(
                jet.multiplier_coefficient_balls[order].lower(),
                jet.multiplier_coefficient_balls[order].upper(),
                norm**order,
            )
            for order in range(1, 5)
        )
        return {
            "lower": lower,
            "upper": upper,
            "multiplier_coefficient_intervals": multiplier_intervals,
            "jet_closed": bool(
                jet.closed
                and jet.infinite_length_sum_certified
                and jet.length_cutoff_removed
            ),
            "elapsed_seconds": time.monotonic() - started,
        }

    return evaluate


def _parse_direction_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "direction indices must be comma-separated integers"
        ) from error
    if not indices:
        raise argparse.ArgumentTypeError("direction index queue cannot be empty")
    return indices


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source-cache", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--max-new-directions", type=int)
    parser.add_argument("--direction-index", type=int)
    parser.add_argument("--direction-indices", type=_parse_direction_indices)
    parser.add_argument("--retry-open-direction", action="store_true")
    parser.add_argument("--migrate-v2-unit-axes", action="store_true")
    parser.add_argument(
        "--legacy-checkpoint",
        type=Path,
        default=LEGACY_V2_CHECKPOINT,
    )
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--exact-infinite-length", action="store_true")
    return parser.parse_args(argv)


def _print_state(state: Chapter5WLCQuarticRunnerState) -> None:
    print(f"checkpoint={state.checkpoint_path}")
    print(f"completed={state.completed_directions}/{state.total_directions}")
    for result in state.results:
        if result is None:
            continue
        print(
            f"direction={result.index:02d} vector={result.direction} "
            f"lower={result.lower:.12g} upper={result.upper:.12g} "
            f"jet_closed={str(result.jet_closed).lower()} "
            f"elapsed_seconds={result.elapsed_seconds:.3f}"
        )
    print(f"complete={str(state.complete).lower()}")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    checkpoint = (
        EXACT_INFINITE_CHECKPOINT
        if arguments.exact_infinite_length
        and arguments.checkpoint == DEFAULT_CHECKPOINT
        else arguments.checkpoint
    )
    run_selectors = sum(
        value is not None
        for value in (
            arguments.max_new_directions,
            arguments.direction_index,
            arguments.direction_indices,
        )
    )
    if run_selectors > 1:
        raise ValueError("direction run selectors are mutually exclusive")
    if arguments.retry_open_direction and (
        arguments.direction_index is None and arguments.direction_indices is None
    ):
        raise ValueError(
            "--retry-open-direction requires a selected direction or queue"
        )
    if arguments.migrate_v2_unit_axes and (
        arguments.direction_index is not None
        or arguments.direction_indices is not None
        or arguments.max_new_directions is not None
        or arguments.retry_open_direction
        or arguments.status_only
        or arguments.exact_infinite_length
    ):
        raise ValueError("--migrate-v2-unit-axes cannot be combined with run options")
    if arguments.status_only:
        if not checkpoint.exists():
            print(f"checkpoint={checkpoint}")
            print("status=missing")
            return 1
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        completed = len(payload.get("results", {}))
        total = int(payload.get("total_directions", 0))
        print(f"checkpoint={checkpoint}")
        print(f"completed={completed}/{total}")
        print(f"complete={str(completed == total and total > 0).lower()}")
        return 0

    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the production runner")
    design = chapter5_wlc_quartic_direction_design()
    if arguments.source_cache.exists():
        source = _load_source_cache(arguments.source_cache)
        print(f"source_cache={arguments.source_cache} status=loaded")
    else:
        phase = _authoritative_source()
        occupation = evaluate_chapter6_continuum_occupation_bound(
            phase,
            field_error_bound=0.0,
            angular_excluded_scale=1.0,
            barta_grid_points=BARTA_GRID_POINTS,
        )
        source = _source_data_from_phase(phase, occupation)
        _save_source_cache(arguments.source_cache, source)
        print(f"source_cache={arguments.source_cache} status=created")
    if arguments.migrate_v2_unit_axes:
        state = migrate_chapter5_wlc_quartic_unit_axes(
            legacy_checkpoint_path=arguments.legacy_checkpoint,
            revised_checkpoint_path=arguments.checkpoint,
            source=source,
        )
        _print_state(state)
        print("check=passed: unchanged unit axes migrated to evaluator revision 2")
        return 0
    evaluator = (
        _exact_infinite_production_evaluator(source)
        if arguments.exact_infinite_length
        else _production_evaluator(source)
    )
    source_signature = _quartic_source_signature(
        source,
        exact_infinite_length=arguments.exact_infinite_length,
    )
    if arguments.direction_indices is not None:
        state = run_direction_index_queue(
            checkpoint_path=checkpoint,
            source_signature=source_signature,
            directions=design.directions,
            direction_indices=arguments.direction_indices,
            evaluator=evaluator,
            require_multiplier_coefficients=True,
            replace_open_result=arguments.retry_open_direction,
        )
    elif arguments.direction_index is None:
        state = run_direction_jobs(
            checkpoint_path=checkpoint,
            source_signature=source_signature,
            directions=design.directions,
            evaluator=evaluator,
            maximum_new_directions=arguments.max_new_directions,
            require_multiplier_coefficients=True,
        )
    else:
        state = run_selected_direction_job(
            checkpoint_path=checkpoint,
            source_signature=source_signature,
            directions=design.directions,
            direction_index=arguments.direction_index,
            evaluator=evaluator,
            require_multiplier_coefficients=True,
            replace_open_result=arguments.retry_open_direction,
        )
    _print_state(state)
    if not state.complete:
        print("check=checkpointed: rerun the same command to resume")
        return 0
    if any(result is None or not result.jet_closed for result in state.results):
        print("check=failed: at least one Arb direction did not close")
        return 1
    multiplier_taylor = reconstruct_multiplier_taylor_from_runner_state(state)
    print("multiplier_taylor_enclosed=" f"{str(multiplier_taylor.closed).lower()}")
    if not multiplier_taylor.closed:
        print("check=failed: multiplier Taylor replay did not close")
        return 1
    intervals = [
        (
            Fraction.from_float(result.lower),
            Fraction.from_float(result.upper),
        )
        for result in state.results
        if result is not None
    ]
    enclosure = reconstruct_chapter5_wlc_quartic_coefficient_intervals(intervals)
    sphere = bound_chapter5_wlc_quartic_unit_sphere(enclosure)
    frobenius = bound_chapter5_wlc_quartic_tensor_frobenius(enclosure)
    target = evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
    )
    center_budget_positive = bool(
        frobenius.directed_rounding_closed
        and target.closed
        and frobenius.tensor_frobenius_upper < target.maximum_uniform_fourth_response
    )
    print(
        "quartic_unit_sphere_absolute_upper="
        f"{sphere.unit_sphere_absolute_upper_bound:.12g}"
    )
    print("quartic_tensor_frobenius_upper=" f"{frobenius.tensor_frobenius_upper:.12g}")
    print(
        "quartic_center_tensor_target=" f"{target.maximum_uniform_fourth_response:.12g}"
    )
    print(
        "quartic_center_tensor_budget_positive="
        f"{str(center_budget_positive).lower()}"
    )
    if not center_budget_positive:
        print("check=failed: center quartic tensor exhausts the low-ball budget")
        return 1
    print("check=passed: all 35 Arb directions reconstructed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
