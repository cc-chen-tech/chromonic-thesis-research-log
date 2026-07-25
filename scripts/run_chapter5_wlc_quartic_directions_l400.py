#!/usr/bin/env python3
"""Durable 35-direction Arb runner for the Chapter 5 L400 source."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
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
    bound_chapter5_wlc_quartic_unit_sphere,
    chapter5_wlc_quartic_direction_design,
    reconstruct_chapter5_wlc_quartic_coefficient_intervals,
)
from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
    evaluate_chapter6_arb_p2_center_fourth_response,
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
DEFAULT_CHECKPOINT = Path(
    ".chapter5-checkpoints/chapter5-wlc-quartic-l400.json"
)
DEFAULT_SOURCE_CACHE = Path(
    ".chapter5-checkpoints/chapter5-wlc-source-l400.npz"
)


@dataclass(frozen=True)
class Chapter5WLCQuarticDirectionResult:
    index: int
    direction: tuple[int, ...]
    lower: float
    upper: float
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
) -> Chapter5WLCQuarticDirectionResult:
    required = {"lower", "upper", "jet_closed", "elapsed_seconds"}
    if set(raw) != required:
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
    return Chapter5WLCQuarticDirectionResult(
        index=index,
        direction=direction,
        lower=lower,
        upper=upper,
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


def _result_payload(result: Chapter5WLCQuarticDirectionResult) -> dict[str, Any]:
    return {
        "direction": list(result.direction),
        "elapsed_seconds": result.elapsed_seconds,
        "jet_closed": result.jet_closed,
        "lower": result.lower,
        "upper": result.upper,
    }


def _load_results(
    payload: dict[str, Any],
    directions: tuple[tuple[int, ...], ...],
) -> list[Chapter5WLCQuarticDirectionResult | None]:
    raw_results = payload.get("results")
    if not isinstance(raw_results, dict):
        raise ValueError("checkpoint results must be an object")
    results: list[Chapter5WLCQuarticDirectionResult | None] = [
        None for _ in directions
    ]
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
            for field in ("lower", "upper", "jet_closed", "elapsed_seconds")
            if field in raw
        }
        results[index] = _validated_result(
            index,
            directions[index],
            result_fields,
        )
    return results


def run_direction_jobs(
    *,
    checkpoint_path: Path,
    source_signature: str,
    directions: Sequence[Sequence[int]],
    evaluator: Callable[[int, tuple[int, ...]], dict[str, Any]],
    maximum_new_directions: int | None = None,
    runtime_versions: dict[str, str] | None = None,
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
    normalized_directions = tuple(
        tuple(int(component) for component in direction)
        for direction in directions
    )
    if (
        not normalized_directions
        or any(len(direction) != 4 for direction in normalized_directions)
    ):
        raise ValueError("direction design must contain nonempty 4-vectors")
    design_signature = _direction_signature(normalized_directions)
    versions = dict(_runtime_versions() if runtime_versions is None else runtime_versions)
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
        results = _load_results(payload, normalized_directions)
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
        result = _validated_result(index, direction, evaluator(index, direction))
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


def _production_evaluator(source: Chapter5WLCQuarticSourceData):
    density = source.molecular_density
    weights = source.interaction_weights

    def evaluate(index: int, direction: tuple[int, ...]) -> dict[str, Any]:
        del index
        started = time.monotonic()
        gaunt = sum(
            float(direction[mode])
            * math.sqrt(float(weights[mode]))
            * source.gaunt_top4[mode]
            for mode in range(4)
        )
        jet = evaluate_chapter6_arb_fixed_mass_p2_jet(
            generator=source.generator,
            p2_gaunt_matrix=np.asarray(gaunt, dtype=float),
            interaction_weight=1.0,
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
        lower, upper = _outward_binary64_interval(
            response.normalized_fourth_derivative_ball.lower(),
            response.normalized_fourth_derivative_ball.upper(),
        )
        return {
            "lower": lower,
            "upper": upper,
            "jet_closed": bool(jet.closed and response.closed),
            "elapsed_seconds": time.monotonic() - started,
        }

    return evaluate


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source-cache", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--max-new-directions", type=int)
    parser.add_argument("--status-only", action="store_true")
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
    if arguments.status_only:
        if not arguments.checkpoint.exists():
            print(f"checkpoint={arguments.checkpoint}")
            print("status=missing")
            return 1
        payload = json.loads(arguments.checkpoint.read_text(encoding="utf-8"))
        completed = len(payload.get("results", {}))
        total = int(payload.get("total_directions", 0))
        print(f"checkpoint={arguments.checkpoint}")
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
    state = run_direction_jobs(
        checkpoint_path=arguments.checkpoint,
        source_signature=_source_signature(source),
        directions=design.directions,
        evaluator=_production_evaluator(source),
        maximum_new_directions=arguments.max_new_directions,
    )
    _print_state(state)
    if not state.complete:
        print("check=checkpointed: rerun the same command to resume")
        return 0
    if any(result is None or not result.jet_closed for result in state.results):
        print("check=failed: at least one Arb direction did not close")
        return 1
    intervals = [
        (
            Fraction.from_float(result.lower),
            Fraction.from_float(result.upper),
        )
        for result in state.results
        if result is not None
    ]
    enclosure = reconstruct_chapter5_wlc_quartic_coefficient_intervals(
        intervals
    )
    sphere = bound_chapter5_wlc_quartic_unit_sphere(enclosure)
    print(
        "quartic_unit_sphere_absolute_upper="
        f"{sphere.unit_sphere_absolute_upper_bound:.12g}"
    )
    print("check=passed: all 35 Arb directions reconstructed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
