#!/usr/bin/env python3
"""Durable 15-direction L400 runner for one selected multihigh mode."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from chromonic.chapter5_wlc import even_legendre_gaunt_slice
from chromonic.chapter5_wlc_arb_low_ball import (
    evaluate_chapter5_wlc_low_ball_variation_target,
)
from chromonic.chapter5_wlc_high_tail_targets import (
    evaluate_chapter5_wlc_high_tail_targets,
)
from chromonic.chapter5_wlc_multihigh_reconstruction import (
    bound_chapter5_wlc_multihigh_sector_frobenius,
    chapter5_wlc_multihigh_direction_design,
    reconstruct_chapter5_wlc_multihigh_coefficient_intervals,
)
from chromonic.chapter5_wlc_one_high_reconstruction import (
    chapter5_wlc_one_high_cubic_direction_design,
    reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals,
)
from chromonic.chapter5_wlc_quartic_reconstruction import (
    chapter5_wlc_quartic_direction_design,
    reconstruct_chapter5_wlc_quartic_coefficient_intervals,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
    evaluate_chapter6_arb_fixed_mass_p2_jet,
    evaluate_chapter6_arb_p2_center_fourth_response,
)
from chromonic.odf import onsager_legendre_eigenvalue

try:
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        LENGTH_CUTOFF,
        LOW_VARIATION_TRIAL,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
        WORKING_ENERGY_RADIUS,
    )
    from scripts.check_chapter5_wlc_arb_p2_p10_correlated_l400 import (
        GAUNT_QUADRATURE_POINTS,
    )
    from scripts.run_chapter5_wlc_one_high_p10_directions_l400 import (
        _checkpoint_for_high_degree as _one_high_checkpoint,
        _parse_high_degree,
        _tensor_source_signature,
    )
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_CHECKPOINT as DEFAULT_LOW_CHECKPOINT,
        DEFAULT_SOURCE_CACHE,
        EXACT_INFINITE_CHECKPOINT as EXACT_INFINITE_LOW_CHECKPOINT,
        Chapter5WLCQuarticSourceData,
        _load_source_cache,
        _outward_rescale_interval,
        _parse_direction_indices,
        _quartic_source_signature,
        _source_signature,
        load_chapter5_wlc_quartic_runner_state,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_p2_l400 import (
        LENGTH_CUTOFF,
        LOW_VARIATION_TRIAL,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
        WORKING_ENERGY_RADIUS,
    )
    from check_chapter5_wlc_arb_p2_p10_correlated_l400 import (
        GAUNT_QUADRATURE_POINTS,
    )
    from run_chapter5_wlc_one_high_p10_directions_l400 import (
        _checkpoint_for_high_degree as _one_high_checkpoint,
        _parse_high_degree,
        _tensor_source_signature,
    )
    from run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_CHECKPOINT as DEFAULT_LOW_CHECKPOINT,
        DEFAULT_SOURCE_CACHE,
        EXACT_INFINITE_CHECKPOINT as EXACT_INFINITE_LOW_CHECKPOINT,
        Chapter5WLCQuarticSourceData,
        _load_source_cache,
        _outward_rescale_interval,
        _parse_direction_indices,
        _quartic_source_signature,
        _source_signature,
        load_chapter5_wlc_quartic_runner_state,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )


DEFAULT_HIGH_DEGREE = 12
DEFAULT_CHECKPOINT = Path(".chapter5-checkpoints/chapter5-wlc-multihigh-p12-l400.json")


def _low_checkpoint_for_reconstruction(
    *,
    exact_infinite_length: bool,
) -> Path:
    """Select a pure-low tensor with matching aggregate-length semantics."""

    return (
        EXACT_INFINITE_LOW_CHECKPOINT
        if exact_infinite_length
        else DEFAULT_LOW_CHECKPOINT
    )


def _checkpoint_for_high_degree(
    high_degree: int,
    *,
    exact_infinite_length: bool = False,
) -> Path:
    suffix = "-exact-infinite" if exact_infinite_length else ""
    if high_degree == DEFAULT_HIGH_DEGREE:
        if not exact_infinite_length:
            return DEFAULT_CHECKPOINT
        return DEFAULT_CHECKPOINT.with_name(
            f"chapter5-wlc-multihigh-p{high_degree}-l400{suffix}.json"
        )
    return Path(
        ".chapter5-checkpoints/"
        f"chapter5-wlc-multihigh-p{high_degree}-l400{suffix}.json"
    )


def _multihigh_source_signature(
    source: Chapter5WLCQuarticSourceData,
    high_gaunt: np.ndarray,
    high_weight: float,
    *,
    high_degree: int,
    exact_infinite_length: bool = False,
) -> str:
    digest = hashlib.sha256()
    digest.update(_source_signature(source).encode("ascii"))
    digest.update(np.asarray(high_gaunt, dtype=float).tobytes())
    digest.update(float(high_weight).hex().encode("ascii"))
    signature_controls = (
        (
            "chapter5-multihigh-15-ray-v2-exact-infinite",
            high_degree,
            GAUNT_QUADRATURE_POINTS,
            PRECISION_BITS,
        )
        if exact_infinite_length
        else (
            "chapter5-multihigh-15-ray-v1",
            high_degree,
            GAUNT_QUADRATURE_POINTS,
            LENGTH_CUTOFF,
            PRECISION_BITS,
        )
    )
    digest.update(repr(signature_controls).encode("ascii"))
    return digest.hexdigest()


def _production_evaluator(
    source: Chapter5WLCQuarticSourceData,
    high_gaunt: np.ndarray,
    high_weight: float,
):
    gaunts = (*tuple(source.gaunt_top4), np.asarray(high_gaunt, dtype=float))
    weights = (*tuple(source.interaction_weights), float(high_weight))

    def evaluate(index: int, direction: tuple[int, ...]) -> dict[str, Any]:
        del index
        started = time.monotonic()
        squared_norm = sum(component * component for component in direction)
        if squared_norm <= 0:
            raise ValueError("production direction must be nonzero")
        normalization_weight = 1.0 / float(squared_norm)
        combined_gaunt = sum(
            float(direction[mode]) * math.sqrt(float(weights[mode])) * gaunts[mode]
            for mode in range(5)
        )
        jet = evaluate_chapter6_arb_fixed_mass_p2_jet(
            generator=source.generator,
            p2_gaunt_matrix=np.asarray(combined_gaunt, dtype=float),
            interaction_weight=normalization_weight,
            lambda_effective=source.lambda_effective,
            activity_prefactor=1.0,
            target_molecular_density=source.molecular_density,
            spectral_gap_lower=source.spectral_gap_lower,
            length_cutoff=LENGTH_CUTOFF,
            precision_bits=PRECISION_BITS,
        )
        response = evaluate_chapter6_arb_p2_center_fourth_response(
            jet,
            working_energy_radius=WORKING_ENERGY_RADIUS,
            outward_tensor_variation_allowance=LOW_VARIATION_TRIAL,
        )
        lower, upper = _outward_rescale_interval(
            response.normalized_fourth_derivative_ball.lower(),
            response.normalized_fourth_derivative_ball.upper(),
            normalization_weight**-2.0,
        )
        return {
            "lower": lower,
            "upper": upper,
            "jet_closed": bool(
                jet.closed and response.p2_center_fourth_response_enclosed
            ),
            "elapsed_seconds": time.monotonic() - started,
        }

    return evaluate


def _exact_infinite_production_evaluator(
    source: Chapter5WLCQuarticSourceData,
    high_gaunt: np.ndarray,
    high_weight: float,
):
    gaunts = (*tuple(source.gaunt_top4), np.asarray(high_gaunt, dtype=float))
    weights = (*tuple(source.interaction_weights), float(high_weight))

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
            target_molecular_density=source.molecular_density,
            spectral_gap_lower=source.spectral_gap_lower,
            length_cutoff=1,
            precision_bits=PRECISION_BITS,
            normalize_direction_coordinates=True,
            exact_infinite_length=True,
            maximum_order=4,
        )
        ball = jet.normalized_fourth_derivative_ball
        if ball is None:
            raise RuntimeError("exact infinite fourth derivative was not evaluated")
        lower, upper = _outward_rescale_interval(
            ball.lower(),
            ball.upper(),
            float(squared_norm) ** 2,
        )
        return {
            "lower": lower,
            "upper": upper,
            "jet_closed": bool(
                jet.closed
                and jet.infinite_length_sum_certified
                and jet.length_cutoff_removed
            ),
            "elapsed_seconds": time.monotonic() - started,
        }

    return evaluate


def _known_tensor_enclosures(
    *,
    source: Chapter5WLCQuarticSourceData,
    high_gaunt: np.ndarray,
    high_weight: float,
    high_degree: int,
    exact_infinite_length: bool = False,
    low_checkpoint_path: Path | None = None,
    one_high_checkpoint_path: Path | None = None,
):
    low_design = chapter5_wlc_quartic_direction_design()
    if low_checkpoint_path is None:
        low_checkpoint = _low_checkpoint_for_reconstruction(
            exact_infinite_length=exact_infinite_length,
        )
        low_runtime_versions = None
    else:
        low_checkpoint = Path(low_checkpoint_path)
        low_runtime_versions = json.loads(
            low_checkpoint.read_text(encoding="utf-8")
        ).get("runtime_versions")
    low_state = load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=low_checkpoint,
        source_signature=_quartic_source_signature(
            source,
            exact_infinite_length=exact_infinite_length,
        ),
        directions=low_design.directions,
        runtime_versions=low_runtime_versions,
        require_complete=True,
        require_multiplier_coefficients=True,
    )
    if any(
        result is None or not result.jet_closed
        for result in low_state.results
    ):
        raise RuntimeError(
            "every prerequisite low direction must have jet_closed=true"
        )
    low = reconstruct_chapter5_wlc_quartic_coefficient_intervals(
        tuple(
            (
                Fraction.from_float(result.lower),
                Fraction.from_float(result.upper),
            )
            for result in low_state.results
            if result is not None
        )
    )
    one_high_design = chapter5_wlc_one_high_cubic_direction_design()
    if one_high_checkpoint_path is None:
        one_high_checkpoint = _one_high_checkpoint(high_degree)
        one_high_runtime_versions = None
    else:
        one_high_checkpoint = Path(one_high_checkpoint_path)
        one_high_runtime_versions = json.loads(
            one_high_checkpoint.read_text(encoding="utf-8")
        ).get("runtime_versions")
    one_high_state = load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=one_high_checkpoint,
        source_signature=_tensor_source_signature(
            source,
            high_gaunt,
            high_weight,
            high_degree=high_degree,
        ),
        directions=one_high_design.directions,
        runtime_versions=one_high_runtime_versions,
        require_complete=True,
    )
    if any(
        result is None or not result.jet_closed
        for result in one_high_state.results
    ):
        raise RuntimeError(
            "every prerequisite one-high direction must have jet_closed=true"
        )
    one_high = reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals(
        tuple(
            (
                Fraction.from_float(result.lower),
                Fraction.from_float(result.upper),
            )
            for result in one_high_state.results
            if result is not None
        )
    )
    return low, one_high


def _repeated_degree_normalized_constants(
    bound: Any,
    *,
    high_generator_square_weight: float,
) -> dict[int, float]:
    """Normalize repeated-degree sectors without promoting a uniform claim."""

    square_weight = float(high_generator_square_weight)
    if not math.isfinite(square_weight) or square_weight <= 0.0:
        raise ValueError("high_generator_square_weight must be positive")
    constants: dict[int, float] = {}
    for high_power in (2, 3, 4):
        numerator = float(bound.sector_frobenius_upper[high_power])
        denominator = (
            math.sqrt(math.comb(4, high_power))
            * square_weight ** (high_power / 2.0)
        )
        constants[high_power] = math.nextafter(
            numerator / denominator,
            math.inf,
        )
    return constants


def _print_completion(
    state: Any,
    *,
    high_degree: int,
    low_enclosure: Any | None = None,
    one_high_enclosure: Any | None = None,
    molecular_density: float | None = None,
    high_generator_square_weight: float | None = None,
) -> None:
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
    if not state.complete:
        print("multihigh_sector_certified=false")
        print(f"status=multihigh_p{high_degree}_direction_run_checkpointed")
        return
    if low_enclosure is None or one_high_enclosure is None:
        raise ValueError("complete multihigh replay requires the known tensors")
    intervals = tuple(
        (
            Fraction.from_float(result.lower),
            Fraction.from_float(result.upper),
        )
        for result in state.results
        if result is not None
    )
    enclosure = reconstruct_chapter5_wlc_multihigh_coefficient_intervals(
        low_enclosure,
        one_high_enclosure,
        intervals,
    )
    bound = bound_chapter5_wlc_multihigh_sector_frobenius(enclosure)
    target = evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
    )
    certified = bool(
        all(result is not None and result.jet_closed for result in state.results)
        and bound.directed_rounding_closed
        and target.closed
        and all(
            bound.sector_frobenius_upper[high_power]
            < target.maximum_uniform_fourth_response
            for high_power in (2, 3, 4)
        )
    )
    for high_power in (2, 3, 4):
        print(
            f"exactly_{high_power}_high_frobenius_upper="
            f"{bound.sector_frobenius_upper[high_power]:.12g}"
        )
    if molecular_density is None or high_generator_square_weight is None:
        raise ValueError(
            "complete replay requires normalized high-degree metadata"
        )
    normalized = _repeated_degree_normalized_constants(
        bound,
        high_generator_square_weight=high_generator_square_weight,
    )
    targets = (
        evaluate_chapter5_wlc_high_tail_targets(
            molecular_density=molecular_density,
            minimum_high_degree=12,
            low_variation_coefficient_budget=(
                target.maximum_uniform_fourth_response
            ),
        )
        if high_degree >= 12
        else None
    )
    for high_power in (2, 3, 4):
        print(
            f"repeated_degree_C{high_power}="
            f"{normalized[high_power]:.12g}"
        )
        if targets is None:
            print(f"p12_plus_C{high_power}_target=not_applicable")
            print(
                f"repeated_degree_C{high_power}_target_met=false"
            )
            continue
        target_constant = (
            targets.targets[
                high_power - 1
            ].maximum_normalized_response_constant
        )
        print(
            f"p12_plus_C{high_power}_target="
            f"{target_constant:.12g}"
        )
        print(
            f"repeated_degree_C{high_power}_target_met="
            f"{str(normalized[high_power] < target_constant).lower()}"
        )
    print("uniform_all_degree_normalized_comparison=false")
    print("multihigh_sector_target=" f"{target.maximum_uniform_fourth_response:.12g}")
    print(f"multihigh_sector_certified={str(certified).lower()}")
    print(
        "status="
        + (
            f"multihigh_p{high_degree}_center_sectors_closed"
            if certified
            else f"multihigh_p{high_degree}_center_sectors_open"
        )
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--source-cache",
        type=Path,
        default=DEFAULT_SOURCE_CACHE,
    )
    parser.add_argument(
        "--high-degree",
        type=_parse_high_degree,
        default=DEFAULT_HIGH_DEGREE,
    )
    parser.add_argument("--max-new-directions", type=int)
    parser.add_argument("--direction-index", type=int)
    parser.add_argument("--direction-indices", type=_parse_direction_indices)
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--exact-infinite-length", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    high_degree = int(arguments.high_degree)
    checkpoint = (
        arguments.checkpoint
        if arguments.checkpoint is not None
        else _checkpoint_for_high_degree(
            high_degree,
            exact_infinite_length=arguments.exact_infinite_length,
        )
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
    if arguments.status_only:
        if not checkpoint.exists():
            print(f"checkpoint={checkpoint}")
            print("completed=0/15")
            print("multihigh_sector_certified=false")
            return 0
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        completed = len(payload.get("results", {}))
        total = int(payload.get("total_directions", 0))
        print(f"checkpoint={checkpoint}")
        print(f"completed={completed}/{total}")
        print("multihigh_sector_certified=false")
        print("status=status_only_does_not_reconstruct_tensor")
        return 0
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the production runner")
    if not arguments.source_cache.exists():
        raise RuntimeError("authoritative L400 source cache is missing")
    source = _load_source_cache(arguments.source_cache)
    high_gaunt = even_legendre_gaunt_slice(
        maximum_degree=MAXIMUM_DEGREE,
        direction_degree=high_degree,
        quadrature_points=GAUNT_QUADRATURE_POINTS,
    )
    high_weight = float(
        -2.0 * source.molecular_density * onsager_legendre_eigenvalue(high_degree)
    )
    design = chapter5_wlc_multihigh_direction_design()
    signature = _multihigh_source_signature(
        source,
        high_gaunt,
        high_weight,
        high_degree=high_degree,
        exact_infinite_length=arguments.exact_infinite_length,
    )
    evaluator = (
        _exact_infinite_production_evaluator(source, high_gaunt, high_weight)
        if arguments.exact_infinite_length
        else _production_evaluator(source, high_gaunt, high_weight)
    )
    if arguments.direction_indices is not None:
        state = run_direction_index_queue(
            checkpoint_path=checkpoint,
            source_signature=signature,
            directions=design.directions,
            direction_indices=arguments.direction_indices,
            evaluator=evaluator,
        )
    elif arguments.direction_index is None:
        state = run_direction_jobs(
            checkpoint_path=checkpoint,
            source_signature=signature,
            directions=design.directions,
            evaluator=evaluator,
            maximum_new_directions=arguments.max_new_directions,
        )
    else:
        state = run_selected_direction_job(
            checkpoint_path=checkpoint,
            source_signature=signature,
            directions=design.directions,
            direction_index=arguments.direction_index,
            evaluator=evaluator,
        )
    if state.complete:
        low, one_high = _known_tensor_enclosures(
            source=source,
            high_gaunt=high_gaunt,
            high_weight=high_weight,
            high_degree=high_degree,
            exact_infinite_length=arguments.exact_infinite_length,
        )
    else:
        low = None
        one_high = None
    _print_completion(
        state,
        high_degree=high_degree,
        low_enclosure=low,
        one_high_enclosure=one_high,
        molecular_density=source.molecular_density,
        high_generator_square_weight=math.nextafter(
            high_weight * (2 * high_degree + 1),
            0.0,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
