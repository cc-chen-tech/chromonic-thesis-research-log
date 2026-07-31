#!/usr/bin/env python3
"""Durable 21-direction L400 runner for two distinct high angular modes."""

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
from chromonic.chapter5_wlc_distinct_high_reconstruction import (
    bound_chapter5_wlc_distinct_two_high_frobenius,
    chapter5_wlc_distinct_two_high_direction_design,
    reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals,
)
from chromonic.chapter5_wlc_multihigh_reconstruction import (
    chapter5_wlc_multihigh_direction_design,
    reconstruct_chapter5_wlc_multihigh_coefficient_intervals,
)
from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.odf import onsager_legendre_eigenvalue

try:
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        LOW_VARIATION_TRIAL,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
        WORKING_ENERGY_RADIUS,
    )
    from scripts.check_chapter5_wlc_arb_p2_p10_correlated_l400 import (
        GAUNT_QUADRATURE_POINTS,
    )
    from scripts.run_chapter5_wlc_multihigh_directions_l400 import (
        _checkpoint_for_high_degree as _multihigh_checkpoint,
        _known_tensor_enclosures,
        _multihigh_source_signature,
    )
    from scripts.run_chapter5_wlc_one_high_p10_directions_l400 import (
        _parse_high_degree,
    )
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        Chapter5WLCQuarticSourceData,
        _load_source_cache,
        _outward_rescale_interval,
        _parse_direction_indices,
        _source_signature,
        load_chapter5_wlc_quartic_runner_state,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from check_chapter5_wlc_arb_p2_l400 import (
        LOW_VARIATION_TRIAL,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
        WORKING_ENERGY_RADIUS,
    )
    from check_chapter5_wlc_arb_p2_p10_correlated_l400 import (
        GAUNT_QUADRATURE_POINTS,
    )
    from run_chapter5_wlc_multihigh_directions_l400 import (
        _checkpoint_for_high_degree as _multihigh_checkpoint,
        _known_tensor_enclosures,
        _multihigh_source_signature,
    )
    from run_chapter5_wlc_one_high_p10_directions_l400 import (
        _parse_high_degree,
    )
    from run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        Chapter5WLCQuarticSourceData,
        _load_source_cache,
        _outward_rescale_interval,
        _parse_direction_indices,
        _source_signature,
        load_chapter5_wlc_quartic_runner_state,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )


DEFAULT_FIRST_HIGH_DEGREE = 14
DEFAULT_SECOND_HIGH_DEGREE = 16


def _canonical_high_degrees(first: int, second: int) -> tuple[int, int]:
    first = int(_parse_high_degree(str(first)))
    second = int(_parse_high_degree(str(second)))
    if first == second:
        raise ValueError("distinct-high degrees must be different")
    return tuple(sorted((first, second)))  # type: ignore[return-value]


def _checkpoint_for_high_degrees(first: int, second: int) -> Path:
    first, second = _canonical_high_degrees(first, second)
    return Path(
        ".chapter5-checkpoints/"
        f"chapter5-wlc-distinct-p{first}-p{second}-l400-exact-infinite.json"
    )


def _source_signature_for_high_degrees(
    source: Chapter5WLCQuarticSourceData,
    first_gaunt: np.ndarray,
    first_weight: float,
    second_gaunt: np.ndarray,
    second_weight: float,
    *,
    first_high_degree: int,
    second_high_degree: int,
) -> str:
    raw_first = int(_parse_high_degree(str(first_high_degree)))
    raw_second = int(_parse_high_degree(str(second_high_degree)))
    first_high_degree, second_high_degree = _canonical_high_degrees(
        first_high_degree,
        second_high_degree,
    )
    if raw_first > raw_second:
        first_gaunt, second_gaunt = second_gaunt, first_gaunt
        first_weight, second_weight = second_weight, first_weight
    digest = hashlib.sha256()
    digest.update(_source_signature(source).encode("ascii"))
    digest.update(np.asarray(first_gaunt, dtype=float).tobytes())
    digest.update(float(first_weight).hex().encode("ascii"))
    digest.update(np.asarray(second_gaunt, dtype=float).tobytes())
    digest.update(float(second_weight).hex().encode("ascii"))
    digest.update(
        repr(
            (
                "chapter5-distinct-two-high-21-ray-v1-exact-infinite",
                first_high_degree,
                second_high_degree,
                GAUNT_QUADRATURE_POINTS,
                PRECISION_BITS,
            )
        ).encode("ascii")
    )
    return digest.hexdigest()


def _production_evaluator(
    source: Chapter5WLCQuarticSourceData,
    first_gaunt: np.ndarray,
    first_weight: float,
    second_gaunt: np.ndarray,
    second_weight: float,
):
    gaunts = (
        *tuple(source.gaunt_top4),
        np.asarray(first_gaunt, dtype=float),
        np.asarray(second_gaunt, dtype=float),
    )
    weights = (
        *tuple(source.interaction_weights),
        float(first_weight),
        float(second_weight),
    )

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


def _single_high_tensors(
    *,
    source: Chapter5WLCQuarticSourceData,
    high_gaunt: np.ndarray,
    high_weight: float,
    high_degree: int,
    checkpoint_path: Path | None = None,
    low_checkpoint_path: Path | None = None,
    one_high_checkpoint_path: Path | None = None,
):
    low, one_high = _known_tensor_enclosures(
        source=source,
        high_gaunt=high_gaunt,
        high_weight=high_weight,
        high_degree=high_degree,
        exact_infinite_length=True,
        low_checkpoint_path=low_checkpoint_path,
        one_high_checkpoint_path=one_high_checkpoint_path,
    )
    design = chapter5_wlc_multihigh_direction_design()
    if checkpoint_path is None:
        checkpoint = _multihigh_checkpoint(
            high_degree,
            exact_infinite_length=True,
        )
        runtime_versions = None
    else:
        checkpoint = Path(checkpoint_path)
        runtime_versions = json.loads(
            checkpoint.read_text(encoding="utf-8")
        ).get("runtime_versions")
    state = load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=checkpoint,
        source_signature=_multihigh_source_signature(
            source,
            high_gaunt,
            high_weight,
            high_degree=high_degree,
            exact_infinite_length=True,
        ),
        directions=design.directions,
        runtime_versions=runtime_versions,
        require_complete=True,
    )
    if any(
        result is None or not result.jet_closed for result in state.results
    ):
        raise RuntimeError(
            "every prerequisite same-high direction must have jet_closed=true"
        )
    intervals = tuple(
        (
            Fraction.from_float(result.lower),
            Fraction.from_float(result.upper),
        )
        for result in state.results
        if result is not None
    )
    multihigh = reconstruct_chapter5_wlc_multihigh_coefficient_intervals(
        low,
        one_high,
        intervals,
    )
    return low, one_high, multihigh


def _known_tensors(
    *,
    source: Chapter5WLCQuarticSourceData,
    first_gaunt: np.ndarray,
    first_weight: float,
    first_high_degree: int,
    second_gaunt: np.ndarray,
    second_weight: float,
    second_high_degree: int,
    first_checkpoint_path: Path | None = None,
    second_checkpoint_path: Path | None = None,
    low_checkpoint_path: Path | None = None,
    first_one_high_checkpoint_path: Path | None = None,
    second_one_high_checkpoint_path: Path | None = None,
):
    low, first_one, first_multi = _single_high_tensors(
        source=source,
        high_gaunt=first_gaunt,
        high_weight=first_weight,
        high_degree=first_high_degree,
        checkpoint_path=first_checkpoint_path,
        low_checkpoint_path=low_checkpoint_path,
        one_high_checkpoint_path=first_one_high_checkpoint_path,
    )
    second_low, second_one, second_multi = _single_high_tensors(
        source=source,
        high_gaunt=second_gaunt,
        high_weight=second_weight,
        high_degree=second_high_degree,
        checkpoint_path=second_checkpoint_path,
        low_checkpoint_path=low_checkpoint_path,
        one_high_checkpoint_path=second_one_high_checkpoint_path,
    )
    if low.coefficient_intervals != second_low.coefficient_intervals:
        raise RuntimeError("single-high tensors do not share the same low tensor")
    return low, first_one, first_multi, second_one, second_multi


def _print_completion(
    state: Any,
    *,
    first_high_degree: int,
    second_high_degree: int,
    known_tensors: tuple[Any, ...] | None = None,
) -> None:
    first_high_degree, second_high_degree = _canonical_high_degrees(
        first_high_degree,
        second_high_degree,
    )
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
        print("distinct_high_sector_certified=false")
        print(
            f"status=distinct_p{first_high_degree}_p{second_high_degree}"
            "_direction_run_checkpointed"
        )
        return
    if known_tensors is None:
        raise ValueError("complete replay requires both single-high tensors")
    intervals = tuple(
        (
            Fraction.from_float(result.lower),
            Fraction.from_float(result.upper),
        )
        for result in state.results
        if result is not None
    )
    enclosure = reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
        *known_tensors,
        intervals,
    )
    bound = bound_chapter5_wlc_distinct_two_high_frobenius(enclosure)
    target = evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
    )
    certified = bool(
        all(result is not None and result.jet_closed for result in state.results)
        and bound.directed_rounding_closed
        and target.closed
        and bound.tensor_frobenius_upper
        < target.maximum_uniform_fourth_response
    )
    print(
        "distinct_high_frobenius_upper="
        f"{bound.tensor_frobenius_upper:.12g}"
    )
    for pair, value in sorted(
        bound.high_power_pair_frobenius_upper.items()
    ):
        print(
            f"high_power_pair_{pair[0]}_{pair[1]}_frobenius_upper="
            f"{value:.12g}"
        )
    print(
        "distinct_high_sector_target="
        f"{target.maximum_uniform_fourth_response:.12g}"
    )
    print(f"distinct_high_sector_certified={str(certified).lower()}")
    print("uniform_all_degree_comparison=false")
    print("full_p2468_ball_enclosed=false")
    print("continuum_source_enclosed=false")
    print("continuum_coercivity=false")
    print(
        f"status=distinct_p{first_high_degree}_p{second_high_degree}_"
        + ("center_sector_closed" if certified else "center_sector_open")
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source-cache", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument(
        "--first-high-degree",
        type=_parse_high_degree,
        default=DEFAULT_FIRST_HIGH_DEGREE,
    )
    parser.add_argument(
        "--second-high-degree",
        type=_parse_high_degree,
        default=DEFAULT_SECOND_HIGH_DEGREE,
    )
    parser.add_argument("--max-new-directions", type=int)
    parser.add_argument("--direction-index", type=int)
    parser.add_argument("--direction-indices", type=_parse_direction_indices)
    parser.add_argument("--status-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    first_degree, second_degree = _canonical_high_degrees(
        arguments.first_high_degree,
        arguments.second_high_degree,
    )
    checkpoint = (
        arguments.checkpoint
        if arguments.checkpoint is not None
        else _checkpoint_for_high_degrees(first_degree, second_degree)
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
            print("completed=0/21")
            print("distinct_high_sector_certified=false")
            return 0
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        completed = len(payload.get("results", {}))
        total = int(payload.get("total_directions", 0))
        print(f"checkpoint={checkpoint}")
        print(f"completed={completed}/{total}")
        print("distinct_high_sector_certified=false")
        print("status=status_only_does_not_reconstruct_tensor")
        return 0
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the production runner")
    if not arguments.source_cache.exists():
        raise RuntimeError("authoritative L400 source cache is missing")
    source = _load_source_cache(arguments.source_cache)
    first_gaunt = even_legendre_gaunt_slice(
        maximum_degree=MAXIMUM_DEGREE,
        direction_degree=first_degree,
        quadrature_points=GAUNT_QUADRATURE_POINTS,
    )
    second_gaunt = even_legendre_gaunt_slice(
        maximum_degree=MAXIMUM_DEGREE,
        direction_degree=second_degree,
        quadrature_points=GAUNT_QUADRATURE_POINTS,
    )
    first_weight = float(
        -2.0
        * source.molecular_density
        * onsager_legendre_eigenvalue(first_degree)
    )
    second_weight = float(
        -2.0
        * source.molecular_density
        * onsager_legendre_eigenvalue(second_degree)
    )
    design = chapter5_wlc_distinct_two_high_direction_design()
    signature = _source_signature_for_high_degrees(
        source,
        first_gaunt,
        first_weight,
        second_gaunt,
        second_weight,
        first_high_degree=first_degree,
        second_high_degree=second_degree,
    )
    evaluator = _production_evaluator(
        source,
        first_gaunt,
        first_weight,
        second_gaunt,
        second_weight,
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
    tensors = (
        _known_tensors(
            source=source,
            first_gaunt=first_gaunt,
            first_weight=first_weight,
            first_high_degree=first_degree,
            second_gaunt=second_gaunt,
            second_weight=second_weight,
            second_high_degree=second_degree,
        )
        if state.complete
        else None
    )
    _print_completion(
        state,
        first_high_degree=first_degree,
        second_high_degree=second_degree,
        known_tensors=tensors,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
