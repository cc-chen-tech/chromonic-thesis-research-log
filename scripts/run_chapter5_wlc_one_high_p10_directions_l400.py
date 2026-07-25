#!/usr/bin/env python3
"""Durable 20-direction runner for one L400 high/three-low tensor.

P10 remains the default production mode.  Higher even modes use the same
exact cubic design but receive distinct source signatures and checkpoints.
"""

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
from chromonic.chapter5_wlc_one_high_reconstruction import (
    bound_chapter5_wlc_one_high_cubic_sector_frobenius,
    bound_chapter5_wlc_one_high_cubic_unit_sphere,
    chapter5_wlc_one_high_cubic_direction_design,
    reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_source_correlated_one_high_jet,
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
        HIGH_DEGREE,
    )
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        Chapter5WLCQuarticSourceData,
        _load_source_cache,
        _parse_direction_indices,
        _source_signature,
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
        HIGH_DEGREE,
    )
    from run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        Chapter5WLCQuarticSourceData,
        _load_source_cache,
        _parse_direction_indices,
        _source_signature,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )


DEFAULT_CHECKPOINT = Path(".chapter5-checkpoints/chapter5-wlc-one-high-p10-l400.json")


def _parse_high_degree(value: str) -> int:
    degree = int(value)
    if degree < 10 or degree % 2:
        raise ValueError("high degree must be an even integer at least 10")
    return degree


def _checkpoint_for_high_degree(high_degree: int) -> Path:
    if high_degree == HIGH_DEGREE:
        return DEFAULT_CHECKPOINT
    return Path(
        ".chapter5-checkpoints/" f"chapter5-wlc-one-high-p{high_degree}-l400.json"
    )


def _tensor_source_signature(
    source: Chapter5WLCQuarticSourceData,
    high_gaunt: np.ndarray,
    high_weight: float,
    *,
    high_degree: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(_source_signature(source).encode("ascii"))
    digest.update(np.asarray(high_gaunt, dtype=float).tobytes())
    digest.update(float(high_weight).hex().encode("ascii"))
    digest.update(
        repr(
            (
                high_degree,
                GAUNT_QUADRATURE_POINTS,
                LENGTH_CUTOFF,
                PRECISION_BITS,
            )
        ).encode("ascii")
    )
    return digest.hexdigest()


def _production_evaluator(
    source: Chapter5WLCQuarticSourceData,
    high_gaunt: np.ndarray,
    high_weight: float,
):
    low_weights = np.asarray(source.interaction_weights, dtype=float)

    def evaluate(index: int, direction: tuple[int, ...]) -> dict[str, Any]:
        del index
        started = time.monotonic()
        common_gaunt = sum(
            float(direction[mode])
            * math.sqrt(float(low_weights[mode]))
            * source.gaunt_top4[mode]
            for mode in range(4)
        )
        fixed_mass = evaluate_chapter6_arb_fixed_mass_p2_jet(
            generator=source.generator,
            p2_gaunt_matrix=np.asarray(common_gaunt, dtype=float),
            interaction_weight=1.0,
            lambda_effective=source.lambda_effective,
            activity_prefactor=1.0,
            target_molecular_density=source.molecular_density,
            spectral_gap_lower=source.spectral_gap_lower,
            length_cutoff=LENGTH_CUTOFF,
            precision_bits=PRECISION_BITS,
        )
        response = evaluate_chapter6_arb_source_correlated_one_high_jet(
            generator=source.generator,
            common_gaunt_matrix=np.asarray(common_gaunt, dtype=float),
            common_interaction_weight=1.0,
            high_gaunt_matrix=high_gaunt,
            high_interaction_weight=high_weight,
            fixed_mass_jet=fixed_mass,
            activity_prefactor=1.0,
            target_molecular_density=source.molecular_density,
            spectral_gap_lower=source.spectral_gap_lower,
            precision_bits=PRECISION_BITS,
        )
        ball = response.normalized_one_high_third_derivative_ball
        return {
            "lower": math.nextafter(float(ball.lower()), -math.inf),
            "upper": math.nextafter(float(ball.upper()), math.inf),
            "jet_closed": bool(fixed_mass.closed and response.closed),
            "elapsed_seconds": time.monotonic() - started,
        }

    return evaluate


def _print_completion(state: Any, *, high_degree: int = HIGH_DEGREE) -> None:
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
        print("one_high_low_sphere_bound_certified=false")
        print(f"status=one_high_p{high_degree}_direction_run_checkpointed")
        return
    intervals = tuple(
        (Fraction(result.lower), Fraction(result.upper))
        for result in state.results
        if result is not None
    )
    enclosure = reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals(intervals)
    bound = bound_chapter5_wlc_one_high_cubic_unit_sphere(enclosure)
    sector = bound_chapter5_wlc_one_high_cubic_sector_frobenius(
        enclosure,
    )
    closed = bool(
        all(result is not None and result.jet_closed for result in state.results)
        and enclosure.coefficient_intervals_closed
        and bound.directed_rounding_closed
    )
    sector_closed = bool(closed and sector.directed_rounding_closed)
    target = evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
    )
    budget_positive = bool(
        sector_closed
        and target.closed
        and sector.one_high_sector_frobenius_upper
        < target.maximum_uniform_fourth_response
    )
    print(
        "one_high_low_sphere_abs_upper="
        f"{bound.unit_sphere_absolute_upper_bound:.12g}"
    )
    print(f"one_high_low_sphere_bound_certified={str(closed).lower()}")
    print(
        "one_high_low_cubic_frobenius_upper=" f"{sector.low_cubic_frobenius_upper:.12g}"
    )
    print("one_high_symmetric_slot_count=" f"{sector.symmetric_high_slot_count}")
    print(
        "one_high_sector_frobenius_upper="
        f"{sector.one_high_sector_frobenius_upper:.12g}"
    )
    print("one_high_sector_frobenius_certified=" f"{str(sector_closed).lower()}")
    print("one_high_sector_target=" f"{target.maximum_uniform_fourth_response:.12g}")
    print("one_high_sector_budget_positive=" f"{str(budget_positive).lower()}")
    print(
        "status="
        + (
            "one_high_p10_sector_budget_closed"
            if budget_positive and high_degree == 10
            else (
                f"one_high_p{high_degree}_sector_budget_closed"
                if budget_positive
                else f"one_high_p{high_degree}_low_sphere_bound_open"
            )
        )
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--high-degree",
        type=_parse_high_degree,
        default=HIGH_DEGREE,
    )
    parser.add_argument(
        "--source-cache",
        type=Path,
        default=DEFAULT_SOURCE_CACHE,
    )
    parser.add_argument("--max-new-directions", type=int)
    parser.add_argument("--direction-index", type=int)
    parser.add_argument("--direction-indices", type=_parse_direction_indices)
    parser.add_argument("--status-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    high_degree = int(arguments.high_degree)
    checkpoint = (
        arguments.checkpoint
        if arguments.checkpoint is not None
        else _checkpoint_for_high_degree(high_degree)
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
            print("completed=0/20")
            print("one_high_low_sphere_bound_certified=false")
            return 0
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        completed = len(payload.get("results", {}))
        total = int(payload.get("total_directions", 0))
        print(f"checkpoint={checkpoint}")
        print(f"completed={completed}/{total}")
        print("one_high_low_sphere_bound_certified=false")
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
    design = chapter5_wlc_one_high_cubic_direction_design()
    source_signature = _tensor_source_signature(
        source,
        high_gaunt,
        high_weight,
        high_degree=high_degree,
    )
    evaluator = _production_evaluator(source, high_gaunt, high_weight)
    if arguments.direction_indices is not None:
        state = run_direction_index_queue(
            checkpoint_path=checkpoint,
            source_signature=source_signature,
            directions=design.directions,
            direction_indices=arguments.direction_indices,
            evaluator=evaluator,
        )
    elif arguments.direction_index is None:
        state = run_direction_jobs(
            checkpoint_path=checkpoint,
            source_signature=source_signature,
            directions=design.directions,
            evaluator=evaluator,
            maximum_new_directions=arguments.max_new_directions,
        )
    else:
        state = run_selected_direction_job(
            checkpoint_path=checkpoint,
            source_signature=source_signature,
            directions=design.directions,
            direction_index=arguments.direction_index,
            evaluator=evaluator,
        )
    _print_completion(state, high_degree=high_degree)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
