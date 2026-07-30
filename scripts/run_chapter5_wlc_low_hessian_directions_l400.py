#!/usr/bin/env python3
"""Durable ten-ray L400 retained-low fixed-mass Hessian runner."""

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

from chromonic.chapter5_wlc_low_hessian_reconstruction import (
    bound_chapter5_wlc_symmetric_hessian_operator_norm,
    bound_chapter5_wlc_symmetric_hessian_spectral_norm,
    chapter5_wlc_symmetric_hessian_direction_design,
    reconstruct_chapter5_wlc_symmetric_hessian_intervals,
)
from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)

try:
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        LENGTH_CUTOFF,
        PRECISION_BITS,
    )
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        Chapter5WLCQuarticSourceData,
        _load_source_cache,
        _outward_rescale_interval,
        _parse_direction_indices,
        _source_signature,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_p2_l400 import (
        LENGTH_CUTOFF,
        PRECISION_BITS,
    )
    from run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        Chapter5WLCQuarticSourceData,
        _load_source_cache,
        _outward_rescale_interval,
        _parse_direction_indices,
        _source_signature,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )


DEFAULT_CHECKPOINT = Path(".chapter5-checkpoints/chapter5-wlc-low-hessian-l400.json")
DEFAULT_DENSITY_TUBE_CHECKPOINT = Path(
    ".chapter5-checkpoints/chapter5-wlc-low-hessian-density-tube-l400.json"
)


def _low_hessian_source_signature(
    source: Chapter5WLCQuarticSourceData,
    *,
    target_density_radius: float = 0.0,
) -> str:
    design = chapter5_wlc_symmetric_hessian_direction_design()
    digest = hashlib.sha256()
    digest.update(_source_signature(source).encode("ascii"))
    payload: tuple[Any, ...] = (
        "chapter5-low-hessian-10-ray-v2-order2",
        design.directions,
        LENGTH_CUTOFF,
        PRECISION_BITS,
    )
    if target_density_radius != 0.0:
        payload = (
            "chapter5-low-hessian-density-tube-10-ray-v1-order2",
            design.directions,
            LENGTH_CUTOFF,
            PRECISION_BITS,
            float(target_density_radius).hex(),
        )
    digest.update(repr(payload).encode("ascii"))
    return digest.hexdigest()


def _normalized_second_derivative_ball(jet: Any) -> Any:
    if jet.order < 2 or not jet.closed:
        raise ValueError("fixed-mass direction jet must close through order two")
    return jet.normalized_second_derivative_ball


def _production_evaluator(
    source: Chapter5WLCQuarticSourceData,
    *,
    target_density_radius: float = 0.0,
):
    low_weights = np.asarray(source.interaction_weights, dtype=float)

    def evaluate(index: int, direction: tuple[int, ...]) -> dict[str, Any]:
        del index
        started = time.monotonic()
        squared_norm = sum(component * component for component in direction)
        if squared_norm <= 0:
            raise ValueError("production direction must be nonzero")
        norm = math.sqrt(float(squared_norm))
        common_gaunt = sum(
            float(direction[mode])
            / norm
            * math.sqrt(float(low_weights[mode]))
            * source.gaunt_top4[mode]
            for mode in range(4)
        )
        jet = evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=source.generator,
            gaunt_matrices=(np.asarray(common_gaunt, dtype=float),),
            interaction_weights=(1.0,),
            direction_coordinates=(1.0,),
            lambda_effective=source.lambda_effective,
            activity_prefactor=1.0,
            target_molecular_density=source.molecular_density,
            spectral_gap_lower=source.spectral_gap_lower,
            length_cutoff=LENGTH_CUTOFF,
            precision_bits=PRECISION_BITS,
            maximum_order=2,
            target_molecular_density_radius=target_density_radius,
        )
        second = _normalized_second_derivative_ball(jet)
        lower, upper = _outward_rescale_interval(
            second.lower(),
            second.upper(),
            float(squared_norm),
        )
        return {
            "lower": lower,
            "upper": upper,
            "jet_closed": bool(jet.closed and second.is_finite()),
            "elapsed_seconds": time.monotonic() - started,
        }

    return evaluate


def _print_completion(state: Any) -> None:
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
        print("center_low_block_certified=false")
        print("status=low_hessian_direction_run_checkpointed")
        return
    intervals = tuple(
        (
            Fraction.from_float(result.lower),
            Fraction.from_float(result.upper),
        )
        for result in state.results
        if result is not None
    )
    reconstruction = reconstruct_chapter5_wlc_symmetric_hessian_intervals(intervals)
    row_sum_bound = bound_chapter5_wlc_symmetric_hessian_operator_norm(
        reconstruction.matrix_intervals
    )
    spectral_bound = bound_chapter5_wlc_symmetric_hessian_spectral_norm(
        reconstruction.matrix_intervals
    )
    certified = bool(
        all(result is not None and result.jet_closed for result in state.results)
        and reconstruction.closed
        and row_sum_bound.closed
        and spectral_bound.closed
        and spectral_bound.strict_contraction
    )
    print(
        "center_low_response_row_sum_upper=" f"{row_sum_bound.operator_norm_upper:.12g}"
    )
    print(
        "center_low_response_midpoint_spectral_upper="
        f"{spectral_bound.midpoint_spectral_upper:.12g}"
    )
    print(
        "center_low_response_interval_perturbation_upper="
        f"{spectral_bound.interval_perturbation_operator_upper:.12g}"
    )
    print(
        "center_low_response_operator_norm_upper="
        f"{spectral_bound.operator_norm_upper:.12g}"
    )
    print(f"center_low_block_certified={str(certified).lower()}")
    print(
        "status="
        + (
            "low_hessian_center_block_closed"
            if certified
            else "low_hessian_center_block_open"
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
    parser.add_argument("--max-new-directions", type=int)
    parser.add_argument("--direction-index", type=int)
    parser.add_argument("--direction-indices", type=_parse_direction_indices)
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument(
        "--target-density-radius",
        type=float,
        default=0.0,
        help="enclose fixed-mass response over rho +/- this radius",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    target_density_radius = float(arguments.target_density_radius)
    if not math.isfinite(target_density_radius) or target_density_radius < 0.0:
        raise ValueError("target-density-radius must be finite and nonnegative")
    checkpoint = arguments.checkpoint
    if checkpoint is None:
        checkpoint = (
            DEFAULT_DENSITY_TUBE_CHECKPOINT
            if target_density_radius > 0.0
            else DEFAULT_CHECKPOINT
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
    design = chapter5_wlc_symmetric_hessian_direction_design()
    if arguments.status_only:
        if not checkpoint.exists():
            print(f"checkpoint={checkpoint}")
            print("completed=0/10")
        else:
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            print(f"checkpoint={checkpoint}")
            print(
                f"completed={len(payload.get('results', {}))}/"
                f"{int(payload.get('total_directions', 0))}"
            )
        print("center_low_block_certified=false")
        print("status=status_only_does_not_reconstruct_hessian")
        return 0
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the production runner")
    if not arguments.source_cache.exists():
        raise RuntimeError("authoritative L400 source cache is missing")
    source = _load_source_cache(arguments.source_cache)
    if target_density_radius >= source.molecular_density:
        raise ValueError(
            "target-density-radius must be smaller than the source density"
        )
    signature = _low_hessian_source_signature(
        source,
        target_density_radius=target_density_radius,
    )
    evaluator = _production_evaluator(
        source,
        target_density_radius=target_density_radius,
    )
    if arguments.direction_indices is not None:
        state = run_direction_index_queue(
            checkpoint_path=checkpoint,
            source_signature=signature,
            directions=design.directions,
            direction_indices=arguments.direction_indices,
            evaluator=evaluator,
        )
    elif arguments.direction_index is not None:
        state = run_selected_direction_job(
            checkpoint_path=checkpoint,
            source_signature=signature,
            directions=design.directions,
            direction_index=arguments.direction_index,
            evaluator=evaluator,
        )
    else:
        state = run_direction_jobs(
            checkpoint_path=checkpoint,
            source_signature=signature,
            directions=design.directions,
            evaluator=evaluator,
            maximum_new_directions=arguments.max_new_directions,
        )
    _print_completion(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
