#!/usr/bin/env python3
"""Durable exact all-length L400 retained-low cubic-response runner."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
    evaluate_chapter6_arb_symmetric_cubic_tensor_nd,
)

try:
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        PRECISION_BITS,
        Chapter5WLCQuarticSourceData,
        _closed_float_ball,
        _load_source_cache,
        _outward_rescale_interval,
        _parse_direction_indices,
        _quartic_source_signature,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )
except ModuleNotFoundError:
    from run_chapter5_wlc_quartic_directions_l400 import (  # type: ignore[no-redef]
        DEFAULT_SOURCE_CACHE,
        PRECISION_BITS,
        Chapter5WLCQuarticSourceData,
        _closed_float_ball,
        _load_source_cache,
        _outward_rescale_interval,
        _parse_direction_indices,
        _quartic_source_signature,
        run_direction_index_queue,
        run_direction_jobs,
        run_selected_direction_job,
    )


DEFAULT_CHECKPOINT = Path(
    ".chapter5-checkpoints/chapter5-wlc-cubic-l400-exact-infinite.json"
)


def _cubic_source_signature(source: Chapter5WLCQuarticSourceData) -> str:
    digest = hashlib.sha256()
    digest.update(
        _quartic_source_signature(
            source,
            exact_infinite_length=True,
        ).encode("ascii")
    )
    digest.update(
        repr(
            (
                "chapter5-cubic-20-ray-v1-order3-exact-infinite",
                chapter6_p2468_anchored_cubic_frame().directions,
                PRECISION_BITS,
            )
        ).encode("ascii")
    )
    return digest.hexdigest()


def _production_evaluator(source: Chapter5WLCQuarticSourceData):
    gaunts = tuple(source.gaunt_top4)
    weights = tuple(float(value) for value in source.interaction_weights)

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
            maximum_order=3,
        )
        third = jet.normalized_third_derivative_ball
        if third is None:
            raise RuntimeError("exact infinite third derivative was not evaluated")
        norm = math.sqrt(float(squared_norm))
        lower, upper = _outward_rescale_interval(
            third.lower(),
            third.upper(),
            norm**3,
        )
        return {
            "lower": lower,
            "upper": upper,
            "jet_closed": bool(
                jet.closed
                and jet.infinite_length_sum_certified
                and jet.length_cutoff_removed
                and third.is_finite()
            ),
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
        print("center_cubic_tensor_certified=false")
        print("status=cubic_direction_run_checkpointed")
        return
    arb, _, _ = _load_flint()
    directional = tuple(
        _closed_float_ball(result.lower, result.upper, arb)
        for result in state.results
        if result is not None
    )
    frame = chapter6_p2468_anchored_cubic_frame()
    tensor = evaluate_chapter6_arb_symmetric_cubic_tensor_nd(
        directional,
        frame=frame,
    )
    certified = bool(
        len(directional) == frame.component_count
        and all(result is not None and result.jet_closed for result in state.results)
        and tensor.closed
    )
    print(
        "center_cubic_tensor_frobenius_upper="
        f"{tensor.frobenius_norm_upper_bound:.12g}"
    )
    print(f"center_cubic_tensor_certified={str(certified).lower()}")
    print(
        "status="
        + (
            "cubic_center_tensor_closed"
            if certified
            else "cubic_center_tensor_open"
        )
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source-cache", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--max-new-directions", type=int)
    parser.add_argument("--direction-index", type=int)
    parser.add_argument("--direction-indices", type=_parse_direction_indices)
    parser.add_argument("--retry-open-direction", action="store_true")
    parser.add_argument("--status-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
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
    frame = chapter6_p2468_anchored_cubic_frame()
    if arguments.status_only:
        if not arguments.checkpoint.exists():
            print(f"checkpoint={arguments.checkpoint}")
            print(f"completed=0/{frame.component_count}")
        else:
            payload = json.loads(arguments.checkpoint.read_text(encoding="utf-8"))
            print(f"checkpoint={arguments.checkpoint}")
            print(
                f"completed={len(payload.get('results', {}))}/"
                f"{int(payload.get('total_directions', 0))}"
            )
        print("center_cubic_tensor_certified=false")
        print("status=status_only_does_not_reconstruct_cubic_tensor")
        return 0
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the production runner")
    if not arguments.source_cache.exists():
        raise RuntimeError("authoritative L400 source cache is missing")
    source = _load_source_cache(arguments.source_cache)
    signature = _cubic_source_signature(source)
    evaluator = _production_evaluator(source)
    if arguments.direction_indices is not None:
        state = run_direction_index_queue(
            checkpoint_path=arguments.checkpoint,
            source_signature=signature,
            directions=frame.directions,
            direction_indices=arguments.direction_indices,
            evaluator=evaluator,
            replace_open_result=arguments.retry_open_direction,
        )
    elif arguments.direction_index is not None:
        state = run_selected_direction_job(
            checkpoint_path=arguments.checkpoint,
            source_signature=signature,
            directions=frame.directions,
            direction_index=arguments.direction_index,
            evaluator=evaluator,
            replace_open_result=arguments.retry_open_direction,
        )
    else:
        state = run_direction_jobs(
            checkpoint_path=arguments.checkpoint,
            source_signature=signature,
            directions=frame.directions,
            evaluator=evaluator,
            maximum_new_directions=arguments.max_new_directions,
        )
    _print_completion(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
