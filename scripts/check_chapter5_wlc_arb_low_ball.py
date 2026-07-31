#!/usr/bin/env python3
"""Replay the Chapter 5 L400 source and its complete low-mode Taylor data."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from chromonic.chapter5_wlc_arb_low_ball import (
    Chapter5WLCArbLowBallContext,
    build_chapter5_wlc_arb_low_ball_context,
)
from chromonic.chapter5_wlc_quartic_reconstruction import (
    chapter5_wlc_quartic_direction_design,
)

try:
    from scripts.chapter5_continuum_checkpoint_bundle import (
        BUNDLE_DIRECTORY,
        REQUIRED_ARTIFACT_FILENAMES,
        load_chapter5_continuum_checkpoint_bundle,
    )
    from scripts.check_chapter5_wlc_arb_p2_l400 import WORKING_ENERGY_RADIUS
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        _load_source_cache,
        _quartic_source_signature,
        load_chapter5_wlc_quartic_runner_state,
        reconstruct_legacy_multiplier_predictor_from_runner_state,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from chapter5_continuum_checkpoint_bundle import (  # type: ignore[no-redef]
        BUNDLE_DIRECTORY,
        REQUIRED_ARTIFACT_FILENAMES,
        load_chapter5_continuum_checkpoint_bundle,
    )
    from check_chapter5_wlc_arb_p2_l400 import (  # type: ignore[no-redef]
        WORKING_ENERGY_RADIUS,
    )
    from run_chapter5_wlc_quartic_directions_l400 import (  # type: ignore[no-redef]
        _load_source_cache,
        _quartic_source_signature,
        load_chapter5_wlc_quartic_runner_state,
        reconstruct_legacy_multiplier_predictor_from_runner_state,
    )


DEFAULT_SOURCE_CACHE = (
    BUNDLE_DIRECTORY / REQUIRED_ARTIFACT_FILENAMES["source_l400"]
)
DEFAULT_CHECKPOINT = (
    BUNDLE_DIRECTORY / REQUIRED_ARTIFACT_FILENAMES["quartic_l400"]
)
EXACT_INFINITE_CHECKPOINT = (
    BUNDLE_DIRECTORY
    / REQUIRED_ARTIFACT_FILENAMES["quartic_l400_exact_infinite"]
)


def load_chapter5_wlc_arb_low_ball_context_from_artifacts(
    *,
    source_cache_path: Path = DEFAULT_SOURCE_CACHE,
    quartic_checkpoint_path: Path = DEFAULT_CHECKPOINT,
    physical_energy_radius: float = WORKING_ENERGY_RADIUS,
    exact_infinite_length: bool = False,
) -> Chapter5WLCArbLowBallContext:
    """Validate matching production artifacts and bind the Chapter 5 source."""

    source = _load_source_cache(Path(source_cache_path))
    checkpoint = Path(quartic_checkpoint_path)
    if exact_infinite_length and checkpoint == DEFAULT_CHECKPOINT:
        checkpoint = EXACT_INFINITE_CHECKPOINT
    if Path(source_cache_path) == DEFAULT_SOURCE_CACHE and checkpoint in {
        DEFAULT_CHECKPOINT,
        EXACT_INFINITE_CHECKPOINT,
    }:
        load_chapter5_continuum_checkpoint_bundle()
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    design = chapter5_wlc_quartic_direction_design()
    state = load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=checkpoint,
        source_signature=_quartic_source_signature(
            source,
            exact_infinite_length=exact_infinite_length,
        ),
        directions=design.directions,
        runtime_versions=payload.get("runtime_versions"),
        require_complete=True,
        require_multiplier_coefficients=True,
    )
    # The v3 low-ball cells were generated with the historical index-aligned
    # predictor.  Their own interval-Newton mass solve corrects that arbitrary
    # predictor, but replay must preserve it exactly.  It is not multiplier
    # transfer evidence; use reconstruct_multiplier_taylor_from_runner_state
    # for the physical, direction-reframed Taylor polynomial.
    multiplier_taylor = (
        reconstruct_legacy_multiplier_predictor_from_runner_state(state)
    )
    return build_chapter5_wlc_arb_low_ball_context(
        generator=source.generator,
        gaunt_matrices=source.gaunt_top4,
        interaction_weights=source.interaction_weights,
        target_molecular_density=source.molecular_density,
        physical_energy_radius=physical_energy_radius,
        reference_spectral_gap=source.spectral_gap_lower,
        source_lambda=source.lambda_effective,
        root_max_abs_residual=source.root_max_abs_residual,
        multiplier_taylor=multiplier_taylor,
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-cache",
        type=Path,
        default=DEFAULT_SOURCE_CACHE,
    )
    parser.add_argument(
        "--quartic-checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument("--exact-infinite-length", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    try:
        context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
            source_cache_path=arguments.source_cache,
            quartic_checkpoint_path=arguments.quartic_checkpoint,
            exact_infinite_length=arguments.exact_infinite_length,
        )
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"check=failed: {error}")
        return 1
    print(f"target_molecular_density={context.target_molecular_density:.12g}")
    print(f"source_lambda={context.source_lambda:.12g}")
    print(f"reference_spectral_gap={context.reference_spectral_gap:.12g}")
    print(f"physical_energy_radius={context.physical_energy_radius:.12g}")
    print(
        "exact_infinite_length="
        f"{str(arguments.exact_infinite_length).lower()}"
    )
    print(
        "affine_multiplier_slopes="
        + ",".join(f"{value:.12g}" for value in context.affine_multiplier_slopes)
    )
    print(f"multiplier_taylor_enclosed={str(context.multiplier_taylor.closed).lower()}")
    print(f"context_closed={str(context.closed).lower()}")
    if not context.closed:
        print("check=failed: Chapter 5 low-ball context did not close")
        return 1
    print("check=passed: Chapter 5 L400 low-ball context replayed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
