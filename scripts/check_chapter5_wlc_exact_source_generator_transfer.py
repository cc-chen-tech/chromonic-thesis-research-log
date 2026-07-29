#!/usr/bin/env python3
"""Transfer the enclosed continuum source to a retained generator tube.

This checker deliberately separates two statements:

1. the certified continuum stationary-source rectangle maps into an exact
   degree-12 retained-generator interval; and
2. direct entrywise interval propagation through the full response atlas.

The first statement closes.  The second is retained as a fail-closed
diagnostic because entrywise matrix intervals discard the correlations among
the source coefficients.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

from chromonic.chapter5_wlc_arb_full_sphere_response import (
    evaluate_chapter5_wlc_arb_full_sphere_finite_atlas,
)
from chromonic.chapter5_wlc_exact_full_sphere import (
    evaluate_chapter5_wlc_exact_source_generator_tube,
)

try:
    from scripts.check_chapter5_wlc_arb_full_sphere_exact_gaunt import (
        _evaluate_authoritative_source,
    )
    from scripts.check_chapter5_wlc_high_cubic_pilot import (
        _evaluate_smoke_row,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_full_sphere_exact_gaunt import (
        _evaluate_authoritative_source,
    )
    from check_chapter5_wlc_high_cubic_pilot import _evaluate_smoke_row


CHAPTER5_SOURCE_TRANSFER_TRIAL_LOWER_RATIO = 0.2
CHAPTER5_SOURCE_TRANSFER_PRECISION_BITS = 128


@dataclass(frozen=True)
class Chapter5WLCExactSourceGeneratorTransferResult:
    """One exact source-to-generator transfer and response diagnostic."""

    source: Any
    source_proof: Any
    generator_tube: Any
    interval_response_atlas: Any
    interval_spectral_gap_lower: float
    trial_lower_ratio: float
    failed_signed_orders: tuple[int, ...]


def _evaluate_authoritative_transfer(
) -> Chapter5WLCExactSourceGeneratorTransferResult:
    source = _evaluate_authoritative_source()
    source_proof = _evaluate_smoke_row()
    tube = evaluate_chapter5_wlc_exact_source_generator_tube(
        mode_degrees=source.exact_gaunt_atlas.mode_degrees,
        mode_orders=source.exact_gaunt_atlas.mode_orders,
        molecular_density=source.molecular_density,
        low_energy_radius=source_proof.source_low_radius,
        high_energy_radius=source_proof.source_high_radius,
        continuum_source_rectangle_certified=(
            source_proof.continuum_source_enclosed
        ),
        precision_bits=CHAPTER5_SOURCE_TRANSFER_PRECISION_BITS,
    )
    interval_gap = math.nextafter(
        source.spectral_gap_lower - tube.generator_error_row_sum_upper,
        -math.inf,
    )
    if interval_gap <= 0.0:
        raise RuntimeError(
            "the retained generator tube exhausts the source spectral gap"
        )
    atlas = evaluate_chapter5_wlc_arb_full_sphere_finite_atlas(
        generator=source.exact_operator.generator_midpoint,
        generator_absolute_error_bounds=(
            tube.generator_absolute_error_bounds
        ),
        gaunt_tensors=source.exact_gaunt_atlas.midpoint_tensors,
        mode_degrees=source.exact_gaunt_atlas.mode_degrees,
        mode_orders=source.exact_gaunt_atlas.mode_orders,
        field_coefficients=source.field_coefficients,
        interaction_weights=(
            source.exact_operator.interaction_weight_midpoints
        ),
        lambda_effective=source.lambda_effective,
        activity_prefactor=source.activity_prefactor,
        target_molecular_density=source.molecular_density,
        spectral_gap_lower=interval_gap,
        trial_lower_ratio=CHAPTER5_SOURCE_TRANSFER_TRIAL_LOWER_RATIO,
        length_cutoff=1,
        precision_bits=CHAPTER5_SOURCE_TRANSFER_PRECISION_BITS,
        exact_infinite_length=True,
    )
    failed_orders = tuple(
        int(block.signed_order)
        for block, certificate in zip(
            atlas.response_blocks,
            atlas.curvature_certificates,
        )
        if not block.closed or not certificate.closed
    )
    return Chapter5WLCExactSourceGeneratorTransferResult(
        source=source,
        source_proof=source_proof,
        generator_tube=tube,
        interval_response_atlas=atlas,
        interval_spectral_gap_lower=interval_gap,
        trial_lower_ratio=CHAPTER5_SOURCE_TRANSFER_TRIAL_LOWER_RATIO,
        failed_signed_orders=failed_orders,
    )


def _first_failed_gate(
    result: Chapter5WLCExactSourceGeneratorTransferResult,
) -> str | None:
    source = result.source
    proof = result.source_proof
    tube = result.generator_tube
    atlas = result.interval_response_atlas
    if not (
        isinstance(source.source_cache_signature, str)
        and len(source.source_cache_signature) == 64
        and source.source_maximum_degree == 400
        and math.isfinite(source.molecular_density)
        and source.molecular_density > 0.0
        and math.isfinite(source.spectral_gap_lower)
        and source.spectral_gap_lower > 0.0
    ):
        return "source_provenance"
    if not bool(proof.continuum_source_enclosed):
        return "continuum_stationary_source_rectangle"
    if not (
        math.isfinite(proof.source_low_radius)
        and proof.source_low_radius > 0.0
        and math.isfinite(proof.source_high_radius)
        and proof.source_high_radius > 0.0
    ):
        return "source_rectangle_radii"
    if not (
        tube.closed
        and tube.maximum_degree == 12
        and tube.maximum_source_degree == 24
        and tube.low_source_degrees == (2, 4, 6, 8)
        and tube.high_source_degrees
        == (10, 12, 14, 16, 18, 20, 22, 24)
        and tube.exact_stationary_source_to_retained_generator_transferred
    ):
        return "exact_source_to_retained_generator"
    if not (
        math.isfinite(result.interval_spectral_gap_lower)
        and result.interval_spectral_gap_lower > 0.0
        and result.trial_lower_ratio
        == CHAPTER5_SOURCE_TRANSFER_TRIAL_LOWER_RATIO
    ):
        return "interval_response_configuration"
    if (
        atlas.exact_stationary_source_transferred
        or atlas.exact_continuum_gaunt_transferred
        or atlas.continuum_high_tail_enclosed
        or atlas.continuum_coercivity
        or tube.continuum_high_response_tail_enclosed
        or tube.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    result_evaluator: Callable[
        [], Chapter5WLCExactSourceGeneratorTransferResult
    ] = _evaluate_authoritative_transfer,
) -> int:
    argparse.ArgumentParser().parse_args(argv)
    try:
        result = result_evaluator()
        failed_gate = _first_failed_gate(result)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=source_transfer_evaluation")
        print("check=failed: exact source-generator transfer unavailable")
        return 1
    if failed_gate is not None:
        print(f"first_failed_gate={failed_gate}")
        print("check=failed: exact source-generator transfer invalid")
        return 1

    source = result.source
    proof = result.source_proof
    tube = result.generator_tube
    atlas = result.interval_response_atlas
    failed = (
        ",".join(f"{order:+d}" for order in result.failed_signed_orders)
        if result.failed_signed_orders
        else "none"
    )
    print(f"source_cache_signature={source.source_cache_signature}")
    print(f"source_low_energy_radius={proof.source_low_radius:.12g}")
    print(f"source_high_energy_radius={proof.source_high_radius:.12g}")
    print(
        "maximum_source_degree_affecting_retained_generator="
        f"{tube.maximum_source_degree:d}"
    )
    print(
        "maximum_generator_absolute_error="
        f"{tube.maximum_generator_absolute_error:.12g}"
    )
    print(
        "generator_error_row_sum_upper="
        f"{tube.generator_error_row_sum_upper:.12g}"
    )
    print(
        "interval_spectral_gap_lower="
        f"{result.interval_spectral_gap_lower:.12g}"
    )
    print(
        "direct_interval_maximum_response_radius="
        f"{atlas.maximum_interval_radius:.12g}"
    )
    print(f"direct_interval_failed_signed_orders={failed}")
    print("source_to_retained_generator_transferred=true")
    print(
        "direct_entrywise_interval_response_closed="
        f"{str(bool(atlas.closed)).lower()}"
    )
    print(
        "exact_stationary_source_to_retained_response_transferred=false"
    )
    print("continuum_high_tail_enclosed=false")
    print("continuum_coercivity=false")
    print(
        "check=passed: exact source-to-retained-generator tube certified; "
        "direct response diagnostic kept fail closed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
