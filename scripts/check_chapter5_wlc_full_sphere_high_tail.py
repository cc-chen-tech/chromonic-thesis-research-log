#!/usr/bin/env python3
"""Certify, or record a rigorous no-go for, the full-sphere high tail."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

from chromonic.chapter5_wlc_full_sphere_tail import (
    certify_chapter5_wlc_full_sphere_high_tail,
)
from chromonic.chapter6_wlc_block_response_majorant import (
    evaluate_chapter6_arb_block_grand_response_majorant,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_normalized_high_block_operator_envelope,
)

try:
    from scripts import check_chapter5_wlc_correlated_source_response as retained
    from scripts import check_chapter5_wlc_high_cubic_pilot as source
except ModuleNotFoundError:
    import check_chapter5_wlc_correlated_source_response as retained
    import check_chapter5_wlc_high_cubic_pilot as source


CHAPTER5_FULL_SPHERE_FIRST_HIGH_DEGREE = 14
CHAPTER5_FULL_SPHERE_PRECISION_BITS = 128


@dataclass(frozen=True)
class Chapter5WLCFullSphereHighTailResult:
    """Authoritative source, retained response, and complete high-tail result."""

    source_evidence: Any
    source_row: Any
    retained_response: Any
    insertion_envelope: Any
    grand_response_majorant: Any
    tail_certificate: Any
    retained_response_replayed: bool
    source_signatures_match: bool
    source_rectangles_match: bool


def _evaluate_authoritative_result() -> Chapter5WLCFullSphereHighTailResult:
    evidence = (
        source.evaluate_chapter5_wlc_source_rectangle_comparison_evidence()
    )
    source_row = source._evaluate_full_row()
    retained_response = retained._evaluate_authoritative_transfer()
    retained_replayed = retained._first_failed_gate(retained_response) is None
    retained_signature = (
        retained_response.source_transfer.source.source_cache_signature
    )
    signatures_match = bool(
        isinstance(retained_signature, str)
        and retained_signature == evidence.source_signature
    )
    retained_source_proof = retained_response.source_transfer.source_proof
    rectangles_match = bool(
        retained_source_proof.continuum_source_enclosed
        and retained_source_proof.source_low_radius
        == source_row.source_low_radius
        == evidence.source_low_radius
        and retained_source_proof.source_high_radius
        == source_row.source_high_radius
        == evidence.source_high_radius
    )
    envelope = evaluate_chapter6_normalized_high_block_operator_envelope(
        high_multiplicity=1,
        block_count=evidence.base_comparison_matrix.shape[0],
    )
    majorant = evaluate_chapter6_arb_block_grand_response_majorant(
        base_comparison_matrix=evidence.base_comparison_matrix,
        insertion_block_norm_matrix=envelope.block_operator_norm_upper,
        endpoint_block_index=0,
        activity_prefactor=evidence.activity_prefactor,
        molecular_density=evidence.molecular_density,
        full_sphere_insertion_envelope_consumed=envelope.closed,
        precision_bits=CHAPTER5_FULL_SPHERE_PRECISION_BITS,
    )
    certificate = certify_chapter5_wlc_full_sphere_high_tail(
        molecular_density=evidence.molecular_density,
        minimum_high_degree=CHAPTER5_FULL_SPHERE_FIRST_HIGH_DEGREE,
        retained_separation_lower_bound=(
            retained_response.retained_separation_lower_bound
        ),
        normalized_grand_response_upper=(
            majorant.normalized_grand_response_upper
        ),
        continuum_source_enclosed=source_row.continuum_source_enclosed,
        response_majorant_enclosed=majorant.closed,
        full_sphere_insertion_enclosed=envelope.closed,
        full_sphere_generator_comparison_enclosed=False,
        fixed_mass_positivity_enclosed=(
            majorant.fixed_mass_dominated_by_grand_response
        ),
    )
    return Chapter5WLCFullSphereHighTailResult(
        source_evidence=evidence,
        source_row=source_row,
        retained_response=retained_response,
        insertion_envelope=envelope,
        grand_response_majorant=majorant,
        tail_certificate=certificate,
        retained_response_replayed=retained_replayed,
        source_signatures_match=signatures_match,
        source_rectangles_match=rectangles_match,
    )


def _first_failed_gate(
    result: Chapter5WLCFullSphereHighTailResult,
) -> str | None:
    evidence = result.source_evidence
    row = result.source_row
    retained_response = result.retained_response
    majorant = result.grand_response_majorant
    certificate = result.tail_certificate
    if not (
        evidence.closed
        and row.authoritative_source_evaluated
        and row.continuum_source_enclosed
        and row.source_low_radius == evidence.source_low_radius
        and row.source_high_radius == evidence.source_high_radius
    ):
        return "continuum_source_evidence"
    if not (
        result.retained_response_replayed
        and result.source_signatures_match
        and result.source_rectangles_match
        and math.isfinite(
            retained_response.retained_separation_lower_bound
        )
        and retained_response.retained_separation_lower_bound > 0.0
    ):
        return "retained_response_evidence"
    if not result.insertion_envelope.closed:
        return "full_sphere_insertion_envelope"
    if not (
        majorant.closed
        and majorant.base_comparison_spectral_upper < 0.0
        and majorant.comparison_gap_lower > 0.0
        and majorant.fixed_mass_dominated_by_grand_response
        and majorant.full_sphere_insertion_envelope_consumed
    ):
        return "grand_response_majorant"
    if (
        certificate.continuum_goldstone_quotient
        or certificate.continuum_coercivity
    ):
        return "claim_boundary"
    expected = certify_chapter5_wlc_full_sphere_high_tail(
        molecular_density=evidence.molecular_density,
        minimum_high_degree=CHAPTER5_FULL_SPHERE_FIRST_HIGH_DEGREE,
        retained_separation_lower_bound=(
            retained_response.retained_separation_lower_bound
        ),
        normalized_grand_response_upper=(
            majorant.normalized_grand_response_upper
        ),
        continuum_source_enclosed=row.continuum_source_enclosed,
        response_majorant_enclosed=majorant.closed,
        full_sphere_insertion_enclosed=result.insertion_envelope.closed,
        full_sphere_generator_comparison_enclosed=False,
        fixed_mass_positivity_enclosed=(
            majorant.fixed_mass_dominated_by_grand_response
        ),
    )
    if certificate != expected:
        return "directed_tail_certificate"
    positive = certificate.closed
    no_go = bool(
        not positive
        and not certificate.continuum_high_tail_enclosed
        and certificate.high_response_trace_upper
        >= certificate.retained_separation_lower_bound
        and certificate.nonrotational_continuum_separation_lower_bound <= 0.0
    )
    if not (positive or no_go):
        return "tail_outcome"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    result_evaluator: Callable[
        [], Chapter5WLCFullSphereHighTailResult
    ] = _evaluate_authoritative_result,
) -> int:
    argparse.ArgumentParser().parse_args(argv)
    try:
        result = result_evaluator()
        failure = _first_failed_gate(result)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=authoritative_reconstruction")
        print("check=failed: full-sphere high-tail evidence unavailable")
        return 1
    certificate = result.tail_certificate
    majorant = result.grand_response_majorant
    print(
        "source_signature="
        f"{result.source_evidence.source_signature}"
    )
    print(
        "retained_separation_lower_bound="
        f"{certificate.retained_separation_lower_bound:.15g}"
    )
    print(
        "base_comparison_spectral_upper="
        f"{majorant.base_comparison_spectral_upper:.15g}"
    )
    print(
        "normalized_grand_response_upper="
        f"{certificate.normalized_grand_response_upper:.15g}"
    )
    print(
        "physical_shell_tail_upper="
        f"{certificate.physical_shell_tail_upper:.15g}"
    )
    print(
        "high_response_trace_upper="
        f"{certificate.high_response_trace_upper:.15g}"
    )
    print(
        "nonrotational_continuum_separation_lower_bound="
        f"{certificate.nonrotational_continuum_separation_lower_bound:.15g}"
    )
    candidate_no_go = bool(
        not certificate.closed
        and certificate.high_response_trace_upper
        >= certificate.retained_separation_lower_bound
    )
    no_go = bool(failure is None and candidate_no_go)
    print(f"comparison_route_no_go={str(no_go).lower()}")
    print(
        "full_sphere_generator_comparison_enclosed="
        f"{str(certificate.full_sphere_generator_comparison_enclosed).lower()}"
    )
    print(
        "continuum_high_tail_enclosed="
        f"{str(certificate.continuum_high_tail_enclosed).lower()}"
    )
    print(
        "continuum_goldstone_quotient="
        f"{str(certificate.continuum_goldstone_quotient).lower()}"
    )
    print(
        "continuum_coercivity="
        f"{str(certificate.continuum_coercivity).lower()}"
    )
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: full-sphere high-tail evidence invalid")
        return 1
    if no_go:
        print(
            "check=passed: block-comparison high-tail route "
            "rigorously fails its separation target"
        )
    else:
        print("check=passed: full-sphere nonrotational high tail enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
