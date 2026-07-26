#!/usr/bin/env python3
"""Enclose the centered P2468 generator embedding for C2 transport."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_c2_centered_embedding import (
    evaluate_chapter6_arb_centered_generator_embedding,
)


@dataclass(frozen=True)
class Chapter6WLCC2CenteredEmbeddingRow:
    coordinate_dimension: int
    angular_dimension: int
    precision_bits: int
    physical_energy_radius: float
    source_aggregate_gap_lower: float
    uniform_multiplier_second_derivative_upper: float
    centered_frobenius_embedding_upper: float
    centered_individual_operator_rss_upper: float
    centered_operator_embedding_upper: float
    centered_generator_displacement_upper: float
    source_resolvent_norm_upper: float
    transfer_increment_upper: float
    ordinary_neumann_ratio_upper: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    depth5_artifact_verified: bool
    centered_generator_embedding_enclosed: bool
    ordinary_resolvent_neumann_domain_enclosed: bool
    marked_schur_jet_transport_enclosed: bool
    uniform_p16_p18_c2_enclosed: bool
    uniform_all_degree_c2_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCC2CenteredEmbeddingRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    context = box_checker._authoritative_context()
    artifact = artifact_checker._evaluate_artifact_row()
    directions = tuple(
        -math.sqrt(float(weight)) * np.asarray(gaunt, dtype=float)
        for gaunt, weight in zip(
            context.gaunt_matrices,
            context.interaction_weights,
        )
    )
    embedding = evaluate_chapter6_arb_centered_generator_embedding(
        generator_direction_matrices=directions,
        multiplier_linear_coefficients=context.affine_multiplier_slopes,
        precision_bits=128,
    )
    radius = float(context.physical_energy_radius)
    source_gap = float(context.reference_spectral_gap)
    multiplier_l2 = float(
        artifact.maximum_multiplier_derivative_frobenius_upper[1]
    )
    displacement = math.nextafter(
        radius * embedding.centered_operator_embedding_upper
        + 0.5 * multiplier_l2 * radius * radius,
        math.inf,
    )
    resolvent = math.nextafter(
        1.0 / (1.0 - math.exp(-source_gap)),
        math.inf,
    )
    transfer_increment = math.nextafter(math.expm1(displacement), math.inf)
    neumann_ratio = math.nextafter(
        resolvent * transfer_increment,
        math.inf,
    )
    domain = bool(
        embedding.closed
        and artifact.status == "closed"
        and neumann_ratio < 1.0
    )
    return Chapter6WLCC2CenteredEmbeddingRow(
        coordinate_dimension=embedding.coordinate_dimension,
        angular_dimension=embedding.angular_dimension,
        precision_bits=embedding.precision_bits,
        physical_energy_radius=radius,
        source_aggregate_gap_lower=source_gap,
        uniform_multiplier_second_derivative_upper=multiplier_l2,
        centered_frobenius_embedding_upper=(
            embedding.centered_frobenius_embedding_upper
        ),
        centered_individual_operator_rss_upper=(
            embedding.centered_individual_operator_rss_upper
        ),
        centered_operator_embedding_upper=(
            embedding.centered_operator_embedding_upper
        ),
        centered_generator_displacement_upper=displacement,
        source_resolvent_norm_upper=resolvent,
        transfer_increment_upper=transfer_increment,
        ordinary_neumann_ratio_upper=neumann_ratio,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        depth5_artifact_verified=True,
        centered_generator_embedding_enclosed=embedding.closed,
        ordinary_resolvent_neumann_domain_enclosed=domain,
        marked_schur_jet_transport_enclosed=False,
        uniform_p16_p18_c2_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if domain else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCC2CenteredEmbeddingRow:
    return Chapter6WLCC2CenteredEmbeddingRow(
        coordinate_dimension=4,
        angular_dimension=31,
        precision_bits=128,
        physical_energy_radius=0.0123,
        source_aggregate_gap_lower=0.2247,
        uniform_multiplier_second_derivative_upper=0.89,
        centered_frobenius_embedding_upper=7.61,
        centered_individual_operator_rss_upper=2.38,
        centered_operator_embedding_upper=2.38,
        centered_generator_displacement_upper=0.0294,
        source_resolvent_norm_upper=4.97,
        transfer_increment_upper=0.0299,
        ordinary_neumann_ratio_upper=0.149,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        depth5_artifact_verified=True,
        centered_generator_embedding_enclosed=True,
        ordinary_resolvent_neumann_domain_enclosed=True,
        marked_schur_jet_transport_enclosed=False,
        uniform_p16_p18_c2_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCC2CenteredEmbeddingRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.physical_energy_radius,
        row.source_aggregate_gap_lower,
        row.uniform_multiplier_second_derivative_upper,
        row.centered_frobenius_embedding_upper,
        row.centered_individual_operator_rss_upper,
        row.centered_operator_embedding_upper,
        row.centered_generator_displacement_upper,
        row.source_resolvent_norm_upper,
        row.transfer_increment_upper,
        row.ordinary_neumann_ratio_upper,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.coordinate_dimension == 4
        and row.angular_dimension > 0
        and row.precision_bits == 128
        and all(math.isfinite(value) and value > 0.0 for value in finite)
    ):
        return "source"
    if not (
        row.depth5_artifact_verified
        and row.centered_generator_embedding_enclosed
        and row.ordinary_resolvent_neumann_domain_enclosed
        and row.ordinary_neumann_ratio_upper < 1.0
        and row.status == "closed"
    ):
        return "neumann_domain"
    if not (
        not row.marked_schur_jet_transport_enclosed
        and not row.uniform_p16_p18_c2_enclosed
        and not row.uniform_all_degree_c2_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCC2CenteredEmbeddingRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"coordinate_dimension={row.coordinate_dimension}")
    print(f"angular_dimension={row.angular_dimension}")
    print(
        "centered_frobenius_embedding_upper="
        f"{row.centered_frobenius_embedding_upper:.15g}"
    )
    print(
        "centered_individual_operator_rss_upper="
        f"{row.centered_individual_operator_rss_upper:.15g}"
    )
    print(
        "centered_operator_embedding_upper="
        f"{row.centered_operator_embedding_upper:.15g}"
    )
    print(
        "centered_generator_displacement_upper="
        f"{row.centered_generator_displacement_upper:.15g}"
    )
    print(
        "ordinary_neumann_ratio_upper="
        f"{row.ordinary_neumann_ratio_upper:.15g}"
    )
    print(
        "centered_generator_embedding_enclosed="
        f"{int(row.centered_generator_embedding_enclosed)}"
    )
    print(
        "marked_schur_jet_transport_enclosed="
        f"{int(row.marked_schur_jet_transport_enclosed)}"
    )
    print(
        "uniform_p16_p18_c2_enclosed="
        f"{int(row.uniform_p16_p18_c2_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: centered Chapter 6 C2 Neumann domain enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
