#!/usr/bin/env python3
"""Check the Chapter 6 principal-eigenvalue gauge and angular gap."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_principal_gauge import (
    evaluate_chapter6_wlc_principal_eigenjet,
    evaluate_chapter6_wlc_principal_gauge,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


@dataclass(frozen=True)
class Chapter6WLCPrincipalGaugeRow:
    dimension: int
    root_max_abs_residual: float
    principal_eigenvalue: float
    lambda_effective: float
    reduced_lambda: float
    angular_spectral_gap: float
    interaction_embedding: float
    energy_radius: float
    field_radius: float
    uniform_angular_gap_lower: float
    reduced_resolvent_norm_upper: float
    principal_derivative_upper_bounds: tuple[float, ...]
    principal_projector_derivative_upper_bounds: tuple[float, ...]
    p2_direction_operator_norm: float
    p2_principal_derivatives: tuple[float, ...]
    p2_principal_derivative_bounds: tuple[float, ...]
    p2_projector_derivative_norms: tuple[float, ...]
    p2_projector_derivative_bounds: tuple[float, ...]
    p2_eigenjet_maximum_residual: float
    authoritative_source_evaluated: bool
    principal_gauge_identity_closed: bool
    uniform_angular_gap_positive: bool
    reduced_resolvent_bound_closed: bool
    p2_principal_eigenjet_closed: bool
    fixed_mass_tensor_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCPrincipalGaugeRow:
    root = source_checker._authoritative_l60_root()
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=(
            center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        ),
    )
    state = root.result.state
    embedding = math.sqrt(
        2.0
        * center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[0]
        + center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        * state.target_molecular_density
    )
    gauge = evaluate_chapter6_wlc_principal_gauge(
        state.propagator.generator,
        root.result.lambda_effective,
        embedding,
        center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS,
    )
    p2_direction = (
        -math.sqrt(block.interaction_weights[0])
        * state.basis.gaunt_tensors[1]
    )
    p2 = evaluate_chapter6_wlc_principal_eigenjet(
        state.propagator.generator,
        p2_direction,
    )
    return Chapter6WLCPrincipalGaugeRow(
        dimension=gauge.dimension,
        root_max_abs_residual=float(root.result.max_abs_residual),
        principal_eigenvalue=gauge.principal_eigenvalue,
        lambda_effective=gauge.lambda_effective,
        reduced_lambda=gauge.reduced_lambda,
        angular_spectral_gap=gauge.angular_spectral_gap,
        interaction_embedding=gauge.interaction_embedding,
        energy_radius=gauge.energy_radius,
        field_radius=gauge.field_radius,
        uniform_angular_gap_lower=gauge.uniform_angular_gap_lower,
        reduced_resolvent_norm_upper=gauge.reduced_resolvent_norm_upper,
        principal_derivative_upper_bounds=(
            gauge.principal_derivative_upper_bounds
        ),
        principal_projector_derivative_upper_bounds=(
            gauge.principal_projector_derivative_upper_bounds
        ),
        p2_direction_operator_norm=p2.direction_operator_norm,
        p2_principal_derivatives=p2.eigenvalue_derivatives,
        p2_principal_derivative_bounds=p2.derivative_upper_bounds,
        p2_projector_derivative_norms=p2.projector_derivative_norms,
        p2_projector_derivative_bounds=(
            p2.projector_derivative_upper_bounds
        ),
        p2_eigenjet_maximum_residual=p2.maximum_coefficient_residual,
        authoritative_source_evaluated=True,
        principal_gauge_identity_closed=gauge.principal_gauge_identity_closed,
        uniform_angular_gap_positive=gauge.uniform_angular_gap_positive,
        reduced_resolvent_bound_closed=gauge.reduced_resolvent_bound_closed,
        p2_principal_eigenjet_closed=p2.closed,
        fixed_mass_tensor_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if gauge.closed and p2.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCPrincipalGaugeRow:
    interaction_embedding = 2.0292267479275656
    uniform_angular_gap_lower = 1.4953070030993445
    projector_ratio = interaction_embedding / uniform_angular_gap_lower
    return Chapter6WLCPrincipalGaugeRow(
        dimension=31,
        root_max_abs_residual=8.24788018354e-14,
        principal_eigenvalue=1.6400724307794383,
        lambda_effective=1.8949782222625713,
        reduced_lambda=0.25490579148313297,
        angular_spectral_gap=1.5453070030993445,
        interaction_embedding=interaction_embedding,
        energy_radius=0.012319963762320953,
        field_radius=0.025,
        uniform_angular_gap_lower=uniform_angular_gap_lower,
        reduced_resolvent_norm_upper=0.6687589892425339,
        principal_derivative_upper_bounds=(
            2.0292267479275656,
            5.507579628758163,
            44.84481598435149,
            608.5726871653651,
        ),
        principal_projector_derivative_upper_bounds=tuple(
            math.factorial(order) * (2.0 * projector_ratio) ** order
            for order in range(1, 5)
        ),
        p2_direction_operator_norm=1.724024326147647,
        p2_principal_derivatives=(
            -1.446289968720073,
            0.09236215490687333,
            0.09624883592102018,
            0.1739515345580717,
        ),
        p2_principal_derivative_bounds=(
            1.724024326147647,
            3.8468212092322576,
            25.750274850585516,
            287.28336931340107,
        ),
        p2_projector_derivative_norms=(
            0.172019120892,
            0.158943346514,
            0.265526289021,
            0.66460716388,
        ),
        p2_projector_derivative_bounds=(
            2.2313033237924347,
            14.9361435683015,
            166.63533394296067,
            2602.697821417333,
        ),
        p2_eigenjet_maximum_residual=6.084604380671559e-16,
        authoritative_source_evaluated=False,
        principal_gauge_identity_closed=True,
        uniform_angular_gap_positive=True,
        reduced_resolvent_bound_closed=True,
        p2_principal_eigenjet_closed=True,
        fixed_mass_tensor_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCPrincipalGaugeRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.dimension == 31
        and row.root_max_abs_residual < 1e-10
        and row.interaction_embedding > 0.0
        and row.energy_radius > 0.0
        and math.isclose(
            row.field_radius,
            row.interaction_embedding * row.energy_radius,
            rel_tol=2e-15,
        )
    ):
        return "source"
    if not (
        row.principal_gauge_identity_closed
        and row.uniform_angular_gap_positive
        and row.reduced_resolvent_bound_closed
        and row.angular_spectral_gap > row.uniform_angular_gap_lower > 0.0
        and math.isclose(
            row.reduced_lambda,
            row.lambda_effective - row.principal_eigenvalue,
            rel_tol=2e-15,
            abs_tol=2e-15,
        )
        and math.isclose(
            row.reduced_resolvent_norm_upper,
            1.0 / row.uniform_angular_gap_lower,
            rel_tol=2e-15,
        )
    ):
        return "gauge"
    if not (
        len(row.principal_derivative_upper_bounds) == 4
        and len(row.principal_projector_derivative_upper_bounds) == 4
        and len(row.p2_principal_derivatives) == 4
        and len(row.p2_principal_derivative_bounds) == 4
        and len(row.p2_projector_derivative_norms) == 4
        and len(row.p2_projector_derivative_bounds) == 4
        and row.p2_principal_eigenjet_closed
        and row.p2_eigenjet_maximum_residual < 1e-12
        and all(
            abs(value) <= bound
            for value, bound in zip(
                row.p2_principal_derivatives,
                row.p2_principal_derivative_bounds,
            )
        )
        and all(
            value <= bound
            for value, bound in zip(
                row.p2_projector_derivative_norms,
                row.p2_projector_derivative_bounds,
            )
        )
    ):
        return "eigenjet"
    if not (
        not row.fixed_mass_tensor_certified
        and not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCPrincipalGaugeRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"principal_eigenvalue={row.principal_eigenvalue:.12g}")
    print(f"lambda_effective={row.lambda_effective:.12g}")
    print(f"reduced_lambda={row.reduced_lambda:.12g}")
    print(f"angular_spectral_gap={row.angular_spectral_gap:.12g}")
    print(f"field_radius={row.field_radius:.12g}")
    print(f"uniform_angular_gap_lower={row.uniform_angular_gap_lower:.12g}")
    print(
        "reduced_resolvent_norm_upper="
        f"{row.reduced_resolvent_norm_upper:.12g}"
    )
    print(
        "principal_derivative_upper_bounds="
        + ",".join(f"{value:.12g}" for value in row.principal_derivative_upper_bounds)
    )
    print(
        "p2_principal_derivatives="
        + ",".join(f"{value:.12g}" for value in row.p2_principal_derivatives)
    )
    print(
        "principal_projector_derivative_upper_bounds="
        + ",".join(
            f"{value:.12g}"
            for value in row.principal_projector_derivative_upper_bounds
        )
    )
    print(
        "p2_projector_derivative_norms="
        + ",".join(f"{value:.12g}" for value in row.p2_projector_derivative_norms)
    )
    print(f"principal_gauge_identity_closed={int(row.principal_gauge_identity_closed)}")
    print(f"uniform_angular_gap_positive={int(row.uniform_angular_gap_positive)}")
    print(f"p2_principal_eigenjet_closed={int(row.p2_principal_eigenjet_closed)}")
    print(f"fixed_mass_tensor_certified={int(row.fixed_mass_tensor_certified)}")
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: Chapter 6 principal gauge and angular gap closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
