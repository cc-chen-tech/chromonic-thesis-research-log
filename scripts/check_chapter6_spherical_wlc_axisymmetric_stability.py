#!/usr/bin/env python3
"""Certify full-sphere stability of the axisymmetric annealed-WLC binodal."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCAxisymmetricStability,
    Chapter6SphericalWLCGeometry,
    Chapter6SphericalWLCPhaseRoot,
    chapter6_real_apolar_wlc_basis,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_coexistence_point,
    evaluate_chapter6_spherical_wlc_phase_residual,
)


@dataclass(frozen=True)
class Chapter6WLCStabilityRefinementConfig:
    maximum_degree: int
    polar_points: int
    azimuth_points: int
    reference_isotropic_density: float
    reference_nematic_density: float


@dataclass(frozen=True)
class Chapter6WLCStabilityRefinementRow:
    maximum_degree: int
    isotropic_density: float
    nematic_density: float
    order_parameter: float
    tail_enrichment_exponent: float
    pressure_residual: float
    multiplier_residual: float
    full_sphere_residual: float
    cross_block_max_abs: float
    paired_block_spectrum_error: float
    block_union_spectrum_error: float
    goldstone_max_abs: float
    goldstone_residual_max: float
    goldstone_subspace_overlap: float
    minimum_nongoldstone_curvature: float
    step_difference: float
    signed_orders: tuple[int, ...]
    block_minimum_curvatures: np.ndarray
    status: str


CHAPTER6_WLC_STABILITY_REFINEMENT = (
    Chapter6WLCStabilityRefinementConfig(4, 20, 48, 1.66925449, 2.26104370),
    Chapter6WLCStabilityRefinementConfig(8, 24, 64, 1.62590866, 2.72734998),
    Chapter6WLCStabilityRefinementConfig(12, 32, 96, 1.62546316, 2.74598459),
)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _initial_axisymmetric_field(maximum_degree: int) -> np.ndarray:
    seed = np.array(
        [-1.2, 0.1, -0.02, 0.004, -0.001, 0.0002],
        dtype=float,
    )
    return seed[: maximum_degree // 2]


def _step_difference(
    coarse: Chapter6SphericalWLCAxisymmetricStability,
    fine: Chapter6SphericalWLCAxisymmetricStability,
) -> float:
    if coarse.signed_orders != fine.signed_orders:
        return float("inf")
    return float(
        max(
            abs(
                coarse.minimum_nongoldstone_curvature
                - fine.minimum_nongoldstone_curvature
            ),
            np.max(
                np.abs(
                    coarse.block_minimum_curvatures
                    - fine.block_minimum_curvatures
                )
            ),
            np.max(
                np.abs(
                    coarse.goldstone_curvatures - fine.goldstone_curvatures
                )
            ),
            np.max(
                np.abs(
                    coarse.goldstone_residuals - fine.goldstone_residuals
                )
            ),
            abs(
                coarse.goldstone_subspace_overlap
                - fine.goldstone_subspace_overlap
            ),
        )
    )


def _evaluate_authoritative_row(
    config: Chapter6WLCStabilityRefinementConfig,
) -> Chapter6WLCStabilityRefinementRow:
    axisymmetric, full_residual, coexistence = _solve_authoritative_source(
        config
    )
    stationary = bool(
        full_residual.max_abs_residual < 1e-8
        and abs(full_residual.state.pressure_identity_error) < 1e-8
        and full_residual.state.population.tail_exponent < 0.0
    )
    coarse = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        full_residual,
        perturbation_size=2e-4,
    )
    fine = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        full_residual,
        perturbation_size=1e-4,
    )
    tail_enrichment = float(
        full_residual.state.population.tail_exponent
        - coexistence.isotropic.state.population.tail_exponent
    )
    step_difference = _step_difference(coarse, fine)
    expected_orders = tuple(
        range(-config.maximum_degree, config.maximum_degree + 1)
    )
    density_error = max(
        abs(
            coexistence.isotropic.state.target_molecular_density
            - axisymmetric.result.isotropic_molecular_density
        ),
        abs(
            full_residual.state.target_molecular_density
            - axisymmetric.result.nematic_molecular_density
        ),
    )
    closed = bool(
        axisymmetric.converged
        and axisymmetric.transition_direction == "isotropic_to_nematic"
        and axisymmetric.result.max_abs_residual < 2e-9
        and stationary
        and coexistence.max_abs_residual < 5e-8
        and coexistence.tails_normalizable
        and tail_enrichment > 0.0
        and coarse.locally_stable
        and fine.locally_stable
        and coarse.signed_orders == expected_orders
        and fine.signed_orders == expected_orders
        and step_difference < 5e-5
        and density_error < 5e-8
    )
    return Chapter6WLCStabilityRefinementRow(
        maximum_degree=config.maximum_degree,
        isotropic_density=float(
            coexistence.isotropic.state.target_molecular_density
        ),
        nematic_density=float(full_residual.state.target_molecular_density),
        order_parameter=float(full_residual.state.second_rank_order_norm),
        tail_enrichment_exponent=tail_enrichment,
        pressure_residual=float(coexistence.pressure_residual),
        multiplier_residual=float(coexistence.multiplier_residual),
        full_sphere_residual=float(full_residual.max_abs_residual),
        cross_block_max_abs=coarse.cross_block_max_abs,
        paired_block_spectrum_error=coarse.paired_block_spectrum_error,
        block_union_spectrum_error=coarse.block_union_spectrum_error,
        goldstone_max_abs=float(
            np.max(np.abs(coarse.goldstone_curvatures))
        ),
        goldstone_residual_max=float(np.max(coarse.goldstone_residuals)),
        goldstone_subspace_overlap=coarse.goldstone_subspace_overlap,
        minimum_nongoldstone_curvature=(
            coarse.minimum_nongoldstone_curvature
        ),
        step_difference=step_difference,
        signed_orders=coarse.signed_orders,
        block_minimum_curvatures=np.array(
            coarse.block_minimum_curvatures,
            copy=True,
        ),
        status="closed" if closed else "not_converged",
    )


def _solve_authoritative_source(
    config: Chapter6WLCStabilityRefinementConfig,
    initial_field_coefficients: np.ndarray | None = None,
):
    """Solve and embed one authoritative axial coexistence source."""

    axisymmetric_basis = even_legendre_wlc_basis(
        config.maximum_degree,
        config.polar_points,
    )
    initial_field = (
        _initial_axisymmetric_field(config.maximum_degree)
        if initial_field_coefficients is None
        else np.asarray(initial_field_coefficients, dtype=float)
    )
    if initial_field.shape != (config.maximum_degree // 2,):
        raise ValueError("initial axial field must match the modal cutoff")
    axisymmetric = solve_chapter5_wlc_infinite_coexistence(
        basis=axisymmetric_basis,
        initial_isotropic_molecular_density=config.reference_isotropic_density,
        initial_nematic_molecular_density=config.reference_nematic_density,
        initial_field_coefficients=initial_field,
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-11,
        coexistence_tolerance=2e-9,
        phase_max_iterations=100,
        coexistence_max_iterations=40,
        density_step=0.02,
        maier_saupe_strength=0.4,
    )
    axisymmetric_nematic = axisymmetric.result.nematic.result
    sphere = chapter6_full_sphere_quadrature(
        config.polar_points,
        config.azimuth_points,
    )
    basis = chapter6_real_apolar_wlc_basis(config.maximum_degree, sphere)
    full_field = np.zeros(len(basis.mode_degrees) - 1)
    full_field[basis.axisymmetric_indices[1:] - 1] = (
        axisymmetric_nematic.state.field_coefficients
    )
    full_residual = evaluate_chapter6_spherical_wlc_phase_residual(
        basis=basis,
        molecular_density=axisymmetric.result.nematic_molecular_density,
        field_coefficients=full_field,
        lambda_effective=axisymmetric_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
    )
    stationary = bool(
        full_residual.max_abs_residual < 1e-8
        and abs(full_residual.state.pressure_identity_error) < 1e-8
        and full_residual.state.population.tail_exponent < 0.0
    )
    full_root = Chapter6SphericalWLCPhaseRoot(
        result=full_residual,
        residual_norm_history=(full_residual.max_abs_residual,),
        step_norm_history=(),
        iterations=0,
        stationary=stationary,
        status=(
            "spherical_wlc_phase_stationary"
            if stationary
            else "spherical_wlc_phase_not_converged"
        ),
    )
    coexistence = evaluate_chapter6_spherical_wlc_coexistence_point(full_root)
    return axisymmetric, full_residual, coexistence


def _print_row(row: Chapter6WLCStabilityRefinementRow) -> None:
    print(
        f"row {row.maximum_degree:d} {row.isotropic_density:.12g} "
        f"{row.nematic_density:.12g} {row.order_parameter:.12g} "
        f"{row.tail_enrichment_exponent:.12g} "
        f"{row.pressure_residual:.12g} {row.multiplier_residual:.12g} "
        f"{row.full_sphere_residual:.12g} "
        f"{row.cross_block_max_abs:.12g} "
        f"{row.paired_block_spectrum_error:.12g} "
        f"{row.block_union_spectrum_error:.12g} "
        f"{row.goldstone_max_abs:.12g} "
        f"{row.goldstone_residual_max:.12g} "
        f"{row.goldstone_subspace_overlap:.12g} "
        f"{row.minimum_nongoldstone_curvature:.12g} "
        f"{row.step_difference:.12g} {row.status}"
    )
    for order, curvature in zip(
        row.signed_orders,
        row.block_minimum_curvatures,
    ):
        print(
            f"block L={row.maximum_degree:d} m={order:+d} "
            f"minimum_curvature={curvature:.12g}"
        )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[
        [Chapter6WLCStabilityRefinementConfig],
        Chapter6WLCStabilityRefinementRow,
    ] = _evaluate_authoritative_row,
) -> int:
    arguments = _arguments(argv)
    configs = (
        CHAPTER6_WLC_STABILITY_REFINEMENT[:1]
        if arguments.mode == "smoke"
        else CHAPTER6_WLC_STABILITY_REFINEMENT
    )
    rows = tuple(row_evaluator(config) for config in configs)
    print(f"mode={arguments.mode}")
    print(
        "columns L M_I M_N S2 tail_delta pressure_residual multiplier_residual "
        "full_residual cross_block paired_spectrum block_union goldstone_max "
        "goldstone_residual goldstone_overlap min_nongoldstone "
        "step_difference status"
    )
    for row in rows:
        _print_row(row)
    if arguments.mode == "smoke":
        print("authoritative_refinement=SKIPPED/NOT RUN")
        if len(rows) == 1 and rows[0].status == "closed":
            print("check=passed: smoke validation only")
            return 0
        print("check=failed: smoke row did not close")
        return 1

    isotropic_drifts = np.abs(
        np.diff([row.isotropic_density for row in rows])
    )
    nematic_drifts = np.abs(np.diff([row.nematic_density for row in rows]))
    modal_refinement = bool(
        len(rows) == len(CHAPTER6_WLC_STABILITY_REFINEMENT)
        and isotropic_drifts[-1] < isotropic_drifts[0]
        and nematic_drifts[-1] < nematic_drifts[0]
    )
    closed = bool(
        all(row.status == "closed" for row in rows) and modal_refinement
    )
    print(
        "isotropic_density_drifts="
        + ",".join(f"{value:.12g}" for value in isotropic_drifts)
    )
    print(
        "nematic_density_drifts="
        + ",".join(f"{value:.12g}" for value in nematic_drifts)
    )
    print(f"modal_refinement={str(modal_refinement).lower()}")
    print("continuum_full_sphere_stability=OPEN/NOT PROVED")
    if closed:
        print("check=passed: finite-modal full-sphere WLC stability closed")
        return 0
    print("check=failed: full-sphere WLC stability did not close")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
