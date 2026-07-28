#!/usr/bin/env python3
"""Certify the baseline L12 finite full-sphere WLC response atlas."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_arb_full_sphere_response import (
    Chapter5WLCArbFullSphereFiniteAtlas,
    evaluate_chapter5_wlc_arb_full_sphere_finite_atlas,
)
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    evaluate_chapter6_spherical_wlc_phase_residual,
)


CHAPTER5_ARB_FULL_SPHERE_MAXIMUM_DEGREE = 12
CHAPTER5_ARB_FULL_SPHERE_TRIAL_LOWER_RATIO = 0.4
CHAPTER5_ARB_FULL_SPHERE_PRECISION_BITS = 128


@dataclass(frozen=True)
class Chapter5WLCArbFiniteSource:
    atlas: Chapter5WLCArbFullSphereFiniteAtlas | Any
    root_converged: bool
    source_residual: float
    molecular_density: float
    spectral_gap_lower: float


def _evaluate_authoritative_source() -> Chapter5WLCArbFiniteSource:
    maximum_degree = CHAPTER5_ARB_FULL_SPHERE_MAXIMUM_DEGREE
    axial_basis = even_legendre_wlc_basis(maximum_degree, 32)
    root = solve_chapter5_wlc_infinite_coexistence(
        basis=axial_basis,
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.37,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, -0.001, 0.0002]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-11,
        coexistence_tolerance=2e-9,
        phase_max_iterations=100,
        coexistence_max_iterations=60,
        density_step=0.02,
        maier_saupe_strength=0.0,
    )
    phase = root.result.nematic.result
    sphere = chapter6_full_sphere_quadrature(32, 96)
    basis = chapter6_real_apolar_wlc_basis(maximum_degree, sphere)
    field = np.zeros(len(basis.mode_degrees) - 1)
    field[basis.axisymmetric_indices[1:] - 1] = (
        phase.state.field_coefficients
    )
    residual = evaluate_chapter6_spherical_wlc_phase_residual(
        basis=basis,
        molecular_density=root.result.nematic_molecular_density,
        field_coefficients=field,
        lambda_effective=phase.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 1.0),
        persistence_length=10.0,
        maier_saupe_strength=0.0,
    )
    density = float(residual.state.target_molecular_density)
    weights = -2.0 * density * basis.onsager_eigenvalues[1:]
    exact_gap = float(
        residual.state.lambda_effective
        - residual.state.propagator.dominant_eigenvalue
    )
    spectral_gap_lower = math.nextafter(0.99 * exact_gap, -math.inf)
    atlas = evaluate_chapter5_wlc_arb_full_sphere_finite_atlas(
        generator=residual.state.propagator.generator,
        gaunt_tensors=basis.gaunt_tensors,
        mode_degrees=basis.mode_degrees,
        mode_orders=basis.mode_orders,
        field_coefficients=residual.state.field_coefficients,
        interaction_weights=weights,
        lambda_effective=residual.state.lambda_effective,
        activity_prefactor=residual.state.population.amplitude,
        target_molecular_density=density,
        spectral_gap_lower=spectral_gap_lower,
        trial_lower_ratio=CHAPTER5_ARB_FULL_SPHERE_TRIAL_LOWER_RATIO,
        length_cutoff=1,
        precision_bits=CHAPTER5_ARB_FULL_SPHERE_PRECISION_BITS,
        exact_infinite_length=True,
    )
    return Chapter5WLCArbFiniteSource(
        atlas=atlas,
        root_converged=bool(root.converged),
        source_residual=float(residual.max_abs_residual),
        molecular_density=density,
        spectral_gap_lower=spectral_gap_lower,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    source_evaluator: Callable[[], Chapter5WLCArbFiniteSource] = (
        _evaluate_authoritative_source
    ),
) -> int:
    argparse.ArgumentParser().parse_args(argv)
    try:
        source = source_evaluator()
        atlas = source.atlas
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=finite_atlas_evaluation")
        print("check=failed: finite full-sphere Arb atlas could not be evaluated")
        return 1

    for block, curvature in zip(
        atlas.response_blocks,
        atlas.curvature_certificates,
    ):
        selection_defect = max(
            block.generator_cross_order_defect,
            block.first_insertion_selection_defect,
        )
        proof = (
            "goldstone_trace_rayleigh"
            if abs(block.signed_order) == 1
            else "interval_ldlt"
        )
        print(
            f"m={block.signed_order:+d} "
            f"dimension={len(block.field_indices):d} "
            f"directions={block.direction_count:d} "
            f"interval_radius={block.maximum_interval_radius:.12g} "
            f"selection_defect={selection_defect:.12g} "
            "rotation_reduced_lower="
            f"{curvature.rotation_reduced_curvature_lower_bound:.12g} "
            f"proof={proof} "
            f"closed={str(curvature.closed).lower()}"
        )
    finite_source_closed = bool(
        source.root_converged
        and math.isfinite(source.source_residual)
        and 0.0 <= source.source_residual < 1e-8
        and math.isfinite(source.molecular_density)
        and source.molecular_density > 0.0
        and math.isfinite(source.spectral_gap_lower)
        and source.spectral_gap_lower > 0.0
    )
    finite_atlas_closed = bool(
        atlas.closed
        and atlas.finite_center_rotation_reduced_atlas_certified
        and atlas.trial_lower_ratio
        == CHAPTER5_ARB_FULL_SPHERE_TRIAL_LOWER_RATIO
    )
    claim_boundary_closed = bool(
        not atlas.exact_stationary_source_transferred
        and not atlas.exact_continuum_gaunt_transferred
        and not atlas.continuum_high_tail_enclosed
        and not atlas.continuum_coercivity
    )
    print(f"maximum_degree={atlas.maximum_degree:d}")
    print(f"signed_order_count={atlas.signed_order_count:d}")
    print(f"total_direction_count={atlas.total_direction_count:d}")
    print(f"source_residual={source.source_residual:.12g}")
    print(f"molecular_density={source.molecular_density:.12g}")
    print(f"spectral_gap_lower={source.spectral_gap_lower:.12g}")
    print(f"trial_rotation_reduced_lower={atlas.trial_lower_ratio:.12g}")
    print(f"maximum_interval_radius={atlas.maximum_interval_radius:.12g}")
    print(f"maximum_selection_defect={atlas.maximum_selection_defect:.12g}")
    print(
        "finite_center_rotation_reduced_atlas_certified="
        f"{str(atlas.finite_center_rotation_reduced_atlas_certified).lower()}"
    )
    print(
        "exact_stationary_source_transferred="
        f"{str(atlas.exact_stationary_source_transferred).lower()}"
    )
    print(
        "exact_continuum_gaunt_transferred="
        f"{str(atlas.exact_continuum_gaunt_transferred).lower()}"
    )
    print(
        "continuum_high_tail_enclosed="
        f"{str(atlas.continuum_high_tail_enclosed).lower()}"
    )
    print(f"continuum_coercivity={str(atlas.continuum_coercivity).lower()}")
    if not finite_source_closed:
        print("first_failed_gate=finite_source")
        print("check=failed: finite full-sphere source did not close")
        return 1
    if not finite_atlas_closed:
        print("first_failed_gate=finite_signed_order_atlas")
        print("check=failed: at least one finite signed-order block stayed open")
        return 1
    if not claim_boundary_closed:
        print("first_failed_gate=claim_boundary")
        print("check=failed: finite atlas was promoted beyond its evidence")
        return 1
    print("check=passed: finite full-sphere Arb atlas certified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
