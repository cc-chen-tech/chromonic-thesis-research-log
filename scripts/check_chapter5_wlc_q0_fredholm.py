#!/usr/bin/env python3
"""Evaluate q=0 full-sphere Fredholm stability on the Chapter 5 baseline."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_continuum_stability import (
    evaluate_chapter5_wlc_continuum_coercivity,
)
from chromonic.chapter5_wlc_infinite import solve_chapter5_wlc_infinite_coexistence
from chromonic.chapter6_continuum_fredholm import (
    evaluate_chapter6_fredholm_factorization,
)
from chromonic.chapter6_interaction_tail import (
    evaluate_chapter6_interaction_tail_diagnostic,
)
from chromonic.chapter6_wlc_marginal_smoothing import (
    evaluate_chapter6_marginal_smoothing_diagnostic,
)
from chromonic.chapter6_spherical_entropy import chapter6_full_sphere_quadrature
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
    evaluate_chapter6_spherical_wlc_phase_residual,
)


def _field(maximum_degree: int) -> np.ndarray:
    seed = np.array([-1.2, 0.1, -0.02, 0.004, -0.001, 0.0002])
    return seed[: maximum_degree // 2]


def main() -> int:
    rows = []
    prior_field = None
    for maximum_degree, polar_points, azimuth_points in (
        (4, 20, 48),
        (8, 24, 64),
        (12, 32, 96),
    ):
        basis = even_legendre_wlc_basis(maximum_degree, polar_points)
        initial = _field(maximum_degree)
        if prior_field is not None:
            initial[:] = 0.0
            initial[: len(prior_field)] = prior_field
        root = solve_chapter5_wlc_infinite_coexistence(
            basis=basis,
            initial_isotropic_molecular_density=1.97,
            initial_nematic_molecular_density=2.37,
            initial_field_coefficients=initial,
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
        if not root.converged:
            print(f"L={maximum_degree} source_converged=false")
            return 1
        phase = root.result.nematic.result
        prior_field = np.asarray(phase.state.field_coefficients, dtype=float)
        sphere = chapter6_full_sphere_quadrature(polar_points, azimuth_points)
        full_basis = chapter6_real_apolar_wlc_basis(maximum_degree, sphere)
        full_field = np.zeros(len(full_basis.mode_degrees) - 1)
        full_field[full_basis.axisymmetric_indices[1:] - 1] = prior_field
        residual = evaluate_chapter6_spherical_wlc_phase_residual(
            basis=full_basis,
            molecular_density=root.result.nematic_molecular_density,
            field_coefficients=full_field,
            lambda_effective=phase.lambda_effective,
            beta=1.0,
            stacking_energy=0.0,
            geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 1.0),
            persistence_length=10.0,
            maier_saupe_strength=0.0,
        )
        raw = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
            residual,
            perturbation_size=2e-4,
        )
        generalized = evaluate_chapter6_spherical_wlc_generalized_stability(raw)
        fredholm = evaluate_chapter6_fredholm_factorization(generalized)
        tail = evaluate_chapter6_interaction_tail_diagnostic(fredholm)
        smoothing = evaluate_chapter6_marginal_smoothing_diagnostic(fredholm)
        rows.append(
            (maximum_degree, root, residual, generalized, fredholm, tail, smoothing)
        )
        print(
            f"L={maximum_degree} rho_I={root.result.isotropic_molecular_density:.12g} "
            f"rho_N={root.result.nematic_molecular_density:.12g} "
            f"residual={residual.max_abs_residual:.12g} "
            f"minimum_physical={generalized.minimum_physical_curvature:.12g} "
            f"ratio={fredholm.finite_physical_ratio:.12g} "
            f"tail_ratio={tail.envelope_bound_to_margin:.12g} "
            f"smoothed_tail_ratio={smoothing.inverse_cube_bound_to_margin:.12g} "
            f"marginal_min={smoothing.marginal.minimum_density:.12g} "
            f"first_tail_cutoff={tail.first_even_envelope_cutoff:d} "
            f"factorization_error={fredholm.operator_reconstruction_error:.12g} "
            f"closed={str(fredholm.closed).lower()}"
        )
    finite_rows_closed = bool(
        all(
            root.converged
            and residual.max_abs_residual < 1e-8
            and generalized.locally_stable
            and fredholm.closed
            and fredholm.minimum_physical_curvature > 0.0
            for _, root, residual, generalized, fredholm, _, _ in rows
        )
    )
    finest = rows[-1]
    _, _, _, _, finest_fredholm, _, finest_smoothing = finest
    finite_ratio = float(finest_fredholm.finite_physical_ratio)
    conditional_tail = float(
        finest_smoothing.ordered_tail.inverse_cube_tail_bound
    )
    certificate = evaluate_chapter5_wlc_continuum_coercivity(
        maximum_degree=12,
        molecular_density=finest_fredholm.molecular_density,
        finite_physical_ratio_lower_bound=finite_ratio,
        finite_physical_ratio_upper_bound=finite_ratio,
        source_error_bound=0.0,
        high_tail_bound=conditional_tail,
        low_block_error_bound=0.0,
        goldstone_quotient_error_bound=0.0,
        finite_interval_certified=False,
        source_enclosed=False,
        high_tail_enclosed=False,
        low_block_enclosed=False,
        goldstone_quotient_enclosed=False,
    )
    print(f"finite_q0_rows_closed={str(finite_rows_closed).lower()}")
    print(f"conditional_finite_ratio={finite_ratio:.12g}")
    print(f"conditional_high_tail={conditional_tail:.12g}")
    print(
        "conditional_remaining_ratio="
        f"{certificate.continuum_lower_ratio:.12g}"
    )
    print(
        "missing_enclosures=" + ",".join(certificate.missing_enclosures)
    )
    print(f"continuum_q0_coercivity={str(certificate.coercive).lower()}")
    print(f"continuum_status={certificate.status}")
    if not finite_rows_closed:
        print("check=failed: Chapter 5 q=0 finite Fredholm rows did not close")
        return 1
    print("check=passed: Chapter 5 q=0 finite Fredholm rows closed; continuum open")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
