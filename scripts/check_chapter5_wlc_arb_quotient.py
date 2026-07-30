#!/usr/bin/env python3
"""Certify a binary64 lower bound for the baseline L12 physical quotient."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_arb_quotient import (
    evaluate_chapter5_wlc_arb_finite_quotient,
)
from chromonic.chapter5_wlc_continuum_stability import (
    chapter5_wlc_physical_quotient_matrix,
)
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter6_spherical_entropy import chapter6_full_sphere_quadrature
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
    evaluate_chapter6_spherical_wlc_phase_residual,
)


CHAPTER5_ARB_Q0_MAXIMUM_DEGREE = 12
CHAPTER5_ARB_Q0_TRIAL_LOWER_BOUND = 0.42
CHAPTER5_ARB_Q0_PRECISION_BITS = 192
CHAPTER5_ARB_Q0_INPUT_ULPS = 2


@dataclass(frozen=True)
class Chapter5WLCArbQ0Source:
    normalized_physical_quotient: np.ndarray
    reported_finite_ratio: float
    source_residual: float
    root_converged: bool


def _evaluate_authoritative_source() -> Chapter5WLCArbQ0Source:
    maximum_degree = CHAPTER5_ARB_Q0_MAXIMUM_DEGREE
    basis = even_legendre_wlc_basis(maximum_degree, 32)
    root = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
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
    full_basis = chapter6_real_apolar_wlc_basis(maximum_degree, sphere)
    full_field = np.zeros(len(full_basis.mode_degrees) - 1)
    full_field[full_basis.axisymmetric_indices[1:] - 1] = (
        phase.state.field_coefficients
    )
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
    generalized = evaluate_chapter6_spherical_wlc_generalized_stability(
        evaluate_chapter6_spherical_wlc_axisymmetric_stability(
            residual,
            perturbation_size=2e-4,
        )
    )
    density = float(residual.state.target_molecular_density)
    quotient = chapter5_wlc_physical_quotient_matrix(
        susceptibility_metric=generalized.susceptibility_metric,
        whitened_hessian=generalized.whitened_hessian,
        goldstone_tangents=generalized.source.goldstone_tangents,
    )
    normalized = np.asarray(quotient / density, dtype=float)
    normalized = 0.5 * (normalized + normalized.T)
    normalized.setflags(write=False)
    return Chapter5WLCArbQ0Source(
        normalized_physical_quotient=normalized,
        reported_finite_ratio=float(
            generalized.minimum_physical_curvature / density
        ),
        source_residual=float(residual.max_abs_residual),
        root_converged=bool(root.converged),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    source_evaluator: Callable[[], Chapter5WLCArbQ0Source] = (
        _evaluate_authoritative_source
    ),
) -> int:
    argparse.ArgumentParser().parse_args(argv)
    try:
        source = source_evaluator()
        matrix = np.asarray(source.normalized_physical_quotient, dtype=float)
        observed_minimum = float(np.min(np.linalg.eigvalsh(matrix)))
        certificate = evaluate_chapter5_wlc_arb_finite_quotient(
            matrix,
            trial_lower_bound=CHAPTER5_ARB_Q0_TRIAL_LOWER_BOUND,
            precision_bits=CHAPTER5_ARB_Q0_PRECISION_BITS,
            input_ulps=CHAPTER5_ARB_Q0_INPUT_ULPS,
        )
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=authoritative_source")
        print("check=failed: Arb quotient source could not be evaluated")
        return 1

    source_closed = bool(
        source.root_converged
        and 0.0 <= source.source_residual < 1e-8
        and math.isfinite(source.reported_finite_ratio)
        and abs(observed_minimum - source.reported_finite_ratio) < 2e-10
    )
    print(f"dimension={certificate.dimension:d}")
    print(f"source_residual={source.source_residual:.12g}")
    print(f"reported_finite_ratio={source.reported_finite_ratio:.12g}")
    print(f"observed_matrix_minimum={observed_minimum:.12g}")
    print(f"certified_lower_bound={certificate.certified_lower_bound:.12g}")
    print(
        "minimum_pivot_lower_bound="
        f"{certificate.minimum_pivot_lower_bound:.12g}"
    )
    print(f"maximum_pivot_radius={certificate.maximum_pivot_radius:.12g}")
    print(
        "binary64_entries_enclosed="
        f"{str(certificate.binary64_entries_enclosed).lower()}"
    )
    print(
        "binary64_quotient_lower_bound_certified="
        f"{str(certificate.binary64_quotient_lower_bound_certified).lower()}"
    )
    print(
        "upstream_finite_operator_enclosed="
        f"{str(certificate.upstream_finite_operator_enclosed).lower()}"
    )
    print(
        "continuum_source_enclosed="
        f"{str(certificate.continuum_source_enclosed).lower()}"
    )
    print(
        "continuum_goldstone_quotient_enclosed="
        f"{str(certificate.continuum_goldstone_quotient_enclosed).lower()}"
    )
    print(
        "continuum_coercivity="
        f"{str(certificate.continuum_coercivity).lower()}"
    )
    if not source_closed:
        print("first_failed_gate=finite_source_identity")
        print("check=failed: finite source and quotient identity did not close")
        return 1
    if not certificate.binary64_quotient_lower_bound_certified:
        print("first_failed_gate=arb_shifted_ldlt")
        print("check=failed: Arb shifted quotient LDL did not stay positive")
        return 1
    if not (
        certificate.binary64_entries_enclosed
        and not certificate.upstream_finite_operator_enclosed
        and not certificate.continuum_source_enclosed
        and not certificate.continuum_goldstone_quotient_enclosed
        and not certificate.continuum_coercivity
    ):
        print("first_failed_gate=claim_boundary")
        print("check=failed: Arb quotient claim boundary was violated")
        return 1
    print("check=passed: Arb binary64 quotient lower bound certified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
