#!/usr/bin/env python3
"""Verify the finite identities behind the Chapter 6 continuum Fredholm theorem."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

try:
    from scripts import (
        check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker,
    )
    from scripts import (
        check_chapter6_spherical_wlc_generalized_stability as generalized_checker,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
    import check_chapter6_spherical_wlc_generalized_stability as generalized_checker
from chromonic.chapter6_continuum_fredholm import (
    evaluate_chapter6_fredholm_factorization,
)
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
)


@dataclass(frozen=True)
class Chapter6ContinuumFredholmRow:
    maximum_degree: int
    molecular_density: float
    minimum_physical_curvature: float
    finite_physical_ratio: float
    correction_minimum: float
    correction_maximum: float
    maximum_reconstruction_error: float
    operator_reconstruction_error: float
    goldstone_correction_residual: float
    phase_closed: bool
    generalized_closed: bool
    factorization_closed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _raw_config(config):
    return raw_checker.Chapter6WLCStabilityRefinementConfig(
        maximum_degree=config.maximum_degree,
        polar_points=config.polar_points,
        azimuth_points=config.azimuth_points,
        reference_isotropic_density=config.reference_isotropic_density,
        reference_nematic_density=config.reference_nematic_density,
    )


def _failed_gate(row: Chapter6ContinuumFredholmRow) -> str | None:
    finite = np.asarray(
        [
            row.molecular_density,
            row.minimum_physical_curvature,
            row.finite_physical_ratio,
            row.correction_minimum,
            row.correction_maximum,
            row.maximum_reconstruction_error,
            row.operator_reconstruction_error,
            row.goldstone_correction_residual,
        ]
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"
    domain_closed = bool(
        row.molecular_density > 0.0
        and row.correction_minimum <= row.correction_maximum
        and row.maximum_reconstruction_error >= 0.0
        and row.operator_reconstruction_error >= 0.0
        and row.goldstone_correction_residual >= 0.0
    )
    if not domain_closed:
        return "row_domain"

    checks = (
        (
            "goldstone_spectrum",
            abs(row.correction_minimum + 1.0) <= 2e-5,
        ),
        ("phase_closed", row.phase_closed),
        ("generalized_closed", row.generalized_closed),
        ("factorization_closed", row.factorization_closed),
        (
            "reconstruction_error",
            row.maximum_reconstruction_error <= 2e-6
            and row.operator_reconstruction_error <= 2e-6,
        ),
        (
            "goldstone_correction",
            row.goldstone_correction_residual <= 2e-5,
        ),
        (
            "finite_physical_curvature",
            row.minimum_physical_curvature > 0.0
            and row.finite_physical_ratio > 0.0,
        ),
        (
            "row_consistency",
            bool(
                np.isclose(
                    row.finite_physical_ratio,
                    row.minimum_physical_curvature / row.molecular_density,
                    rtol=1e-10,
                    atol=1e-12,
                )
            ),
        ),
    )
    return next((name for name, closed in checks if not closed), None)


def _evaluate_authoritative_row(config, initial_field):
    axisymmetric, source, coexistence = raw_checker._solve_authoritative_source(
        _raw_config(config),
        initial_field_coefficients=initial_field,
    )
    axial_field = np.asarray(
        axisymmetric.result.nematic.result.state.field_coefficients,
        dtype=float,
    )
    raw = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=2e-4,
    )
    generalized = evaluate_chapter6_spherical_wlc_generalized_stability(raw)
    factorization = evaluate_chapter6_fredholm_factorization(generalized)
    phase_closed = bool(
        axisymmetric.converged
        and axisymmetric.transition_direction == "isotropic_to_nematic"
        and axisymmetric.result.max_abs_residual < 2e-9
        and source.max_abs_residual < 1e-8
        and abs(source.state.pressure_identity_error) < 1e-8
        and coexistence.max_abs_residual < 5e-8
        and coexistence.tails_normalizable
    )
    provisional = Chapter6ContinuumFredholmRow(
        maximum_degree=int(config.maximum_degree),
        molecular_density=factorization.molecular_density,
        minimum_physical_curvature=(
            factorization.minimum_physical_curvature
        ),
        finite_physical_ratio=factorization.finite_physical_ratio,
        correction_minimum=float(
            np.min(factorization.correction_eigenvalues)
        ),
        correction_maximum=float(
            np.max(factorization.correction_eigenvalues)
        ),
        maximum_reconstruction_error=(
            factorization.maximum_reconstruction_error
        ),
        operator_reconstruction_error=(
            factorization.operator_reconstruction_error
        ),
        goldstone_correction_residual=float(
            np.max(factorization.goldstone_correction_residuals)
        ),
        phase_closed=phase_closed,
        generalized_closed=generalized.locally_stable,
        factorization_closed=factorization.closed,
        status="pending_gate_evaluation",
    )
    failure = _failed_gate(provisional)
    return (
        Chapter6ContinuumFredholmRow(
            **{
                **provisional.__dict__,
                "status": "closed" if failure is None else f"failed_{failure}",
            }
        ),
        axial_field,
    )


def _print_row(row: Chapter6ContinuumFredholmRow) -> None:
    print(
        f"row L={row.maximum_degree:d} M={row.molecular_density:.12g} "
        f"min_physical={row.minimum_physical_curvature:.12g} "
        f"finite_ratio={row.finite_physical_ratio:.12g} "
        f"C_min={row.correction_minimum:.12g} "
        f"C_max={row.correction_maximum:.12g} "
        f"max_error={row.maximum_reconstruction_error:.12g} "
        f"operator_error={row.operator_reconstruction_error:.12g} "
        f"goldstone_error={row.goldstone_correction_residual:.12g} "
        f"status={row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[object, np.ndarray | None], tuple[object, np.ndarray]]
    = _evaluate_authoritative_row,
) -> int:
    arguments = _arguments(argv)
    configs = (
        generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[:1]
        if arguments.mode == "smoke"
        else generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[:3]
    )
    print(f"mode={arguments.mode}")
    rows = []
    prior_field = None
    for config in configs:
        initial_field = None
        if prior_field is not None:
            initial_field = np.zeros(config.maximum_degree // 2)
            count = min(len(prior_field), len(initial_field))
            initial_field[:count] = prior_field[:count]
        try:
            row, prior_field = row_evaluator(config, initial_field)
        except (
            ArithmeticError,
            RuntimeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as error:
            print(f"source_error={type(error).__name__}")
            print("first_failed_gate=authoritative_source")
            print("check=failed: authoritative Fredholm source did not close")
            return 1
        rows.append(row)
        _print_row(row)
        failure = _failed_gate(row)
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: continuum Fredholm row did not close")
            return 1

    if arguments.mode == "smoke":
        print("complete_refinement=SKIPPED/NOT RUN")
    print("essential_spectrum_anchor=molecular_density")
    print("continuum_coercivity=OPEN/TAIL BOUND NOT SUPPLIED")
    expected_count = 1 if arguments.mode == "smoke" else 3
    if len(rows) != expected_count:
        print("first_failed_gate=refinement_schedule")
        print("check=failed: continuum Fredholm schedule incomplete")
        return 1
    print("check=passed: continuum Fredholm reduction closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
