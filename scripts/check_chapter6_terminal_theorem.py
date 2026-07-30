#!/usr/bin/env python3
"""Certify the exact high-degree terminal identities of the Chapter 6 WLC model."""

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
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_terminal_curvature,
)
from chromonic.chapter6_terminal_theorem import (
    evaluate_chapter6_onsager_terminal_spectrum,
    evaluate_chapter6_terminal_factorization,
)
from chromonic.odf import onsager_legendre_eigenvalue


@dataclass(frozen=True)
class Chapter6TerminalSpectrumGate:
    maximum_degree: int
    repository_match_error: float
    all_negative: bool
    scaled_initial: float
    scaled_terminal: float
    asymptotic_contracts: bool
    maximum_asymptotic_error: float
    status: str


@dataclass(frozen=True)
class Chapter6TerminalTheoremRow:
    maximum_degree: int
    molecular_density: float
    onsager_eigenvalue: float
    segment_response: float
    residual_response: float
    raw_curvature: float
    density_ratio: float
    factorization_error: float
    factorization_closed: bool
    terminal_signs_valid: bool
    phase_closed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_spectrum_gate() -> Chapter6TerminalSpectrumGate:
    spectrum = evaluate_chapter6_onsager_terminal_spectrum(400)
    comparison_errors = []
    for degree in range(2, 22, 2):
        index = degree // 2 - 1
        comparison_errors.append(
            abs(
                float(spectrum.eigenvalues[index])
                - onsager_legendre_eigenvalue(degree)
            )
        )
    repository_error = float(max(comparison_errors))
    all_negative = bool(np.all(spectrum.eigenvalues < 0.0))
    scaled = np.asarray(spectrum.scaled_eigenvalues, dtype=float)
    scaled_differences = np.diff(scaled)
    asymptotic_contracts = bool(
        np.all(scaled_differences >= -16.0 * np.finfo(float).eps)
        and np.any(scaled_differences > 0.0)
        and np.all(scaled < 1.0)
        and abs(float(scaled[-1]) - 1.0) < abs(float(scaled[0]) - 1.0)
        and spectrum.maximum_asymptotic_error < 0.005
    )
    closed = bool(
        repository_error <= 1e-10
        and all_negative
        and asymptotic_contracts
    )
    return Chapter6TerminalSpectrumGate(
        maximum_degree=400,
        repository_match_error=repository_error,
        all_negative=all_negative,
        scaled_initial=float(scaled[0]),
        scaled_terminal=float(scaled[-1]),
        asymptotic_contracts=asymptotic_contracts,
        maximum_asymptotic_error=spectrum.maximum_asymptotic_error,
        status="closed" if closed else "not_closed",
    )


def _raw_config(config):
    return raw_checker.Chapter6WLCStabilityRefinementConfig(
        maximum_degree=config.maximum_degree,
        polar_points=config.polar_points,
        azimuth_points=config.azimuth_points,
        reference_isotropic_density=config.reference_isotropic_density,
        reference_nematic_density=config.reference_nematic_density,
    )


def _evaluate_authoritative_row(config, initial_field):
    axisymmetric, source, coexistence = raw_checker._solve_authoritative_source(
        _raw_config(config),
        initial_field_coefficients=initial_field,
    )
    axial_field = np.asarray(
        axisymmetric.result.nematic.result.state.field_coefficients,
        dtype=float,
    )
    terminal = evaluate_chapter6_spherical_wlc_terminal_curvature(
        source,
        perturbation_size=1e-4,
    )
    factorization = evaluate_chapter6_terminal_factorization(terminal)
    segment_response = float(np.mean(terminal.segment_responses))
    residual_response = float(np.mean(terminal.residual_responses))
    raw_curvature = float(np.mean(terminal.raw_curvatures))
    density_ratio = float(np.mean(terminal.density_ratios))
    pair_error = float(
        max(
            terminal.segment_pair_error,
            terminal.residual_pair_error,
            terminal.raw_pair_error,
            terminal.normalized_pair_error,
            terminal.density_ratio_pair_error,
        )
    )
    terminal_signs = bool(
        np.all(terminal.segment_responses < 0.0)
        and np.all(terminal.residual_responses > 0.0)
        and np.all(terminal.raw_curvatures > 0.0)
        and np.all(terminal.density_ratios > 0.0)
        and pair_error <= 5e-6
    )
    phase_closed = bool(
        axisymmetric.converged
        and axisymmetric.transition_direction == "isotropic_to_nematic"
        and axisymmetric.result.max_abs_residual < 2e-9
        and source.max_abs_residual < 1e-8
        and abs(source.state.pressure_identity_error) < 1e-8
        and coexistence.max_abs_residual < 5e-8
        and coexistence.tails_normalizable
    )
    closed = bool(phase_closed and factorization.closed and terminal_signs)
    return (
        Chapter6TerminalTheoremRow(
            maximum_degree=int(config.maximum_degree),
            molecular_density=float(source.state.target_molecular_density),
            onsager_eigenvalue=factorization.onsager_eigenvalue,
            segment_response=segment_response,
            residual_response=residual_response,
            raw_curvature=raw_curvature,
            density_ratio=density_ratio,
            factorization_error=factorization.maximum_factorization_error,
            factorization_closed=factorization.closed,
            terminal_signs_valid=terminal_signs,
            phase_closed=phase_closed,
            status="closed" if closed else "not_closed",
        ),
        axial_field,
    )


def _spectrum_failed_gate(gate: Chapter6TerminalSpectrumGate) -> str | None:
    checks = (
        ("spectrum_match", gate.repository_match_error <= 1e-10),
        ("onsager_sign", gate.all_negative),
        (
            "asymptotic_contraction",
            gate.asymptotic_contracts
            and gate.maximum_asymptotic_error < 0.005,
        ),
    )
    return next((name for name, closed in checks if not closed), None)


def _row_failed_gate(row: Chapter6TerminalTheoremRow) -> str | None:
    finite = np.asarray(
        [
            row.molecular_density,
            row.onsager_eigenvalue,
            row.segment_response,
            row.residual_response,
            row.raw_curvature,
            row.density_ratio,
            row.factorization_error,
        ]
    )
    checks = (
        ("row_finite", bool(np.all(np.isfinite(finite)))),
        ("phase_closed", row.phase_closed),
        ("factorization_closed", row.factorization_closed),
        ("factorization_error", row.factorization_error <= 2e-8),
        (
            "terminal_signs",
            row.terminal_signs_valid
            and row.molecular_density > 0.0
            and row.onsager_eigenvalue < 0.0
            and row.segment_response < 0.0
            and row.residual_response > 0.0
            and row.raw_curvature > 0.0
            and row.density_ratio > 0.0,
        ),
    )
    return next((name for name, closed in checks if not closed), None)


def _print_spectrum(gate: Chapter6TerminalSpectrumGate) -> None:
    print(
        "spectrum "
        f"Lmax={gate.maximum_degree:d} "
        f"repository_error={gate.repository_match_error:.12g} "
        f"all_negative={str(gate.all_negative).lower()} "
        f"scaled_initial={gate.scaled_initial:.12g} "
        f"scaled_terminal={gate.scaled_terminal:.12g} "
        f"maximum_asymptotic_error={gate.maximum_asymptotic_error:.12g} "
        f"status={gate.status}"
    )


def _print_row(row: Chapter6TerminalTheoremRow) -> None:
    print(
        f"row L={row.maximum_degree:d} M={row.molecular_density:.12g} "
        f"onsager={row.onsager_eigenvalue:.12g} "
        f"a={row.segment_response:.12g} b={row.residual_response:.12g} "
        f"H={row.raw_curvature:.12g} ratio={row.density_ratio:.12g} "
        f"factorization_error={row.factorization_error:.12g} "
        f"status={row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[object, np.ndarray | None], tuple[object, np.ndarray]]
    = _evaluate_authoritative_row,
    spectrum_evaluator: Callable[[], Chapter6TerminalSpectrumGate]
    = _evaluate_spectrum_gate,
) -> int:
    arguments = _arguments(argv)
    spectrum = spectrum_evaluator()
    print(f"mode={arguments.mode}")
    _print_spectrum(spectrum)
    spectrum_failure = _spectrum_failed_gate(spectrum)
    if spectrum_failure is not None:
        print(f"first_failed_gate={spectrum_failure}")
        print("check=failed: terminal theorem spectrum gate did not close")
        return 1

    configs = (
        generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[:1]
        if arguments.mode == "smoke"
        else generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT
    )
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
            print("first_failed_gate=phase_source")
            print("check=failed: authoritative terminal source did not close")
            return 1
        rows.append(row)
        _print_row(row)
        row_failure = _row_failed_gate(row)
        if row_failure is not None:
            print(f"first_failed_gate={row_failure}")
            print("check=failed: terminal theorem row did not close")
            return 1

    if arguments.mode == "smoke":
        print("high_degree_terminal_continuation=SKIPPED/NOT RUN")
        print("complete_continuum_coercivity=OPEN/NOT PROVED")
        print("check=passed: compact-response terminal theorem smoke")
        return 0

    endpoint_approach = bool(
        abs(rows[-1].density_ratio - 1.0)
        <= abs(rows[0].density_ratio - 1.0) + 5e-4
    )
    endpoint_close = bool(abs(rows[-1].density_ratio - 1.0) <= 1e-3)
    print(f"density_ratio_approaches_one={str(endpoint_approach).lower()}")
    print(f"density_ratio_endpoint_close={str(endpoint_close).lower()}")
    print("complete_continuum_coercivity=OPEN/NOT PROVED")
    if not endpoint_approach or not endpoint_close:
        print("first_failed_gate=density_ratio_endpoint")
        print("check=failed: terminal density-ratio limit did not close")
        return 1
    print("check=passed: compact-response terminal theorem certified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
