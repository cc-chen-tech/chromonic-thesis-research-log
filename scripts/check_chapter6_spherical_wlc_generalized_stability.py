#!/usr/bin/env python3
"""Certify response-normalized WLC stability and terminal-mode scaling."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

try:
    from scripts import (
        check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
    evaluate_chapter6_spherical_wlc_terminal_curvature,
)


@dataclass(frozen=True)
class Chapter6WLCGeneralizedRefinementConfig:
    maximum_degree: int
    polar_points: int
    azimuth_points: int
    reference_isotropic_density: float
    reference_nematic_density: float
    full_spectrum: bool


@dataclass(frozen=True)
class Chapter6WLCGeneralizedRefinementRow:
    maximum_degree: int
    polar_points: int
    azimuth_points: int
    full_spectrum: bool
    isotropic_density: float
    nematic_density: float
    order_parameter: float
    tail_enrichment_exponent: float
    tails_normalizable: bool
    pressure_residual: float
    multiplier_residual: float
    full_sphere_residual: float
    susceptibility_positive: bool
    susceptibility_minimum: float
    susceptibility_condition_number: float
    susceptibility_symmetry_error: float
    susceptibility_symmetry_contracts: bool
    minimum_physical_curvature: float
    coarse_terminal_segment_response: float
    coarse_terminal_raw_curvature: float
    coarse_terminal_normalized_curvature: float
    coarse_terminal_density_ratio: float
    terminal_segment_response: float
    terminal_raw_curvature: float
    terminal_normalized_curvature: float
    terminal_density_ratio: float
    terminal_signs_valid: bool
    terminal_pair_error: float
    terminal_step_difference: float
    dense_directional_error: float
    generalized_step_difference: float
    scaled_raw_curvature: float
    scaled_segment_response: float
    phase_closed: bool
    status: str


CHAPTER6_WLC_GENERALIZED_REFINEMENT = (
    Chapter6WLCGeneralizedRefinementConfig(
        4, 20, 48, 1.66925449, 2.26104370, True
    ),
    Chapter6WLCGeneralizedRefinementConfig(
        8, 24, 64, 1.62590866, 2.72734998, True
    ),
    Chapter6WLCGeneralizedRefinementConfig(
        12, 32, 96, 1.62546316, 2.74598459, True
    ),
    Chapter6WLCGeneralizedRefinementConfig(
        16, 40, 128, 1.62546316, 2.74598459, False
    ),
    Chapter6WLCGeneralizedRefinementConfig(
        20, 48, 160, 1.62546316, 2.74598459, False
    ),
)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _raw_config(config: Chapter6WLCGeneralizedRefinementConfig):
    return raw_checker.Chapter6WLCStabilityRefinementConfig(
        maximum_degree=config.maximum_degree,
        polar_points=config.polar_points,
        azimuth_points=config.azimuth_points,
        reference_isotropic_density=config.reference_isotropic_density,
        reference_nematic_density=config.reference_nematic_density,
    )


def _maximum_pair_error(result) -> float:
    return float(
        max(
            result.segment_pair_error,
            result.residual_pair_error,
            result.raw_pair_error,
            result.normalized_pair_error,
            result.density_ratio_pair_error,
        )
    )


def _terminal_step_difference(coarse, fine) -> float:
    return float(
        max(
            np.max(
                np.abs(coarse.segment_responses - fine.segment_responses)
            ),
            np.max(
                np.abs(coarse.raw_curvatures - fine.raw_curvatures)
            ),
            np.max(
                np.abs(
                    coarse.normalized_curvatures
                    - fine.normalized_curvatures
                )
            ),
            np.max(np.abs(coarse.density_ratios - fine.density_ratios)),
        )
    )


def _dense_directional_error(stability, terminal) -> float:
    certificate = stability.reduced_hessian
    indices = np.asarray(terminal.field_indices, dtype=int)
    response_diagonal = np.diag(certificate.segment_response)[indices]
    residual_diagonal = np.diag(certificate.residual_jacobian)[indices]
    hessian_diagonal = np.diag(certificate.reduced_hessian)[indices]
    generalized_diagonal = hessian_diagonal / (-response_diagonal)
    return float(
        max(
            np.max(np.abs(response_diagonal - terminal.segment_responses)),
            np.max(
                np.abs(residual_diagonal - terminal.residual_responses)
            ),
            np.max(np.abs(hessian_diagonal - terminal.raw_curvatures)),
            np.max(
                np.abs(
                    generalized_diagonal - terminal.normalized_curvatures
                )
            ),
        )
    )


def _failed_gates(row) -> tuple[str, ...]:
    gates = (
        ("phase_closed", row.phase_closed),
        ("tails_normalizable", row.tails_normalizable),
        ("tail_enrichment", row.tail_enrichment_exponent > 0.0),
        ("terminal_signs", row.terminal_signs_valid),
        ("terminal_segment_response", row.terminal_segment_response < 0.0),
        ("terminal_raw_curvature", row.terminal_raw_curvature > 0.0),
        (
            "terminal_normalized_curvature",
            row.terminal_normalized_curvature > 0.0,
        ),
        ("terminal_density_ratio", row.terminal_density_ratio > 0.0),
        ("terminal_pair_error", row.terminal_pair_error <= 5e-6),
        ("terminal_step_difference", row.terminal_step_difference <= 5e-4),
        ("scaled_raw_curvature", row.scaled_raw_curvature > 0.0),
        ("scaled_segment_response", row.scaled_segment_response > 0.0),
    )
    failures = [name for name, closed in gates if not closed]
    if row.full_spectrum:
        generalized_gates = (
            ("susceptibility_positive", row.susceptibility_positive),
            (
                "susceptibility_symmetry_contracts",
                row.susceptibility_symmetry_contracts,
            ),
            ("susceptibility_minimum", row.susceptibility_minimum > 0.0),
            (
                "susceptibility_symmetry_error",
                row.susceptibility_symmetry_error <= 5e-6,
            ),
            (
                "minimum_physical_curvature",
                row.minimum_physical_curvature > 0.0,
            ),
            ("dense_directional_error", row.dense_directional_error <= 5e-6),
            (
                "generalized_step_difference",
                row.generalized_step_difference <= 5e-3,
            ),
        )
        failures.extend(
            name for name, closed in generalized_gates if not closed
        )
    return tuple(failures)


def _row_closed(row) -> bool:
    return not _failed_gates(row)


def _failure_row(config, status: str) -> Chapter6WLCGeneralizedRefinementRow:
    nan = float("nan")
    return Chapter6WLCGeneralizedRefinementRow(
        maximum_degree=config.maximum_degree,
        polar_points=config.polar_points,
        azimuth_points=config.azimuth_points,
        full_spectrum=config.full_spectrum,
        isotropic_density=nan,
        nematic_density=nan,
        order_parameter=nan,
        tail_enrichment_exponent=nan,
        tails_normalizable=False,
        pressure_residual=nan,
        multiplier_residual=nan,
        full_sphere_residual=nan,
        susceptibility_positive=False,
        susceptibility_minimum=nan,
        susceptibility_condition_number=nan,
        susceptibility_symmetry_error=nan,
        susceptibility_symmetry_contracts=False,
        minimum_physical_curvature=nan,
        coarse_terminal_segment_response=nan,
        coarse_terminal_raw_curvature=nan,
        coarse_terminal_normalized_curvature=nan,
        coarse_terminal_density_ratio=nan,
        terminal_segment_response=nan,
        terminal_raw_curvature=nan,
        terminal_normalized_curvature=nan,
        terminal_density_ratio=nan,
        terminal_signs_valid=False,
        terminal_pair_error=nan,
        terminal_step_difference=nan,
        dense_directional_error=nan,
        generalized_step_difference=nan,
        scaled_raw_curvature=nan,
        scaled_segment_response=nan,
        phase_closed=False,
        status=status,
    )


class _AuthoritativeRowEvaluator:
    def __init__(self) -> None:
        self._previous_field: np.ndarray | None = None
        self._failed = False

    def __call__(
        self,
        config: Chapter6WLCGeneralizedRefinementConfig,
    ) -> Chapter6WLCGeneralizedRefinementRow:
        if self._failed:
            return _failure_row(config, "not_run_after_failed_continuation")
        initial_field = None
        if self._previous_field is not None:
            target = config.maximum_degree // 2
            if len(self._previous_field) > target:
                self._failed = True
                return _failure_row(config, "invalid_continuation_order")
            initial_field = np.pad(
                self._previous_field,
                (0, target - len(self._previous_field)),
            )
        try:
            row, next_field = _evaluate_authoritative_row(
                config,
                initial_field_coefficients=initial_field,
            )
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            self._failed = True
            return _failure_row(
                config,
                f"not_converged_{type(error).__name__}",
            )
        if not _row_closed(row):
            self._failed = True
            return row
        self._previous_field = np.array(next_field, copy=True)
        return row


def _evaluate_authoritative_row(
    config: Chapter6WLCGeneralizedRefinementConfig,
    *,
    initial_field_coefficients: np.ndarray | None = None,
) -> tuple[Chapter6WLCGeneralizedRefinementRow, np.ndarray]:
    axisymmetric, full_residual, coexistence = (
        raw_checker._solve_authoritative_source(
            _raw_config(config),
            initial_field_coefficients=initial_field_coefficients,
        )
    )
    axisymmetric_field = np.asarray(
        axisymmetric.result.nematic.result.state.field_coefficients,
        dtype=float,
    )
    tail_enrichment = float(
        full_residual.state.population.tail_exponent
        - coexistence.isotropic.state.population.tail_exponent
    )
    phase_closed = bool(
        axisymmetric.converged
        and axisymmetric.transition_direction == "isotropic_to_nematic"
        and axisymmetric.result.max_abs_residual < 2e-9
        and full_residual.max_abs_residual < 1e-8
        and abs(full_residual.state.pressure_identity_error) < 1e-8
        and coexistence.max_abs_residual < 5e-8
        and coexistence.tails_normalizable
        and tail_enrichment > 0.0
    )
    if not phase_closed:
        return _failure_row(config, "phase_not_converged"), axisymmetric_field

    terminal_coarse = evaluate_chapter6_spherical_wlc_terminal_curvature(
        full_residual,
        perturbation_size=2e-4,
    )
    terminal_fine = evaluate_chapter6_spherical_wlc_terminal_curvature(
        full_residual,
        perturbation_size=1e-4,
    )
    terminal_pair_error = max(
        _maximum_pair_error(terminal_coarse),
        _maximum_pair_error(terminal_fine),
    )
    terminal_step_difference = _terminal_step_difference(
        terminal_coarse,
        terminal_fine,
    )
    coarse_segment_response = float(
        np.mean(terminal_coarse.segment_responses)
    )
    coarse_raw_curvature = float(np.mean(terminal_coarse.raw_curvatures))
    coarse_normalized_curvature = float(
        np.mean(terminal_coarse.normalized_curvatures)
    )
    coarse_density_ratio = float(np.mean(terminal_coarse.density_ratios))
    segment_response = float(np.mean(terminal_fine.segment_responses))
    raw_curvature = float(np.mean(terminal_fine.raw_curvatures))
    normalized_curvature = float(
        np.mean(terminal_fine.normalized_curvatures)
    )
    density_ratio = float(np.mean(terminal_fine.density_ratios))
    terminal_signs_valid = bool(
        np.all(terminal_coarse.segment_responses < 0.0)
        and np.all(terminal_fine.segment_responses < 0.0)
        and np.all(terminal_coarse.raw_curvatures > 0.0)
        and np.all(terminal_fine.raw_curvatures > 0.0)
        and np.all(terminal_coarse.normalized_curvatures > 0.0)
        and np.all(terminal_fine.normalized_curvatures > 0.0)
        and np.all(terminal_coarse.density_ratios > 0.0)
        and np.all(terminal_fine.density_ratios > 0.0)
    )

    susceptibility_positive = True
    susceptibility_minimum = float("nan")
    susceptibility_condition_number = float("nan")
    susceptibility_symmetry_error = float("nan")
    susceptibility_symmetry_contracts = True
    minimum_physical_curvature = float("nan")
    dense_directional_error = float("nan")
    generalized_step_difference = float("nan")
    if config.full_spectrum:
        raw_coarse = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
            full_residual,
            perturbation_size=2e-4,
        )
        raw_fine = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
            full_residual,
            perturbation_size=1e-4,
        )
        generalized_coarse = (
            evaluate_chapter6_spherical_wlc_generalized_stability(raw_coarse)
        )
        generalized_fine = (
            evaluate_chapter6_spherical_wlc_generalized_stability(raw_fine)
        )
        susceptibility_positive = bool(
            np.min(generalized_coarse.susceptibility_eigenvalues) > 0.0
            and np.min(generalized_fine.susceptibility_eigenvalues) > 0.0
        )
        susceptibility_minimum = float(
            min(
                np.min(generalized_coarse.susceptibility_eigenvalues),
                np.min(generalized_fine.susceptibility_eigenvalues),
            )
        )
        susceptibility_condition_number = float(
            max(
                generalized_coarse.susceptibility_condition_number,
                generalized_fine.susceptibility_condition_number,
            )
        )
        susceptibility_symmetry_error = float(
            max(
                generalized_coarse.susceptibility_symmetry_error,
                generalized_fine.susceptibility_symmetry_error,
            )
        )
        susceptibility_symmetry_contracts = bool(
            generalized_fine.susceptibility_symmetry_error
            <= generalized_coarse.susceptibility_symmetry_error
        )
        minimum_physical_curvature = float(
            min(
                generalized_coarse.minimum_physical_curvature,
                generalized_fine.minimum_physical_curvature,
            )
        )
        dense_directional_error = _dense_directional_error(
            raw_coarse,
            terminal_coarse,
        )
        generalized_step_difference = float(
            abs(
                generalized_coarse.minimum_physical_curvature
                - generalized_fine.minimum_physical_curvature
            )
        )
        phase_closed = bool(
            phase_closed
            and raw_coarse.locally_stable
            and raw_fine.locally_stable
            and generalized_coarse.locally_stable
            and generalized_fine.locally_stable
        )

    degree_squared = float(config.maximum_degree**2)
    provisional = Chapter6WLCGeneralizedRefinementRow(
        maximum_degree=config.maximum_degree,
        polar_points=config.polar_points,
        azimuth_points=config.azimuth_points,
        full_spectrum=config.full_spectrum,
        isotropic_density=float(
            coexistence.isotropic.state.target_molecular_density
        ),
        nematic_density=float(full_residual.state.target_molecular_density),
        order_parameter=float(full_residual.state.second_rank_order_norm),
        tail_enrichment_exponent=tail_enrichment,
        tails_normalizable=bool(coexistence.tails_normalizable),
        pressure_residual=float(coexistence.pressure_residual),
        multiplier_residual=float(coexistence.multiplier_residual),
        full_sphere_residual=float(full_residual.max_abs_residual),
        susceptibility_positive=susceptibility_positive,
        susceptibility_minimum=susceptibility_minimum,
        susceptibility_condition_number=susceptibility_condition_number,
        susceptibility_symmetry_error=susceptibility_symmetry_error,
        susceptibility_symmetry_contracts=(
            susceptibility_symmetry_contracts
        ),
        minimum_physical_curvature=minimum_physical_curvature,
        coarse_terminal_segment_response=coarse_segment_response,
        coarse_terminal_raw_curvature=coarse_raw_curvature,
        coarse_terminal_normalized_curvature=coarse_normalized_curvature,
        coarse_terminal_density_ratio=coarse_density_ratio,
        terminal_segment_response=segment_response,
        terminal_raw_curvature=raw_curvature,
        terminal_normalized_curvature=normalized_curvature,
        terminal_density_ratio=density_ratio,
        terminal_signs_valid=terminal_signs_valid,
        terminal_pair_error=terminal_pair_error,
        terminal_step_difference=terminal_step_difference,
        dense_directional_error=dense_directional_error,
        generalized_step_difference=generalized_step_difference,
        scaled_raw_curvature=degree_squared * raw_curvature,
        scaled_segment_response=-degree_squared * segment_response,
        phase_closed=phase_closed,
        status="pending_gate_evaluation",
    )
    failed_gates = _failed_gates(provisional)
    return (
        Chapter6WLCGeneralizedRefinementRow(
            **{
                **provisional.__dict__,
                "status": (
                    "closed"
                    if not failed_gates
                    else f"failed_{failed_gates[0]}"
                ),
            }
        ),
        axisymmetric_field,
    )


def _print_row(row) -> None:
    print(
        f"row {row.maximum_degree:d} {row.polar_points:d} "
        f"{row.azimuth_points:d} {int(row.full_spectrum):d} "
        f"{row.isotropic_density:.12g} {row.nematic_density:.12g} "
        f"{row.order_parameter:.12g} {row.tail_enrichment_exponent:.12g} "
        f"{row.susceptibility_minimum:.12g} "
        f"{row.susceptibility_condition_number:.12g} "
        f"{int(row.susceptibility_symmetry_contracts):d} "
        f"{row.minimum_physical_curvature:.12g} "
        f"{row.coarse_terminal_segment_response:.12g} "
        f"{row.coarse_terminal_raw_curvature:.12g} "
        f"{row.coarse_terminal_normalized_curvature:.12g} "
        f"{row.coarse_terminal_density_ratio:.12g} "
        f"{row.terminal_segment_response:.12g} "
        f"{row.terminal_raw_curvature:.12g} "
        f"{row.terminal_normalized_curvature:.12g} "
        f"{row.terminal_density_ratio:.12g} "
        f"{int(row.terminal_signs_valid):d} "
        f"{row.terminal_pair_error:.12g} "
        f"{row.terminal_step_difference:.12g} "
        f"{row.dense_directional_error:.12g} "
        f"{row.scaled_raw_curvature:.12g} "
        f"{row.scaled_segment_response:.12g} {row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[Chapter6WLCGeneralizedRefinementConfig], object]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    configs = (
        CHAPTER6_WLC_GENERALIZED_REFINEMENT[:1]
        if arguments.mode == "smoke"
        else CHAPTER6_WLC_GENERALIZED_REFINEMENT
    )
    evaluator = row_evaluator or _AuthoritativeRowEvaluator()
    rows = tuple(evaluator(config) for config in configs)
    print(f"mode={arguments.mode}")
    print(
        "columns L n_theta n_phi full_spectrum M_I M_N S2 tail_delta "
        "min_S cond_S symmetry_contracts min_kappa "
        "a_coarse H_coarse kappa_coarse ratio_coarse "
        "a_fine H_fine kappa_fine ratio_fine terminal_signs pair_error "
        "step_error dense_error L2H minus_L2a status"
    )
    for row in rows:
        _print_row(row)
        failed_gates = _failed_gates(row)
        if failed_gates:
            print(
                f"failed_gate L={row.maximum_degree:d} "
                f"gate={failed_gates[0]}"
            )

    if arguments.mode == "smoke":
        print("high_degree_terminal_continuation=SKIPPED/NOT RUN")
        if len(rows) == 1 and _row_closed(rows[0]):
            print("check=passed: smoke validation only")
            return 0
        print("check=failed: smoke row did not close")
        return 1

    scaled_raw = np.asarray([row.scaled_raw_curvature for row in rows])
    scaled_response = np.asarray(
        [row.scaled_segment_response for row in rows]
    )
    bounded_scaling = bool(
        np.all(np.isfinite(scaled_raw))
        and np.all(np.isfinite(scaled_response))
        and np.min(scaled_raw) > 0.0
        and np.min(scaled_response) > 0.0
        and np.max(scaled_raw) / np.min(scaled_raw) < 100.0
        and np.max(scaled_response) / np.min(scaled_response) < 100.0
    )
    endpoint_approach = bool(
        abs(rows[-1].terminal_density_ratio - 1.0)
        <= abs(rows[0].terminal_density_ratio - 1.0) + 5e-4
    )
    endpoint_close = bool(
        abs(rows[-1].terminal_density_ratio - 1.0) <= 1e-3
    )
    closed = bool(
        len(rows) == len(CHAPTER6_WLC_GENERALIZED_REFINEMENT)
        and all(_row_closed(row) for row in rows)
        and bounded_scaling
        and endpoint_approach
        and endpoint_close
    )
    print(f"terminal_scaled_window_bounded={str(bounded_scaling).lower()}")
    print(f"terminal_density_ratio_approaches_one={str(endpoint_approach).lower()}")
    print(f"terminal_density_ratio_endpoint_close={str(endpoint_close).lower()}")
    print("continuum_full_sphere_coercivity=OPEN/NOT PROVED")
    if closed:
        print(
            "check=passed: generalized spectra and terminal continuation closed"
        )
        return 0
    print("check=failed: generalized WLC stability did not close")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
