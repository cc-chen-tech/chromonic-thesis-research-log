#!/usr/bin/env python3
"""Evaluate the P20-relative P22--P400 coexistence-source residual."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_infinite_phase_residual,
)
from chromonic.chapter5_wlc_p20_relative_tail import (
    evaluate_chapter5_wlc_p20_h2_tail_target,
    evaluate_chapter5_wlc_p20_h4_tail_target,
    evaluate_chapter5_wlc_p20_relative_tail_diagnostic,
)

try:
    from scripts.check_chapter5_wlc_continuum_coexistence_bridge import (
        BASELINE_L10_P20_CENTER,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_continuum_coexistence_bridge import (
        BASELINE_L10_P20_CENTER,
    )


P20_RETAINED_MAXIMUM_DEGREE = 20
P20_DIAGNOSTIC_MAXIMUM_DEGREE = 400
P20_DIAGNOSTIC_QUADRATURE_POINTS = 808
# Lower sufficient high-residual ceiling from the audited P20 multiplier
# budget.  It is a target only; this checker does not claim the H2 tail.
P20_REQUIRED_ENERGY_RESIDUAL_UPPER = 6.95015820249124e-7


@dataclass(frozen=True)
class Chapter5WLCP20RelativeTailRow:
    retained_maximum_degree: int
    represented_maximum_degree: int
    relative_mass_residual: float
    retained_residual_l2_norm: float
    retained_residual_maximum: float
    explicit_tail_l2_norm: float
    explicit_tail_maximum: float
    explicit_tail_maximum_degree: int
    leading_tail_residuals: tuple[float, ...]
    leading_decay_ratios: tuple[float, ...]
    explicit_h2_seminorm_upper: float
    total_h2_norm_ceiling_lower: float
    unspent_h2_squared_budget_lower: float
    conditional_h2_route_feasible: bool
    explicit_h4_graph_norm_upper: float
    total_h4_graph_norm_ceiling_lower: float
    semigroup_h4_prefactor_ceiling_lower: float
    h4_product_constant_upper: float
    conditional_h4_route_feasible: bool
    semigroup_h4_envelope_enclosed: bool
    remote_h2_tail_enclosed: bool
    remote_energy_tail_enclosed: bool
    authoritative_source_evaluated: bool
    explicit_p22_to_represented_evaluated: bool
    remote_tail_enclosed: bool
    p20_relative_source_enclosed: bool
    multiplier_derivative_enclosed: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str
    h4_target: object | None = None
    diagnostic: object | None = None


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _row_from_diagnostic(
    diagnostic,
    *,
    h2_target,
    h4_target,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCP20RelativeTailRow:
    return Chapter5WLCP20RelativeTailRow(
        retained_maximum_degree=diagnostic.retained_maximum_degree,
        represented_maximum_degree=diagnostic.represented_maximum_degree,
        relative_mass_residual=diagnostic.relative_mass_residual,
        retained_residual_l2_norm=diagnostic.retained_residual_l2_norm,
        retained_residual_maximum=diagnostic.retained_residual_maximum,
        explicit_tail_l2_norm=diagnostic.explicit_tail_l2_norm,
        explicit_tail_maximum=diagnostic.explicit_tail_maximum,
        explicit_tail_maximum_degree=(
            diagnostic.explicit_tail_maximum_degree
        ),
        leading_tail_residuals=diagnostic.leading_tail_residuals,
        leading_decay_ratios=diagnostic.leading_decay_ratios,
        explicit_h2_seminorm_upper=h2_target.explicit_h2_seminorm_upper,
        total_h2_norm_ceiling_lower=(
            h2_target.total_h2_norm_ceiling_lower
        ),
        unspent_h2_squared_budget_lower=(
            h2_target.unspent_h2_squared_budget_lower
        ),
        conditional_h2_route_feasible=(
            h2_target.conditional_h2_route_feasible
        ),
        explicit_h4_graph_norm_upper=(
            h4_target.explicit_h4_graph_norm_upper
        ),
        total_h4_graph_norm_ceiling_lower=(
            h4_target.total_h4_graph_norm_ceiling_lower
        ),
        semigroup_h4_prefactor_ceiling_lower=(
            h4_target.semigroup_h4_prefactor_ceiling_lower
        ),
        h4_product_constant_upper=(
            h4_target.product_algebra.product_constant_upper
        ),
        conditional_h4_route_feasible=(
            h4_target.conditional_h4_route_feasible
        ),
        semigroup_h4_envelope_enclosed=(
            h4_target.semigroup_h4_envelope_enclosed
        ),
        remote_h2_tail_enclosed=h2_target.remote_h2_tail_enclosed,
        remote_energy_tail_enclosed=h2_target.remote_energy_tail_enclosed,
        authoritative_source_evaluated=authoritative_source_evaluated,
        explicit_p22_to_represented_evaluated=(
            diagnostic.explicit_p22_to_represented_evaluated
        ),
        remote_tail_enclosed=diagnostic.remote_tail_enclosed,
        p20_relative_source_enclosed=(
            diagnostic.p20_relative_source_enclosed
        ),
        multiplier_derivative_enclosed=(
            diagnostic.multiplier_derivative_enclosed
        ),
        thermodynamic_derivative_transfer=(
            diagnostic.thermodynamic_derivative_transfer
        ),
        joint_interval_newton=diagnostic.joint_interval_newton,
        continuous_coexistence_root_certified=(
            diagnostic.continuous_coexistence_root_certified
        ),
        status=diagnostic.status,
        h4_target=h4_target,
        diagnostic=diagnostic,
    )


def _evaluate_smoke_row() -> Chapter5WLCP20RelativeTailRow:
    residuals = np.zeros(P20_DIAGNOSTIC_MAXIMUM_DEGREE // 2)
    residuals[:10] = 1e-11
    residuals[10:18] = np.array(
        [1.13e-9, 1.42e-10, 1.76e-11, 2.18e-12, 2.66e-13, 3.23e-14, 3.9e-15, 4.5e-16]
    )
    diagnostic = evaluate_chapter5_wlc_p20_relative_tail_diagnostic(
        retained_maximum_degree=P20_RETAINED_MAXIMUM_DEGREE,
        represented_maximum_degree=P20_DIAGNOSTIC_MAXIMUM_DEGREE,
        field_residuals=residuals,
        relative_mass_residual=3.2e-12,
    )
    degrees = np.arange(
        0,
        P20_DIAGNOSTIC_MAXIMUM_DEGREE + 1,
        2,
        dtype=float,
    )
    normalized_modes = np.exp(-0.25 * degrees)
    normalized_modes[0] = 1.0
    h2_target = evaluate_chapter5_wlc_p20_h2_tail_target(
        represented_maximum_degree=P20_DIAGNOSTIC_MAXIMUM_DEGREE,
        normalized_segment_modes=normalized_modes,
        molecular_density=2.3655135,
        angular_excluded_scale=1.0,
        required_energy_residual_upper=P20_REQUIRED_ENERGY_RESIDUAL_UPPER,
    )
    h4_target = evaluate_chapter5_wlc_p20_h4_tail_target(
        represented_maximum_degree=P20_DIAGNOSTIC_MAXIMUM_DEGREE,
        normalized_segment_modes=normalized_modes,
        molecular_density=2.3655135,
        angular_excluded_scale=1.0,
        required_energy_residual_upper=P20_REQUIRED_ENERGY_RESIDUAL_UPPER,
        annealed_tail_gap=0.370015,
        activity_prefactor=1.0,
    )
    return _row_from_diagnostic(
        diagnostic,
        h2_target=h2_target,
        h4_target=h4_target,
        authoritative_source_evaluated=False,
    )


def _evaluate_full_row() -> Chapter5WLCP20RelativeTailRow:
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    basis = even_legendre_wlc_basis(
        P20_DIAGNOSTIC_MAXIMUM_DEGREE,
        P20_DIAGNOSTIC_QUADRATURE_POINTS,
    )
    field = np.zeros(P20_DIAGNOSTIC_MAXIMUM_DEGREE // 2)
    field[: P20_RETAINED_MAXIMUM_DEGREE // 2] = center[2:12]
    residual = evaluate_chapter5_wlc_infinite_phase_residual(
        basis=basis,
        molecular_density=float(center[1]),
        field_coefficients=field,
        lambda_effective=float(center[-1]),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        maier_saupe_strength=0.0,
    )
    diagnostic = evaluate_chapter5_wlc_p20_relative_tail_diagnostic(
        retained_maximum_degree=P20_RETAINED_MAXIMUM_DEGREE,
        represented_maximum_degree=P20_DIAGNOSTIC_MAXIMUM_DEGREE,
        field_residuals=residual.field_residuals,
        relative_mass_residual=residual.relative_mass_residual,
    )
    # ``total_segment_odf_coefficients`` is already normalized by the
    # population molecular density in
    # ``evaluate_chapter5_wlc_spectral_population`` and therefore has q_0=1.
    # Dividing by rho_N again would understate every nonconstant mode.
    normalized_modes = residual.state.total_segment_odf_coefficients
    h2_target = evaluate_chapter5_wlc_p20_h2_tail_target(
        represented_maximum_degree=P20_DIAGNOSTIC_MAXIMUM_DEGREE,
        normalized_segment_modes=normalized_modes,
        molecular_density=float(center[1]),
        angular_excluded_scale=1.0,
        required_energy_residual_upper=P20_REQUIRED_ENERGY_RESIDUAL_UPPER,
    )
    tail_gap = float(
        center[-1] - residual.state.propagator.dominant_eigenvalue
    )
    h4_target = evaluate_chapter5_wlc_p20_h4_tail_target(
        represented_maximum_degree=P20_DIAGNOSTIC_MAXIMUM_DEGREE,
        normalized_segment_modes=normalized_modes,
        molecular_density=float(center[1]),
        angular_excluded_scale=1.0,
        required_energy_residual_upper=P20_REQUIRED_ENERGY_RESIDUAL_UPPER,
        annealed_tail_gap=tail_gap,
        activity_prefactor=1.0,
    )
    return _row_from_diagnostic(
        diagnostic,
        h2_target=h2_target,
        h4_target=h4_target,
        authoritative_source_evaluated=True,
    )


def _failed_gate(
    row: Chapter5WLCP20RelativeTailRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.relative_mass_residual,
        row.retained_residual_l2_norm,
        row.retained_residual_maximum,
        row.explicit_tail_l2_norm,
        row.explicit_tail_maximum,
        row.explicit_h2_seminorm_upper,
        row.total_h2_norm_ceiling_lower,
        row.unspent_h2_squared_budget_lower,
        row.explicit_h4_graph_norm_upper,
        row.total_h4_graph_norm_ceiling_lower,
        row.semigroup_h4_prefactor_ceiling_lower,
        row.h4_product_constant_upper,
        *row.leading_tail_residuals,
        *row.leading_decay_ratios,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        row.retained_maximum_degree == 20
        and row.represented_maximum_degree == 400
        and abs(row.relative_mass_residual) < 1e-10
        and row.retained_residual_l2_norm < 1e-9
        and row.retained_residual_maximum < 1e-9
        and 0.0 < row.explicit_tail_l2_norm < 2e-9
        and 0.0 < row.explicit_tail_maximum < 2e-9
        and row.explicit_tail_maximum_degree == 22
        and len(row.leading_decay_ratios) >= 4
        and max(row.leading_decay_ratios[:4]) < 0.2
        and 0.0
        < row.explicit_h2_seminorm_upper
        < row.total_h2_norm_ceiling_lower
        and row.unspent_h2_squared_budget_lower > 0.0
        and row.conditional_h2_route_feasible
        and 0.0
        < row.explicit_h4_graph_norm_upper
        < row.total_h4_graph_norm_ceiling_lower
        and 1e3 < row.semigroup_h4_prefactor_ceiling_lower < 2e3
        and 12.0 < row.h4_product_constant_upper < 13.0
        and row.conditional_h4_route_feasible
    ):
        return "p20_relative_residual"
    if not (
        row.explicit_p22_to_represented_evaluated
        and not row.semigroup_h4_envelope_enclosed
        and not row.remote_h2_tail_enclosed
        and not row.remote_energy_tail_enclosed
        and not row.remote_tail_enclosed
        and not row.p20_relative_source_enclosed
        and not row.multiplier_derivative_enclosed
        and not row.thermodynamic_derivative_transfer
        and not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status == "chapter5_wlc_p20_relative_tail_diagnostic_only"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter5WLCP20RelativeTailRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _evaluate_full_row() if full else _evaluate_smoke_row()
        )
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: P20-relative residual unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"retained_maximum_degree={row.retained_maximum_degree}")
    print(f"represented_maximum_degree={row.represented_maximum_degree}")
    print(f"relative_mass_residual={row.relative_mass_residual:.15g}")
    print(
        f"retained_residual_l2_norm={row.retained_residual_l2_norm:.15g}"
    )
    print(f"explicit_tail_l2_norm={row.explicit_tail_l2_norm:.15g}")
    print(f"explicit_tail_maximum={row.explicit_tail_maximum:.15g}")
    print(
        f"explicit_tail_maximum_degree={row.explicit_tail_maximum_degree}"
    )
    print(
        "leading_tail_residuals="
        + ",".join(f"{value:.15g}" for value in row.leading_tail_residuals)
    )
    print(
        "leading_decay_ratios="
        + ",".join(f"{value:.15g}" for value in row.leading_decay_ratios)
    )
    for name in (
        "explicit_h2_seminorm_upper",
        "total_h2_norm_ceiling_lower",
        "unspent_h2_squared_budget_lower",
        "explicit_h4_graph_norm_upper",
        "total_h4_graph_norm_ceiling_lower",
        "semigroup_h4_prefactor_ceiling_lower",
        "h4_product_constant_upper",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "conditional_h2_route_feasible",
        "conditional_h4_route_feasible",
        "semigroup_h4_envelope_enclosed",
        "remote_h2_tail_enclosed",
        "remote_energy_tail_enclosed",
        "explicit_p22_to_represented_evaluated",
        "remote_tail_enclosed",
        "p20_relative_source_enclosed",
        "multiplier_derivative_enclosed",
        "thermodynamic_derivative_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: P20-relative diagnostic is inconsistent")
        return 1
    print(
        "check=passed: P22--P400 residual is tiny and the H4 semigroup "
        "route has a quantified sufficient threshold; remote P402+ tail "
        "remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
