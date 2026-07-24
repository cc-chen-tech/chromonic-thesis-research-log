#!/usr/bin/env python3
"""Check the one-high fixed-mass reduction and its nondecaying source budget."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import (
        check_chapter6_wlc_one_high_principal_response as principal_checker,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_one_high_principal_response as principal_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    evaluate_chapter6_arb_homogeneous_polynomial_nd,
)
from chromonic.chapter6_wlc_fixed_mass_reduction import (
    evaluate_chapter6_wlc_one_high_fixed_mass_reduction,
)
from chromonic.chapter6_wlc_principal_gauge import (
    evaluate_chapter6_wlc_principal_eigenjet,
)


@dataclass(frozen=True)
class Chapter6WLCFixedMassReductionRow:
    reduced_multiplier_derivative_frobenius_upper: tuple[float, float, float]
    principal_fourth_upper: float
    projector_shape_fourth_upper: float
    nondecaying_fourth_subtotal: float
    mixed_fourth_response_target: float
    remaining_transverse_allowance: float
    source_direction_count: int
    source_reduced_multiplier_diagnostic: bool
    exact_one_high_product_rule_closed: bool
    nondecaying_budget_positive: bool
    authoritative_source_evaluated: bool
    uniform_reduced_multiplier_enclosed: bool
    transverse_semigroup_certified: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _polynomial_value(polynomial, direction, arb):
    value = arb(0)
    for alpha, coefficient in polynomial.coefficient_balls.items():
        term = arb(coefficient)
        for coordinate, power in zip(direction, alpha):
            term *= arb(repr(float(coordinate))) ** power
        value += term
    return value


def _derivative_frobenius_upper(polynomial) -> float:
    arb, _, _ = _load_flint()
    order = polynomial.order
    squared = arb(0)
    for alpha, coefficient in polynomial.coefficient_balls.items():
        alpha_factorial = math.prod(math.factorial(entry) for entry in alpha)
        squared += (
            math.factorial(order)
            * alpha_factorial
            * coefficient**2
        )
    return math.nextafter(float(squared.sqrt().upper()), math.inf)


def _source_reduced_multiplier_bounds(context) -> tuple[float, float, float]:
    arb, _, _ = _load_flint()
    frame = context.frame
    generator = np.asarray(context.generator, dtype=float)
    normalized_directions = tuple(
        tuple(
            coordinate / math.sqrt(sum(entry * entry for entry in direction))
            for coordinate in direction
        )
        for direction in frame.directions
    )
    eigenjets = []
    for direction in normalized_directions:
        perturbation = np.zeros_like(generator)
        for coordinate, weight, gaunt in zip(
            direction,
            context.interaction_weights,
            context.gaunt_matrices,
        ):
            perturbation -= (
                math.sqrt(weight) * coordinate * np.asarray(gaunt, dtype=float)
            )
        eigenjets.append(
            evaluate_chapter6_wlc_principal_eigenjet(
                generator,
                perturbation,
            )
        )

    bounds = []
    for order in range(1, 4):
        multiplier = context.multiplier_taylor.homogeneous_polynomials[
            order - 1
        ]
        directional_reduced = tuple(
            _polynomial_value(multiplier, direction, arb)
            - chapter6_enclose_binary64(
                eigenjet.eigenvalue_taylor_coefficients[order]
            )
            for direction, eigenjet in zip(
                normalized_directions,
                eigenjets,
            )
        )
        polynomial = evaluate_chapter6_arb_homogeneous_polynomial_nd(
            order,
            directional_reduced,
            frame,
        )
        bounds.append(_derivative_frobenius_upper(polynomial))
    return tuple(bounds)  # type: ignore[return-value]


def _assemble_row(
    *,
    multiplier_bounds: tuple[float, float, float],
    principal_fourth: float,
    projector_bounds: tuple[float, float, float, float],
    target: float,
    source_direction_count: int,
    authoritative: bool,
) -> Chapter6WLCFixedMassReductionRow:
    reduction = evaluate_chapter6_wlc_one_high_fixed_mass_reduction(
        activity_prefactor=math.exp(-0.3),
        molecular_density=2.745984325468291,
        reduced_multiplier_lower=0.1747148367922813,
        reduced_multiplier_derivative_bounds=multiplier_bounds,
        principal_fourth_derivative_bound=principal_fourth,
        projector_mixed_derivative_bounds=projector_bounds,
        transverse_mixed_derivative_prefactors=(0.0, 0.0, 0.0, 0.0),
        transverse_decay_rate=0.5476035923576162,
        mixed_fourth_response_target=target,
    )
    subtotal = float(
        reduction.principal_fourth_derivative_bound
        + reduction.projector_shape_fourth_bound
    )
    return Chapter6WLCFixedMassReductionRow(
        reduced_multiplier_derivative_frobenius_upper=multiplier_bounds,
        principal_fourth_upper=principal_fourth,
        projector_shape_fourth_upper=(
            reduction.projector_shape_fourth_bound
        ),
        nondecaying_fourth_subtotal=subtotal,
        mixed_fourth_response_target=target,
        remaining_transverse_allowance=(
            reduction.remaining_transverse_allowance
        ),
        source_direction_count=source_direction_count,
        source_reduced_multiplier_diagnostic=True,
        exact_one_high_product_rule_closed=(
            reduction.exact_one_high_product_rule_closed
        ),
        nondecaying_budget_positive=bool(
            reduction.remaining_transverse_allowance > 0.0
        ),
        authoritative_source_evaluated=authoritative,
        uniform_reduced_multiplier_enclosed=False,
        transverse_semigroup_certified=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _evaluate_smoke_row() -> Chapter6WLCFixedMassReductionRow:
    return _assemble_row(
        multiplier_bounds=(
            0.0652786782606,
            0.068840731012,
            0.1289329849,
        ),
        principal_fourth=898.320411591799,
        projector_bounds=(
            1.049423774084733,
            6.222073987836482,
            55.33637458882103,
            656.1829937778383,
        ),
        target=2701.73608171408,
        source_direction_count=35,
        authoritative=False,
    )


def _evaluate_full_row() -> Chapter6WLCFixedMassReductionRow:
    context = box_checker._authoritative_context()
    principal = principal_checker._evaluate_full_row()
    return _assemble_row(
        multiplier_bounds=_source_reduced_multiplier_bounds(context),
        principal_fourth=principal.principal_fourth_upper,
        projector_bounds=principal.projector_derivative_upper_bounds,
        target=principal.mixed_fourth_response_target,
        source_direction_count=len(context.frame.directions),
        authoritative=True,
    )


def _failed_gate(
    row: Chapter6WLCFixedMassReductionRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        *row.reduced_multiplier_derivative_frobenius_upper,
        row.principal_fourth_upper,
        row.projector_shape_fourth_upper,
        row.nondecaying_fourth_subtotal,
        row.mixed_fourth_response_target,
        row.remaining_transverse_allowance,
    )
    if not all(math.isfinite(value) and value > 0.0 for value in finite):
        return "finite"
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.source_direction_count == 35
        and row.source_reduced_multiplier_diagnostic
    ):
        return "source"
    if not row.exact_one_high_product_rule_closed:
        return "product_rule"
    if not (
        row.nondecaying_budget_positive
        and row.nondecaying_fourth_subtotal
        < row.mixed_fourth_response_target
        and math.isclose(
            row.remaining_transverse_allowance,
            row.mixed_fourth_response_target
            - row.nondecaying_fourth_subtotal,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        return "budget"
    if not (
        not row.uniform_reduced_multiplier_enclosed
        and not row.transverse_semigroup_certified
        and not row.fixed_mass_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


def _print_row(row: Chapter6WLCFixedMassReductionRow) -> None:
    print(
        "reduced_multiplier_derivative_frobenius_upper="
        + ",".join(
            f"{value:.12g}"
            for value in row.reduced_multiplier_derivative_frobenius_upper
        )
    )
    print(f"principal_fourth_upper={row.principal_fourth_upper:.12g}")
    print(
        "projector_shape_fourth_upper="
        f"{row.projector_shape_fourth_upper:.12g}"
    )
    print(
        "nondecaying_fourth_subtotal="
        f"{row.nondecaying_fourth_subtotal:.12g}"
    )
    print(
        "mixed_fourth_response_target="
        f"{row.mixed_fourth_response_target:.12g}"
    )
    print(
        "remaining_transverse_allowance="
        f"{row.remaining_transverse_allowance:.12g}"
    )
    print(
        "uniform_reduced_multiplier_enclosed="
        f"{int(row.uniform_reduced_multiplier_enclosed)}"
    )
    print(
        "transverse_semigroup_certified="
        f"{int(row.transverse_semigroup_certified)}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.fixed_mass_tensor_certified)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")


def main(
    argv: Sequence[str] | None = None,
    *,
    full_evaluator: Callable[[], Chapter6WLCFixedMassReductionRow]
    = _evaluate_full_row,
) -> int:
    arguments = _arguments(argv)
    row = (
        full_evaluator()
        if arguments.mode == "full"
        else _evaluate_smoke_row()
    )
    _print_row(row)
    failure = _failed_gate(row, expected_full=arguments.mode == "full")
    if failure is not None:
        print(f"check=failed: {failure}")
        return 1
    print("check=passed: Chapter 6 fixed-mass reduction source budget closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
