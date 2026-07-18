#!/usr/bin/env python3
"""Check the Arb fixed-mass multiplier jet along the Chapter 6 P2 path."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
    evaluate_chapter6_arb_p2_center_fourth_response,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_ARB_P2_LENGTH_CUTOFF = 200
CHAPTER6_ARB_P2_PRECISION_BITS = 128
CHAPTER6_ARB_P2_BETA_STACKING_ENERGY = 0.3
CHAPTER6_ARB_P2_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_ARB_P2_MAIER_SAUPE_STRENGTH = 0.4
CHAPTER6_ARB_P2_BARTA_GRID_POINTS = 5001
CHAPTER6_ARB_P2_WORKING_ENERGY_RADIUS = 0.012319963762320953
CHAPTER6_ARB_P2_OUTWARD_ALLOWANCE = 28.3361150295


@dataclass(frozen=True)
class Chapter6WLCArbFixedMassP2Row:
    length_cutoff: int
    precision_bits: int
    root_max_abs_residual: float
    certified_spectral_gap: float
    used_spectral_gap: float
    lambda0_domain_lower: float
    lambda0_domain_upper: float
    lambda0_newton_lower: float
    lambda0_newton_upper: float
    multiplier_midpoints: tuple[float, ...]
    multiplier_radii: tuple[float, ...]
    susceptibility_lower: float
    susceptibility_upper: float
    base_residual_lower: float
    base_residual_upper: float
    substituted_residual_lowers: tuple[float, ...]
    substituted_residual_uppers: tuple[float, ...]
    mass_tail_uppers: tuple[float, ...]
    normalized_fourth_lower: float
    normalized_fourth_upper: float
    diagonal_fourth_derivative_upper_bound: float
    polarization_constant: float
    multilinear_fourth_derivative_upper_bound: float
    working_energy_radius: float
    p2_tensor_variation_charge: float
    remaining_outward_allowance: float
    maximum_multiplier_radius: float
    maximum_mass_residual_radius: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    occupation_transfer_enclosed: bool
    lambda0_interval_newton_enclosed: bool
    base_mass_enclosed: bool
    susceptibility_positive: bool
    mass_residuals_enclosed: tuple[bool, ...]
    p2_fixed_mass_multiplier_jet_enclosed: bool
    p2_center_fourth_response_enclosed: bool
    p2_outward_budget_positive: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _midpoint_radius(ball) -> tuple[float, float]:
    return float(ball.mid()), float(ball.rad())


def _bounds(ball) -> tuple[float, float]:
    return float(ball.lower()), float(ball.upper())


def _evaluate_full_row() -> Chapter6WLCArbFixedMassP2Row:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=CHAPTER6_ARB_P2_ANGULAR_EXCLUDED_SCALE,
        barta_grid_points=CHAPTER6_ARB_P2_BARTA_GRID_POINTS,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=CHAPTER6_ARB_P2_BETA_STACKING_ENERGY,
        angular_excluded_scale=CHAPTER6_ARB_P2_ANGULAR_EXCLUDED_SCALE,
        maier_saupe_strength=CHAPTER6_ARB_P2_MAIER_SAUPE_STRENGTH,
    )
    state = root.result.state
    result = evaluate_chapter6_arb_fixed_mass_p2_jet(
        generator=state.propagator.generator,
        p2_gaunt_matrix=state.basis.gaunt_tensors[1],
        interaction_weight=block.interaction_weights[0],
        lambda_effective=root.result.lambda_effective,
        activity_prefactor=math.exp(-CHAPTER6_ARB_P2_BETA_STACKING_ENERGY),
        target_molecular_density=state.target_molecular_density,
        spectral_gap_lower=occupation.spectral_decay_rate,
        length_cutoff=CHAPTER6_ARB_P2_LENGTH_CUTOFF,
        precision_bits=CHAPTER6_ARB_P2_PRECISION_BITS,
    )
    response = evaluate_chapter6_arb_p2_center_fourth_response(
        result,
        working_energy_radius=CHAPTER6_ARB_P2_WORKING_ENERGY_RADIUS,
        outward_tensor_variation_allowance=CHAPTER6_ARB_P2_OUTWARD_ALLOWANCE,
    )
    midpoints, radii = zip(
        *(_midpoint_radius(ball) for ball in result.multiplier_coefficient_balls)
    )
    base_lower, base_upper = _bounds(result.base_mass_residual_ball)
    residual_bounds = tuple(
        _bounds(ball) for ball in result.substituted_mass_residual_balls
    )
    residual_lowers, residual_uppers = zip(*residual_bounds)
    susceptibility_lower, susceptibility_upper = _bounds(
        result.all_length_susceptibility_ball
    )
    fourth_lower, fourth_upper = _bounds(
        response.normalized_fourth_derivative_ball
    )
    domain_lower, domain_upper = _bounds(result.lambda0_domain_ball)
    newton_lower, newton_upper = _bounds(result.lambda0_newton_image_ball)
    return Chapter6WLCArbFixedMassP2Row(
        length_cutoff=result.length_cutoff,
        precision_bits=result.precision_bits,
        root_max_abs_residual=float(root.result.max_abs_residual),
        certified_spectral_gap=float(occupation.spectral_decay_rate),
        used_spectral_gap=result.spectral_gap_lower,
        lambda0_domain_lower=domain_lower,
        lambda0_domain_upper=domain_upper,
        lambda0_newton_lower=newton_lower,
        lambda0_newton_upper=newton_upper,
        multiplier_midpoints=tuple(midpoints),
        multiplier_radii=tuple(radii),
        susceptibility_lower=susceptibility_lower,
        susceptibility_upper=susceptibility_upper,
        base_residual_lower=base_lower,
        base_residual_upper=base_upper,
        substituted_residual_lowers=tuple(residual_lowers),
        substituted_residual_uppers=tuple(residual_uppers),
        mass_tail_uppers=tuple(
            float(ball.upper()) for ball in result.mass_coefficient_tail_bounds
        ),
        normalized_fourth_lower=fourth_lower,
        normalized_fourth_upper=fourth_upper,
        diagonal_fourth_derivative_upper_bound=(
            response.diagonal_fourth_derivative_upper_bound
        ),
        polarization_constant=response.polarization_constant,
        multilinear_fourth_derivative_upper_bound=(
            response.multilinear_fourth_derivative_upper_bound
        ),
        working_energy_radius=response.working_energy_radius,
        p2_tensor_variation_charge=response.p2_tensor_variation_charge,
        remaining_outward_allowance=response.remaining_outward_allowance,
        maximum_multiplier_radius=result.maximum_multiplier_radius,
        maximum_mass_residual_radius=result.maximum_mass_residual_radius,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        occupation_transfer_enclosed=occupation.reference_transfer_enclosed,
        lambda0_interval_newton_enclosed=(
            result.lambda0_interval_newton_enclosed
        ),
        base_mass_enclosed=result.base_mass_enclosed,
        susceptibility_positive=result.susceptibility_positive,
        mass_residuals_enclosed=result.mass_residuals_enclosed,
        p2_fixed_mass_multiplier_jet_enclosed=(
            result.p2_fixed_mass_multiplier_jet_enclosed
        ),
        p2_center_fourth_response_enclosed=(
            response.p2_center_fourth_response_enclosed
        ),
        p2_outward_budget_positive=response.p2_outward_budget_positive,
        finite_length_interval_certified=result.finite_length_interval_certified,
        finite_angular_interval_certified=(
            result.finite_angular_interval_certified
        ),
        finite_low_tensor_certified=result.finite_low_tensor_certified,
        finite_low_block_certified=result.finite_low_block_certified,
        low_projection_certified=result.low_projection_certified,
        source_specific_p2_certified=result.source_specific_p2_certified,
        continuum_source_enclosed=result.continuum_source_enclosed,
        continuum_coercivity=result.continuum_coercivity,
        status="closed" if result.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbFixedMassP2Row:
    return Chapter6WLCArbFixedMassP2Row(
        length_cutoff=CHAPTER6_ARB_P2_LENGTH_CUTOFF,
        precision_bits=CHAPTER6_ARB_P2_PRECISION_BITS,
        root_max_abs_residual=8.24788018354e-14,
        certified_spectral_gap=0.22471483679211543,
        used_spectral_gap=0.22471483679211537,
        lambda0_domain_lower=1.8949782221625711,
        lambda0_domain_upper=1.8949782223625717,
        lambda0_newton_lower=1.8949782222626215,
        lambda0_newton_upper=1.8949782222626232,
        multiplier_midpoints=(
            1.8949782222626224,
            -1.3945950181675328,
            0.07432328002235668,
            0.034400272325534706,
            0.01989201820172983,
        ),
        multiplier_radii=(
            7.92634957789e-16,
            3.74661580993e-14,
            1.98885124949e-13,
            1.653461205843379e-11,
            1.945077612863777e-09,
        ),
        susceptibility_lower=21.1366125436036,
        susceptibility_upper=21.1366125436042,
        base_residual_lower=-2.41415553304e-14,
        base_residual_upper=2.41415573478e-14,
        substituted_residual_lowers=(
            -8.68912172152e-13,
            -8.38921849073e-12,
            -6.99558900775e-10,
            -8.22951828850e-08,
        ),
        substituted_residual_uppers=(
            8.63689238958e-13,
            8.38949691635e-12,
            6.99559033580e-10,
            8.22951833401e-08,
        ),
        mass_tail_uppers=(
            1.826313542645616e-17,
            8.748535551695638e-15,
            2.096695879282535e-12,
            3.3521503613572386e-10,
            4.0221824337273145e-08,
        ),
        normalized_fourth_lower=0.6857599002185732,
        normalized_fourth_upper=0.6857600921771116,
        diagonal_fourth_derivative_upper_bound=0.6857600921771116,
        polarization_constant=10.666666666666666,
        multilinear_fourth_derivative_upper_bound=7.314774316555857,
        working_energy_radius=CHAPTER6_ARB_P2_WORKING_ENERGY_RADIUS,
        p2_tensor_variation_charge=0.09011775450952417,
        remaining_outward_allowance=28.245997274990476,
        maximum_multiplier_radius=1.945077612863777e-09,
        maximum_mass_residual_radius=8.229518311255e-08,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        occupation_transfer_enclosed=True,
        lambda0_interval_newton_enclosed=True,
        base_mass_enclosed=True,
        susceptibility_positive=True,
        mass_residuals_enclosed=(True, True, True, True),
        p2_fixed_mass_multiplier_jet_enclosed=True,
        p2_center_fourth_response_enclosed=True,
        p2_outward_budget_positive=True,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _evaluate_row(full: bool) -> Chapter6WLCArbFixedMassP2Row:
    if not isinstance(full, bool):
        raise TypeError("full must be boolean")
    return _evaluate_full_row() if full else _evaluate_smoke_row()


def _failed_gate(
    row: Chapter6WLCArbFixedMassP2Row,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCArbFixedMassP2Row):
        return "row_type"
    scalar_values = (
        row.root_max_abs_residual,
        row.certified_spectral_gap,
        row.used_spectral_gap,
        row.lambda0_domain_lower,
        row.lambda0_domain_upper,
        row.lambda0_newton_lower,
        row.lambda0_newton_upper,
        row.susceptibility_lower,
        row.susceptibility_upper,
        row.base_residual_lower,
        row.base_residual_upper,
        row.maximum_multiplier_radius,
        row.maximum_mass_residual_radius,
        row.elapsed_seconds,
        *row.multiplier_midpoints,
        *row.multiplier_radii,
        *row.substituted_residual_lowers,
        *row.substituted_residual_uppers,
        *row.mass_tail_uppers,
        row.normalized_fourth_lower,
        row.normalized_fourth_upper,
        row.diagonal_fourth_derivative_upper_bound,
        row.polarization_constant,
        row.multilinear_fourth_derivative_upper_bound,
        row.working_energy_radius,
        row.p2_tensor_variation_charge,
        row.remaining_outward_allowance,
    )
    if not all(math.isfinite(value) for value in scalar_values):
        return "row_finite"
    if not (
        row.length_cutoff == CHAPTER6_ARB_P2_LENGTH_CUTOFF
        and row.precision_bits == CHAPTER6_ARB_P2_PRECISION_BITS
        and len(row.multiplier_midpoints) == 5
        and len(row.multiplier_radii) == 5
        and len(row.substituted_residual_lowers) == 4
        and len(row.substituted_residual_uppers) == 4
        and len(row.mass_tail_uppers) == 5
        and len(row.mass_residuals_enclosed) == 4
    ):
        return "shape"
    if not (
        row.arb_backend_available
        and row.occupation_transfer_enclosed
        and 0.0 <= row.root_max_abs_residual < 1e-8
        and 0.0 < row.used_spectral_gap <= row.certified_spectral_gap
        and row.authoritative_source_evaluated == expected_full
    ):
        return "source"
    if not (
        row.lambda0_interval_newton_enclosed
        and row.lambda0_domain_lower < row.lambda0_newton_lower
        and row.lambda0_newton_lower <= row.lambda0_newton_upper
        and row.lambda0_newton_upper < row.lambda0_domain_upper
    ):
        return "lambda0_interval_newton"
    if not (
        row.susceptibility_positive
        and 0.0 < row.susceptibility_lower <= row.susceptibility_upper
        and row.base_mass_enclosed
        and row.base_residual_lower <= 0.0 <= row.base_residual_upper
        and all(row.mass_residuals_enclosed)
        and all(
            lower <= 0.0 <= upper
            for lower, upper in zip(
                row.substituted_residual_lowers,
                row.substituted_residual_uppers,
            )
        )
    ):
        return "fixed_mass"
    if not (
        all(radius > 0.0 for radius in row.multiplier_radii)
        and math.isclose(
            row.maximum_multiplier_radius,
            max(row.multiplier_radii),
            rel_tol=1e-12,
            abs_tol=0.0,
        )
        and math.isclose(
            row.maximum_mass_residual_radius,
            max(
            0.5 * (upper - lower)
            for lower, upper in zip(
                (row.base_residual_lower, *row.substituted_residual_lowers),
                (row.base_residual_upper, *row.substituted_residual_uppers),
            )
            ),
            rel_tol=1e-12,
            abs_tol=0.0,
        )
        and all(bound >= 0.0 for bound in row.mass_tail_uppers)
    ):
        return "interval_diagnostics"
    if not row.p2_fixed_mass_multiplier_jet_enclosed:
        return "p2_multiplier"
    expected_multilinear = (
        row.polarization_constant
        * row.diagonal_fourth_derivative_upper_bound
    )
    expected_charge = expected_multilinear * row.working_energy_radius
    expected_remaining = CHAPTER6_ARB_P2_OUTWARD_ALLOWANCE - expected_charge
    if not (
        row.p2_center_fourth_response_enclosed
        and row.p2_outward_budget_positive
        and row.normalized_fourth_lower <= row.normalized_fourth_upper
        and row.diagonal_fourth_derivative_upper_bound
        >= max(abs(row.normalized_fourth_lower), abs(row.normalized_fourth_upper))
        and math.isclose(
            row.polarization_constant,
            4.0**4 / math.factorial(4),
            rel_tol=1e-14,
        )
        and math.isclose(
            row.multilinear_fourth_derivative_upper_bound,
            expected_multilinear,
            rel_tol=1e-12,
        )
        and math.isclose(
            row.p2_tensor_variation_charge,
            expected_charge,
            rel_tol=1e-12,
        )
        and math.isclose(
            row.remaining_outward_allowance,
            expected_remaining,
            rel_tol=1e-12,
        )
        and row.remaining_outward_allowance > 0.0
    ):
        return "p2_center_fourth_response"
    if not (
        not row.finite_length_interval_certified
        and not row.finite_angular_interval_certified
        and not row.finite_low_tensor_certified
        and not row.finite_low_block_certified
        and not row.low_projection_certified
        and not row.source_specific_p2_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[bool], Chapter6WLCArbFixedMassP2Row] = _evaluate_row,
) -> int:
    args = _arguments(argv)
    full = args.mode == "full"
    try:
        row = row_evaluator(full)
    except RuntimeError as error:
        print(f"check=failed:backend:{error}")
        return 2
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={args.mode}")
    print(f"proof_point=L60 N{row.length_cutoff}")
    print(f"precision_bits={row.precision_bits}")
    print(f"root_max_abs_residual={row.root_max_abs_residual:.12g}")
    print(f"certified_spectral_gap={row.certified_spectral_gap:.17g}")
    print(f"used_spectral_gap={row.used_spectral_gap:.17g}")
    print(
        "lambda0_domain_interval="
        f"[{row.lambda0_domain_lower:.17g}, {row.lambda0_domain_upper:.17g}]"
    )
    print(
        "lambda0_newton_interval="
        f"[{row.lambda0_newton_lower:.17g}, {row.lambda0_newton_upper:.17g}]"
    )
    print(
        "lambda0_interval_newton_enclosed="
        f"{int(row.lambda0_interval_newton_enclosed)}"
    )
    for order, (midpoint, radius) in enumerate(
        zip(row.multiplier_midpoints, row.multiplier_radii)
    ):
        print(f"lambda_coefficient_{order}_midpoint={midpoint:.17g}")
        print(f"lambda_coefficient_{order}_radius={radius:.12g}")
    print(
        "susceptibility_interval="
        f"[{row.susceptibility_lower:.17g}, {row.susceptibility_upper:.17g}]"
    )
    print(
        "base_mass_residual_interval="
        f"[{row.base_residual_lower:.12g}, {row.base_residual_upper:.12g}]"
    )
    for order, (lower, upper, tail) in enumerate(
        zip(
            row.substituted_residual_lowers,
            row.substituted_residual_uppers,
            row.mass_tail_uppers[1:],
        ),
        start=1,
    ):
        print(f"mass_residual_{order}_interval=[{lower:.12g}, {upper:.12g}]")
        print(f"mass_tail_{order}_upper={tail:.12g}")
    print(
        "normalized_p2_fourth_interval="
        f"[{row.normalized_fourth_lower:.12g}, "
        f"{row.normalized_fourth_upper:.12g}]"
    )
    print(
        "p2_tensor_variation_charge="
        f"{row.p2_tensor_variation_charge:.12g}"
    )
    print(
        "remaining_outward_allowance="
        f"{row.remaining_outward_allowance:.12g}"
    )
    print(f"elapsed_seconds={row.elapsed_seconds:.6g}")
    print(
        "p2_fixed_mass_multiplier_jet_enclosed="
        f"{int(row.p2_fixed_mass_multiplier_jet_enclosed)}"
    )
    print(
        "p2_center_fourth_response_enclosed="
        f"{int(row.p2_center_fourth_response_enclosed)}"
    )
    print(
        "finite_length_interval_certified="
        f"{int(row.finite_length_interval_certified)}"
    )
    print(
        "finite_angular_interval_certified="
        f"{int(row.finite_angular_interval_certified)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"source_specific_p2_certified={int(row.source_specific_p2_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: Chapter 6 Arb fixed-mass P2 multiplier jet is enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
