#!/usr/bin/env python3
"""Check signed derivatives of the reduced continuum coexistence residual."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from functools import lru_cache
import json
import math

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_low_hessian_reconstruction import (
    reconstruct_chapter5_wlc_symmetric_hessian_intervals,
)
from chromonic.chapter5_wlc_signed_thermodynamic_derivative import (
    Chapter5WLCSignedThermodynamicDerivative,
    certify_chapter5_wlc_signed_thermodynamic_derivative,
)
try:
    from scripts import (
        check_chapter5_wlc_center_multiplier_transfer as center_checker,
    )
    from scripts import (
        check_chapter5_wlc_continuum_coexistence_bridge as bridge_checker,
    )
    from scripts import check_chapter5_wlc_high_cubic_pilot as source_checker
    from scripts import check_chapter5_wlc_mass_target_scaling as scaling_checker
    from scripts import (
        check_chapter5_wlc_source_density_interval as density_checker,
    )
except ModuleNotFoundError:
    import check_chapter5_wlc_center_multiplier_transfer as center_checker
    import check_chapter5_wlc_continuum_coexistence_bridge as bridge_checker
    import check_chapter5_wlc_high_cubic_pilot as source_checker
    import check_chapter5_wlc_mass_target_scaling as scaling_checker
    import check_chapter5_wlc_source_density_interval as density_checker


@dataclass(frozen=True)
class Chapter5WLCSignedThermodynamicDerivativeRow:
    nematic_density_lower: float
    nematic_density_upper: float
    isotropic_density_lower: float
    isotropic_density_upper: float
    source_derivative_defect_low_upper: float
    source_derivative_defect_high_upper: float
    source_derivative_displacement_low_upper: float
    source_derivative_displacement_high_upper: float
    multiplier_source_pairing_upper: float
    multiplier_derivative_pairing_upper: float
    nematic_physical_derivative_lower: float
    nematic_physical_derivative_upper: float
    isotropic_physical_derivative_lower: float
    isotropic_physical_derivative_upper: float
    endpoint_density_gap_lower: float
    reduced_jacobian_determinant_lower: float
    authoritative_source_evaluated: bool
    source_derivative_enclosed: bool
    nematic_derivative_strictly_negative: bool
    isotropic_derivative_strictly_negative: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _row_from_certificate(
    certificate: Chapter5WLCSignedThermodynamicDerivative,
    *,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCSignedThermodynamicDerivativeRow:
    return Chapter5WLCSignedThermodynamicDerivativeRow(
        nematic_density_lower=certificate.nematic_density_interval[0],
        nematic_density_upper=certificate.nematic_density_interval[1],
        isotropic_density_lower=certificate.isotropic_density_interval[0],
        isotropic_density_upper=certificate.isotropic_density_interval[1],
        source_derivative_defect_low_upper=(
            certificate.source_derivative_defect_low_upper
        ),
        source_derivative_defect_high_upper=(
            certificate.source_derivative_defect_high_upper
        ),
        source_derivative_displacement_low_upper=(
            certificate.source_derivative_displacement_low_upper
        ),
        source_derivative_displacement_high_upper=(
            certificate.source_derivative_displacement_high_upper
        ),
        multiplier_source_pairing_upper=(
            certificate.multiplier_source_pairing_upper
        ),
        multiplier_derivative_pairing_upper=(
            certificate.multiplier_derivative_pairing_upper
        ),
        nematic_physical_derivative_lower=(
            certificate.nematic_physical_derivative_lower
        ),
        nematic_physical_derivative_upper=(
            certificate.nematic_physical_derivative_upper
        ),
        isotropic_physical_derivative_lower=(
            certificate.isotropic_physical_derivative_lower
        ),
        isotropic_physical_derivative_upper=(
            certificate.isotropic_physical_derivative_upper
        ),
        endpoint_density_gap_lower=certificate.endpoint_density_gap_lower,
        reduced_jacobian_determinant_lower=(
            certificate.reduced_jacobian_determinant_lower
        ),
        authoritative_source_evaluated=authoritative_source_evaluated,
        source_derivative_enclosed=certificate.source_derivative_enclosed,
        nematic_derivative_strictly_negative=(
            certificate.nematic_derivative_strictly_negative
        ),
        isotropic_derivative_strictly_negative=(
            certificate.isotropic_derivative_strictly_negative
        ),
        thermodynamic_derivative_transfer=(
            certificate.thermodynamic_derivative_transfer
        ),
        joint_interval_newton=certificate.joint_interval_newton,
        continuous_coexistence_root_certified=(
            certificate.continuous_coexistence_root_certified
        ),
        status=certificate.status,
    )


def _evaluate_smoke_row() -> Chapter5WLCSignedThermodynamicDerivativeRow:
    return Chapter5WLCSignedThermodynamicDerivativeRow(
        nematic_density_lower=2.3655125,
        nematic_density_upper=2.3655144,
        isotropic_density_lower=1.9715779,
        isotropic_density_upper=1.9715799,
        source_derivative_defect_low_upper=0.064,
        source_derivative_defect_high_upper=0.19,
        source_derivative_displacement_low_upper=0.16,
        source_derivative_displacement_high_upper=0.25,
        multiplier_source_pairing_upper=0.16,
        multiplier_derivative_pairing_upper=1.2,
        nematic_physical_derivative_lower=-0.8,
        nematic_physical_derivative_upper=-0.12,
        isotropic_physical_derivative_lower=-1.75,
        isotropic_physical_derivative_upper=-1.73,
        endpoint_density_gap_lower=0.3939,
        reduced_jacobian_determinant_lower=0.08,
        authoritative_source_evaluated=False,
        source_derivative_enclosed=True,
        nematic_derivative_strictly_negative=True,
        isotropic_derivative_strictly_negative=True,
        thermodynamic_derivative_transfer=True,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_signed_thermodynamic_derivative_enclosed",
    )


def _p20_energy_data(point_box):
    center = np.asarray(scaling_checker.P20_CENTER, dtype=float)
    jacobian = 0.5 * (
        point_box.jacobian_lower + point_box.jacobian_upper
    )
    onsager = 0.5 * (point_box.onsager_lower + point_box.onsager_upper)
    mode_count = 10
    rho_n = float(center[1])
    weights = -2.0 * rho_n * onsager[1:]
    if np.any(weights <= 0.0):
        raise ValueError("P20 interaction-energy weights must be positive")
    scale = np.sqrt(weights)
    field_jacobian = jacobian[:mode_count, 2 : 2 + mode_count]
    field_lambda = jacobian[:mode_count, -1]
    mass_field = jacobian[mode_count, 2 : 2 + mode_count]
    mass_lambda = float(jacobian[mode_count, -1])
    if mass_lambda == 0.0:
        raise ValueError("P20 mass susceptibility is singular")
    reduced = field_jacobian - np.outer(
        field_lambda,
        mass_field,
    ) / mass_lambda
    field_response = np.eye(mode_count) - reduced
    response = (
        field_response * scale[np.newaxis, :]
    ) / scale[:, np.newaxis]
    multiplier_gradient = (-mass_field / mass_lambda) * scale
    internal_derivative = np.linalg.solve(
        jacobian[: mode_count + 1, 2:],
        -jacobian[: mode_count + 1, 1],
    )
    source = center[2 : 2 + mode_count] / scale
    source_derivative = (
        internal_derivative[:mode_count] / scale
        - source / (2.0 * rho_n)
    )
    return (
        center,
        onsager,
        response,
        multiplier_gradient,
        source,
        source_derivative,
    )


def _density_low_response_intervals(source) -> tuple[tuple[tuple[
    Fraction,
    Fraction,
], ...], ...]:
    checkpoint = source_checker.DEFAULT_LOW_HESSIAN_CHECKPOINT
    source_checker.load_chapter5_continuum_checkpoint_bundle()
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    design = (
        source_checker.low_hessian_runner
        .chapter5_wlc_symmetric_hessian_direction_design()
    )
    signature = source_checker.low_hessian_runner._low_hessian_source_signature(
        source
    )
    state = source_checker.load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=checkpoint,
        source_signature=signature,
        directions=design.directions,
        runtime_versions=payload.get("runtime_versions"),
        require_complete=True,
    )
    intervals = []
    for result in state.results:
        if result is None or not result.jet_closed:
            raise ValueError("density-low Hessian evidence is incomplete")
        lower = float(result.lower)
        upper = float(result.upper)
        if not (
            math.isfinite(lower)
            and math.isfinite(upper)
            and lower <= upper
        ):
            raise ValueError("density-low Hessian evidence is invalid")
        intervals.append(
            (Fraction.from_float(lower), Fraction.from_float(upper))
        )
    reconstruction = reconstruct_chapter5_wlc_symmetric_hessian_intervals(
        intervals
    )
    if not reconstruction.closed:
        raise ValueError("density-low Hessian reconstruction is open")
    return reconstruction.matrix_intervals


def _low_response_deviation_upper(
    p20_low_response: np.ndarray,
    intervals,
) -> float:
    midpoint = np.asarray(
        [
            [
                0.5 * (float(lower) + float(upper))
                for lower, upper in row
            ]
            for row in intervals
        ],
        dtype=float,
    )
    radius = np.asarray(
        [
            [
                max(
                    float(midpoint[i, j] - float(lower)),
                    float(float(upper) - midpoint[i, j]),
                )
                for j, (lower, upper) in enumerate(row)
            ]
            for i, row in enumerate(intervals)
        ],
        dtype=float,
    )
    center_difference = float(
        np.linalg.norm(p20_low_response - midpoint, ord=2)
    )
    interval_radius = float(np.max(np.sum(radius, axis=1)))
    return math.nextafter(center_difference + interval_radius, math.inf)


def _intersect(
    first: tuple[float, float],
    second: tuple[float, float],
) -> tuple[float, float]:
    result = max(first[0], second[0]), min(first[1], second[1])
    if not result[0] < result[1]:
        raise ValueError("certified intervals do not overlap")
    return result


@lru_cache(maxsize=1)
def _evaluate_full_row() -> Chapter5WLCSignedThermodynamicDerivativeRow:
    density_row = density_checker._evaluate_full_row()
    source_tube = density_row.source_tube_certificate
    if source_tube is None or not source_tube.closed:
        raise ValueError("density-parameterized source tube is open")
    comparison = (
        source_checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            density_checker.EVIDENCE_DENSITY_RADIUS
        )
    )
    if not comparison.closed:
        raise ValueError("source rectangle comparison is open")
    finite_root = bridge_checker._finite_root()
    point_box = finite_root.point_enclosure
    root_box = finite_root.root_box_enclosure
    (
        center,
        onsager,
        response,
        multiplier_gradient,
        p20_source,
        p20_source_derivative,
    ) = _p20_energy_data(point_box)

    source = comparison.source
    l400_field = -np.asarray(source.generator[0, 1:], dtype=float)
    l400_basis = even_legendre_wlc_basis(2 * l400_field.size, 512)
    l400_weights = (
        -2.0
        * float(source.molecular_density)
        * np.asarray(
            l400_basis.onsager_eigenvalues[1 : l400_field.size + 1],
            dtype=float,
        )
    )
    if (
        l400_weights.shape != l400_field.shape
        or np.any(l400_weights <= 0.0)
    ):
        raise ValueError("L400 source energy coordinates are invalid")
    l400_source = l400_field / np.sqrt(l400_weights)
    if l400_source.size < p20_source.size:
        raise ValueError("L400 source must contain the P20 modes")
    p20_source_padded = np.zeros_like(l400_source)
    p20_source_padded[: p20_source.size] = p20_source
    source_derivative_padded = np.zeros_like(l400_source)
    source_derivative_padded[: p20_source_derivative.size] = (
        p20_source_derivative
    )
    multiplier_gradient_padded = np.zeros_like(l400_source)
    multiplier_gradient_padded[: multiplier_gradient.size] = (
        multiplier_gradient
    )
    completion = source_tube.source_completion
    source_low_radius = math.nextafter(
        completion.low_radius
        + float(np.linalg.norm(p20_source[:4] - l400_source[:4])),
        math.inf,
    )
    source_high_radius = math.nextafter(
        completion.high_radius
        + float(np.linalg.norm(p20_source_padded[4:] - l400_source[4:])),
        math.inf,
    )
    low_gradient_deviation = math.nextafter(
        density_row.low_mass_multiplier_remainder_upper
        + float(
            np.linalg.norm(
                multiplier_gradient[:4]
                - np.asarray(
                    comparison.context.affine_multiplier_slopes,
                    dtype=float,
                )
            )
        ),
        math.inf,
    )
    low_intervals = _density_low_response_intervals(source)
    low_response_deviation = _low_response_deviation_upper(
        response[:4, :4],
        low_intervals,
    )
    center_row = center_checker._full_row()
    if not center_row.center_multiplier_precision_sufficient:
        raise ValueError("P20-relative center source transfer is open")
    source_evidence = source_checker._evaluate_full_row()
    density_distance = max(
        abs(source_tube.density_interval[0] - float(center[1])),
        abs(source_tube.density_interval[1] - float(center[1])),
    )
    local_low_radius = math.nextafter(
        center_row.low_displacement_upper
        + float(np.linalg.norm(p20_source_padded[:4] - l400_source[:4]))
        + density_distance * density_row.low_stationary_source_derivative_upper,
        math.inf,
    )
    local_high_radius = math.nextafter(
        center_row.high_displacement_upper
        + float(np.linalg.norm(p20_source_padded[4:] - l400_source[4:]))
        + density_distance * density_row.high_stationary_source_derivative_upper,
        math.inf,
    )
    if not (
        local_low_radius < completion.tensor_domain_low_radius
        and local_high_radius < completion.tensor_domain_high_radius
    ):
        raise ValueError("localized derivative source tube leaves tensor domain")
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        low_radius_d = Decimal.from_float(local_low_radius)
        high_radius_d = Decimal.from_float(local_high_radius)
        local_variation = (
            Decimal.from_float(source_evidence.low_cubic_response_upper)
            * low_radius_d
            + Decimal("0.5")
            * Decimal.from_float(source_evidence.low_quartic_response_upper)
            * low_radius_d
            * low_radius_d
            + Decimal.from_float(
                source_evidence.complete_one_high_cubic_sector_upper
            )
            * high_radius_d
            + Decimal.from_float(
                source_evidence.complete_one_high_quartic_sector_upper
            )
            * low_radius_d
            * high_radius_d
            + Decimal("0.5")
            * Decimal.from_float(
                source_evidence.complete_two_high_quartic_sector_upper
            )
            * high_radius_d
            * high_radius_d
        )
        rho_lower_d = Decimal.from_float(source_tube.density_interval[0])
        delta_density_d = Decimal.from_float(
            density_checker.TARGET_DENSITY_RADIUS
        )
        center_response_d = Decimal.from_float(
            completion.radii_certificate.center_low_response_bound
        )
        density_charge = (
            delta_density_d
            * (center_response_d + Decimal(3) * local_variation)
            / (Decimal(2) * rho_lower_d)
        )
    low_response_deviation = math.nextafter(
        low_response_deviation
        + float(local_variation)
        + float(density_charge),
        math.inf,
    )

    nematic_interval = source_tube.density_interval
    isotropic_interval = (
        math.nextafter(root_box.center[0] - root_box.radii[0], -math.inf),
        math.nextafter(root_box.center[0] + root_box.radii[0], math.inf),
    )
    isotropic_derivative_interval = (
        float(root_box.jacobian_lower[11, 0]),
        float(root_box.jacobian_upper[11, 0]),
    )
    radii = completion.radii_certificate
    normalized_susceptibility = (
        comparison.correlated_cell.susceptibility_ball
        / comparison.correlated_cell.target_molecular_density_ball
    )
    susceptibility_interval = (
        math.nextafter(float(normalized_susceptibility.lower()), 0.0),
        math.nextafter(float(normalized_susceptibility.upper()), math.inf),
    )
    certificate = certify_chapter5_wlc_signed_thermodynamic_derivative(
        center_nematic_density=float(center[1]),
        nematic_density_interval=nematic_interval,
        isotropic_density_interval=isotropic_interval,
        center_source_low=p20_source_padded[:4],
        center_source_high=p20_source_padded[4:],
        source_low_radius=source_low_radius,
        source_high_radius=source_high_radius,
        center_multiplier_gradient_low=multiplier_gradient_padded[:4],
        center_multiplier_gradient_high=multiplier_gradient_padded[4:],
        low_multiplier_gradient_deviation_upper=low_gradient_deviation,
        high_multiplier_gradient_absolute_upper=(
            density_row.high_mass_multiplier_gradient_upper
        ),
        center_source_derivative_low=source_derivative_padded[:4],
        center_source_derivative_high=source_derivative_padded[4:],
        center_response_low_low=response[:4, :4],
        center_response_low_high_norm=float(
            np.linalg.norm(response[:4, 4:], ord=2)
        ),
        center_response_high_low_norm=float(
            np.linalg.norm(response[4:, :4], ord=2)
        ),
        center_response_high_high_norm=float(
            np.linalg.norm(response[4:, 4:], ord=2)
        ),
        continuum_low_low_deviation_upper=low_response_deviation,
        continuum_cross_block_upper=radii.cross_block_bound,
        continuum_high_block_upper=radii.high_response_on_ball,
        low_inverse_norm_upper=radii.low_inverse_norm_bound,
        preconditioned_majorant_matrix=radii.majorant_matrix,
        normalized_mass_susceptibility_interval=susceptibility_interval,
        isotropic_physical_derivative_interval=(
            isotropic_derivative_interval
        ),
        constant_field_density_derivative=2.0 * float(onsager[0]),
    )
    return _row_from_certificate(
        certificate,
        authoritative_source_evaluated=True,
    )


def _failed_gate(
    row: Chapter5WLCSignedThermodynamicDerivativeRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.nematic_density_lower,
        row.nematic_density_upper,
        row.isotropic_density_lower,
        row.isotropic_density_upper,
        row.source_derivative_defect_low_upper,
        row.source_derivative_defect_high_upper,
        row.source_derivative_displacement_low_upper,
        row.source_derivative_displacement_high_upper,
        row.multiplier_source_pairing_upper,
        row.multiplier_derivative_pairing_upper,
        row.nematic_physical_derivative_lower,
        row.nematic_physical_derivative_upper,
        row.isotropic_physical_derivative_lower,
        row.isotropic_physical_derivative_upper,
        row.endpoint_density_gap_lower,
        row.reduced_jacobian_determinant_lower,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        0.0 < row.isotropic_density_lower < row.isotropic_density_upper
        < row.nematic_density_lower < row.nematic_density_upper
        and row.source_derivative_defect_low_upper >= 0.0
        and row.source_derivative_defect_high_upper >= 0.0
        and row.source_derivative_displacement_low_upper >= 0.0
        and row.source_derivative_displacement_high_upper >= 0.0
        and row.nematic_physical_derivative_lower
        <= row.nematic_physical_derivative_upper < 0.0
        and row.isotropic_physical_derivative_lower
        <= row.isotropic_physical_derivative_upper < 0.0
        and row.endpoint_density_gap_lower > 0.0
        and row.reduced_jacobian_determinant_lower > 0.0
        and row.source_derivative_enclosed
        and row.nematic_derivative_strictly_negative
        and row.isotropic_derivative_strictly_negative
        and row.thermodynamic_derivative_transfer
    ):
        return "signed_derivative"
    if not (
        not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status
        == "chapter5_wlc_signed_thermodynamic_derivative_enclosed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[
        [], Chapter5WLCSignedThermodynamicDerivativeRow
    ] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _evaluate_full_row() if full else _evaluate_smoke_row()
        )
    except (
        ArithmeticError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        np.linalg.LinAlgError,
    ) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: signed thermodynamic derivative unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "nematic_density_lower",
        "nematic_density_upper",
        "isotropic_density_lower",
        "isotropic_density_upper",
        "source_derivative_defect_low_upper",
        "source_derivative_defect_high_upper",
        "source_derivative_displacement_low_upper",
        "source_derivative_displacement_high_upper",
        "multiplier_source_pairing_upper",
        "multiplier_derivative_pairing_upper",
        "nematic_physical_derivative_lower",
        "nematic_physical_derivative_upper",
        "isotropic_physical_derivative_lower",
        "isotropic_physical_derivative_upper",
        "endpoint_density_gap_lower",
        "reduced_jacobian_determinant_lower",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "source_derivative_enclosed",
        "nematic_derivative_strictly_negative",
        "isotropic_derivative_strictly_negative",
        "thermodynamic_derivative_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: signed thermodynamic derivative is inconsistent")
        return 1
    print(
        "check=passed: both endpoint multiplier derivatives and the reduced "
        "common-tangent determinant keep their signs; joint root remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
