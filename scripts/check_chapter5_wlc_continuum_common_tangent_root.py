#!/usr/bin/env python3
"""Certify the baseline continuous-angle common-tangent root."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_arb_reduced_thermodynamic_center import (
    evaluate_chapter5_wlc_arb_reduced_thermodynamic_center,
)
from chromonic.chapter5_wlc_continuum_center_thermodynamic_transfer import (
    certify_chapter5_wlc_continuum_center_thermodynamic_transfer,
)
from chromonic.chapter5_wlc_continuum_common_tangent_root import (
    certify_chapter5_wlc_continuum_common_tangent_root,
)

try:
    from scripts import (
        check_chapter5_wlc_center_multiplier_transfer as center_checker,
    )
    from scripts import check_chapter5_wlc_high_cubic_pilot as source_checker
    from scripts import check_chapter5_wlc_mass_target_scaling as scaling_checker
    from scripts import (
        check_chapter5_wlc_signed_thermodynamic_derivative as derivative_checker,
    )
    from scripts import (
        check_chapter5_wlc_source_density_interval as density_checker,
    )
except ModuleNotFoundError:
    import check_chapter5_wlc_center_multiplier_transfer as center_checker
    import check_chapter5_wlc_high_cubic_pilot as source_checker
    import check_chapter5_wlc_mass_target_scaling as scaling_checker
    import check_chapter5_wlc_signed_thermodynamic_derivative as derivative_checker
    import check_chapter5_wlc_source_density_interval as density_checker


@dataclass(frozen=True)
class Chapter5WLCContinuumCommonTangentRootRow:
    isotropic_density_center: float
    nematic_density_center: float
    isotropic_density_radius: float
    nematic_density_radius: float
    multiplier_residual_lower: float
    multiplier_residual_upper: float
    common_tangent_residual_lower: float
    common_tangent_residual_upper: float
    multiplier_correction_upper: float
    reduced_free_energy_correction_upper: float
    krawczyk_isotropic_ratio_upper: float
    krawczyk_nematic_ratio_upper: float
    authoritative_source_evaluated: bool
    finite_angular_center_enclosed: bool
    center_thermodynamic_transfer: bool
    thermodynamic_value_transfer: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_smoke_row() -> Chapter5WLCContinuumCommonTangentRootRow:
    return Chapter5WLCContinuumCommonTangentRootRow(
        isotropic_density_center=1.9715789,
        nematic_density_center=2.3655135,
        isotropic_density_radius=1e-6,
        nematic_density_radius=4e-6,
        multiplier_residual_lower=-6e-7,
        multiplier_residual_upper=6e-7,
        common_tangent_residual_lower=-3e-9,
        common_tangent_residual_upper=3e-9,
        multiplier_correction_upper=6e-7,
        reduced_free_energy_correction_upper=2e-12,
        krawczyk_isotropic_ratio_upper=0.01,
        krawczyk_nematic_ratio_upper=1.01,
        authoritative_source_evaluated=False,
        finite_angular_center_enclosed=True,
        center_thermodynamic_transfer=True,
        thermodynamic_value_transfer=True,
        thermodynamic_derivative_transfer=True,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_continuum_common_tangent_root_open",
    )


def _response_norm_upper(source_tube) -> float:
    radii = source_tube.source_completion.radii_certificate
    low = (
        radii.center_low_response_bound
        + radii.low_response_variation_bound
    )
    high = radii.high_response_on_ball
    cross = radii.cross_block_bound
    trace = low + high
    discriminant = math.sqrt((low - high) ** 2 + 4.0 * cross**2)
    return math.nextafter(0.5 * (trace + discriminant), math.inf)


def _energy_sources(source, p20_source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    field = -np.asarray(source.generator[0, 1:], dtype=float)
    basis = even_legendre_wlc_basis(2 * field.size, 512)
    weights = (
        -2.0
        * float(source.molecular_density)
        * np.asarray(
            basis.onsager_eigenvalues[1 : field.size + 1],
            dtype=float,
        )
    )
    if np.any(weights <= 0.0):
        raise ValueError("finite source interaction weights must be positive")
    finite = field / np.sqrt(weights)
    p20 = np.zeros_like(finite)
    p20[: p20_source.size] = p20_source
    return p20, finite


def _krawczyk_ratio(root, radii: tuple[float, float]) -> tuple[float, float]:
    ratios = []
    for index, radius in enumerate(radii):
        lower = abs(float(root.krawczyk.krawczyk_lower[index]))
        upper = abs(float(root.krawczyk.krawczyk_upper[index]))
        ratios.append(
            math.nextafter(max(lower, upper) / radius, math.inf)
        )
    return ratios[0], ratios[1]


@lru_cache(maxsize=1)
def _evaluate_full_evidence():
    density_row = density_checker._evaluate_full_row()
    source_tube = density_row.source_tube_certificate
    if source_tube is None or not source_tube.closed:
        raise ValueError("expanded density-parameterized source tube is open")
    derivative_row = derivative_checker._evaluate_full_row()
    if not derivative_row.thermodynamic_derivative_transfer:
        raise ValueError("signed thermodynamic derivative transfer is open")
    center_row = center_checker._full_row()
    if not center_row.center_multiplier_precision_sufficient:
        raise ValueError("P20-relative center source transfer is open")
    comparison = (
        source_checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            density_checker.EVIDENCE_DENSITY_RADIUS
        )
    )
    if not comparison.closed:
        raise ValueError("density-source comparison evidence is open")
    source = source_checker._load_source_cache(
        Path(source_checker.DEFAULT_SOURCE_CACHE)
    )
    finite_root = derivative_checker.bridge_checker._finite_root()
    point_box = finite_root.point_enclosure
    root_box = finite_root.root_box_enclosure
    (
        p20_center,
        _,
        _,
        _,
        p20_source,
        _,
    ) = derivative_checker._p20_energy_data(point_box)
    p20_padded, finite_source = _energy_sources(source, p20_source)
    finite_center = evaluate_chapter5_wlc_arb_reduced_thermodynamic_center(
        generator=source.generator,
        field_coefficients=-source.generator[0, 1:],
        lambda_effective=source.lambda_effective,
        nematic_molecular_density=source.molecular_density,
        isotropic_molecular_density=float(p20_center[0]),
        precision_bits=160,
        lambda_domain_radius=1e-9,
    )
    transfer = certify_chapter5_wlc_continuum_center_thermodynamic_transfer(
        finite_center=finite_center,
        molecular_density=float(source.molecular_density),
        p20_source_low=p20_padded[:4],
        p20_source_high=p20_padded[4:],
        finite_source_low=finite_source[:4],
        finite_source_high=finite_source[4:],
        exact_source_to_p20_low_upper=center_row.low_displacement_upper,
        exact_source_to_p20_high_upper=center_row.high_displacement_upper,
        density_offset=abs(
            float(source.molecular_density) - float(p20_center[1])
        ),
        stationary_source_density_derivative_low_upper=(
            density_row.low_stationary_source_derivative_upper
        ),
        stationary_source_density_derivative_high_upper=(
            density_row.high_stationary_source_derivative_upper
        ),
        low_multiplier_gradient_upper=(
            density_row.low_mass_multiplier_gradient_upper
        ),
        high_multiplier_gradient_upper=(
            density_row.high_mass_multiplier_gradient_upper
        ),
        response_operator_norm_upper=_response_norm_upper(source_tube),
    )
    isotropic_radius = float(root_box.radii[0])
    nematic_radius = float(density_checker.TARGET_DENSITY_RADIUS)
    root = certify_chapter5_wlc_continuum_common_tangent_root(
        center_densities=(
            float(p20_center[0]),
            float(source.molecular_density),
        ),
        density_radii=(isotropic_radius, nematic_radius),
        center_residual_lower=(
            transfer.multiplier_residual_interval[0],
            transfer.common_tangent_residual_interval[0],
        ),
        center_residual_upper=(
            transfer.multiplier_residual_interval[1],
            transfer.common_tangent_residual_interval[1],
        ),
        isotropic_multiplier_derivative_interval=(
            derivative_row.isotropic_physical_derivative_lower,
            derivative_row.isotropic_physical_derivative_upper,
        ),
        nematic_multiplier_derivative_interval=(
            derivative_row.nematic_physical_derivative_lower,
            derivative_row.nematic_physical_derivative_upper,
        ),
        tail_gap_lower=min(
            float(root_box.isotropic_tail_gap_lower),
            float(density_row.spectral_gap_lower),
        ),
        thermodynamic_value_transfer=transfer.thermodynamic_value_transfer,
        thermodynamic_derivative_transfer=(
            derivative_row.thermodynamic_derivative_transfer
        ),
    )
    ratios = _krawczyk_ratio(
        root,
        (isotropic_radius, nematic_radius),
    )
    row = Chapter5WLCContinuumCommonTangentRootRow(
        isotropic_density_center=float(p20_center[0]),
        nematic_density_center=float(source.molecular_density),
        isotropic_density_radius=isotropic_radius,
        nematic_density_radius=nematic_radius,
        multiplier_residual_lower=transfer.multiplier_residual_interval[0],
        multiplier_residual_upper=transfer.multiplier_residual_interval[1],
        common_tangent_residual_lower=(
            transfer.common_tangent_residual_interval[0]
        ),
        common_tangent_residual_upper=(
            transfer.common_tangent_residual_interval[1]
        ),
        multiplier_correction_upper=transfer.multiplier_correction_upper,
        reduced_free_energy_correction_upper=(
            transfer.reduced_free_energy_correction_upper
        ),
        krawczyk_isotropic_ratio_upper=ratios[0],
        krawczyk_nematic_ratio_upper=ratios[1],
        authoritative_source_evaluated=True,
        finite_angular_center_enclosed=finite_center.closed,
        center_thermodynamic_transfer=transfer.closed,
        thermodynamic_value_transfer=transfer.thermodynamic_value_transfer,
        thermodynamic_derivative_transfer=(
            derivative_row.thermodynamic_derivative_transfer
        ),
        joint_interval_newton=root.joint_interval_newton,
        continuous_coexistence_root_certified=(
            root.continuous_coexistence_root_certified
        ),
        status=root.status,
    )
    return row, root, source_tube.source_completion


def _evaluate_full_row() -> Chapter5WLCContinuumCommonTangentRootRow:
    return _evaluate_full_evidence()[0]


def _failed_gate(
    row: Chapter5WLCContinuumCommonTangentRootRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.isotropic_density_center,
        row.nematic_density_center,
        row.isotropic_density_radius,
        row.nematic_density_radius,
        row.multiplier_residual_lower,
        row.multiplier_residual_upper,
        row.common_tangent_residual_lower,
        row.common_tangent_residual_upper,
        row.multiplier_correction_upper,
        row.reduced_free_energy_correction_upper,
        row.krawczyk_isotropic_ratio_upper,
        row.krawczyk_nematic_ratio_upper,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        row.isotropic_density_center > 0.0
        and row.nematic_density_center > row.isotropic_density_center
        and row.isotropic_density_radius > 0.0
        and row.nematic_density_radius >= 3e-6
        and row.multiplier_residual_lower <= row.multiplier_residual_upper
        and row.common_tangent_residual_lower
        <= row.common_tangent_residual_upper
        and row.multiplier_correction_upper > 0.0
        and row.reduced_free_energy_correction_upper > 0.0
        and row.finite_angular_center_enclosed
        and row.center_thermodynamic_transfer
        and row.thermodynamic_value_transfer
        and row.thermodynamic_derivative_transfer
    ):
        return "joint_residual_envelope"
    if expected_full:
        if not (
            row.krawczyk_isotropic_ratio_upper < 1.0
            and row.krawczyk_nematic_ratio_upper < 1.0
            and row.joint_interval_newton
            and row.continuous_coexistence_root_certified
            and row.status
            == "chapter5_wlc_continuum_common_tangent_root_certified"
        ):
            return "joint_interval_newton"
    elif not (
        not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status == "chapter5_wlc_continuum_common_tangent_root_open"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[
        [], Chapter5WLCContinuumCommonTangentRootRow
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
        print("check=failed: joint continuous common-tangent root unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "isotropic_density_center",
        "nematic_density_center",
        "isotropic_density_radius",
        "nematic_density_radius",
        "multiplier_residual_lower",
        "multiplier_residual_upper",
        "common_tangent_residual_lower",
        "common_tangent_residual_upper",
        "multiplier_correction_upper",
        "reduced_free_energy_correction_upper",
        "krawczyk_isotropic_ratio_upper",
        "krawczyk_nematic_ratio_upper",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "finite_angular_center_enclosed",
        "center_thermodynamic_transfer",
        "thermodynamic_value_transfer",
        "thermodynamic_derivative_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: joint common-tangent root certificate is open")
        return 1
    if full:
        print(
            "check=passed: the baseline continuous-angle I/N coexistence "
            "root exists and is unique inside the declared local box"
        )
    else:
        print(
            "check=passed: smoke path remains fail closed before "
            "authoritative interval evidence"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
