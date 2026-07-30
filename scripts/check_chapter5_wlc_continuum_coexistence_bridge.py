#!/usr/bin/env python3
"""Audit the P20 finite-binodal to S24 continuum-source interface."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc_arb_coexistence import (
    certify_chapter5_wlc_arb_local_root,
)
from chromonic.chapter5_wlc_continuum_coexistence import (
    Chapter5WLCContinuumSourcePointEvidence,
    attach_chapter5_wlc_source_density_tube,
    evaluate_chapter5_wlc_continuum_coexistence_bridge,
)

try:
    from scripts import check_chapter5_wlc_high_cubic_pilot as source_checker
    from scripts import (
        check_chapter5_wlc_source_density_interval as density_checker,
    )
except ModuleNotFoundError:
    import check_chapter5_wlc_high_cubic_pilot as source_checker
    import check_chapter5_wlc_source_density_interval as density_checker


BASELINE_L10_P20_CENTER = np.array(
    [
        1.9715789006159528,
        2.3655134575319896,
        -0.6637579295445922,
        -0.05288006094323031,
        -0.007450535404823409,
        -0.00115576851520927,
        -0.0001783751591893984,
        -2.6542134235240752e-05,
        -3.7817772448405646e-06,
        -5.177732112989061e-07,
        -6.862313706822265e-08,
        -8.866819505954499e-09,
        1.3167241623616368,
    ],
    dtype=float,
)


@dataclass(frozen=True)
class Chapter5WLCContinuumCoexistenceBridgeRow:
    """Flat checker row for one P20--S24 bridge audit."""

    maximum_degree: int
    persistence_length: float
    source_molecular_density: float
    source_lambda_effective: float
    source_density_offset: float
    source_lambda_offset: float
    endpoint_density_gap_lower: float
    phase_fraction_jacobian_lower: float
    parent_position: float
    parent_density_center: float
    authoritative_source_evaluated: bool
    finite_modal_unique_root: bool
    finite_length_tails_normalizable: bool
    continuum_source_point_enclosed: bool
    source_density_strictly_inside_root_box: bool
    source_lambda_strictly_inside_root_box: bool
    exact_parent_lever_reduction: bool
    interface_compatible: bool
    density_parameterized_source_tube: bool
    thermodynamic_tail_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    continuum_goldstone_quotient: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _row_from_bridge(
    bridge,
    *,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCContinuumCoexistenceBridgeRow:
    return Chapter5WLCContinuumCoexistenceBridgeRow(
        maximum_degree=bridge.finite_root_maximum_degree,
        persistence_length=bridge.persistence_length,
        source_molecular_density=bridge.source_point.molecular_density,
        source_lambda_effective=bridge.source_point.lambda_effective,
        source_density_offset=bridge.source_density_offset_from_root_center,
        source_lambda_offset=bridge.source_lambda_offset_from_root_center,
        endpoint_density_gap_lower=bridge.endpoint_density_gap_lower,
        phase_fraction_jacobian_lower=(
            bridge.phase_fraction_jacobian_lower
        ),
        parent_position=bridge.parent_position,
        parent_density_center=bridge.parent_density_center,
        authoritative_source_evaluated=authoritative_source_evaluated,
        finite_modal_unique_root=bridge.finite_modal_unique_root,
        finite_length_tails_normalizable=(
            bridge.finite_length_tails_normalizable
        ),
        continuum_source_point_enclosed=(
            bridge.continuum_source_point_enclosed
        ),
        source_density_strictly_inside_root_box=(
            bridge.source_density_strictly_inside_root_box
        ),
        source_lambda_strictly_inside_root_box=(
            bridge.source_lambda_strictly_inside_root_box
        ),
        exact_parent_lever_reduction=bridge.exact_parent_lever_reduction,
        interface_compatible=bridge.interface_compatible,
        density_parameterized_source_tube=(
            bridge.density_parameterized_source_tube
        ),
        thermodynamic_tail_transfer=bridge.thermodynamic_tail_transfer,
        joint_interval_newton=bridge.joint_interval_newton,
        continuous_coexistence_root_certified=(
            bridge.continuous_coexistence_root_certified
        ),
        continuum_goldstone_quotient=bridge.continuum_goldstone_quotient,
        continuum_coercivity=bridge.continuum_coercivity,
        status=bridge.status,
    )


def _finite_root():
    return certify_chapter5_wlc_arb_local_root(
        center=BASELINE_L10_P20_CENTER,
        radii=np.full(BASELINE_L10_P20_CENTER.size, 1e-6),
        maximum_degree=20,
        persistence_length=10.0,
        precision_bits=160,
    )


def _evaluate_smoke_row() -> Chapter5WLCContinuumCoexistenceBridgeRow:
    source = Chapter5WLCContinuumSourcePointEvidence(
        beta=1.0,
        stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
        persistence_length=10.0,
        molecular_density=2.365513476625477,
        lambda_effective=1.316724184184267,
        low_energy_radius=0.001195,
        high_energy_radius=0.001695,
        source_signature=(
            "29117930dca121996003f70c1820aaafe7d4459eca138b32889936290c6e1ff5"
        ),
        source_radii_closed=True,
        continuum_source_enclosed=True,
        status="chapter5_wlc_continuum_source_point_enclosed",
    )
    bridge = evaluate_chapter5_wlc_continuum_coexistence_bridge(
        finite_root=_finite_root(),
        source_point=source,
        parent_position=0.5,
    )
    return _row_from_bridge(
        bridge,
        authoritative_source_evaluated=False,
    )


def _evaluate_full_row() -> Chapter5WLCContinuumCoexistenceBridgeRow:
    density_row = density_checker._evaluate_full_row()
    comparison = (
        source_checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            density_checker.EVIDENCE_DENSITY_RADIUS
        )
    )
    if not comparison.closed:
        raise ValueError("S24 source comparison evidence is open")
    if not (
        density_row.authoritative_source_evaluated
        and density_row.density_parameterized_source_tube
        and density_row.source_tube_certificate is not None
        and density_row.source_tube_certificate.closed
    ):
        raise ValueError("S24 density-parameterized source tube is open")
    source_tube = density_row.source_tube_certificate
    completion = source_tube.source_completion
    raw_source = comparison.source
    source = Chapter5WLCContinuumSourcePointEvidence(
        beta=1.0,
        stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
        persistence_length=10.0,
        molecular_density=float(raw_source.molecular_density),
        lambda_effective=float(raw_source.lambda_effective),
        low_energy_radius=float(completion.low_radius),
        high_energy_radius=float(completion.high_radius),
        source_signature=comparison.source_signature,
        source_radii_closed=completion.algebraic_radii_closed,
        continuum_source_enclosed=completion.source_enclosed,
        status="chapter5_wlc_continuum_source_point_enclosed",
    )
    bridge = evaluate_chapter5_wlc_continuum_coexistence_bridge(
        finite_root=_finite_root(),
        source_point=source,
        parent_position=0.5,
    )
    bridge = attach_chapter5_wlc_source_density_tube(
        bridge,
        source_tube,
    )
    return _row_from_bridge(
        bridge,
        authoritative_source_evaluated=True,
    )


def _failed_gate(
    row: Chapter5WLCContinuumCoexistenceBridgeRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.persistence_length,
        row.source_molecular_density,
        row.source_lambda_effective,
        row.source_density_offset,
        row.source_lambda_offset,
        row.endpoint_density_gap_lower,
        row.phase_fraction_jacobian_lower,
        row.parent_position,
        row.parent_density_center,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if not (
        row.maximum_degree == 20
        and row.persistence_length == 10.0
        and row.authoritative_source_evaluated == expected_full
    ):
        return "provenance"
    if not (
        row.finite_modal_unique_root
        and row.finite_length_tails_normalizable
        and row.continuum_source_point_enclosed
        and row.source_density_strictly_inside_root_box
        and row.source_lambda_strictly_inside_root_box
        and row.exact_parent_lever_reduction
        and row.endpoint_density_gap_lower > 0.0
        and row.phase_fraction_jacobian_lower
        == row.endpoint_density_gap_lower
    ):
        return "component_evidence"
    expected_status = (
        "chapter5_wlc_continuum_coexistence_density_tube_ready"
        if expected_full
        else "chapter5_wlc_continuum_coexistence_bridge_ready"
    )
    if not (row.interface_compatible and row.status == expected_status):
        return "interface_compatibility"
    if not (
        row.density_parameterized_source_tube == expected_full
        and not row.thermodynamic_tail_transfer
        and not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and not row.continuum_goldstone_quotient
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[
        [], Chapter5WLCContinuumCoexistenceBridgeRow
    ] | None = None,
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
        print("check=failed: P20-S24 interface unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"maximum_degree={row.maximum_degree:d}")
    print(f"persistence_length={row.persistence_length:.12g}")
    print(f"source_rho_N={row.source_molecular_density:.15g}")
    print(f"source_lambda_N={row.source_lambda_effective:.15g}")
    print(f"source_density_offset={row.source_density_offset:.12g}")
    print(f"source_lambda_offset={row.source_lambda_offset:.12g}")
    print(f"endpoint_density_gap_lower={row.endpoint_density_gap_lower:.12g}")
    print(
        "phase_fraction_jacobian_lower="
        f"{row.phase_fraction_jacobian_lower:.12g}"
    )
    print(f"interface_compatible={str(row.interface_compatible).lower()}")
    print(
        "density_parameterized_source_tube="
        f"{str(row.density_parameterized_source_tube).lower()}"
    )
    print(
        "thermodynamic_tail_transfer="
        f"{str(row.thermodynamic_tail_transfer).lower()}"
    )
    print(f"joint_interval_newton={str(row.joint_interval_newton).lower()}")
    print(
        "continuous_coexistence_root_certified="
        f"{str(row.continuous_coexistence_root_certified).lower()}"
    )
    print(
        "continuum_goldstone_quotient="
        f"{str(row.continuum_goldstone_quotient).lower()}"
    )
    print(f"continuum_coercivity={str(row.continuum_coercivity).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: P20-S24 bridge audit did not close")
        return 1
    if full:
        print(
            "check=passed: P20-S24 density-source bridge closes; "
            "thermodynamic transfer remains open"
        )
    else:
        print(
            "check=passed: P20-S24 interface compatible; "
            "density tube and thermodynamic transfer remain open"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
