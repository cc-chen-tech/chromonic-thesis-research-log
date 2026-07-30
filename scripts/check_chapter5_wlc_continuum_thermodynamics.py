#!/usr/bin/env python3
"""Check the joint continuum multiplier/free-energy/pressure value transfer."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

from chromonic.chapter5_wlc_continuum_thermodynamics import (
    Chapter5WLCDensityMultiplierLipschitzEvidence,
    certify_chapter5_wlc_thermodynamic_tail_transfer,
)

try:
    from scripts import (
        check_chapter5_wlc_continuum_multiplier_budget as multiplier_checker,
    )
    from scripts import check_chapter5_wlc_high_cubic_pilot as source_checker
    from scripts import (
        check_chapter5_wlc_source_density_interval as density_checker,
    )
except ModuleNotFoundError:
    import check_chapter5_wlc_continuum_multiplier_budget as multiplier_checker
    import check_chapter5_wlc_high_cubic_pilot as source_checker
    import check_chapter5_wlc_source_density_interval as density_checker


@dataclass(frozen=True)
class Chapter5WLCContinuumThermodynamicTransferRow:
    density_lower: float
    density_upper: float
    low_multiplier_lipschitz: float
    high_multiplier_lipschitz: float
    multiplier_tail_upper: float
    reduced_free_energy_tail_upper: float
    tangent_tail_upper: float
    pressure_tail_upper: float
    authoritative_source_evaluated: bool
    source_density_tube_closed: bool
    multiplier_uniform_over_density: bool
    fixed_mass_free_energy_identity_applied: bool
    thermodynamic_tail_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _row_from_envelope(
    envelope,
    *,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCContinuumThermodynamicTransferRow:
    return Chapter5WLCContinuumThermodynamicTransferRow(
        density_lower=envelope.density_interval[0],
        density_upper=envelope.density_interval[1],
        low_multiplier_lipschitz=envelope.low_multiplier_lipschitz,
        high_multiplier_lipschitz=envelope.high_multiplier_lipschitz,
        multiplier_tail_upper=envelope.multiplier_tail_upper,
        reduced_free_energy_tail_upper=(
            envelope.reduced_free_energy_tail_upper
        ),
        tangent_tail_upper=envelope.tangent_tail_upper,
        pressure_tail_upper=envelope.pressure_tail_upper,
        authoritative_source_evaluated=authoritative_source_evaluated,
        source_density_tube_closed=envelope.source_density_tube_closed,
        multiplier_uniform_over_density=(
            envelope.multiplier_uniform_over_density
        ),
        fixed_mass_free_energy_identity_applied=(
            envelope.fixed_mass_free_energy_identity_applied
        ),
        thermodynamic_tail_transfer=envelope.thermodynamic_tail_transfer,
        joint_interval_newton=envelope.joint_interval_newton,
        continuous_coexistence_root_certified=(
            envelope.continuous_coexistence_root_certified
        ),
        status=envelope.status,
    )


def _evaluate_smoke_row() -> Chapter5WLCContinuumThermodynamicTransferRow:
    return Chapter5WLCContinuumThermodynamicTransferRow(
        density_lower=2.3655125,
        density_upper=2.3655144,
        low_multiplier_lipschitz=1.15,
        high_multiplier_lipschitz=0.71,
        multiplier_tail_upper=0.00258,
        reduced_free_energy_tail_upper=8.6e-6,
        tangent_tail_upper=8.6e-6,
        pressure_tail_upper=0.00612,
        authoritative_source_evaluated=False,
        source_density_tube_closed=True,
        multiplier_uniform_over_density=True,
        fixed_mass_free_energy_identity_applied=True,
        thermodynamic_tail_transfer=True,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_thermodynamic_tail_transfer_enclosed",
    )


def _evaluate_full_row() -> Chapter5WLCContinuumThermodynamicTransferRow:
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
    low_affine, low_remainder, _ = multiplier_checker._low_multiplier_bounds()
    high_lipschitz = multiplier_checker._high_generator_lipschitz(comparison)
    evidence = Chapter5WLCDensityMultiplierLipschitzEvidence(
        density_interval=source_tube.density_interval,
        source_signature=comparison.source_signature,
        low_multiplier_affine_norm=low_affine,
        low_multiplier_remainder_frobenius_upper=low_remainder,
        high_generator_lipschitz=high_lipschitz,
        mass_interval_newton_enclosed=(
            source_tube.density_interval_mass_newton_enclosed
        ),
        low_multiplier_derivative_enclosed=True,
        high_generator_embedding_enclosed=(
            comparison.high_tail_targets.closed
        ),
        status="chapter5_wlc_density_multiplier_lipschitz_enclosed",
    )
    envelope = certify_chapter5_wlc_thermodynamic_tail_transfer(
        source_density_tube=source_tube,
        multiplier_lipschitz_evidence=evidence,
    )
    return _row_from_envelope(
        envelope,
        authoritative_source_evaluated=True,
    )


def _failed_gate(
    row: Chapter5WLCContinuumThermodynamicTransferRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.density_lower,
        row.density_upper,
        row.low_multiplier_lipschitz,
        row.high_multiplier_lipschitz,
        row.multiplier_tail_upper,
        row.reduced_free_energy_tail_upper,
        row.tangent_tail_upper,
        row.pressure_tail_upper,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        0.0 < row.density_lower < row.density_upper
        and row.low_multiplier_lipschitz > 0.0
        and row.high_multiplier_lipschitz > 0.0
        and row.multiplier_tail_upper > 0.0
        and row.reduced_free_energy_tail_upper > 0.0
        and row.tangent_tail_upper == row.reduced_free_energy_tail_upper
        and row.pressure_tail_upper
        >= (
            row.tangent_tail_upper
            + row.density_upper * row.multiplier_tail_upper
        )
    ):
        return "joint_value_envelope"
    if not (
        row.source_density_tube_closed
        and row.multiplier_uniform_over_density
        and row.fixed_mass_free_energy_identity_applied
        and row.thermodynamic_tail_transfer
        and not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status
        == "chapter5_wlc_thermodynamic_tail_transfer_enclosed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[
        [], Chapter5WLCContinuumThermodynamicTransferRow
    ] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _evaluate_full_row() if full else _evaluate_smoke_row()
        )
    except (ArithmeticError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: joint thermodynamic transfer unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "density_lower",
        "density_upper",
        "low_multiplier_lipschitz",
        "high_multiplier_lipschitz",
        "multiplier_tail_upper",
        "reduced_free_energy_tail_upper",
        "tangent_tail_upper",
        "pressure_tail_upper",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "source_density_tube_closed",
        "multiplier_uniform_over_density",
        "fixed_mass_free_energy_identity_applied",
        "thermodynamic_tail_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: joint thermodynamic transfer is inconsistent")
        return 1
    print(
        "check=passed: multiplier, reduced free energy, and pressure "
        "value transfer enclosed; joint root remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
