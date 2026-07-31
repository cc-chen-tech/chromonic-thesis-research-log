#!/usr/bin/env python3
"""Audit the conditional P242 principal-channel Schur localization target."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_componentwise_schur import (
    Chapter6WLCComponentwiseSchurTarget,
    evaluate_chapter6_componentwise_schur_target,
)
from chromonic.chapter6_wlc_harmonic_localization import (
    evaluate_chapter6_harmonic_localized_principal_second_derivative,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_wlc_high_resolvent_bound,
)
from chromonic.chapter6_wlc_source_tail import (
    evaluate_chapter6_projected_generator_isolation,
)


CHAPTER6_COMPONENTWISE_WORKING_RADIUS = 0.0045
CHAPTER6_COMPONENTWISE_LOW_RESPONSE = 0.700919034715969
CHAPTER6_COMPONENTWISE_HIGH_RESPONSE = 0.00437167343111419
CHAPTER6_COMPONENTWISE_HIGH_RESIDUAL = 0.0039611299337343588
CHAPTER6_COMPONENTWISE_LOW_DIMENSION = 4
CHAPTER6_COMPONENTWISE_NEGATIVE_CONTROL_CUTOFF = 100
CHAPTER6_COMPONENTWISE_EXTERIOR_CUTOFF = 120


@dataclass(frozen=True)
class Chapter6WLCComponentwiseSchurLocalizationRow:
    scalar_target: Chapter6WLCComponentwiseSchurTarget
    molecular_density: float
    root_max_abs_residual: float
    l100_cutoff: int
    l100_high_minimum_degree: int
    l100_source_tail_linf: float
    l100_conditional_gap: float
    l100_high_row_resolvent: float
    l100_principal_cross_bound: float
    l120_cutoff: int
    l120_high_minimum_degree: int
    l120_source_tail_linf: float
    l120_conditional_gap: float
    l120_high_row_resolvent: float
    l120_principal_cross_bound: float
    maximum_cross_response: float
    l120_cross_margin: float
    authoritative_source_evaluated: bool
    scalar_psd_information_insufficient: bool
    sharp_cross_target_derived: bool
    l100_harmonic_localization_closed: bool
    l120_harmonic_localization_closed: bool
    l100_negative_control_confirmed: bool
    principal_exterior_cross_target_met: bool
    fixed_mass_tensor_certified: bool
    componentwise_correction_localized: bool
    localized_transport_certified: bool
    finite_angular_transport_certified: bool
    uniform_l200_low_block: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _scalar_target() -> Chapter6WLCComponentwiseSchurTarget:
    return evaluate_chapter6_componentwise_schur_target(
        low_response_bound=CHAPTER6_COMPONENTWISE_LOW_RESPONSE,
        high_response_bound=CHAPTER6_COMPONENTWISE_HIGH_RESPONSE,
        high_residual_bound=CHAPTER6_COMPONENTWISE_HIGH_RESIDUAL,
        permitted_low_correction=(
            CHAPTER6_COMPONENTWISE_WORKING_RADIUS / 16.0
        ),
        low_dimension=CHAPTER6_COMPONENTWISE_LOW_DIMENSION,
        asymmetric_coordinate_box=True,
    )


def _evaluate_cutoff(
    *,
    cutoff: int,
    root,
    full_embedding: float,
) -> tuple[float, float, float, float, bool]:
    state = root.result.state
    field = np.zeros(cutoff // 2, dtype=float)
    field[: len(state.field_coefficients)] = state.field_coefficients
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=cutoff,
        field_coefficients=field,
        molecular_density=state.target_molecular_density,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        persistence_length=state.propagator.persistence_length,
        lambda_effective=root.result.lambda_effective,
    )
    high_resolvent = evaluate_chapter6_wlc_high_resolvent_bound(
        isolation,
        operator_ball_radius=(
            full_embedding
            * center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
    )
    high_minimum = 2 * cutoff + 2
    principal = (
        evaluate_chapter6_harmonic_localized_principal_second_derivative(
            high_resolvent,
            low_maximum_degree=cutoff,
            high_minimum_degree=high_minimum,
            high_direction_norm=1.0,
            other_direction_norm=1.0,
        )
    )
    return (
        float(isolation.source_tail.field_linf_tail_bound),
        float(isolation.conditional_exact_gap_lower_bound),
        float(high_resolvent.high_row_resolvent_norm_upper),
        float(principal.second_derivative_bound),
        bool(principal.closed),
    )


def _build_row(
    *,
    molecular_density: float,
    root_max_abs_residual: float,
    l100_data: tuple[float, float, float, float, bool],
    l120_data: tuple[float, float, float, float, bool],
    authoritative_source_evaluated: bool,
) -> Chapter6WLCComponentwiseSchurLocalizationRow:
    target = _scalar_target()
    l100_tail, l100_gap, l100_high_row, l100_cross, l100_closed = l100_data
    l120_tail, l120_gap, l120_high_row, l120_cross, l120_closed = l120_data
    maximum = target.maximum_magnitude_cross_response
    negative_control = bool(l100_closed and l100_cross > maximum)
    exterior = bool(l120_closed and l120_cross < maximum)
    return Chapter6WLCComponentwiseSchurLocalizationRow(
        scalar_target=target,
        molecular_density=float(molecular_density),
        root_max_abs_residual=float(root_max_abs_residual),
        l100_cutoff=CHAPTER6_COMPONENTWISE_NEGATIVE_CONTROL_CUTOFF,
        l100_high_minimum_degree=202,
        l100_source_tail_linf=l100_tail,
        l100_conditional_gap=l100_gap,
        l100_high_row_resolvent=l100_high_row,
        l100_principal_cross_bound=l100_cross,
        l120_cutoff=CHAPTER6_COMPONENTWISE_EXTERIOR_CUTOFF,
        l120_high_minimum_degree=242,
        l120_source_tail_linf=l120_tail,
        l120_conditional_gap=l120_gap,
        l120_high_row_resolvent=l120_high_row,
        l120_principal_cross_bound=l120_cross,
        maximum_cross_response=maximum,
        l120_cross_margin=float(maximum - l120_cross),
        authoritative_source_evaluated=authoritative_source_evaluated,
        scalar_psd_information_insufficient=(
            target.scalar_psd_information_insufficient
        ),
        sharp_cross_target_derived=target.sharp_cross_target_derived,
        l100_harmonic_localization_closed=l100_closed,
        l120_harmonic_localization_closed=l120_closed,
        l100_negative_control_confirmed=negative_control,
        principal_exterior_cross_target_met=exterior,
        fixed_mass_tensor_certified=False,
        componentwise_correction_localized=False,
        localized_transport_certified=False,
        finite_angular_transport_certified=False,
        uniform_l200_low_block=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "conditional_principal_exterior_target_met"
            if negative_control and exterior
            else "principal_exterior_target_open"
        ),
    )


def _evaluate_full_row() -> Chapter6WLCComponentwiseSchurLocalizationRow:
    root = source_checker._authoritative_l60_root()
    state = root.result.state
    density = float(state.target_molecular_density)
    excluded = float(
        center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
    )
    full_embedding = math.sqrt(
        2.0 * excluded * density * state.basis.onsager_eigenvalues[0]
        + center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH * density
    )
    return _build_row(
        molecular_density=density,
        root_max_abs_residual=root.result.max_abs_residual,
        l100_data=_evaluate_cutoff(
            cutoff=CHAPTER6_COMPONENTWISE_NEGATIVE_CONTROL_CUTOFF,
            root=root,
            full_embedding=full_embedding,
        ),
        l120_data=_evaluate_cutoff(
            cutoff=CHAPTER6_COMPONENTWISE_EXTERIOR_CUTOFF,
            root=root,
            full_embedding=full_embedding,
        ),
        authoritative_source_evaluated=True,
    )


def _evaluate_smoke_row() -> Chapter6WLCComponentwiseSchurLocalizationRow:
    return _build_row(
        molecular_density=2.745984325468291,
        root_max_abs_residual=8.24788018354e-14,
        l100_data=(
            0.0378787051985984,
            0.5664574204310078,
            0.009047153422733954,
            0.027141410888835777,
            True,
        ),
        l120_data=(
            0.031643456074017584,
            0.578937045611924,
            0.006179994227159514,
            0.01853996617279368,
            True,
        ),
        authoritative_source_evaluated=False,
    )


def _failed_gate(
    row: Chapter6WLCComponentwiseSchurLocalizationRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCComponentwiseSchurLocalizationRow):
        return "row_type"
    if not (
        row.authoritative_source_evaluated == expected_full
        and math.isfinite(row.molecular_density)
        and row.molecular_density > 0.0
        and math.isfinite(row.root_max_abs_residual)
        and 0.0 <= row.root_max_abs_residual < 1e-8
    ):
        return "provenance"
    if not (
        row.scalar_target.closed
        and row.scalar_psd_information_insufficient
        == row.scalar_target.scalar_psd_information_insufficient
        and row.sharp_cross_target_derived
        == row.scalar_target.sharp_cross_target_derived
        and row.maximum_cross_response
        == row.scalar_target.maximum_magnitude_cross_response
    ):
        return "scalar_target"
    positive = (
        row.l100_source_tail_linf,
        row.l100_conditional_gap,
        row.l100_high_row_resolvent,
        row.l100_principal_cross_bound,
        row.l120_source_tail_linf,
        row.l120_conditional_gap,
        row.l120_high_row_resolvent,
        row.l120_principal_cross_bound,
        row.maximum_cross_response,
    )
    if not (
        row.l100_cutoff == 100
        and row.l100_high_minimum_degree == 202
        and row.l120_cutoff == 120
        and row.l120_high_minimum_degree == 242
        and all(math.isfinite(value) and value > 0.0 for value in positive)
        and math.isfinite(row.l120_cross_margin)
        and row.l100_harmonic_localization_closed
        and row.l120_harmonic_localization_closed
    ):
        return "harmonic_data"
    if not (
        row.l100_principal_cross_bound > row.maximum_cross_response
        and row.l100_negative_control_confirmed
    ):
        return "negative_control"
    if not (
        row.l120_principal_cross_bound < row.maximum_cross_response
        and math.isclose(
            row.l120_cross_margin,
            row.maximum_cross_response - row.l120_principal_cross_bound,
            rel_tol=2e-15,
            abs_tol=2e-15,
        )
        and row.principal_exterior_cross_target_met
    ):
        return "principal_target"
    if not (
        not row.fixed_mass_tensor_certified
        and not row.componentwise_correction_localized
        and not row.localized_transport_certified
        and not row.finite_angular_transport_certified
        and not row.uniform_l200_low_block
        and not row.nonzero_p10_base
        and not row.nonzero_p12_plus_base
        and not row.continuum_source
        and not row.continuum_coercivity
        and not row.full_sphere
        and row.status == "conditional_principal_exterior_target_met"
    ):
        return "claim_boundary"
    return None


def _print_row(row: Chapter6WLCComponentwiseSchurLocalizationRow) -> None:
    print(
        "authoritative_source_evaluated="
        f"{int(row.authoritative_source_evaluated)}"
    )
    print(
        "scalar_psd_information_insufficient="
        f"{int(row.scalar_psd_information_insufficient)}"
    )
    print(
        "generic_psd_cross_response="
        f"{row.scalar_target.generic_psd_cross_response:.15g}"
    )
    print(f"maximum_cross_response={row.maximum_cross_response:.15g}")
    print(
        "l100_principal_cross_bound="
        f"{row.l100_principal_cross_bound:.15g}"
    )
    print(
        "l100_negative_control_confirmed="
        f"{int(row.l100_negative_control_confirmed)}"
    )
    print(
        "l120_principal_cross_bound="
        f"{row.l120_principal_cross_bound:.15g}"
    )
    print(f"l120_cross_margin={row.l120_cross_margin:.15g}")
    print(
        "principal_exterior_cross_target_met="
        f"{int(row.principal_exterior_cross_target_met)}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.fixed_mass_tensor_certified)}"
    )
    print(
        "componentwise_correction_localized="
        f"{int(row.componentwise_correction_localized)}"
    )
    print(
        "localized_transport_certified="
        f"{int(row.localized_transport_certified)}"
    )
    print(
        "finite_angular_transport_certified="
        f"{int(row.finite_angular_transport_certified)}"
    )
    print(f"uniform_l200_low_block={int(row.uniform_l200_low_block)}")
    print(f"nonzero_p10_base={int(row.nonzero_p10_base)}")
    print(f"nonzero_p12_plus_base={int(row.nonzero_p12_plus_base)}")
    print(f"continuum_source={int(row.continuum_source)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"full_sphere={int(row.full_sphere)}")


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCComponentwiseSchurLocalizationRow]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    _print_row(row)
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print(
        "check=passed: conditional P242 principal-channel target met; "
        "fixed-mass componentwise transport remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
