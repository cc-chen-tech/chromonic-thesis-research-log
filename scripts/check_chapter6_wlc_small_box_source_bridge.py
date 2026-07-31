#!/usr/bin/env python3
"""Check the bounded Chapter 6 small-box source bridge."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import (
        check_chapter6_wlc_fixed_mass_one_high_transport
        as exterior_checker,
    )
    from scripts import (
        check_chapter6_wlc_l60_l200_low_tensor_transport
        as transport_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
    from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_fixed_mass_one_high_transport as exterior_checker
    import check_chapter6_wlc_l60_l200_low_tensor_transport as transport_checker
    import check_chapter6_wlc_source_contraction as source_checker
    import check_chapter6_wlc_source_sobolev as sobolev_checker

from chromonic.chapter6_wlc_small_box_source_bridge import (
    Chapter6WLCSmallBoxSourceBridge,
    evaluate_chapter6_wlc_small_box_source_bridge,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_SMALL_BOX_MAXIMUM_DEGREE = 200
CHAPTER6_SMALL_BOX_LOW_DIMENSION = 4
CHAPTER6_SMALL_BOX_RADIUS_DIVISOR = 16.0


@dataclass(frozen=True)
class Chapter6WLCSmallBoxSourceBridgeRow:
    maximum_degree: int
    working_energy_radius: float
    low_coordinate_radius: float
    low_dimension: int
    small_box_spectral_gap_lower: float
    small_box_low_response_upper: float
    high_response_upper: float
    high_residual_upper: float
    exterior_cross_upper: float
    center_jacobian_steps: tuple[float, ...]
    center_p10_p200_cross_diagnostics: tuple[float, ...]
    bridge: Chapter6WLCSmallBoxSourceBridge
    small_box_response_certified: bool
    exterior_cross_certified: bool
    authoritative_source_evaluated: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _build_row(
    *,
    maximum_degree: int,
    working_energy_radius: float,
    low_coordinate_radius: float,
    small_box_spectral_gap_lower: float,
    small_box_low_response_upper: float,
    high_response_upper: float,
    high_residual_upper: float,
    exterior_cross_upper: float,
    center_jacobian_steps: Sequence[float],
    center_p10_p200_cross_diagnostics: Sequence[float],
    small_box_response_certified: bool,
    exterior_cross_certified: bool,
    authoritative_source_evaluated: bool,
) -> Chapter6WLCSmallBoxSourceBridgeRow:
    steps = tuple(float(value) for value in center_jacobian_steps)
    diagnostics = tuple(
        float(value) for value in center_p10_p200_cross_diagnostics
    )
    center_diagnostic = max(diagnostics) if diagnostics else math.inf
    bridge = evaluate_chapter6_wlc_small_box_source_bridge(
        low_response_bound=small_box_low_response_upper,
        high_response_bound=high_response_upper,
        high_residual_bound=high_residual_upper,
        low_coordinate_radius=low_coordinate_radius,
        low_dimension=CHAPTER6_SMALL_BOX_LOW_DIMENSION,
        exterior_cross_upper=exterior_cross_upper,
        center_p10_p200_cross_diagnostic=center_diagnostic,
        small_box_response_certified=small_box_response_certified,
        exterior_cross_certified=exterior_cross_certified,
        authoritative_source_evaluated=authoritative_source_evaluated,
    )
    return Chapter6WLCSmallBoxSourceBridgeRow(
        maximum_degree=int(maximum_degree),
        working_energy_radius=float(working_energy_radius),
        low_coordinate_radius=float(low_coordinate_radius),
        low_dimension=CHAPTER6_SMALL_BOX_LOW_DIMENSION,
        small_box_spectral_gap_lower=float(small_box_spectral_gap_lower),
        small_box_low_response_upper=float(small_box_low_response_upper),
        high_response_upper=float(high_response_upper),
        high_residual_upper=float(high_residual_upper),
        exterior_cross_upper=float(exterior_cross_upper),
        center_jacobian_steps=steps,
        center_p10_p200_cross_diagnostics=diagnostics,
        bridge=bridge,
        small_box_response_certified=bool(small_box_response_certified),
        exterior_cross_certified=bool(exterior_cross_certified),
        authoritative_source_evaluated=bool(
            authoritative_source_evaluated
        ),
        status=(
            "chapter6_small_box_source_bridge_certified"
            if bridge.closed
            else "chapter6_small_box_source_bridge_smoke"
        ),
    )


def _slice_neighborhood_field_error(
    total_interaction_embedding: float,
    working_energy_radius: float,
) -> float:
    return float(2.0 * total_interaction_embedding * working_energy_radius)


def _evaluate_full_row() -> Chapter6WLCSmallBoxSourceBridgeRow:
    low_root = source_checker._authoritative_l60_root()
    source, high_field = sobolev_checker._evaluate_authoritative_row(
        CHAPTER6_SMALL_BOX_MAXIMUM_DEGREE,
        None,
    )
    if (
        sobolev_checker._failed_gate(
            source,
            expected_maximum_degree=CHAPTER6_SMALL_BOX_MAXIMUM_DEGREE,
        )
        is not None
    ):
        raise RuntimeError("L200 Sobolev source prerequisite did not close")
    high_root = sobolev_checker._solve_refined_root(
        CHAPTER6_SMALL_BOX_MAXIMUM_DEGREE,
        high_field,
    )
    low_context = box_checker._authoritative_context_from_root(low_root)
    high_data = transport_checker._high_angular_data(high_root)
    radius = (
        transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS
        / CHAPTER6_SMALL_BOX_RADIUS_DIVISOR
    )
    cell = transport_checker._evaluate_l200_box(
        coordinate_bounds=((-radius, radius),) * CHAPTER6_SMALL_BOX_LOW_DIMENSION,
        lambda_domain_radius=(
            transport_checker.CHAPTER6_TRANSPORT_SYMMETRIC_LAMBDA_RADIUS
        ),
        high_root=high_root,
        low_context=low_context,
        high_data=high_data,
    )
    small_box_upper = transport_checker._quadratic_upper(cell)
    field_error = _slice_neighborhood_field_error(
        source.total_interaction_embedding,
        transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS,
    )
    neighborhood = evaluate_chapter6_continuum_occupation_bound(
        high_root,
        field_error_bound=field_error,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    high_response_closed = bool(
        neighborhood.reference_transfer_enclosed
        and 0.0 < neighborhood.contraction_ratio < 1.0
    )

    exterior = exterior_checker._evaluate_full_row()
    exterior_closed = bool(
        exterior_checker._failed_gate(exterior, expected_full=True) is None
    )

    block = evaluate_chapter6_fixed_density_susceptibility_block(
        high_root,
        beta_stacking_energy=(
            center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        ),
    )
    diagnostics = tuple(
        float(np.linalg.norm(response[:4, 4:], ord=2))
        for response in block.whitened_responses
    )
    return _build_row(
        maximum_degree=CHAPTER6_SMALL_BOX_MAXIMUM_DEGREE,
        working_energy_radius=(
            transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS
        ),
        low_coordinate_radius=radius,
        small_box_spectral_gap_lower=cell.spectral_gap_lower,
        small_box_low_response_upper=small_box_upper,
        high_response_upper=neighborhood.contraction_ratio,
        high_residual_upper=source.energy_residual_bound,
        exterior_cross_upper=exterior.fixed_mass_cross_upper,
        center_jacobian_steps=block.jacobian_steps,
        center_p10_p200_cross_diagnostics=diagnostics,
        small_box_response_certified=(
            cell.closed and high_response_closed
        ),
        exterior_cross_certified=exterior_closed,
        authoritative_source_evaluated=True,
    )


def _evaluate_smoke_row() -> Chapter6WLCSmallBoxSourceBridgeRow:
    return _build_row(
        maximum_degree=CHAPTER6_SMALL_BOX_MAXIMUM_DEGREE,
        working_energy_radius=0.0045,
        low_coordinate_radius=0.0045 / CHAPTER6_SMALL_BOX_RADIUS_DIVISOR,
        small_box_spectral_gap_lower=0.18361917384494925,
        small_box_low_response_upper=0.7126633794403429,
        high_response_upper=0.00437167343111419,
        high_residual_upper=0.0039611299337343588,
        exterior_cross_upper=0.00708784626637902,
        center_jacobian_steps=(3e-6, 1e-6, 3e-7),
        center_p10_p200_cross_diagnostics=(
            0.01789877295305308,
            0.01789877289836934,
            0.017898773195105994,
        ),
        small_box_response_certified=False,
        exterior_cross_certified=False,
        authoritative_source_evaluated=False,
    )


def _failed_gate(
    row: Chapter6WLCSmallBoxSourceBridgeRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCSmallBoxSourceBridgeRow):
        return "row_type"
    finite = (
        row.working_energy_radius,
        row.low_coordinate_radius,
        row.small_box_spectral_gap_lower,
        row.small_box_low_response_upper,
        row.high_response_upper,
        row.high_residual_upper,
        row.exterior_cross_upper,
        *row.center_jacobian_steps,
        *row.center_p10_p200_cross_diagnostics,
    )
    if not (
        row.maximum_degree == CHAPTER6_SMALL_BOX_MAXIMUM_DEGREE
        and row.low_dimension == CHAPTER6_SMALL_BOX_LOW_DIMENSION
        and len(row.center_jacobian_steps) >= 3
        and len(row.center_jacobian_steps)
        == len(row.center_p10_p200_cross_diagnostics)
        and all(math.isfinite(value) and value > 0.0 for value in finite)
        and row.low_coordinate_radius
        == row.working_energy_radius / CHAPTER6_SMALL_BOX_RADIUS_DIVISOR
        and 0.0 < row.small_box_low_response_upper < 1.0
        and 0.0 < row.high_response_upper < 1.0
        and row.bridge.low_dimension == row.low_dimension
        and row.bridge.low_coordinate_radius == row.low_coordinate_radius
    ):
        return "source"
    if expected_full:
        if not (
            row.authoritative_source_evaluated
            and row.small_box_response_certified
            and row.bridge.small_box_response_certified
            and row.bridge.authoritative_source_evaluated
            and row.small_box_spectral_gap_lower > 0.0
        ):
            return "small_box"
        if not (
            row.exterior_cross_certified
            and row.bridge.exterior_cross_certified
            and row.bridge.exterior_cross_upper == row.exterior_cross_upper
        ):
            return "exterior"
        if not (
            row.bridge.finite_band_target_derived
            and row.bridge.finite_band_cross_target > 0.0
        ):
            return "target"
        if not (
            row.bridge.center_p10_p200_cross_diagnostic
            == max(row.center_p10_p200_cross_diagnostics)
            and row.bridge.center_p10_p200_diagnostic_below_target
            and row.bridge.center_p10_p200_diagnostic_margin > 0.0
        ):
            return "diagnostic"
    elif not (
        not row.authoritative_source_evaluated
        and not row.small_box_response_certified
        and not row.exterior_cross_certified
        and not row.bridge.small_box_response_certified
        and not row.bridge.exterior_cross_certified
        and not row.bridge.authoritative_source_evaluated
        and not row.bridge.finite_band_target_derived
        and not row.bridge.closed
    ):
        return "smoke_boundary"
    if not (
        not row.bridge.finite_band_cross_certified
        and not row.bridge.localized_transport_certified
        and not row.bridge.nonzero_p10_base
        and not row.bridge.nonzero_p12_plus_base
        and not row.bridge.continuum_source
        and not row.bridge.continuum_coercivity
        and not row.bridge.full_sphere
    ):
        return "claim_boundary"
    if expected_full and not row.bridge.closed:
        return "bridge"
    expected_status = (
        "chapter6_small_box_source_bridge_certified"
        if expected_full
        else "chapter6_small_box_source_bridge_smoke"
    )
    if row.status != expected_status:
        return "status"
    return None


def _print_row(row: Chapter6WLCSmallBoxSourceBridgeRow) -> None:
    print(
        "authoritative_source_evaluated="
        f"{int(row.authoritative_source_evaluated)}"
    )
    print(
        "small_box_spectral_gap_lower="
        f"{row.small_box_spectral_gap_lower:.15g}"
    )
    print(
        "small_box_low_response_upper="
        f"{row.small_box_low_response_upper:.15g}"
    )
    print(
        "small_box_response_certified="
        f"{int(row.small_box_response_certified)}"
    )
    print(f"total_cross_ceiling={row.bridge.total_cross_ceiling:.15g}")
    print(f"exterior_cross_upper={row.exterior_cross_upper:.15g}")
    print(
        "finite_band_cross_target="
        f"{row.bridge.finite_band_cross_target:.15g}"
    )
    print(
        "center_p10_p200_cross_diagnostic="
        f"{row.bridge.center_p10_p200_cross_diagnostic:.15g}"
    )
    print(
        "center_p10_p200_diagnostic_margin="
        f"{row.bridge.center_p10_p200_diagnostic_margin:.15g}"
    )
    print(
        "finite_band_cross_certified="
        f"{int(row.bridge.finite_band_cross_certified)}"
    )
    print(
        "localized_transport_certified="
        f"{int(row.bridge.localized_transport_certified)}"
    )
    print(f"nonzero_p10_base={int(row.bridge.nonzero_p10_base)}")
    print(f"nonzero_p12_plus_base={int(row.bridge.nonzero_p12_plus_base)}")
    print(f"continuum_source={int(row.bridge.continuum_source)}")
    print(f"continuum_coercivity={int(row.bridge.continuum_coercivity)}")
    print(f"full_sphere={int(row.bridge.full_sphere)}")


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCSmallBoxSourceBridgeRow]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    print(f"mode={arguments.mode}")
    _print_row(row)
    failure = _failed_gate(row, expected_full=full)
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    if full:
        print(
            "check=passed: small L200 source box and revised finite-band "
            "target certified; P10-P240 transport remains open"
        )
    else:
        print("check=passed: smoke structure only; no certificate evaluated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
