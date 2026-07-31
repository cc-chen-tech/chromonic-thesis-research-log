#!/usr/bin/env python3
"""Enclose one finite-band response cell on one exact L200 source operator."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from typing import Any

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import (
        check_chapter6_wlc_finite_band_source_response as source_checker,
    )
    from scripts import (
        check_chapter6_wlc_l60_l200_low_tensor_transport
        as transport_checker,
    )
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_finite_band_source_response as source_checker
    import check_chapter6_wlc_l60_l200_low_tensor_transport as transport_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_source_sobolev as sobolev_checker

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _outward_float_upper,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_first_response,
)
from chromonic.chapter6_wlc_finite_band_cross_taylor import (
    CHAPTER6_FINITE_BAND_TAYLOR_GROUPS,
)
from chromonic.chapter6_wlc_finite_band_direction_hull import (
    evaluate_chapter6_arb_finite_band_energy_direction_hull,
)
from chromonic.chapter6_wlc_l200_same_source_contract import (
    chapter6_l200_operator_fingerprint,
    chapter6_l200_small_box_orthants,
)
from chromonic.chapter6_wlc_source_contract import (
    chapter6_wlc_state_fingerprint,
)


@dataclass(frozen=True)
class Chapter6L200SameSourcePilotRow:
    source_state_fingerprint: str
    operator_fingerprint: str
    orthant_id: str
    coordinate_bounds: tuple[tuple[float, float], ...]
    support_degrees: tuple[int, ...]
    spectral_gap_lower: float
    low_cross_component_uppers: tuple[float, ...]
    group_cross_upper: float
    root_residual_upper: float
    source_state_recorded: bool
    operator_recorded: bool
    same_source_low_context: bool
    same_operator_response: bool
    base_cell_enclosed: bool
    every_low_cross_response_enclosed: bool
    single_cell_pilot_enclosed: bool
    finite_l200_response_certified: bool
    nonzero_high_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    authoritative_source_evaluated: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--orthant-id", default="0000")
    parser.add_argument("--group-index", type=int, default=0)
    return parser.parse_args(argv)


def _valid_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _outward_l2(values: tuple[float, ...]) -> float:
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        square = sum(
            (Decimal.from_float(value) ** 2 for value in values),
            Decimal(0),
        )
        norm = square.sqrt()
    result = float(norm)
    if Decimal.from_float(result) < norm:
        result = math.nextafter(result, math.inf)
    return result


def _same_source_low_context(high_root: Any, low_context: Any) -> bool:
    state = high_root.result.state
    return bool(
        np.array_equal(low_context.generator, state.propagator.generator)
        and float(low_context.target_molecular_density)
        == float(state.target_molecular_density)
        and float(low_context.source_lambda)
        == float(high_root.result.lambda_effective)
    )


def _group_direction(
    *,
    basis: Any,
    degrees: tuple[int, ...],
    density: float,
) -> tuple[Any, bool]:
    gaunts = mode_checker._restricted_high_gaunt_matrices(basis, degrees)
    excluded = float.fromhex(
        source_checker.CHAPTER6_FINITE_BAND_PHYSICAL_CONTRACT[
            "angular_excluded_scale_hex"
        ]
    )
    weights = tuple(
        -2.0
        * excluded
        * density
        * chapter6_onsager_even_eigenvalue_closed_form(degree)
        for degree in degrees
    )
    if len(degrees) == 1:
        _, arb_mat, _ = _load_flint()
        direction = _arb_matrix_from_binary64(gaunts[0], arb_mat) * (
            -chapter6_enclose_binary64(weights[0]).sqrt()
        )
        return direction, True
    hull = evaluate_chapter6_arb_finite_band_energy_direction_hull(
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        degrees=degrees,
        precision_bits=source_checker.CHAPTER6_FINITE_BAND_PRECISION_BITS,
    )
    return hull.energy_direction_ball, hull.closed


def _evaluate_full_row(
    *,
    orthant_id: str = "0000",
    group_index: int = 0,
) -> Chapter6L200SameSourcePilotRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required")
    orthants = {
        cell.orthant_id: cell
        for cell in chapter6_l200_small_box_orthants(
            transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS / 16.0
        )
    }
    if orthant_id not in orthants:
        raise ValueError("orthant_id must be a four-bit L200 orthant key")
    if not 0 <= group_index < len(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS):
        raise ValueError("group_index is outside the nine support groups")

    high_root = sobolev_checker._solve_refined_root(200, None)
    if not high_root.converged:
        raise RuntimeError("the L200 ordered source did not converge")
    state = high_root.result.state
    low_context = box_checker._authoritative_context_from_root(high_root)
    high_data = transport_checker._high_angular_data(high_root)
    orthant = orthants[orthant_id]
    cell = transport_checker._evaluate_l200_box(
        coordinate_bounds=orthant.coordinate_bounds,
        lambda_domain_radius=(
            transport_checker.CHAPTER6_TRANSPORT_SYMMETRIC_LAMBDA_RADIUS
        ),
        high_root=high_root,
        low_context=low_context,
        high_data=high_data,
    )

    source_state_fingerprint = chapter6_wlc_state_fingerprint(
        angular_basis_maximum_degree=int(state.basis.maximum_degree),
        molecular_density_hex=float(state.target_molecular_density).hex(),
        lambda_effective_hex=float(high_root.result.lambda_effective).hex(),
        field_coefficients_hex=tuple(
            float(value).hex() for value in state.field_coefficients
        ),
    )
    physical = source_checker.CHAPTER6_FINITE_BAND_PHYSICAL_CONTRACT
    operator_fingerprint = chapter6_l200_operator_fingerprint(
        source_state_fingerprint=source_state_fingerprint,
        angular_basis_maximum_degree=int(state.basis.maximum_degree),
        quadrature_points=len(state.basis.grid.nodes),
        length_cutoff=source_checker.CHAPTER6_FINITE_BAND_LENGTH_CUTOFF,
        precision_bits=source_checker.CHAPTER6_FINITE_BAND_PRECISION_BITS,
        beta_hex=physical["beta_hex"],
        beta_stacking_energy_hex=physical["beta_stacking_energy_hex"],
        angular_excluded_scale_hex=physical["angular_excluded_scale_hex"],
        maier_saupe_strength_hex=physical["maier_saupe_strength_hex"],
        persistence_length_hex=physical["persistence_length_hex"],
        molecular_density_hex=float(state.target_molecular_density).hex(),
        lambda_effective_hex=float(high_root.result.lambda_effective).hex(),
    )
    degrees = CHAPTER6_FINITE_BAND_TAYLOR_GROUPS[group_index]
    _, _, arb_context = _load_flint()
    previous = arb_context.prec
    try:
        arb_context.prec = source_checker.CHAPTER6_FINITE_BAND_PRECISION_BITS
        direction, direction_closed = _group_direction(
            basis=state.basis,
            degrees=degrees,
            density=float(state.target_molecular_density),
        )
        responses = tuple(
            evaluate_chapter6_arb_correlated_one_high_first_response(
                generator_coefficient_blocks=(
                    cell.correlated_common_generator_block_families[index][
                        :2
                    ]
                ),
                high_direction_ball=direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=cell.spectral_gap_lower,
                precision_bits=(
                    source_checker.CHAPTER6_FINITE_BAND_PRECISION_BITS
                ),
            )
            for index in source_checker.CHAPTER6_FINITE_BAND_LOW_DIRECTION_INDICES
        )
    finally:
        arb_context.prec = previous
    components = tuple(
        _outward_float_upper(
            abs(response.normalized_one_high_first_derivative_ball)
        )
        for response in responses
    )
    low_context_same = _same_source_low_context(high_root, low_context)
    responses_closed = bool(
        len(responses) == 4 and all(response.closed for response in responses)
    )
    same_operator = bool(
        low_context_same
        and direction_closed
        and _valid_sha256(operator_fingerprint)
    )
    enclosed = bool(
        cell.closed
        and responses_closed
        and same_operator
        and all(math.isfinite(value) and value >= 0.0 for value in components)
    )
    return Chapter6L200SameSourcePilotRow(
        source_state_fingerprint=source_state_fingerprint,
        operator_fingerprint=operator_fingerprint,
        orthant_id=orthant.orthant_id,
        coordinate_bounds=orthant.coordinate_bounds,
        support_degrees=degrees,
        spectral_gap_lower=float(cell.spectral_gap_lower),
        low_cross_component_uppers=components,
        group_cross_upper=_outward_l2(components),
        root_residual_upper=float(high_root.result.max_abs_residual),
        source_state_recorded=True,
        operator_recorded=True,
        same_source_low_context=low_context_same,
        same_operator_response=same_operator,
        base_cell_enclosed=bool(cell.closed),
        every_low_cross_response_enclosed=responses_closed,
        single_cell_pilot_enclosed=enclosed,
        finite_l200_response_certified=False,
        nonzero_high_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        authoritative_source_evaluated=True,
        status=(
            "chapter6_l200_same_source_single_cell_pilot_enclosed"
            if enclosed
            else "chapter6_l200_same_source_single_cell_pilot_open"
        ),
    )


def _evaluate_smoke_row() -> Chapter6L200SameSourcePilotRow:
    return Chapter6L200SameSourcePilotRow(
        source_state_fingerprint="1" * 64,
        operator_fingerprint="2" * 64,
        orthant_id="0000",
        coordinate_bounds=((-0.00028125, 0.0),) * 4,
        support_degrees=(10,),
        spectral_gap_lower=0.18,
        low_cross_component_uppers=(0.01, 0.005, 0.002, 0.001),
        group_cross_upper=0.0115,
        root_residual_upper=1e-12,
        source_state_recorded=True,
        operator_recorded=True,
        same_source_low_context=True,
        same_operator_response=True,
        base_cell_enclosed=True,
        every_low_cross_response_enclosed=True,
        single_cell_pilot_enclosed=True,
        finite_l200_response_certified=False,
        nonzero_high_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        authoritative_source_evaluated=False,
        status="chapter6_l200_same_source_single_cell_pilot_enclosed",
    )


def _failed_gate(
    row: Chapter6L200SameSourcePilotRow,
    *,
    expected_authoritative: bool,
) -> str | None:
    if not (
        _valid_sha256(row.source_state_fingerprint)
        and row.source_state_recorded
        and row.same_source_low_context
    ):
        return "source"
    if not (
        _valid_sha256(row.operator_fingerprint)
        and row.operator_recorded
        and row.same_operator_response
    ):
        return "operator"
    if not (
        row.authoritative_source_evaluated == expected_authoritative
        and len(row.orthant_id) == 4
        and set(row.orthant_id) <= {"0", "1"}
        and len(row.coordinate_bounds) == 4
        and row.support_degrees in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
    ):
        return "work_key"
    diagnostics = (
        row.spectral_gap_lower,
        *row.low_cross_component_uppers,
        row.group_cross_upper,
        row.root_residual_upper,
    )
    if not (
        len(row.low_cross_component_uppers) == 4
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.spectral_gap_lower > 0.0
        and row.base_cell_enclosed
        and row.every_low_cross_response_enclosed
        and row.single_cell_pilot_enclosed
        and row.status
        == "chapter6_l200_same_source_single_cell_pilot_enclosed"
    ):
        return "pilot_cell"
    if not (
        not row.finite_l200_response_certified
        and not row.nonzero_high_base
        and not row.continuum_source
        and not row.continuum_coercivity
        and not row.full_sphere
    ):
        return "claim_boundary"
    return None


def _print_row(row: Chapter6L200SameSourcePilotRow) -> None:
    print(f"source_state_fingerprint={row.source_state_fingerprint}")
    print(f"operator_fingerprint={row.operator_fingerprint}")
    print(f"orthant_id={row.orthant_id}")
    print(f"support_degrees={row.support_degrees}")
    print(f"spectral_gap_lower={row.spectral_gap_lower:.15g}")
    print(f"low_cross_component_uppers={row.low_cross_component_uppers}")
    print(f"group_cross_upper={row.group_cross_upper:.15g}")
    print(f"root_residual_upper={row.root_residual_upper:.15g}")
    print(f"same_source_low_context={int(row.same_source_low_context)}")
    print(f"same_operator_response={int(row.same_operator_response)}")
    print(f"base_cell_enclosed={int(row.base_cell_enclosed)}")
    print(
        "single_cell_pilot_enclosed="
        f"{int(row.single_cell_pilot_enclosed)}"
    )
    print(
        "finite_l200_response_certified="
        f"{int(row.finite_l200_response_certified)}"
    )
    print(f"nonzero_high_base={int(row.nonzero_high_base)}")
    print(f"continuum_source={int(row.continuum_source)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"full_sphere={int(row.full_sphere)}")


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter6L200SameSourcePilotRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    authoritative = arguments.mode == "full"
    row = (
        evaluator()
        if evaluator is not None
        else (
            _evaluate_full_row(
                orthant_id=arguments.orthant_id,
                group_index=arguments.group_index,
            )
            if authoritative
            else _evaluate_smoke_row()
        )
    )
    _print_row(row)
    failure = _failed_gate(
        row,
        expected_authoritative=authoritative,
    )
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: one same-source L200 pilot cell enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
