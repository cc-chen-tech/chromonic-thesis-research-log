#!/usr/bin/env python3
"""Reproduce the exact-in-length Chapter 5 parent tie-line closure."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfiniteParentResidual,
    Chapter5WLCInfiniteParentState,
    evaluate_chapter5_wlc_infinite_parent_residual,
    evaluate_chapter5_wlc_infinite_parent_state,
    solve_chapter5_wlc_infinite_coexistence,
)


PARENT_POSITIONS = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class Chapter5WLCInfiniteParentRow:
    """One audited parent position on a converged exact-in-length tie line."""

    parent_position: float
    parent_molecular_density: float
    isotropic_molecular_density: float
    nematic_molecular_density: float
    isotropic_fraction: float
    nematic_fraction: float
    reconstructed_parent_molecular_density: float
    lever_residual: float
    unified_residual_max_abs: float
    phase_fraction_jacobian: float
    block_triangular_reduction_closed: bool
    unified_parent_residual_closed: bool
    root_converged: bool
    tails_normalizable: bool
    inside_coexistence_tie_line: bool
    closed: bool


def _row_from_state(
    parent_position: float,
    state: Chapter5WLCInfiniteParentState,
    residual: Chapter5WLCInfiniteParentResidual,
) -> Chapter5WLCInfiniteParentRow:
    return Chapter5WLCInfiniteParentRow(
        parent_position=float(parent_position),
        parent_molecular_density=state.parent_molecular_density,
        isotropic_molecular_density=state.isotropic_molecular_density,
        nematic_molecular_density=state.nematic_molecular_density,
        isotropic_fraction=state.isotropic_fraction,
        nematic_fraction=state.nematic_fraction,
        reconstructed_parent_molecular_density=(
            state.reconstructed_parent_molecular_density
        ),
        lever_residual=state.lever_residual,
        unified_residual_max_abs=residual.max_abs_residual,
        phase_fraction_jacobian=residual.phase_fraction_jacobian,
        block_triangular_reduction_closed=(
            residual.block_triangular_reduction_closed
        ),
        unified_parent_residual_closed=residual.closed,
        root_converged=state.coexistence_root.converged,
        tails_normalizable=state.coexistence_root.result.tails_normalizable,
        inside_coexistence_tie_line=state.inside_coexistence_tie_line,
        closed=state.closed,
    )


def smoke_rows() -> tuple[Chapter5WLCInfiniteParentRow, ...]:
    """Return deterministic algebraic rows for checker unit tests."""

    rho_i = 1.9
    rho_n = 2.4
    rows = []
    for position in PARENT_POSITIONS:
        parent = rho_i + position * (rho_n - rho_i)
        reconstructed = (1.0 - position) * rho_i + position * rho_n
        rows.append(
            Chapter5WLCInfiniteParentRow(
                parent_position=position,
                parent_molecular_density=parent,
                isotropic_molecular_density=rho_i,
                nematic_molecular_density=rho_n,
                isotropic_fraction=1.0 - position,
                nematic_fraction=position,
                reconstructed_parent_molecular_density=reconstructed,
                lever_residual=reconstructed - parent,
                unified_residual_max_abs=0.0,
                phase_fraction_jacobian=rho_n - rho_i,
                block_triangular_reduction_closed=True,
                unified_parent_residual_closed=True,
                root_converged=True,
                tails_normalizable=True,
                inside_coexistence_tie_line=True,
                closed=True,
            )
        )
    return tuple(rows)


def _evaluate_authoritative_rows() -> tuple[Chapter5WLCInfiniteParentRow, ...]:
    basis = even_legendre_wlc_basis(12, 96)
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004]
            + [0.0] * (len(basis.degrees) - 5)
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=96,
    )
    if not finite.converged:
        raise RuntimeError("finite parent seed did not converge")
    finite_nematic = finite.result.nematic.result
    root = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=finite_nematic.state.field_coefficients,
        initial_lambda_effective=finite_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-10,
        coexistence_tolerance=2e-8,
        phase_max_iterations=80,
        coexistence_max_iterations=80,
        maier_saupe_strength=0.0,
    )
    if not root.converged:
        raise RuntimeError("exact-in-length parent root did not converge")
    result = root.result
    rho_i = result.isotropic_molecular_density
    rho_n = result.nematic_molecular_density
    rows = []
    for position in PARENT_POSITIONS:
        parent_density = rho_i + position * (rho_n - rho_i)
        state = evaluate_chapter5_wlc_infinite_parent_state(
            root,
            parent_density,
        )
        residual = evaluate_chapter5_wlc_infinite_parent_residual(
            root,
            parent_molecular_density=parent_density,
            nematic_fraction=position,
        )
        rows.append(_row_from_state(position, state, residual))
    return tuple(rows)


def _lever_rule_closed(
    rows: tuple[Chapter5WLCInfiniteParentRow, ...],
) -> bool:
    if len(rows) != len(PARENT_POSITIONS):
        return False
    for row, expected_position in zip(rows, PARENT_POSITIONS):
        scalars = (
            row.parent_position,
            row.parent_molecular_density,
            row.isotropic_molecular_density,
            row.nematic_molecular_density,
            row.isotropic_fraction,
            row.nematic_fraction,
            row.reconstructed_parent_molecular_density,
            row.lever_residual,
            row.unified_residual_max_abs,
            row.phase_fraction_jacobian,
        )
        if not all(math.isfinite(value) for value in scalars):
            return False
        scale = max(
            1.0,
            abs(row.parent_molecular_density),
            abs(row.isotropic_molecular_density),
            abs(row.nematic_molecular_density),
        )
        tolerance = 128.0 * np.finfo(float).eps * scale
        if not (
            math.isclose(
                row.parent_position,
                expected_position,
                rel_tol=0.0,
                abs_tol=2e-15,
            )
            and row.root_converged
            and row.tails_normalizable
            and row.inside_coexistence_tie_line
            and row.closed
            and row.block_triangular_reduction_closed
            and row.unified_parent_residual_closed
            and row.isotropic_molecular_density
            < row.nematic_molecular_density
            and row.phase_fraction_jacobian > 0.0
            and row.unified_residual_max_abs <= 1e-7
            and abs(row.nematic_fraction - expected_position) <= tolerance
            and abs(
                row.isotropic_fraction + row.nematic_fraction - 1.0
            )
            <= tolerance
            and abs(row.lever_residual) <= tolerance
            and abs(
                row.reconstructed_parent_molecular_density
                - row.parent_molecular_density
            )
            <= tolerance
        ):
            return False
    return True


def main(
    *,
    rows_evaluator: Callable[
        [], tuple[Chapter5WLCInfiniteParentRow, ...]
    ] = _evaluate_authoritative_rows,
) -> int:
    try:
        rows = rows_evaluator()
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("check=failed: exact-in-length parent tie line open")
        return 1
    for row in rows:
        print(
            f"position={row.parent_position:.12g} "
            f"rho_parent={row.parent_molecular_density:.12g} "
            f"rho_I={row.isotropic_molecular_density:.12g} "
            f"rho_N={row.nematic_molecular_density:.12g} "
            f"phi_I={row.isotropic_fraction:.12g} "
            f"phi_N={row.nematic_fraction:.12g} "
            f"lever_residual={row.lever_residual:.12g} "
            f"unified_residual={row.unified_residual_max_abs:.12g}"
        )
    closed = _lever_rule_closed(rows)
    block_closed = bool(
        rows
        and all(row.block_triangular_reduction_closed for row in rows)
    )
    unified_closed = bool(
        closed and all(row.unified_parent_residual_closed for row in rows)
    )
    print("parent_positions=0,0.5,1")
    print(f"lever_rule_closed={str(closed).lower()}")
    print(
        "block_triangular_reduction_closed="
        f"{str(block_closed).lower()}"
    )
    print(
        "unified_parent_residual_closed="
        f"{str(unified_closed).lower()}"
    )
    if not unified_closed:
        print("check=failed: exact-in-length parent tie line open")
        return 1
    print("check=passed: exact-in-length parent tie line closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
