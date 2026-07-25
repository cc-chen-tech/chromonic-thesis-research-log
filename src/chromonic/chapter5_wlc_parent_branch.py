"""Fixed-parent Schur reduction of the Chapter 5 annealed WLC binodal."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_infinite_parent_residual,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    Chapter5WLCInfiniteRigidRefinement,
)


@dataclass(frozen=True)
class Chapter5WLCInfiniteParentBranchPoint:
    """One final-modal tie line evaluated at a fixed parent density."""

    persistence_length: float
    maximum_degree: int
    parent_molecular_density: float
    isotropic_molecular_density: float
    nematic_molecular_density: float
    isotropic_fraction: float
    nematic_fraction: float
    reconstructed_parent_molecular_density: float
    isotropic_mean_length: float
    nematic_mean_length: float
    nematic_order_parameter: float
    isotropic_tail_gap: float
    nematic_tail_gap: float
    phase_residual: float
    multiplier_residual: float
    pressure_residual: float
    lever_residual: float
    unified_residual: float
    modal_error: float
    transition_direction: str
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCInfiniteParentBranch:
    """Parent-controlled section of one branch-preserving binodal continuation."""

    parent_molecular_density: float
    points: tuple[Chapter5WLCInfiniteParentBranchPoint, ...]
    maximum_unified_residual: float
    maximum_abs_lever_residual: float
    maximum_modal_error: float
    exact_schur_reduction: bool
    closed: bool
    status: str


def _finite_positive_scalar(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return result


def _require_closed_refinement(
    refinement: Chapter5WLCInfiniteRigidRefinement,
) -> None:
    if not isinstance(refinement, Chapter5WLCInfiniteRigidRefinement):
        raise TypeError(
            "refinement must be a Chapter5WLCInfiniteRigidRefinement"
        )
    gates = (
        (
            refinement.finite_roots_converged,
            "refinement must have converged finite roots",
        ),
        (
            refinement.tails_normalizable,
            "refinement must have normalizable tails",
        ),
        (
            refinement.physical_crossings,
            "refinement must have physical crossings",
        ),
        (
            refinement.modal_cutoff_converged,
            "refinement must have a converged modal cutoff",
        ),
        (
            refinement.continuation_trace.closed,
            "refinement continuation trace must be closed",
        ),
    )
    for passed, message in gates:
        if not passed:
            raise ValueError(message)


def evaluate_chapter5_wlc_infinite_parent_branch(
    refinement: Chapter5WLCInfiniteRigidRefinement,
    parent_molecular_density: float,
    residual_tolerance: float = 2e-5,
) -> Chapter5WLCInfiniteParentBranch:
    """Evaluate one fixed parent on every final-modal tie line.

    The coexistence endpoints are never re-solved or fitted to the parent.
    For each already-converged endpoint pair, the phase fraction is the exact
    affine lever-rule solution.  This is the scalar Schur reduction of the
    monolithic parent-controlled residual.
    """

    _require_closed_refinement(refinement)
    parent = _finite_positive_scalar(
        parent_molecular_density,
        "parent_molecular_density",
    )
    tolerance = _finite_positive_scalar(
        residual_tolerance,
        "residual_tolerance",
    )
    if len(refinement.modal_errors) != len(refinement.schedule):
        raise ValueError("refinement modal errors do not match its schedule")

    branch_points: list[Chapter5WLCInfiniteParentBranchPoint] = []
    for index, (persistence, degrees) in enumerate(refinement.schedule):
        maximum_degree = int(degrees[-1])
        matches = tuple(
            point
            for point in refinement.points
            if point.persistence_length == persistence
            and point.maximum_degree == maximum_degree
        )
        if len(matches) != 1:
            raise ValueError(
                "refinement must contain exactly one final-modal point "
                f"for persistence length {persistence:g}"
            )
        point = matches[0]
        root = point.root
        rho_i = float(point.isotropic_molecular_density)
        rho_n = float(point.nematic_molecular_density)
        if not (math.isfinite(rho_i) and math.isfinite(rho_n) and rho_i < rho_n):
            raise ValueError("coexistence densities must be finite and ordered")
        if not rho_i < parent < rho_n:
            raise ValueError(
                "parent molecular density lies outside the coexistence tie line "
                f"at persistence length {persistence:g}"
            )
        nematic_fraction = float((parent - rho_i) / (rho_n - rho_i))
        isotropic_fraction = float(1.0 - nematic_fraction)
        reconstructed = float(
            isotropic_fraction * rho_i + nematic_fraction * rho_n
        )
        parent_residual = evaluate_chapter5_wlc_infinite_parent_residual(
            root,
            parent,
            nematic_fraction,
            residual_tolerance=tolerance,
        )
        coexistence = root.result
        isotropic = coexistence.isotropic
        nematic_phase = coexistence.nematic.result
        nematic_state = nematic_phase.state
        isotropic_tail_gap = float(-isotropic.tail_exponent)
        nematic_tail_gap = float(
            -nematic_state.spectral_population.tail_exponent
        )
        modal_error = float(refinement.modal_errors[index])
        transition = str(root.transition_direction)
        phase_residual = float(
            getattr(nematic_phase, "max_abs_residual", 0.0)
        )
        multiplier_residual = float(
            getattr(coexistence, "multiplier_residual", 0.0)
        )
        pressure_residual = float(
            getattr(coexistence, "pressure_residual", 0.0)
        )
        unified_residual = float(parent_residual.max_abs_residual)
        lever_residual = float(parent_residual.lever_residual)
        closed = bool(
            root.converged
            and coexistence.tails_normalizable
            and parent_residual.closed
            and 0.0 < nematic_fraction < 1.0
            and isotropic_tail_gap > 0.0
            and nematic_tail_gap > 0.0
            and transition == "isotropic_to_nematic"
            and modal_error < refinement.modal_tolerance
            and unified_residual <= tolerance
        )
        branch_points.append(
            Chapter5WLCInfiniteParentBranchPoint(
                persistence_length=float(persistence),
                maximum_degree=maximum_degree,
                parent_molecular_density=parent,
                isotropic_molecular_density=rho_i,
                nematic_molecular_density=rho_n,
                isotropic_fraction=isotropic_fraction,
                nematic_fraction=nematic_fraction,
                reconstructed_parent_molecular_density=reconstructed,
                isotropic_mean_length=float(isotropic.mean_length),
                nematic_mean_length=float(nematic_state.mean_length),
                nematic_order_parameter=float(
                    nematic_state.total_order_parameter
                ),
                isotropic_tail_gap=isotropic_tail_gap,
                nematic_tail_gap=nematic_tail_gap,
                phase_residual=phase_residual,
                multiplier_residual=multiplier_residual,
                pressure_residual=pressure_residual,
                lever_residual=lever_residual,
                unified_residual=unified_residual,
                modal_error=modal_error,
                transition_direction=transition,
                closed=closed,
                status=(
                    "chapter5_wlc_infinite_parent_branch_point_closed"
                    if closed
                    else "chapter5_wlc_infinite_parent_branch_point_open"
                ),
            )
        )

    points = tuple(branch_points)
    maximum_unified = max(point.unified_residual for point in points)
    maximum_lever = max(abs(point.lever_residual) for point in points)
    maximum_modal = max(point.modal_error for point in points)
    closed = bool(
        len(points) == len(refinement.schedule)
        and all(point.closed for point in points)
    )
    return Chapter5WLCInfiniteParentBranch(
        parent_molecular_density=parent,
        points=points,
        maximum_unified_residual=maximum_unified,
        maximum_abs_lever_residual=maximum_lever,
        maximum_modal_error=maximum_modal,
        exact_schur_reduction=True,
        closed=closed,
        status=(
            "chapter5_wlc_infinite_parent_branch_closed"
            if closed
            else "chapter5_wlc_infinite_parent_branch_open"
        ),
    )
