"""Tensor cubic selection in the full `l=2` annealed WLC subspace."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc_spherical_bifurcation import (
    Chapter5WLCUnifiedSpinodal,
    chapter5_wlc_unified_effective_excluded_volume_scale,
    solve_chapter5_wlc_unified_infinite_spinodal,
)
from chromonic.chapter5_wlc_subcritical import (
    P2_GAUNT_CUBIC,
    Chapter5WLCSubcriticalState,
    evaluate_chapter5_wlc_subcritical_spinodal,
)


@dataclass(frozen=True)
class Chapter5WLCTensorInvariants:
    """Rotational invariants and isotropic moments of one `l=2` field."""

    tensor: np.ndarray
    trace: float
    trace_square: float
    trace_cube: float
    isotropic_second_moment: float
    isotropic_third_moment: float
    cubic_bound: float
    cubic_inequality_margin: float
    biaxiality: float


@dataclass(frozen=True)
class Chapter5WLCSphericalSubcriticalState:
    """Unified WLC cubic coefficient and its tensor symmetry selection."""

    unified_spinodal: Chapter5WLCUnifiedSpinodal
    source_subcritical: Chapter5WLCSubcriticalState
    quadratic_interaction_coefficient: float
    p2_gaunt_cubic: float
    cubic_partition_density: float
    cubic_residual_coefficient: float
    tensor_cubic_potential_coefficient: float
    onsager_gain_fraction: float
    meanfield_gain_fraction: float
    selected_symmetry: str


def chapter5_wlc_l2_tensor_invariants(
    tensor: np.ndarray,
) -> Chapter5WLCTensorInvariants:
    """Return the exact isotropic quadratic and cubic tensor invariants."""

    raw_matrix = np.asarray(tensor)
    if np.iscomplexobj(raw_matrix):
        raise ValueError("tensor must be real")
    matrix = np.asarray(raw_matrix, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError("tensor must be a 3x3 matrix")
    if np.any(~np.isfinite(matrix)):
        raise ValueError("tensor must be finite")
    scale = float(np.max(np.abs(matrix)))
    if scale == 0.0:
        return Chapter5WLCTensorInvariants(
            tensor=matrix.copy(),
            trace=0.0,
            trace_square=0.0,
            trace_cube=0.0,
            isotropic_second_moment=0.0,
            isotropic_third_moment=0.0,
            cubic_bound=0.0,
            cubic_inequality_margin=0.0,
            biaxiality=0.0,
        )
    normalized = matrix / scale
    tolerance = 64.0 * np.finfo(float).eps
    if not np.allclose(normalized, normalized.T, rtol=0.0, atol=tolerance):
        raise ValueError("tensor must be symmetric")
    normalized_trace = float(np.trace(normalized))
    if abs(normalized_trace) > tolerance:
        raise ValueError("tensor must be traceless")
    trace = float(normalized_trace * scale)
    normalized_square = float(np.trace(normalized @ normalized))
    normalized_cube = float(np.trace(normalized @ normalized @ normalized))
    square = float(normalized_square * scale**2)
    cube = float(normalized_cube * scale**3)
    if not np.isfinite(square) or not np.isfinite(cube):
        raise ValueError("tensor invariants must be representable")
    second_moment = float(2.0 * square / 15.0)
    third_moment = float(8.0 * cube / 105.0)
    squared_bound = float(max(0.0, square**3 / 6.0))
    bound = float(np.sqrt(squared_bound))
    margin = float(square**3 - 6.0 * cube**2)
    if normalized_square > 0.0:
        biaxiality = float(
            1.0
            - 6.0 * normalized_cube**2 / normalized_square**3
        )
        if abs(biaxiality) < 1e-14:
            biaxiality = 0.0
    else:
        biaxiality = 0.0
    return Chapter5WLCTensorInvariants(
        tensor=matrix.copy(),
        trace=trace,
        trace_square=square,
        trace_cube=cube,
        isotropic_second_moment=second_moment,
        isotropic_third_moment=third_moment,
        cubic_bound=bound,
        cubic_inequality_margin=margin,
        biaxiality=biaxiality,
    )


def chapter5_wlc_uniaxial_field_tensor(
    amplitude: float,
    director: np.ndarray,
) -> np.ndarray:
    """Return the tensor for `amplitude * sqrt(5) P2(u.director)`."""

    if np.iscomplexobj(amplitude):
        raise ValueError("amplitude must be real")
    amplitude = float(amplitude)
    if not np.isfinite(amplitude):
        raise ValueError("amplitude must be finite")
    raw_axis = np.asarray(director)
    if np.iscomplexobj(raw_axis):
        raise ValueError("director must be real")
    axis = np.asarray(raw_axis, dtype=float)
    if axis.shape != (3,) or np.any(~np.isfinite(axis)):
        raise ValueError("director must be a finite three-vector")
    axis_scale = float(np.max(np.abs(axis)))
    if axis_scale <= 0.0:
        raise ValueError("director must have positive norm")
    axis = axis / axis_scale
    axis = axis / float(np.linalg.norm(axis))
    projector = np.outer(axis, axis) - np.eye(3) / 3.0
    return float(1.5 * np.sqrt(5.0) * amplitude) * projector


def evaluate_chapter5_wlc_spherical_subcritical_spinodal(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    maier_saupe_strength: float,
    persistence_length: float,
) -> Chapter5WLCSphericalSubcriticalState:
    """Return the exact cubic tensor coefficient at the unified spinodal."""

    effective = chapter5_wlc_unified_effective_excluded_volume_scale(
        excluded_volume_scale,
        maier_saupe_strength,
    )
    source = evaluate_chapter5_wlc_subcritical_spinodal(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=effective,
        persistence_length=persistence_length,
    )
    unified = solve_chapter5_wlc_unified_infinite_spinodal(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        maier_saupe_strength=maier_saupe_strength,
        persistence_length=persistence_length,
    )
    onsager_coefficient = float(np.pi * excluded_volume_scale / 16.0)
    meanfield_coefficient = float(maier_saupe_strength / 5.0)
    interaction_coefficient = onsager_coefficient + meanfield_coefficient
    cubic = float(
        3.0
        * interaction_coefficient
        * P2_GAUNT_CUBIC
        * source.cubic_partition_density
    )
    return Chapter5WLCSphericalSubcriticalState(
        unified_spinodal=unified,
        source_subcritical=source,
        quadratic_interaction_coefficient=interaction_coefficient,
        p2_gaunt_cubic=float(P2_GAUNT_CUBIC),
        cubic_partition_density=source.cubic_partition_density,
        cubic_residual_coefficient=cubic,
        tensor_cubic_potential_coefficient=float(
            4.0 * cubic / (45.0 * np.sqrt(5.0))
        ),
        onsager_gain_fraction=float(
            onsager_coefficient / interaction_coefficient
        ),
        meanfield_gain_fraction=float(
            meanfield_coefficient / interaction_coefficient
        ),
        selected_symmetry="prolate_uniaxial",
    )


def chapter5_wlc_tensor_cubic_potential(
    state: Chapter5WLCSphericalSubcriticalState,
    tensor: np.ndarray,
) -> float:
    """Evaluate the cubic reduced potential for one traceless field tensor."""

    invariants = chapter5_wlc_l2_tensor_invariants(tensor)
    return float(
        state.tensor_cubic_potential_coefficient * invariants.trace_cube
    )
