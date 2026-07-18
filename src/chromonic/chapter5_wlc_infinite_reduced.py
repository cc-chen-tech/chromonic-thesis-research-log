"""Finite-amplitude reduction of the infinite-length Chapter 5 WLC theory.

The aggregate-length sum is exact.  Only the even angular basis remains
finite.  At prescribed leading ``P2`` field amplitude, the molecular-mass
constraint and the stable ``P4,P6,...`` field equations are eliminated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCBasis
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfiniteIsotropicState,
    Chapter5WLCInfinitePhaseResidual,
    evaluate_chapter5_wlc_infinite_isotropic_state,
    evaluate_chapter5_wlc_infinite_phase_residual,
)


@dataclass(frozen=True)
class Chapter5WLCInfiniteReducedFreeEnergy:
    """Off-shell Legendre ledger on the constrained infinite-length manifold."""

    on_shell_free_energy_density: float
    anisotropic_excluded_free_energy_density: float
    maier_saupe_free_energy_density: float
    total_anisotropic_interaction_free_energy_density: float
    field_density_coupling: float
    legendre_correction: float
    free_energy_density: float


@dataclass(frozen=True)
class Chapter5WLCInfiniteConstrainedState:
    """Mass and stable angular modes eliminated at fixed ``P2`` amplitude."""

    amplitude: float
    phase: Chapter5WLCInfinitePhaseResidual
    reduced_free_energy: Chapter5WLCInfiniteReducedFreeEnergy
    stable_residual_norm: float
    p2_residual: float
    stable_jacobian_min_singular_value: float
    stable_jacobian_condition_number: float
    constrained_p2_mode_response: float
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCCommonTangentResidual:
    """Three independent residuals of the reduced infinite-length binodal."""

    isotropic: Chapter5WLCInfiniteIsotropicState
    nematic: Chapter5WLCInfiniteConstrainedState
    amplitude_stationarity_residual: float
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    chemical_potential: float
    tangent_residual: float
    tails_normalizable: bool


@dataclass(frozen=True)
class _StableResidual:
    phase: Chapter5WLCInfinitePhaseResidual
    residual_vector: np.ndarray
    max_abs_residual: float


def _validate_solver_controls(
    basis: Chapter5WLCBasis,
    molecular_density: float,
    amplitude: float,
    persistence_length: float,
    tolerance: float,
    max_iterations: int,
    finite_difference_step: float,
) -> None:
    if len(basis.degrees) < 2 or int(basis.degrees[1]) != 2:
        raise ValueError("the WLC basis must contain P2")
    if not np.isfinite(molecular_density) or molecular_density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if not np.isfinite(amplitude):
        raise ValueError("amplitude must be finite")
    if not np.isfinite(persistence_length) or persistence_length <= 0.0:
        raise ValueError("persistence_length must be finite and positive")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
        max_iterations,
        (int, np.integer),
    ):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")


def _reduced_free_energy(
    phase: Chapter5WLCInfinitePhaseResidual,
    excluded_volume_scale: float,
    maier_saupe_strength: float,
) -> Chapter5WLCInfiniteReducedFreeEnergy:
    state = phase.state
    density = state.target_molecular_density
    modes = state.total_segment_odf_coefficients
    anisotropic_excluded = float(
        excluded_volume_scale
        * density**2
        * np.dot(state.basis.onsager_eigenvalues[1:], modes[1:] ** 2)
    )
    meanfield = float(
        -0.5
        * maier_saupe_strength
        * density**2
        * state.total_order_parameter**2
    )
    field_coupling = float(
        density * np.dot(state.field_coefficients, modes[1:])
    )
    total_anisotropic = anisotropic_excluded + meanfield
    correction = float(2.0 * total_anisotropic - field_coupling)
    return Chapter5WLCInfiniteReducedFreeEnergy(
        on_shell_free_energy_density=state.free_energy_density,
        anisotropic_excluded_free_energy_density=anisotropic_excluded,
        maier_saupe_free_energy_density=meanfield,
        total_anisotropic_interaction_free_energy_density=total_anisotropic,
        field_density_coupling=field_coupling,
        legendre_correction=correction,
        free_energy_density=float(state.free_energy_density + correction),
    )

def solve_chapter5_wlc_infinite_constrained_amplitude(
    basis: Chapter5WLCBasis,
    molecular_density: float,
    amplitude: float,
    initial_stable_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    tolerance: float = 1e-9,
    max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCInfiniteConstrainedState:
    """Eliminate mass and ``P4,P6,...`` at prescribed ``P2`` field."""

    _validate_solver_controls(
        basis,
        molecular_density,
        amplitude,
        persistence_length,
        tolerance,
        max_iterations,
        finite_difference_step,
    )
    if not np.isfinite(maier_saupe_strength) or maier_saupe_strength < 0.0:
        raise ValueError("maier_saupe_strength must be finite and nonnegative")
    stable = np.asarray(initial_stable_field_coefficients, dtype=float)
    expected_stable = len(basis.degrees) - 2
    if stable.shape != (expected_stable,) or np.any(~np.isfinite(stable)):
        raise ValueError("initial stable WLC fields have the wrong shape")
    if not np.isfinite(initial_lambda_effective):
        raise ValueError("initial_lambda_effective must be finite")
    vector = np.concatenate([stable, [float(initial_lambda_effective)]])

    def evaluate_at(
        leading_amplitude: float,
        candidate: np.ndarray,
    ) -> _StableResidual:
        field = np.concatenate([[float(leading_amplitude)], candidate[:-1]])
        phase = evaluate_chapter5_wlc_infinite_phase_residual(
            basis=basis,
            molecular_density=molecular_density,
            field_coefficients=field,
            lambda_effective=float(candidate[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
        )
        residual = np.concatenate(
            [phase.field_residuals[1:], [phase.relative_mass_residual]]
        )
        return _StableResidual(
            phase=phase,
            residual_vector=residual,
            max_abs_residual=float(np.max(np.abs(residual))),
        )

    def evaluate(candidate: np.ndarray) -> _StableResidual:
        return evaluate_at(float(amplitude), candidate)

    def stable_jacobian(
        candidate_vector: np.ndarray,
        base_residual: np.ndarray,
    ) -> np.ndarray:
        jacobian = np.empty(
            (base_residual.size, candidate_vector.size),
            dtype=float,
        )
        for index in range(candidate_vector.size):
            step = finite_difference_step * max(
                1.0,
                abs(candidate_vector[index]),
            )
            shifted = candidate_vector.copy()
            shifted[index] += step
            try:
                shifted_residual = evaluate(shifted).residual_vector
                jacobian[:, index] = (
                    shifted_residual - base_residual
                ) / step
            except ValueError:
                shifted[index] = candidate_vector[index] - step
                shifted_residual = evaluate(shifted).residual_vector
                jacobian[:, index] = (
                    base_residual - shifted_residual
                ) / step
        return jacobian

    current = evaluate(vector)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    for _ in range(max_iterations):
        if current.max_abs_residual < tolerance:
            break
        base = current.residual_vector
        jacobian = stable_jacobian(vector, base)
        delta = np.linalg.lstsq(jacobian, -base, rcond=None)[0]
        if np.any(~np.isfinite(delta)):
            break
        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate_vector = vector + damping * delta
            try:
                candidate = evaluate(candidate_vector)
            except ValueError:
                damping *= 0.5
                continue
            if candidate.max_abs_residual < current.max_abs_residual:
                vector = candidate_vector
                current = candidate
                accepted = True
                break
            damping *= 0.5
        step_history.append(float(damping * np.linalg.norm(delta)))
        residual_history.append(current.max_abs_residual)
        if not accepted:
            break

    closed = bool(current.max_abs_residual < tolerance)
    final_jacobian = stable_jacobian(vector, current.residual_vector)
    singular_values = np.linalg.svd(final_jacobian, compute_uv=False)
    minimum_singular_value = float(np.min(singular_values))
    maximum_singular_value = float(np.max(singular_values))
    condition_number = float(
        maximum_singular_value / minimum_singular_value
        if minimum_singular_value > 0.0
        else np.inf
    )
    amplitude_step = finite_difference_step * max(1.0, abs(amplitude))
    plus_fixed = evaluate_at(float(amplitude) + amplitude_step, vector)
    minus_fixed = evaluate_at(float(amplitude) - amplitude_step, vector)
    amplitude_residual_derivative = (
        plus_fixed.residual_vector - minus_fixed.residual_vector
    ) / (2.0 * amplitude_step)
    stable_response = np.linalg.lstsq(
        final_jacobian,
        -amplitude_residual_derivative,
        rcond=None,
    )[0]
    plus_constrained = evaluate_at(
        float(amplitude) + amplitude_step,
        vector + amplitude_step * stable_response,
    )
    minus_constrained = evaluate_at(
        float(amplitude) - amplitude_step,
        vector - amplitude_step * stable_response,
    )
    p2_mode_response = float(
        (
            plus_constrained.phase.state.total_segment_odf_coefficients[1]
            - minus_constrained.phase.state.total_segment_odf_coefficients[1]
        )
        / (2.0 * amplitude_step)
    )
    reduced = _reduced_free_energy(
        current.phase,
        excluded_volume_scale,
        maier_saupe_strength,
    )
    return Chapter5WLCInfiniteConstrainedState(
        amplitude=float(amplitude),
        phase=current.phase,
        reduced_free_energy=reduced,
        stable_residual_norm=current.max_abs_residual,
        p2_residual=float(current.phase.field_residuals[0]),
        stable_jacobian_min_singular_value=minimum_singular_value,
        stable_jacobian_condition_number=condition_number,
        constrained_p2_mode_response=p2_mode_response,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=closed,
        status=(
            "wlc_infinite_constrained_amplitude_converged"
            if closed
            else "wlc_infinite_constrained_amplitude_not_converged"
        ),
    )


def evaluate_chapter5_wlc_common_tangent(
    basis: Chapter5WLCBasis,
    isotropic_molecular_density: float,
    nematic_molecular_density: float,
    nematic_amplitude: float,
    initial_stable_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    stable_tolerance: float = 1e-9,
    stable_max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCCommonTangentResidual:
    """Evaluate the exact finite-modal common-tangent binodal residual.

    The three independent equations are stationarity in the remaining ``P2``
    amplitude, equality of the physical aggregation multiplier, and equality
    of osmotic pressure.  The reported tangent residual is a dependent check
    of the same thermodynamic construction.
    """

    isotropic = evaluate_chapter5_wlc_infinite_isotropic_state(
        basis=basis,
        molecular_density=isotropic_molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
    )
    nematic = solve_chapter5_wlc_infinite_constrained_amplitude(
        basis=basis,
        molecular_density=nematic_molecular_density,
        amplitude=nematic_amplitude,
        initial_stable_field_coefficients=initial_stable_field_coefficients,
        initial_lambda_effective=initial_lambda_effective,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
        tolerance=stable_tolerance,
        max_iterations=stable_max_iterations,
        finite_difference_step=finite_difference_step,
        maier_saupe_strength=maier_saupe_strength,
    )
    multiplier = float(
        isotropic.physical_lambda - nematic.phase.physical_lambda
    )
    pressure = float(
        isotropic.osmotic_pressure
        - nematic.phase.state.osmotic_pressure
    )
    amplitude_residual = float(nematic.p2_residual)
    residual = np.array(
        [amplitude_residual, multiplier, pressure],
        dtype=float,
    )
    chemical_potential = float(-isotropic.physical_lambda)
    tangent = float(
        nematic.reduced_free_energy.free_energy_density
        - isotropic.free_energy_density
        - chemical_potential
        * (nematic_molecular_density - isotropic_molecular_density)
    )
    tails_normalizable = bool(
        isotropic.tail_exponent < 0.0
        and nematic.phase.state.spectral_population.tail_exponent < 0.0
    )
    return Chapter5WLCCommonTangentResidual(
        isotropic=isotropic,
        nematic=nematic,
        amplitude_stationarity_residual=amplitude_residual,
        multiplier_residual=multiplier,
        pressure_residual=pressure,
        residual_vector=residual,
        max_abs_residual=float(np.max(np.abs(residual))),
        chemical_potential=chemical_potential,
        tangent_residual=tangent,
        tails_normalizable=tails_normalizable,
    )
