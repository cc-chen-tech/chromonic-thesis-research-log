"""Finite-amplitude reduction of the annealed Chapter 5 WLC theory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCBasis,
    Chapter5WLCFreeEnergyState,
    Chapter5WLCPhaseResidual,
    evaluate_chapter5_wlc_free_energy,
    evaluate_chapter5_wlc_phase_residual,
)


@dataclass(frozen=True)
class Chapter5WLCReducedFreeEnergyState:
    """Off-shell variational ledger before imposing the P2 field equation."""

    on_shell_free_energy_density: float
    anisotropic_excluded_free_energy_density: float
    maier_saupe_free_energy_density: float
    total_anisotropic_interaction_free_energy_density: float
    field_density_coupling: float
    legendre_correction: float
    free_energy_density: float


@dataclass(frozen=True)
class Chapter5WLCConstrainedState:
    """Stable-mode saddle at one prescribed leading-field amplitude."""

    amplitude: float
    phase: Chapter5WLCPhaseResidual
    free_energy: Chapter5WLCFreeEnergyState
    reduced_free_energy: Chapter5WLCReducedFreeEnergyState
    stable_residual_norm: float
    p2_residual: float
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCReducedProfile:
    """Ordered continuation on the stable-mode constrained manifold."""

    points: tuple[Chapter5WLCConstrainedState, ...]
    converged: bool
    status: str
    maier_saupe_strength: float = 0.0


@dataclass(frozen=True)
class _StableResidual:
    phase: Chapter5WLCPhaseResidual
    residual_vector: np.ndarray
    max_abs_residual: float


def _validate_maier_saupe_strength(value: float) -> float:
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("maier_saupe_strength must be finite and nonnegative")
    return float(value)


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
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")


def solve_chapter5_wlc_constrained_amplitude(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    molecular_density: float,
    amplitude: float,
    initial_stable_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCConstrainedState:
    """Eliminate ``P4,P6,...`` and mass at fixed ``P2`` field amplitude."""

    _validate_solver_controls(
        basis,
        molecular_density,
        amplitude,
        persistence_length,
        tolerance,
        max_iterations,
        finite_difference_step,
    )
    maier_saupe_strength = _validate_maier_saupe_strength(
        maier_saupe_strength
    )
    stable = np.asarray(initial_stable_field_coefficients, dtype=float)
    expected_stable = len(basis.degrees) - 2
    if stable.shape != (expected_stable,) or np.any(~np.isfinite(stable)):
        raise ValueError("initial stable WLC fields have the wrong shape")
    if not np.isfinite(initial_lambda_effective):
        raise ValueError("initial_lambda_effective must be finite")
    vector = np.concatenate([stable, [float(initial_lambda_effective)]])

    def evaluate(candidate: np.ndarray) -> _StableResidual:
        field = np.concatenate([[float(amplitude)], candidate[:-1]])
        phase = evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=lengths,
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

    current = evaluate(vector)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    for _ in range(max_iterations):
        if current.max_abs_residual < tolerance:
            break
        base = current.residual_vector
        jacobian = np.empty((base.size, vector.size), dtype=float)
        for index in range(vector.size):
            step = finite_difference_step * max(1.0, abs(vector[index]))
            shifted = vector.copy()
            shifted[index] += step
            try:
                shifted_residual = evaluate(shifted).residual_vector
                jacobian[:, index] = (shifted_residual - base) / step
            except ValueError:
                shifted[index] = vector[index] - step
                shifted_residual = evaluate(shifted).residual_vector
                jacobian[:, index] = (base - shifted_residual) / step
        delta = np.linalg.lstsq(jacobian, -base, rcond=None)[0]
        if np.any(~np.isfinite(delta)):
            break
        accepted = False
        damping = 1.0
        for _ in range(20):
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

    closed = current.max_abs_residual < tolerance
    ledger = evaluate_chapter5_wlc_free_energy(
        state=current.phase.state,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        maier_saupe_strength=maier_saupe_strength,
    )
    state = current.phase.state
    anisotropic_excluded = float(
        excluded_volume_scale
        * state.molecular_density**2
        * np.dot(
            basis.onsager_eigenvalues[1:],
            state.total_segment_odf_coefficients[1:] ** 2,
        )
    )
    field_coupling = float(
        state.molecular_density
        * np.dot(
            state.field_coefficients,
            state.total_segment_odf_coefficients[1:],
        )
    )
    meanfield = float(
        -0.5
        * maier_saupe_strength
        * state.molecular_density**2
        * state.total_order_parameter**2
    )
    total_anisotropic = anisotropic_excluded + meanfield
    correction = float(2.0 * total_anisotropic - field_coupling)
    reduced_free_energy = Chapter5WLCReducedFreeEnergyState(
        on_shell_free_energy_density=ledger.free_energy_density,
        anisotropic_excluded_free_energy_density=anisotropic_excluded,
        maier_saupe_free_energy_density=meanfield,
        total_anisotropic_interaction_free_energy_density=(
            total_anisotropic
        ),
        field_density_coupling=field_coupling,
        legendre_correction=correction,
        free_energy_density=float(ledger.free_energy_density + correction),
    )
    return Chapter5WLCConstrainedState(
        amplitude=float(amplitude),
        phase=current.phase,
        free_energy=ledger,
        reduced_free_energy=reduced_free_energy,
        stable_residual_norm=current.max_abs_residual,
        p2_residual=float(current.phase.field_residuals[0]),
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=bool(closed),
        status=(
            "wlc_constrained_amplitude_converged"
            if closed
            else "wlc_constrained_amplitude_not_converged"
        ),
    )


def scan_chapter5_wlc_reduced_profile(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    molecular_density: float,
    amplitudes: np.ndarray,
    initial_stable_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCReducedProfile:
    """Continue the exact stable-mode saddle over prescribed P2 amplitudes."""

    maier_saupe_strength = _validate_maier_saupe_strength(
        maier_saupe_strength
    )
    amplitudes = np.asarray(amplitudes, dtype=float)
    if amplitudes.ndim != 1 or len(amplitudes) == 0:
        raise ValueError("amplitudes must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(amplitudes)):
        raise ValueError("amplitudes must be finite")
    stable = np.asarray(initial_stable_field_coefficients, dtype=float).copy()
    lambda_effective = float(initial_lambda_effective)
    points: list[Chapter5WLCConstrainedState] = []
    for amplitude in amplitudes:
        point = solve_chapter5_wlc_constrained_amplitude(
            basis=basis,
            lengths=lengths,
            molecular_density=molecular_density,
            amplitude=float(amplitude),
            initial_stable_field_coefficients=stable,
            initial_lambda_effective=lambda_effective,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            tolerance=tolerance,
            max_iterations=max_iterations,
            finite_difference_step=finite_difference_step,
            maier_saupe_strength=maier_saupe_strength,
        )
        points.append(point)
        if not point.converged:
            return Chapter5WLCReducedProfile(
                points=tuple(points),
                converged=False,
                status="wlc_reduced_profile_interrupted",
                maier_saupe_strength=maier_saupe_strength,
            )
        stable = point.phase.state.field_coefficients[1:].copy()
        lambda_effective = point.phase.lambda_effective
    return Chapter5WLCReducedProfile(
        points=tuple(points),
        converged=True,
        status="wlc_reduced_profile_converged",
        maier_saupe_strength=maier_saupe_strength,
    )


def _bisect_profile_stationary_point(
    left: Chapter5WLCConstrainedState,
    right: Chapter5WLCConstrainedState,
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    stable_tolerance: float,
    p2_tolerance: float,
    max_iterations: int,
    finite_difference_step: float,
    maier_saupe_strength: float,
) -> Chapter5WLCConstrainedState:
    for _ in range(max_iterations):
        midpoint = 0.5 * (left.amplitude + right.amplitude)
        seed = left if abs(midpoint - left.amplitude) <= abs(
            midpoint - right.amplitude
        ) else right
        candidate = solve_chapter5_wlc_constrained_amplitude(
            basis=basis,
            lengths=lengths,
            molecular_density=molecular_density,
            amplitude=midpoint,
            initial_stable_field_coefficients=(
                seed.phase.state.field_coefficients[1:]
            ),
            initial_lambda_effective=seed.phase.lambda_effective,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            tolerance=stable_tolerance,
            max_iterations=max_iterations,
            finite_difference_step=finite_difference_step,
            maier_saupe_strength=maier_saupe_strength,
        )
        if not candidate.converged:
            raise ValueError("stationary-point constrained solve did not converge")
        if abs(candidate.p2_residual) < p2_tolerance:
            return candidate
        if left.p2_residual * candidate.p2_residual <= 0.0:
            right = candidate
        else:
            left = candidate
    raise ValueError("stationary-point bisection did not converge")


def find_chapter5_wlc_profile_stationary_points(
    profile: Chapter5WLCReducedProfile,
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    stable_tolerance: float = 1e-9,
    p2_tolerance: float = 1e-9,
    max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float | None = None,
) -> tuple[Chapter5WLCConstrainedState, ...]:
    """Recover complete WLC phase roots bracketed by a reduced profile."""

    if not np.isfinite(p2_tolerance) or p2_tolerance <= 0.0:
        raise ValueError("p2_tolerance must be finite and positive")
    if not profile.converged:
        raise ValueError("a converged reduced profile is required")
    profile_strength = _validate_maier_saupe_strength(
        profile.maier_saupe_strength
    )
    if maier_saupe_strength is None:
        maier_saupe_strength = profile_strength
    else:
        maier_saupe_strength = _validate_maier_saupe_strength(
            maier_saupe_strength
        )
        if not np.isclose(
            maier_saupe_strength,
            profile_strength,
            rtol=0.0,
            atol=0.0,
        ):
            raise ValueError(
                "maier_saupe_strength does not match the reduced profile"
            )
    roots: list[Chapter5WLCConstrainedState] = []

    def append_unique(point: Chapter5WLCConstrainedState) -> None:
        if not roots or abs(point.amplitude - roots[-1].amplitude) > 1e-8:
            roots.append(point)

    for point in profile.points:
        if abs(point.p2_residual) < p2_tolerance:
            append_unique(point)
    for left, right in zip(profile.points[:-1], profile.points[1:]):
        if (
            abs(left.p2_residual) < p2_tolerance
            or abs(right.p2_residual) < p2_tolerance
            or left.p2_residual * right.p2_residual >= 0.0
        ):
            continue
        root = _bisect_profile_stationary_point(
            left=left,
            right=right,
            basis=basis,
            lengths=lengths,
            molecular_density=molecular_density,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            stable_tolerance=stable_tolerance,
            p2_tolerance=p2_tolerance,
            max_iterations=max_iterations,
            finite_difference_step=finite_difference_step,
            maier_saupe_strength=maier_saupe_strength,
        )
        append_unique(root)
    return tuple(sorted(roots, key=lambda point: -point.amplitude))
