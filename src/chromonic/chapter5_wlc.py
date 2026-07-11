"""Even-Legendre wormlike-chain closure for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import (
    AngularGrid,
    axisymmetric_grid,
    onsager_legendre_eigenvalue,
)


@dataclass(frozen=True)
class Chapter5WLCBasis:
    """Orthonormal half-range even-Legendre basis and product tensors."""

    maximum_degree: int
    degrees: np.ndarray
    grid: AngularGrid
    basis_values: np.ndarray
    gaunt_tensors: np.ndarray
    onsager_eigenvalues: np.ndarray


@dataclass(frozen=True)
class Chapter5WLCPropagatorState:
    """Modal WLC propagator and segment ODFs for several contour lengths."""

    basis: Chapter5WLCBasis
    lengths: np.ndarray
    field_coefficients: np.ndarray
    persistence_length: float
    generator: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    log_partition_factors: np.ndarray
    segment_odf_coefficients: np.ndarray
    dominant_eigenvalue: float


@dataclass(frozen=True)
class Chapter5WLCThermodynamicState:
    """Field-stationary ingredients shared by WLC thermodynamic ledgers."""

    basis: Chapter5WLCBasis
    propagator: Chapter5WLCPropagatorState
    molecular_density: float
    aggregate_densities: np.ndarray
    aggregate_density: float
    mean_length: float
    segment_odf_coefficients: np.ndarray
    total_segment_odf_coefficients: np.ndarray
    field_coefficients: np.ndarray
    constant_field: float
    order_parameters: np.ndarray
    total_order_parameter: float
    terminal_molecular_weight: float


@dataclass(frozen=True)
class Chapter5WLCPhaseResidual:
    """Closed modal field and annealed molecular-mass residual."""

    state: Chapter5WLCThermodynamicState
    lambda_effective: float
    physical_lambda: float
    field_residuals: np.ndarray
    relative_mass_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5WLCPhaseRoot:
    """Damped-Newton solution of one WLC annealed phase."""

    result: Chapter5WLCPhaseResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCTailDiagnostic:
    """Exact finite-modal annealed tail exponent."""

    dominant_eigenvalue: float
    tail_exponent: float
    terminal_molecular_weight: float
    normalizable: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCFreeEnergyState:
    """Derivative-consistent WLC free-energy ledger."""

    state: Chapter5WLCThermodynamicState
    physical_log_partition_factors: np.ndarray
    ideal_stacking_free_energy_density: float
    single_chain_free_energy_density: float
    excluded_free_energy_density: float
    free_energy_density: float
    aggregate_chemical_potentials: np.ndarray
    osmotic_pressure: float


@dataclass(frozen=True)
class Chapter5WLCCompositionResidual:
    """Onsager field residual at a prescribed aggregate composition."""

    state: Chapter5WLCThermodynamicState
    field_residuals: np.ndarray
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5WLCCompositionRoot:
    """Damped-Newton field root at fixed aggregate densities."""

    result: Chapter5WLCCompositionResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


def even_legendre_wlc_basis(
    maximum_degree: int,
    quadrature_points: int,
) -> Chapter5WLCBasis:
    """Build the even-Legendre WLC basis on ``mu in [0, 1]``."""

    if not isinstance(maximum_degree, (int, np.integer)):
        raise TypeError("maximum_degree must be an integer")
    if maximum_degree < 0 or maximum_degree % 2 != 0:
        raise ValueError("maximum_degree must be a nonnegative even integer")
    if quadrature_points < 2:
        raise ValueError("quadrature_points must be at least 2")
    degrees = np.arange(0, maximum_degree + 1, 2, dtype=int)
    grid = axisymmetric_grid(quadrature_points)
    basis_values = np.empty((len(degrees), len(grid.nodes)), dtype=float)
    for index, degree in enumerate(degrees):
        coefficients = np.zeros(degree + 1, dtype=float)
        coefficients[degree] = 1.0
        basis_values[index] = np.sqrt(2.0 * degree + 1.0) * (
            np.polynomial.legendre.legval(grid.nodes, coefficients)
        )
    gaunt = np.einsum(
        "kx,ix,jx,x->kij",
        basis_values,
        basis_values,
        basis_values,
        grid.weights,
        optimize=True,
    )
    eigenvalues = np.array(
        [
            onsager_legendre_eigenvalue(int(degree))
            for degree in degrees
        ],
        dtype=float,
    )
    return Chapter5WLCBasis(
        maximum_degree=maximum_degree,
        degrees=degrees,
        grid=grid,
        basis_values=basis_values,
        gaunt_tensors=gaunt,
        onsager_eigenvalues=eigenvalues,
    )


def _shifted_divided_difference(
    eigenvalues: np.ndarray,
    contour_length: float,
    dominant: float,
) -> np.ndarray:
    shifted = np.exp(contour_length * (eigenvalues - dominant))
    gaps = eigenvalues[:, None] - eigenvalues[None, :]
    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(eigenvalues[:, None]),
            np.abs(eigenvalues[None, :]),
        ),
    )
    near = np.abs(gaps) <= 1e-11 * scale
    result = np.empty_like(gaps)
    numerator = shifted[:, None] - shifted[None, :]
    np.divide(numerator, gaps, out=result, where=~near)
    midpoint = 0.5 * (
        eigenvalues[:, None] + eigenvalues[None, :]
    )
    result[near] = contour_length * np.exp(
        contour_length * (midpoint[near] - dominant)
    )
    return result


def evaluate_chapter5_wlc_propagator(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    field_coefficients: np.ndarray,
    persistence_length: float,
) -> Chapter5WLCPropagatorState:
    """Evaluate stable WLC partition factors and segment ODF modes."""

    lengths = np.asarray(lengths, dtype=float)
    field = np.asarray(field_coefficients, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(np.diff(lengths) <= 0.0):
        raise ValueError("lengths must be strictly increasing")
    expected_modes = len(basis.degrees) - 1
    if field.shape != (expected_modes,):
        raise ValueError("field_coefficients must contain every nonconstant mode")
    if np.any(~np.isfinite(field)):
        raise ValueError("field_coefficients must be finite")
    if not np.isfinite(persistence_length) or persistence_length <= 0.0:
        raise ValueError("persistence_length must be finite and positive")

    diffusion = -basis.degrees * (basis.degrees + 1.0) / (
        2.0 * persistence_length
    )
    multiplication = np.einsum(
        "k,kij->ij",
        field,
        basis.gaunt_tensors[1:],
        optimize=True,
    )
    generator = np.diag(diffusion) - multiplication
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    initial = np.zeros(len(basis.degrees), dtype=float)
    initial[0] = 1.0
    projection = eigenvectors.T @ initial
    dominant = float(eigenvalues[-1])
    transformed_perturbations = np.array(
        [
            eigenvectors.T @ (-tensor) @ eigenvectors
            for tensor in basis.gaunt_tensors
        ]
    )

    log_partitions = np.empty(len(lengths), dtype=float)
    segment_modes = np.empty(
        (len(lengths), len(basis.degrees)),
        dtype=float,
    )
    for row, contour_length in enumerate(lengths):
        shifted = np.exp(contour_length * (eigenvalues - dominant))
        scaled_partition = float(np.dot(projection * projection, shifted))
        if not np.isfinite(scaled_partition) or scaled_partition <= 0.0:
            raise ValueError("shifted WLC partition factor is not positive")
        log_partitions[row] = (
            contour_length * dominant + np.log(scaled_partition)
        )
        divided = _shifted_divided_difference(
            eigenvalues,
            float(contour_length),
            dominant,
        )
        for mode, perturbation in enumerate(transformed_perturbations):
            derivative = float(
                projection @ ((divided * perturbation) @ projection)
            )
            segment_modes[row, mode] = (
                -derivative / (scaled_partition * contour_length)
            )
    if np.any(~np.isfinite(segment_modes)):
        raise ValueError("WLC segment ODF coefficients are not finite")
    return Chapter5WLCPropagatorState(
        basis=basis,
        lengths=lengths.copy(),
        field_coefficients=field.copy(),
        persistence_length=float(persistence_length),
        generator=generator,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        log_partition_factors=log_partitions,
        segment_odf_coefficients=segment_modes,
        dominant_eigenvalue=dominant,
    )


def evaluate_chapter5_wlc_phase_residual(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    molecular_density: float,
    field_coefficients: np.ndarray,
    lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5WLCPhaseResidual:
    """Evaluate the finite modal ``(W_bar, lambda_eff)`` equations."""

    lengths = np.asarray(lengths, dtype=float)
    field = np.asarray(field_coefficients, dtype=float)
    if not np.isfinite(molecular_density) or molecular_density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if not np.isfinite(lambda_effective):
        raise ValueError("lambda_effective must be finite")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if (
        not np.isfinite(excluded_volume_scale)
        or excluded_volume_scale < 0.0
    ):
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=field,
        persistence_length=persistence_length,
    )
    log_densities = (
        -beta * stacking_energy
        - lambda_effective * lengths
        + propagator.log_partition_factors
    )
    log_tiny = float(np.log(np.finfo(float).tiny))
    log_limit = float(
        np.log(np.finfo(float).max)
        - np.log(16.0 * len(lengths) * max(1.0, float(lengths[-1])))
    )
    if np.any(log_densities < log_tiny) or np.any(log_densities > log_limit):
        raise ValueError("annealed WLC densities lie outside the safe range")
    densities = np.exp(log_densities)
    molecular_densities = lengths * densities
    actual_molecular_density = float(np.sum(molecular_densities))
    aggregate_density = float(np.sum(densities))
    total_modes = (
        molecular_densities @ propagator.segment_odf_coefficients
        / actual_molecular_density
    )
    constant_field = float(
        2.0
        * excluded_volume_scale
        * molecular_density
        * basis.onsager_eigenvalues[0]
    )
    field_residuals = (
        field
        - 2.0
        * excluded_volume_scale
        * molecular_density
        * basis.onsager_eigenvalues[1:]
        * total_modes[1:]
    )
    relative_mass = (
        actual_molecular_density - molecular_density
    ) / molecular_density
    residual_vector = np.concatenate([field_residuals, [relative_mass]])
    if np.any(~np.isfinite(residual_vector)):
        raise ValueError("WLC phase residual is not finite")
    if len(basis.degrees) > 1:
        order_parameters = (
            propagator.segment_odf_coefficients[:, 1] / np.sqrt(5.0)
        )
        total_order = float(total_modes[1] / np.sqrt(5.0))
    else:
        order_parameters = np.zeros(len(lengths), dtype=float)
        total_order = 0.0
    state = Chapter5WLCThermodynamicState(
        basis=basis,
        propagator=propagator,
        molecular_density=actual_molecular_density,
        aggregate_densities=densities,
        aggregate_density=aggregate_density,
        mean_length=actual_molecular_density / aggregate_density,
        segment_odf_coefficients=propagator.segment_odf_coefficients,
        total_segment_odf_coefficients=total_modes,
        field_coefficients=field.copy(),
        constant_field=constant_field,
        order_parameters=order_parameters,
        total_order_parameter=total_order,
        terminal_molecular_weight=float(
            molecular_densities[-1] / actual_molecular_density
        ),
    )
    return Chapter5WLCPhaseResidual(
        state=state,
        lambda_effective=float(lambda_effective),
        physical_lambda=float(lambda_effective - constant_field),
        field_residuals=field_residuals,
        relative_mass_residual=float(relative_mass),
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
    )


def _solve_wlc_damped_newton(
    initial_vector: np.ndarray,
    evaluate,
    tolerance: float,
    max_iterations: int,
    finite_difference_step: float,
):
    vector = np.asarray(initial_vector, dtype=float).copy()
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
    return vector, current, tuple(residual_history), tuple(step_history)


def solve_chapter5_wlc_phase(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
    finite_difference_step: float = 1e-5,
) -> Chapter5WLCPhaseRoot:
    """Solve the finite WLC field and annealed mass constraint together."""

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    initial = np.concatenate(
        [
            np.asarray(initial_field_coefficients, dtype=float),
            [float(initial_lambda_effective)],
        ]
    )
    expected_size = len(basis.degrees)
    if initial.shape != (expected_size,) or np.any(~np.isfinite(initial)):
        raise ValueError("initial WLC phase vector has the wrong shape")

    def evaluate(vector: np.ndarray) -> Chapter5WLCPhaseResidual:
        return evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=lengths,
            molecular_density=molecular_density,
            field_coefficients=vector[:-1],
            lambda_effective=float(vector[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
        )

    _, result, residual_history, step_history = _solve_wlc_damped_newton(
        initial_vector=initial,
        evaluate=evaluate,
        tolerance=tolerance,
        max_iterations=max_iterations,
        finite_difference_step=finite_difference_step,
    )
    residual_closed = result.max_abs_residual < tolerance
    ordered = result.state.total_order_parameter > 1e-3
    if residual_closed and ordered:
        status = "wlc_phase_converged"
    elif residual_closed:
        status = "wlc_ordered_branch_lost"
    else:
        status = "wlc_phase_not_converged"
    return Chapter5WLCPhaseRoot(
        result=result,
        residual_norm_history=residual_history,
        step_norm_history=step_history,
        iterations=len(step_history),
        converged=bool(residual_closed and ordered),
        status=status,
    )


def diagnose_chapter5_wlc_tail(
    root: Chapter5WLCPhaseRoot,
) -> Chapter5WLCTailDiagnostic:
    """Classify the infinite aggregate-length tail from the WLC spectrum."""

    if not root.converged:
        raise ValueError("a converged ordered WLC phase root is required")
    dominant = root.result.state.propagator.dominant_eigenvalue
    exponent = float(-root.result.lambda_effective + dominant)
    normalizable = exponent < 0.0
    return Chapter5WLCTailDiagnostic(
        dominant_eigenvalue=dominant,
        tail_exponent=exponent,
        terminal_molecular_weight=(
            root.result.state.terminal_molecular_weight
        ),
        normalizable=normalizable,
        status=(
            "wlc_tail_normalizable"
            if normalizable
            else "wlc_tail_non_normalizable"
        ),
    )


def evaluate_chapter5_wlc_free_energy(
    state: Chapter5WLCThermodynamicState,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
) -> Chapter5WLCFreeEnergyState:
    """Evaluate one WLC saddle free energy and its thermodynamic derivatives."""

    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if (
        not np.isfinite(excluded_volume_scale)
        or excluded_volume_scale < 0.0
    ):
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    densities = state.aggregate_densities
    lengths = state.propagator.lengths
    physical_log_partitions = (
        state.propagator.log_partition_factors
        - state.constant_field * lengths
    )
    ideal_stacking = float(
        np.dot(
            densities,
            np.log(densities) - 1.0 + beta * stacking_energy,
        )
    )
    single_chain = float(-np.dot(densities, physical_log_partitions))
    excluded = float(
        excluded_volume_scale
        * state.molecular_density**2
        * np.dot(
            state.basis.onsager_eigenvalues,
            state.total_segment_odf_coefficients**2,
        )
    )
    free_energy = ideal_stacking + single_chain - excluded
    chemical_potentials = (
        np.log(densities)
        + beta * stacking_energy
        - physical_log_partitions
    )
    return Chapter5WLCFreeEnergyState(
        state=state,
        physical_log_partition_factors=physical_log_partitions,
        ideal_stacking_free_energy_density=ideal_stacking,
        single_chain_free_energy_density=single_chain,
        excluded_free_energy_density=excluded,
        free_energy_density=free_energy,
        aggregate_chemical_potentials=chemical_potentials,
        osmotic_pressure=float(state.aggregate_density + excluded),
    )


def _evaluate_chapter5_wlc_composition_residual(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    field_coefficients: np.ndarray,
    persistence_length: float,
    excluded_volume_scale: float,
) -> Chapter5WLCCompositionResidual:
    lengths = np.asarray(lengths, dtype=float)
    densities = np.asarray(aggregate_densities, dtype=float)
    field = np.asarray(field_coefficients, dtype=float)
    if densities.shape != lengths.shape:
        raise ValueError("aggregate_densities must match lengths")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0.0):
        raise ValueError("aggregate_densities must be finite and positive")
    if (
        not np.isfinite(excluded_volume_scale)
        or excluded_volume_scale < 0.0
    ):
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=field,
        persistence_length=persistence_length,
    )
    molecular_densities = lengths * densities
    molecular_density = float(np.sum(molecular_densities))
    aggregate_density = float(np.sum(densities))
    total_modes = (
        molecular_densities @ propagator.segment_odf_coefficients
        / molecular_density
    )
    constant_field = float(
        2.0
        * excluded_volume_scale
        * molecular_density
        * basis.onsager_eigenvalues[0]
    )
    field_residuals = (
        field
        - 2.0
        * excluded_volume_scale
        * molecular_density
        * basis.onsager_eigenvalues[1:]
        * total_modes[1:]
    )
    if len(basis.degrees) > 1:
        order_parameters = (
            propagator.segment_odf_coefficients[:, 1] / np.sqrt(5.0)
        )
        total_order = float(total_modes[1] / np.sqrt(5.0))
    else:
        order_parameters = np.zeros(len(lengths), dtype=float)
        total_order = 0.0
    state = Chapter5WLCThermodynamicState(
        basis=basis,
        propagator=propagator,
        molecular_density=molecular_density,
        aggregate_densities=densities.copy(),
        aggregate_density=aggregate_density,
        mean_length=molecular_density / aggregate_density,
        segment_odf_coefficients=propagator.segment_odf_coefficients,
        total_segment_odf_coefficients=total_modes,
        field_coefficients=field.copy(),
        constant_field=constant_field,
        order_parameters=order_parameters,
        total_order_parameter=total_order,
        terminal_molecular_weight=float(
            molecular_densities[-1] / molecular_density
        ),
    )
    return Chapter5WLCCompositionResidual(
        state=state,
        field_residuals=field_residuals,
        residual_vector=field_residuals.copy(),
        max_abs_residual=float(np.max(np.abs(field_residuals))),
    )


def solve_chapter5_wlc_fixed_composition(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    initial_field_coefficients: np.ndarray,
    persistence_length: float,
    excluded_volume_scale: float,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
    finite_difference_step: float = 1e-5,
) -> Chapter5WLCCompositionRoot:
    """Solve the WLC Onsager field for prescribed aggregate densities."""

    initial = np.asarray(initial_field_coefficients, dtype=float)
    if initial.shape != (len(basis.degrees) - 1,):
        raise ValueError("initial_field_coefficients has the wrong shape")

    def evaluate(field: np.ndarray) -> Chapter5WLCCompositionResidual:
        return _evaluate_chapter5_wlc_composition_residual(
            basis=basis,
            lengths=lengths,
            aggregate_densities=aggregate_densities,
            field_coefficients=field,
            persistence_length=persistence_length,
            excluded_volume_scale=excluded_volume_scale,
        )

    _, result, residual_history, step_history = _solve_wlc_damped_newton(
        initial_vector=initial,
        evaluate=evaluate,
        tolerance=tolerance,
        max_iterations=max_iterations,
        finite_difference_step=finite_difference_step,
    )
    converged = result.max_abs_residual < tolerance
    return Chapter5WLCCompositionRoot(
        result=result,
        residual_norm_history=residual_history,
        step_norm_history=step_history,
        iterations=len(step_history),
        converged=converged,
        status=(
            "wlc_composition_converged"
            if converged
            else "wlc_composition_not_converged"
        ),
    )
