"""Even-Legendre wormlike-chain closure for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_annealed import (
    Chapter5AnnealedIsotropicState,
    evaluate_chapter5_annealed_isotropic_state,
)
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
    maier_saupe_free_energy_density: float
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


@dataclass(frozen=True)
class Chapter5WLCCoexistenceResidual:
    """Physical-multiplier-eliminated WLC I-N residual."""

    isotropic: Chapter5AnnealedIsotropicState
    nematic: Chapter5WLCPhaseRoot
    isotropic_molecular_density: float
    nematic_molecular_density: float
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    tail: Chapter5WLCTailDiagnostic


@dataclass(frozen=True)
class Chapter5WLCCoexistenceRoot:
    """Branch-preserving pressure root after multiplier elimination."""

    result: Chapter5WLCCoexistenceResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCRefinementPoint:
    """One persistence, modal-cutoff, and length-cutoff WLC result."""

    persistence_length: float
    maximum_degree: int
    length_cutoff: int
    root: Chapter5WLCCoexistenceRoot
    isotropic_mean_length: float
    nematic_mean_length: float
    terminal_molecular_weight: float
    dominant_eigenvalue: float
    isotropic_tail_exponent: float
    tail_exponent: float
    phase_residual: float
    multiplier_residual: float
    pressure_residual: float


@dataclass(frozen=True)
class Chapter5WLCRefinementScan:
    """Ordered WLC cutoff-refinement table and bounded verdict."""

    points: tuple[Chapter5WLCRefinementPoint, ...]
    finite_roots_converged: bool
    tails_normalizable: bool
    length_cutoff_converged: bool
    modal_cutoff_converged: bool
    status: str


def _orthogonal_similarity_transform(
    eigenvectors: np.ndarray,
    tensor: np.ndarray,
) -> np.ndarray:
    """Return ``V.T @ tensor @ V`` without the macOS Accelerate matmul path."""

    return np.dot(np.dot(eigenvectors.T, tensor), eigenvectors)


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


def even_legendre_gaunt_slice(
    maximum_degree: int,
    direction_degree: int,
    quadrature_points: int,
) -> np.ndarray:
    """Return one even-Legendre Gaunt multiplication matrix.

    This avoids materializing the complete cubic Gaunt tensor when only the
    first omitted angular mode is needed by a low/high response certificate.
    """

    if not isinstance(maximum_degree, (int, np.integer)):
        raise TypeError("maximum_degree must be an integer")
    if maximum_degree < 0 or maximum_degree % 2 != 0:
        raise ValueError("maximum_degree must be a nonnegative even integer")
    if not isinstance(direction_degree, (int, np.integer)):
        raise TypeError("direction_degree must be an integer")
    direction = int(direction_degree)
    if direction < 0 or direction % 2 != 0 or direction > maximum_degree:
        raise ValueError(
            "direction_degree must be even and lie in [0, maximum_degree]"
        )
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
    direction_coefficients = np.zeros(direction + 1, dtype=float)
    direction_coefficients[direction] = 1.0
    direction_values = np.sqrt(2.0 * direction + 1.0) * (
        np.polynomial.legendre.legval(
            grid.nodes,
            direction_coefficients,
        )
    )
    return np.einsum(
        "x,ix,jx,x->ij",
        direction_values,
        basis_values,
        basis_values,
        grid.weights,
        optimize=True,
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
    projection = np.dot(eigenvectors.T, initial)
    dominant = float(eigenvalues[-1])
    transformed_perturbations = np.array(
        [
            _orthogonal_similarity_transform(eigenvectors, -tensor)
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
            contracted = np.dot(divided * perturbation, projection)
            derivative = float(np.dot(projection, contracted))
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
    maier_saupe_strength: float = 0.0,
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
    if (
        not np.isfinite(maier_saupe_strength)
        or maier_saupe_strength < 0.0
    ):
        raise ValueError("maier_saupe_strength must be finite and nonnegative")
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
    if len(field_residuals) > 0:
        field_residuals[0] += (
            maier_saupe_strength
            * molecular_density
            * total_modes[1]
            / 5.0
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
    maier_saupe_strength: float = 0.0,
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
            maier_saupe_strength=maier_saupe_strength,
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
    maier_saupe_strength: float = 0.0,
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
    if (
        not np.isfinite(maier_saupe_strength)
        or maier_saupe_strength < 0.0
    ):
        raise ValueError("maier_saupe_strength must be finite and nonnegative")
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
    meanfield = float(
        -0.5
        * maier_saupe_strength
        * state.molecular_density**2
        * state.total_order_parameter**2
    )
    free_energy = ideal_stacking + single_chain - excluded - meanfield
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
        maier_saupe_free_energy_density=meanfield,
        free_energy_density=free_energy,
        aggregate_chemical_potentials=chemical_potentials,
        osmotic_pressure=float(
            state.aggregate_density + excluded + meanfield
        ),
    )


def _evaluate_chapter5_wlc_composition_residual(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    field_coefficients: np.ndarray,
    persistence_length: float,
    excluded_volume_scale: float,
    maier_saupe_strength: float = 0.0,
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
    if (
        not np.isfinite(maier_saupe_strength)
        or maier_saupe_strength < 0.0
    ):
        raise ValueError("maier_saupe_strength must be finite and nonnegative")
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
    if len(field_residuals) > 0:
        field_residuals[0] += (
            maier_saupe_strength
            * molecular_density
            * total_modes[1]
            / 5.0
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
    maier_saupe_strength: float = 0.0,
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
            maier_saupe_strength=maier_saupe_strength,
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


def _solve_wlc_isotropic_density_for_physical_lambda(
    basis: Chapter5WLCBasis,
    length_cutoff: int,
    target_physical_lambda: float,
    initial_molecular_density: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    azimuth_points: int,
) -> Chapter5AnnealedIsotropicState:
    lengths = np.arange(1, length_cutoff + 1, dtype=float)

    def physical_lambda_at(density: float) -> float:
        target_log_mass = float(np.log(density))

        def log_mass(log_ratio: float) -> float:
            terms = (
                np.log(lengths)
                - beta * stacking_energy
                + log_ratio * lengths
            )
            shift = float(np.max(terms))
            return float(shift + np.log(np.sum(np.exp(terms - shift))))

        lower_log_ratio = -1000.0
        upper_log_ratio = 10.0
        for _ in range(200):
            midpoint = 0.5 * (lower_log_ratio + upper_log_ratio)
            if log_mass(midpoint) > target_log_mass:
                upper_log_ratio = midpoint
            else:
                lower_log_ratio = midpoint
        log_ratio = 0.5 * (lower_log_ratio + upper_log_ratio)
        constant_field = (
            2.0
            * excluded_volume_scale
            * density
            * basis.onsager_eigenvalues[0]
        )
        return float(-log_ratio - constant_field)

    lower_density = min(1e-10, 0.01 * initial_molecular_density)
    upper_density = max(1.0, initial_molecular_density)
    lower_residual = (
        physical_lambda_at(lower_density) - target_physical_lambda
    )
    upper_residual = (
        physical_lambda_at(upper_density) - target_physical_lambda
    )
    while lower_residual < 0.0:
        lower_density *= 0.1
        lower_residual = (
            physical_lambda_at(lower_density) - target_physical_lambda
        )
    while upper_residual > 0.0:
        upper_density *= 2.0
        if upper_density > 1e6:
            raise RuntimeError("could not bracket isotropic WLC multiplier")
        upper_residual = (
            physical_lambda_at(upper_density) - target_physical_lambda
        )
    for _ in range(120):
        midpoint_density = 0.5 * (lower_density + upper_density)
        residual = (
            physical_lambda_at(midpoint_density) - target_physical_lambda
        )
        if abs(residual) < 1e-12:
            lower_density = midpoint_density
            upper_density = midpoint_density
            break
        if residual > 0.0:
            lower_density = midpoint_density
        else:
            upper_density = midpoint_density
    return evaluate_chapter5_annealed_isotropic_state(
        grid=basis.grid,
        molecular_density=0.5 * (lower_density + upper_density),
        length_cutoff=length_cutoff,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )


def evaluate_chapter5_wlc_coexistence_point(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    nematic_molecular_density: float,
    initial_isotropic_molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    phase_tolerance: float = 1e-8,
    phase_max_iterations: int = 50,
    finite_difference_step: float = 1e-5,
    azimuth_points: int = 192,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCCoexistenceResidual:
    """Solve one WLC nematic and eliminate physical multiplier equality."""

    lengths = np.asarray(lengths, dtype=float)
    nematic = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=lengths,
        molecular_density=nematic_molecular_density,
        initial_field_coefficients=initial_field_coefficients,
        initial_lambda_effective=initial_lambda_effective,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
        tolerance=phase_tolerance,
        max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
        maier_saupe_strength=maier_saupe_strength,
    )
    if not nematic.converged:
        raise RuntimeError("WLC ordered phase did not converge")
    isotropic = _solve_wlc_isotropic_density_for_physical_lambda(
        basis=basis,
        length_cutoff=len(lengths),
        target_physical_lambda=nematic.result.physical_lambda,
        initial_molecular_density=initial_isotropic_molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        state=nematic.result.state,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        maier_saupe_strength=maier_saupe_strength,
    )
    multiplier = isotropic.beta_lambda_1 - nematic.result.physical_lambda
    pressure = isotropic.functional.osmotic_pressure - ledger.osmotic_pressure
    vector = np.array([multiplier, pressure], dtype=float)
    return Chapter5WLCCoexistenceResidual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_molecular_density=isotropic.functional.molecular_density,
        nematic_molecular_density=float(nematic_molecular_density),
        multiplier_residual=float(multiplier),
        pressure_residual=float(pressure),
        residual_vector=vector,
        max_abs_residual=float(np.max(np.abs(vector))),
        tail=diagnose_chapter5_wlc_tail(nematic),
    )


def solve_chapter5_wlc_coexistence(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 50,
    coexistence_max_iterations: int = 30,
    finite_difference_step: float = 1e-5,
    azimuth_points: int = 192,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCCoexistenceRoot:
    """Solve finite-cutoff WLC I-N coexistence on the ordered branch."""

    if not np.isfinite(coexistence_tolerance) or coexistence_tolerance <= 0.0:
        raise ValueError("coexistence_tolerance must be finite and positive")
    if coexistence_max_iterations < 1:
        raise ValueError("coexistence_max_iterations must be positive")
    lengths = np.asarray(lengths, dtype=float)

    def evaluate(
        nematic_density: float,
        isotropic_density_seed: float,
        field_seed: np.ndarray,
        lambda_seed: float,
    ) -> Chapter5WLCCoexistenceResidual:
        point = evaluate_chapter5_wlc_coexistence_point(
            basis=basis,
            lengths=lengths,
            nematic_molecular_density=nematic_density,
            initial_isotropic_molecular_density=isotropic_density_seed,
            initial_field_coefficients=field_seed,
            initial_lambda_effective=lambda_seed,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            phase_tolerance=phase_tolerance,
            phase_max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
            maier_saupe_strength=maier_saupe_strength,
        )
        if abs(point.nematic.result.state.total_order_parameter) <= 1e-4:
            raise RuntimeError("WLC ordered branch was lost")
        return point

    current = evaluate(
        nematic_density=initial_nematic_molecular_density,
        isotropic_density_seed=initial_isotropic_molecular_density,
        field_seed=np.asarray(initial_field_coefficients, dtype=float),
        lambda_seed=initial_lambda_effective,
    )
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    best = current
    bracket: tuple[
        Chapter5WLCCoexistenceResidual,
        Chapter5WLCCoexistenceResidual,
    ] | None = None
    branch_lost = False

    if current.max_abs_residual >= coexistence_tolerance:
        direction = 0.94 if current.pressure_residual < 0.0 else 1.06
        previous = current
        for _ in range(max(20, coexistence_max_iterations)):
            state = previous.nematic.result
            candidate_density = previous.nematic_molecular_density * direction
            try:
                candidate = evaluate(
                    nematic_density=candidate_density,
                    isotropic_density_seed=previous.isotropic_molecular_density,
                    field_seed=state.state.field_coefficients,
                    lambda_seed=state.lambda_effective,
                )
            except RuntimeError:
                branch_lost = True
                break
            step_history.append(abs(np.log(direction)))
            residual_history.append(candidate.max_abs_residual)
            if abs(candidate.pressure_residual) < abs(best.pressure_residual):
                best = candidate
            if previous.pressure_residual * candidate.pressure_residual <= 0.0:
                bracket = (previous, candidate)
                break
            previous = candidate

    if bracket is not None:
        lower, upper = sorted(
            bracket,
            key=lambda point: point.nematic_molecular_density,
        )
        for _ in range(max(60, 2 * coexistence_max_iterations)):
            midpoint_density = float(
                np.sqrt(
                    lower.nematic_molecular_density
                    * upper.nematic_molecular_density
                )
            )
            lower_distance = abs(
                np.log(midpoint_density / lower.nematic_molecular_density)
            )
            upper_distance = abs(
                np.log(upper.nematic_molecular_density / midpoint_density)
            )
            seed = lower if lower_distance <= upper_distance else upper
            seed_state = seed.nematic.result
            try:
                midpoint = evaluate(
                    nematic_density=midpoint_density,
                    isotropic_density_seed=seed.isotropic_molecular_density,
                    field_seed=seed_state.state.field_coefficients,
                    lambda_seed=seed_state.lambda_effective,
                )
            except RuntimeError:
                branch_lost = True
                break
            step_history.append(
                abs(
                    np.log(
                        upper.nematic_molecular_density
                        / lower.nematic_molecular_density
                    )
                )
            )
            residual_history.append(midpoint.max_abs_residual)
            if abs(midpoint.pressure_residual) < abs(best.pressure_residual):
                best = midpoint
            if midpoint.max_abs_residual < coexistence_tolerance:
                best = midpoint
                break
            if lower.pressure_residual * midpoint.pressure_residual <= 0.0:
                upper = midpoint
            else:
                lower = midpoint

    finite_root_converged = bool(
        best.nematic.converged
        and best.max_abs_residual < coexistence_tolerance
        and best.isotropic_molecular_density < best.nematic_molecular_density
    )
    isotropic_tail_normalizable = bool(
        0.0 < best.isotropic.geometric_ratio < 1.0
    )
    tails_normalizable = bool(
        isotropic_tail_normalizable and best.tail.normalizable
    )
    if finite_root_converged and not tails_normalizable:
        status = "wlc_tail_non_normalizable"
    elif finite_root_converged:
        status = "wlc_binodal_converged"
    elif branch_lost:
        status = "wlc_ordered_branch_lost"
    else:
        status = "wlc_coexistence_not_converged"
    return Chapter5WLCCoexistenceRoot(
        result=best,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        # ``converged`` denotes closure of the finite algebraic root. Tail
        # normalizability remains a separate physical acceptance gate because
        # fixed-support benchmarks (for example monodisperse rods) have no
        # inferred infinite annealed tail.
        converged=finite_root_converged,
        status=status,
    )


def chapter5_wlc_nematic_fraction(
    root: Chapter5WLCCoexistenceRoot,
    total_molecular_density: float,
) -> float:
    """Return the nematic fraction from the molecular-density lever rule."""

    rho_i = root.result.isotropic_molecular_density
    rho_n = root.result.nematic_molecular_density
    if rho_n <= rho_i:
        raise ValueError("nematic coexistence density must exceed isotropic density")
    fraction = (float(total_molecular_density) - rho_i) / (rho_n - rho_i)
    if fraction < -1e-12 or fraction > 1.0 + 1e-12:
        raise ValueError("total molecular density lies outside the coexistence tie line")
    return float(np.clip(fraction, 0.0, 1.0))


def _relative_change(left: float, right: float) -> float:
    scale = max(abs(left), abs(right), 1e-12)
    return abs(left - right) / scale


def scan_chapter5_wlc_refinement(
    persistence_lengths: tuple[float, ...],
    maximum_degrees: tuple[int, ...],
    length_cutoffs: tuple[int, ...],
    quadrature_points: int,
    azimuth_points: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 50,
    coexistence_max_iterations: int = 30,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCRefinementScan:
    """Continue WLC coexistence across persistence, modal, and length cutoffs."""

    if not persistence_lengths or not maximum_degrees or not length_cutoffs:
        raise ValueError("all WLC refinement axes must be nonempty")
    if any(value <= 0.0 for value in persistence_lengths):
        raise ValueError("persistence lengths must be positive")
    if any(value < 2 or value % 2 for value in maximum_degrees):
        raise ValueError("maximum degrees must be positive and even")
    if any(value < 1 for value in length_cutoffs):
        raise ValueError("length cutoffs must be positive")

    points: list[Chapter5WLCRefinementPoint] = []
    previous_persistence: dict[
        tuple[int, int], Chapter5WLCRefinementPoint
    ] = {}
    for persistence_length in persistence_lengths:
        current_persistence: dict[
            tuple[int, int], Chapter5WLCRefinementPoint
        ] = {}
        for degree_index, maximum_degree in enumerate(maximum_degrees):
            basis = even_legendre_wlc_basis(
                maximum_degree=maximum_degree,
                quadrature_points=quadrature_points,
            )
            previous_length: Chapter5WLCRefinementPoint | None = None
            for length_cutoff in length_cutoffs:
                seed = previous_persistence.get((maximum_degree, length_cutoff))
                if seed is None and degree_index > 0:
                    seed = current_persistence.get(
                        (maximum_degrees[degree_index - 1], length_cutoff)
                    )
                if seed is None:
                    seed = previous_length

                mode_count = len(basis.degrees) - 1
                field_seed = np.zeros(mode_count, dtype=float)
                field_seed[: min(4, mode_count)] = np.array(
                    [-1.5, 0.15, -0.03, 0.006],
                    dtype=float,
                )[: min(4, mode_count)]
                isotropic_seed = initial_isotropic_molecular_density
                nematic_seed = initial_nematic_molecular_density
                lambda_seed = 2.0
                if seed is not None:
                    seed_state = seed.root.result.nematic.result
                    old_field = seed_state.state.field_coefficients
                    field_seed[: min(mode_count, len(old_field))] = old_field[
                        : min(mode_count, len(old_field))
                    ]
                    isotropic_seed = (
                        seed.root.result.isotropic_molecular_density
                    )
                    nematic_seed = seed.root.result.nematic_molecular_density
                    lambda_seed = seed_state.lambda_effective

                root = solve_chapter5_wlc_coexistence(
                    basis=basis,
                    lengths=np.arange(1, length_cutoff + 1, dtype=float),
                    initial_isotropic_molecular_density=isotropic_seed,
                    initial_nematic_molecular_density=nematic_seed,
                    initial_field_coefficients=field_seed,
                    initial_lambda_effective=lambda_seed,
                    beta=beta,
                    stacking_energy=stacking_energy,
                    excluded_volume_scale=excluded_volume_scale,
                    persistence_length=persistence_length,
                    phase_tolerance=phase_tolerance,
                    coexistence_tolerance=coexistence_tolerance,
                    phase_max_iterations=phase_max_iterations,
                    coexistence_max_iterations=coexistence_max_iterations,
                    finite_difference_step=finite_difference_step,
                    azimuth_points=azimuth_points,
                    maier_saupe_strength=maier_saupe_strength,
                )
                result = root.result
                phase = result.nematic.result
                isotropic_mean = (
                    result.isotropic_molecular_density
                    / result.isotropic.functional.aggregate_density
                )
                point = Chapter5WLCRefinementPoint(
                    persistence_length=float(persistence_length),
                    maximum_degree=int(maximum_degree),
                    length_cutoff=int(length_cutoff),
                    root=root,
                    isotropic_mean_length=float(isotropic_mean),
                    nematic_mean_length=phase.state.mean_length,
                    terminal_molecular_weight=(
                        phase.state.terminal_molecular_weight
                    ),
                    dominant_eigenvalue=result.tail.dominant_eigenvalue,
                    isotropic_tail_exponent=float(
                        np.log(result.isotropic.geometric_ratio)
                    ),
                    tail_exponent=result.tail.tail_exponent,
                    phase_residual=phase.max_abs_residual,
                    multiplier_residual=abs(result.multiplier_residual),
                    pressure_residual=abs(result.pressure_residual),
                )
                points.append(point)
                current_persistence[(maximum_degree, length_cutoff)] = point
                previous_length = point
        previous_persistence = current_persistence

    finite_roots = all(
        point.root.result.nematic.converged
        and point.root.result.max_abs_residual < coexistence_tolerance
        and point.root.result.isotropic_molecular_density
        < point.root.result.nematic_molecular_density
        for point in points
    )
    tails = all(
        point.isotropic_tail_exponent < 0.0 and point.tail_exponent < 0.0
        for point in points
    )
    length_converged = len(length_cutoffs) >= 2
    if length_converged:
        for persistence_length in persistence_lengths:
            selected = [
                point
                for point in points
                if point.persistence_length == persistence_length
                and point.maximum_degree == maximum_degrees[-1]
            ]
            left, right = selected[-2:]
            changes = (
                _relative_change(
                    left.root.result.isotropic_molecular_density,
                    right.root.result.isotropic_molecular_density,
                ),
                _relative_change(
                    left.root.result.nematic_molecular_density,
                    right.root.result.nematic_molecular_density,
                ),
                _relative_change(
                    left.isotropic_mean_length,
                    right.isotropic_mean_length,
                ),
                _relative_change(
                    left.nematic_mean_length,
                    right.nematic_mean_length,
                ),
            )
            length_converged = bool(
                length_converged
                and right.terminal_molecular_weight < 1e-4
                and max(changes) < 1e-3
            )

    modal_converged = len(maximum_degrees) >= 2
    if modal_converged:
        for persistence_length in persistence_lengths:
            selected = [
                point
                for point in points
                if point.persistence_length == persistence_length
                and point.length_cutoff == length_cutoffs[-1]
                and point.maximum_degree in maximum_degrees[-2:]
            ]
            left, right = selected
            changes = (
                _relative_change(
                    left.root.result.isotropic_molecular_density,
                    right.root.result.isotropic_molecular_density,
                ),
                _relative_change(
                    left.root.result.nematic_molecular_density,
                    right.root.result.nematic_molecular_density,
                ),
                _relative_change(
                    left.isotropic_mean_length,
                    right.isotropic_mean_length,
                ),
                _relative_change(
                    left.nematic_mean_length,
                    right.nematic_mean_length,
                ),
            )
            modal_converged = bool(
                modal_converged and max(changes) < 1e-3
            )

    if not finite_roots:
        status = "wlc_coexistence_not_converged"
    elif not tails:
        status = "wlc_tail_non_normalizable"
    elif not length_converged:
        status = "wlc_length_cutoff_not_converged"
    elif not modal_converged:
        status = "wlc_modal_cutoff_not_converged"
    else:
        status = "wlc_binodal_converged"
    return Chapter5WLCRefinementScan(
        points=tuple(points),
        finite_roots_converged=finite_roots,
        tails_normalizable=tails,
        length_cutoff_converged=length_converged,
        modal_cutoff_converged=modal_converged,
        status=status,
    )
