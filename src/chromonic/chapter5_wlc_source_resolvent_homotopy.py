"""Differential response of the Chapter 5 source-driven reduced resolvent."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from chromonic.chapter5_wlc_nonlinear_harmonic_resolvent import (
    evaluate_chapter5_wlc_source_resolvent_vector,
)

__all__ = [
    "Chapter5WLCSourceResolventHomotopy",
    "Chapter5WLCSourceResolventResponse",
    "chapter5_wlc_source_resolvent_homotopy_evidence_status",
    "chapter5_wlc_source_resolvent_response_evidence_status",
    "evaluate_chapter5_wlc_source_resolvent_response",
    "integrate_chapter5_wlc_source_resolvent_homotopy",
]


@dataclass(frozen=True)
class Chapter5WLCSourceResolventResponse:
    """Exact finite-matrix derivative of the normalized source resolvent."""

    source_state_count: int
    dominant_index: int
    generator: np.ndarray
    direction: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    dominant_vector: np.ndarray
    subdominant_vector: np.ndarray
    source_projection: float
    dominant_gap: float
    subdominant_spacing: float
    reduced_resolvent: np.ndarray
    reduced_vector: np.ndarray
    source_vector: np.ndarray
    dominant_eigenvalue_derivative: float
    dominant_vector_derivative: np.ndarray
    source_projection_derivative: float
    dominant_gap_derivative: float
    reduced_vector_derivative: np.ndarray
    gap_component: np.ndarray
    overlap_component: np.ndarray
    deformation_component: np.ndarray
    source_vector_derivative: np.ndarray
    generator_symmetry_defect: float
    direction_symmetry_defect: float
    eigenvector_orthogonality_defect: float
    eigenpair_residual: float
    reduced_equation_defect: float
    reduced_orthogonality_defect: float
    dominant_tangent_defect: float
    derivative_equation_defect: float
    derivative_constraint_defect: float
    component_sum_defect: float
    source_vector_reconstruction_defect: float
    spectral_budget: float
    identity_budget: float
    evidence_label: str
    status: str


@dataclass(frozen=True)
class Chapter5WLCSourceResolventHomotopy:
    """Refined integral of the exact source-resolvent differential response."""

    source_state_count: int
    lower_order: int
    upper_order: int
    harmonic_generator: np.ndarray
    nonlinear_generator: np.ndarray
    direction: np.ndarray
    harmonic_vector: np.ndarray
    nonlinear_vector: np.ndarray
    endpoint_difference: np.ndarray
    endpoint_vector_gap: float
    lower_gap_integral: np.ndarray
    lower_overlap_integral: np.ndarray
    lower_deformation_integral: np.ndarray
    gap_integral: np.ndarray
    overlap_integral: np.ndarray
    deformation_integral: np.ndarray
    reconstructed_difference: np.ndarray
    gap_projection: float
    overlap_projection: float
    deformation_projection: float
    gap_relative_norm: float
    overlap_relative_norm: float
    deformation_relative_norm: float
    reconstruction_absolute_defect: float
    reconstruction_relative_defect: float
    quadrature_absolute_difference: float
    quadrature_relative_difference: float
    minimum_dominant_gap: float
    minimum_subdominant_spacing: float
    minimum_source_projection_squared: float
    reconstruction_tolerance: float
    relative_tolerance: float
    evidence_label: str
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _trace_center(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove the scalar gauge that cannot affect a source resolvent."""

    shift = float(np.trace(matrix) / len(matrix))
    return matrix - shift * np.eye(len(matrix)), shift


def chapter5_wlc_source_resolvent_response_evidence_status(
    result: Chapter5WLCSourceResolventResponse,
) -> str:
    """Recompute a local source-resolvent response certificate fail-closed."""

    if not isinstance(result, Chapter5WLCSourceResolventResponse):
        raise TypeError("result must be a Chapter5WLCSourceResolventResponse")
    scalar_fields = (
        "source_projection",
        "dominant_gap",
        "subdominant_spacing",
        "dominant_eigenvalue_derivative",
        "source_projection_derivative",
        "dominant_gap_derivative",
        "generator_symmetry_defect",
        "direction_symmetry_defect",
        "eigenvector_orthogonality_defect",
        "eigenpair_residual",
        "reduced_equation_defect",
        "reduced_orthogonality_defect",
        "dominant_tangent_defect",
        "derivative_equation_defect",
        "derivative_constraint_defect",
        "component_sum_defect",
        "source_vector_reconstruction_defect",
        "spectral_budget",
        "identity_budget",
    )
    array_fields = (
        "generator",
        "direction",
        "eigenvalues",
        "eigenvectors",
        "dominant_vector",
        "subdominant_vector",
        "reduced_resolvent",
        "reduced_vector",
        "source_vector",
        "dominant_vector_derivative",
        "reduced_vector_derivative",
        "gap_component",
        "overlap_component",
        "deformation_component",
        "source_vector_derivative",
    )
    scalars = tuple(float(getattr(result, name)) for name in scalar_fields)
    arrays = tuple(np.asarray(getattr(result, name), dtype=float) for name in array_fields)
    if any(not np.isfinite(value) for value in scalars):
        return "nonfinite"
    if any(np.any(~np.isfinite(values)) for values in arrays):
        return "returned_data_not_closed"
    with np.errstate(over="ignore", invalid="ignore"):
        norms = tuple(float(np.linalg.norm(values)) for values in arrays)
    if any(not np.isfinite(value) for value in norms):
        return "returned_data_not_closed"
    try:
        expected = evaluate_chapter5_wlc_source_resolvent_response(
            result.generator,
            result.direction,
        )
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return "source_not_closed"
    if (
        result.source_state_count != expected.source_state_count
        or result.dominant_index != expected.dominant_index
    ):
        return "returned_data_not_closed"
    tolerance = float(max(expected.identity_budget, expected.spectral_budget))
    scalar_defects = tuple(
        abs(float(getattr(result, name)) - float(getattr(expected, name)))
        for name in scalar_fields
    )
    array_defects = tuple(
        float(
            np.linalg.norm(
                np.asarray(getattr(result, name), dtype=float)
                - np.asarray(getattr(expected, name), dtype=float)
            )
        )
        for name in array_fields
    )
    if any(
        not np.isfinite(value)
        for value in (*scalar_defects, *array_defects, tolerance)
    ):
        return "returned_data_not_closed"
    if any(value > tolerance for value in (*scalar_defects, *array_defects)):
        return "derived_identity_not_closed"
    if (
        result.evidence_label != "finite_modal_differential_identity"
        or result.status != "closed"
    ):
        return "source_not_closed"
    return "closed"


def evaluate_chapter5_wlc_source_resolvent_response(
    generator: np.ndarray,
    direction: np.ndarray,
) -> Chapter5WLCSourceResolventResponse:
    """Evaluate the exact derivative along ``A(s)=A+sD`` at ``s=0``."""

    matrix = np.asarray(generator, dtype=float)
    perturbation = np.asarray(direction, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] < 3
    ):
        raise ValueError("generator must be square with at least three states")
    count = len(matrix)
    if perturbation.shape != matrix.shape:
        raise ValueError("direction must have the generator shape")
    if np.any(~np.isfinite(matrix)) or np.any(~np.isfinite(perturbation)):
        raise ValueError("generator and direction must be finite")
    centered_matrix, matrix_shift = _trace_center(matrix)
    centered_perturbation, perturbation_shift = _trace_center(perturbation)
    matrix_scale = max(
        1.0,
        float(np.linalg.norm(centered_matrix, ord=2)),
        float(np.linalg.norm(centered_perturbation, ord=2)),
    )
    spectral_budget = float(
        2048.0 * np.finfo(float).eps * max(1, count**3) * matrix_scale
    )
    generator_symmetry_defect = float(
        np.linalg.norm(matrix - matrix.T, ord=2)
    )
    direction_symmetry_defect = float(
        np.linalg.norm(perturbation - perturbation.T, ord=2)
    )
    if max(generator_symmetry_defect, direction_symmetry_defect) > spectral_budget:
        raise ValueError("generator and direction must be symmetric")

    centered_eigenvalues, eigenvectors = np.linalg.eigh(centered_matrix)
    eigenvalues = centered_eigenvalues + matrix_shift
    dominant_index = count - 1
    dominant = np.array(eigenvectors[:, dominant_index], copy=True)
    source_projection = float(dominant[0])
    if source_projection < 0.0:
        dominant = -dominant
        eigenvectors[:, dominant_index] *= -1.0
        source_projection = -source_projection
    dominant_gap = float(centered_eigenvalues[-1] - centered_eigenvalues[-2])
    subdominant_spacing = float(
        centered_eigenvalues[-2] - centered_eigenvalues[-3]
    )
    if (
        dominant_gap <= spectral_budget
        or subdominant_spacing <= spectral_budget
        or source_projection <= spectral_budget
    ):
        raise ValueError("dominant spectrum and source projection must be resolved")

    gaps = centered_eigenvalues[-1] - centered_eigenvalues[:-1]
    reduced_resolvent = (
        eigenvectors[:, :-1] / gaps[None, :]
    ) @ eigenvectors[:, :-1].T
    reduced_vector = reduced_resolvent[:, 0]
    subdominant = eigenvectors[:, -2]
    centered_lambda_derivative = float(
        dominant @ centered_perturbation @ dominant
    )
    lambda_derivative = centered_lambda_derivative + perturbation_shift
    dominant_vector_derivative = reduced_resolvent @ (
        centered_perturbation @ dominant
    )
    projection_derivative = float(dominant_vector_derivative[0])
    gap_derivative = float(
        centered_lambda_derivative
        - subdominant @ centered_perturbation @ subdominant
    )
    reduced_vector_derivative = (
        reduced_resolvent
        @ (
            (
                centered_perturbation
                - centered_lambda_derivative * np.eye(count)
            )
            @ reduced_vector
            - source_projection * dominant_vector_derivative
        )
        - dominant
        * float(dominant_vector_derivative @ reduced_vector)
    )
    source_vector = dominant_gap * reduced_vector / source_projection
    gap_component = gap_derivative * source_vector / dominant_gap
    overlap_component = -projection_derivative * source_vector / source_projection
    deformation_component = (
        dominant_gap * reduced_vector_derivative / source_projection
    )
    source_vector_derivative = (
        gap_component + overlap_component + deformation_component
    )

    eigenvector_orthogonality_defect = float(
        np.linalg.norm(eigenvectors.T @ eigenvectors - np.eye(count), ord=2)
    )
    eigenpair_residual = float(
        np.linalg.norm(
            centered_matrix @ eigenvectors
            - eigenvectors * centered_eigenvalues[None, :],
            ord=2,
        )
    )
    shifted = centered_eigenvalues[-1] * np.eye(count) - centered_matrix
    source = np.zeros(count)
    source[0] = 1.0
    reduced_rhs = source - source_projection * dominant
    reduced_equation_defect = float(
        np.linalg.norm(shifted @ reduced_vector - reduced_rhs)
    )
    reduced_orthogonality_defect = float(abs(dominant @ reduced_vector))
    dominant_tangent_defect = float(abs(dominant @ dominant_vector_derivative))
    derivative_rhs = (
        (
            centered_perturbation
            - centered_lambda_derivative * np.eye(count)
        )
        @ reduced_vector
        - projection_derivative * dominant
        - source_projection * dominant_vector_derivative
    )
    derivative_equation_defect = float(
        np.linalg.norm(shifted @ reduced_vector_derivative - derivative_rhs)
    )
    derivative_constraint_defect = float(
        abs(
            dominant @ reduced_vector_derivative
            + dominant_vector_derivative @ reduced_vector
        )
    )
    component_sum_defect = float(
        np.linalg.norm(
            source_vector_derivative
            - gap_component
            - overlap_component
            - deformation_component
        )
    )
    direct = evaluate_chapter5_wlc_source_resolvent_vector(
        centered_eigenvalues,
        eigenvectors,
    )
    source_vector_reconstruction_defect = float(
        np.linalg.norm(source_vector - direct.vector)
    )
    identity_scale = max(
        matrix_scale,
        1.0,
        float(np.linalg.norm(reduced_resolvent, ord=2)),
        float(np.linalg.norm(reduced_vector)),
        float(np.linalg.norm(reduced_vector_derivative)),
        float(np.linalg.norm(source_vector)),
        float(np.linalg.norm(source_vector_derivative)),
    )
    identity_budget = float(
        4096.0 * np.finfo(float).eps * max(1, count**3) * identity_scale
    )
    diagnostics = (
        generator_symmetry_defect,
        direction_symmetry_defect,
        eigenvector_orthogonality_defect,
        eigenpair_residual,
        reduced_equation_defect,
        reduced_orthogonality_defect,
        dominant_tangent_defect,
        derivative_equation_defect,
        derivative_constraint_defect,
        component_sum_defect,
        source_vector_reconstruction_defect,
        spectral_budget,
        identity_budget,
    )
    arrays = (
        eigenvalues,
        eigenvectors,
        dominant,
        subdominant,
        reduced_resolvent,
        reduced_vector,
        source_vector,
        dominant_vector_derivative,
        reduced_vector_derivative,
        gap_component,
        overlap_component,
        deformation_component,
        source_vector_derivative,
    )
    if any(not np.isfinite(value) for value in diagnostics) or any(
        np.any(~np.isfinite(values)) for values in arrays
    ):
        raise ValueError("source-resolvent response diagnostics must be finite")
    if max(
        eigenvector_orthogonality_defect,
        eigenpair_residual,
        reduced_equation_defect,
        reduced_orthogonality_defect,
        dominant_tangent_defect,
        derivative_equation_defect,
        derivative_constraint_defect,
        component_sum_defect,
        source_vector_reconstruction_defect,
    ) > identity_budget:
        raise ValueError("source-resolvent differential identities did not close")

    return Chapter5WLCSourceResolventResponse(
        source_state_count=count,
        dominant_index=dominant_index,
        generator=_readonly(matrix),
        direction=_readonly(perturbation),
        eigenvalues=_readonly(eigenvalues),
        eigenvectors=_readonly(eigenvectors),
        dominant_vector=_readonly(dominant),
        subdominant_vector=_readonly(subdominant),
        source_projection=source_projection,
        dominant_gap=dominant_gap,
        subdominant_spacing=subdominant_spacing,
        reduced_resolvent=_readonly(reduced_resolvent),
        reduced_vector=_readonly(reduced_vector),
        source_vector=_readonly(source_vector),
        dominant_eigenvalue_derivative=lambda_derivative,
        dominant_vector_derivative=_readonly(dominant_vector_derivative),
        source_projection_derivative=projection_derivative,
        dominant_gap_derivative=gap_derivative,
        reduced_vector_derivative=_readonly(reduced_vector_derivative),
        gap_component=_readonly(gap_component),
        overlap_component=_readonly(overlap_component),
        deformation_component=_readonly(deformation_component),
        source_vector_derivative=_readonly(source_vector_derivative),
        generator_symmetry_defect=generator_symmetry_defect,
        direction_symmetry_defect=direction_symmetry_defect,
        eigenvector_orthogonality_defect=eigenvector_orthogonality_defect,
        eigenpair_residual=eigenpair_residual,
        reduced_equation_defect=reduced_equation_defect,
        reduced_orthogonality_defect=reduced_orthogonality_defect,
        dominant_tangent_defect=dominant_tangent_defect,
        derivative_equation_defect=derivative_equation_defect,
        derivative_constraint_defect=derivative_constraint_defect,
        component_sum_defect=component_sum_defect,
        source_vector_reconstruction_defect=source_vector_reconstruction_defect,
        spectral_budget=spectral_budget,
        identity_budget=identity_budget,
        evidence_label="finite_modal_differential_identity",
        status="closed",
    )


def _quadrature_order(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer at least 4")
    order = int(value)
    if order < 4:
        raise ValueError(f"{name} must be an integer at least 4")
    return order


def _integrate_response_components(
    harmonic: np.ndarray,
    direction: np.ndarray,
    order: int,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float, float, float]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    parameters = 0.5 * (nodes + 1.0)
    mapped_weights = 0.5 * weights
    count = len(harmonic)
    integrals = [np.zeros(count), np.zeros(count), np.zeros(count)]
    minimum_gap = float("inf")
    minimum_subdominant = float("inf")
    minimum_projection_squared = float("inf")
    for parameter, weight in zip(parameters, mapped_weights):
        response = evaluate_chapter5_wlc_source_resolvent_response(
            harmonic + parameter * direction,
            direction,
        )
        for target, values in zip(
            integrals,
            (
                response.gap_component,
                response.overlap_component,
                response.deformation_component,
            ),
        ):
            target += weight * values
        minimum_gap = min(minimum_gap, response.dominant_gap)
        minimum_subdominant = min(
            minimum_subdominant,
            response.subdominant_spacing,
        )
        minimum_projection_squared = min(
            minimum_projection_squared,
            response.source_projection**2,
        )
    return (
        (integrals[0], integrals[1], integrals[2]),
        float(minimum_gap),
        float(minimum_subdominant),
        float(minimum_projection_squared),
    )


def integrate_chapter5_wlc_source_resolvent_homotopy(
    harmonic_generator: np.ndarray,
    nonlinear_generator: np.ndarray,
    lower_order: int = 24,
    upper_order: int = 48,
) -> Chapter5WLCSourceResolventHomotopy:
    """Integrate the exact response along the affine endpoint homotopy."""

    harmonic = np.asarray(harmonic_generator, dtype=float)
    nonlinear = np.asarray(nonlinear_generator, dtype=float)
    if (
        harmonic.ndim != 2
        or harmonic.shape[0] != harmonic.shape[1]
        or harmonic.shape[0] < 3
    ):
        raise ValueError("harmonic_generator must be square with at least three states")
    if nonlinear.shape != harmonic.shape:
        raise ValueError("nonlinear_generator must have the harmonic shape")
    if np.any(~np.isfinite(harmonic)) or np.any(~np.isfinite(nonlinear)):
        raise ValueError("homotopy endpoint generators must be finite")
    lower = _quadrature_order(lower_order, "lower_order")
    upper = _quadrature_order(upper_order, "upper_order")
    if lower >= upper:
        raise ValueError("lower_order must be smaller than upper_order")
    direction = nonlinear - harmonic
    centered_harmonic, _ = _trace_center(harmonic)
    centered_nonlinear, _ = _trace_center(nonlinear)
    centered_direction = centered_nonlinear - centered_harmonic
    harmonic_response = evaluate_chapter5_wlc_source_resolvent_response(
        centered_harmonic,
        centered_direction,
    )
    nonlinear_response = evaluate_chapter5_wlc_source_resolvent_response(
        centered_nonlinear,
        centered_direction,
    )
    harmonic_vector = np.asarray(harmonic_response.source_vector)
    nonlinear_vector = np.asarray(nonlinear_response.source_vector)
    endpoint_difference = nonlinear_vector - harmonic_vector
    endpoint_gap = float(np.linalg.norm(endpoint_difference))
    if not np.isfinite(endpoint_gap) or endpoint_gap <= 0.0:
        raise ValueError("homotopy endpoint source vectors must be distinct")

    lower_values, lower_gap, lower_subdominant, lower_projection = (
        _integrate_response_components(
            centered_harmonic,
            centered_direction,
            lower,
        )
    )
    upper_values, upper_gap, upper_subdominant, upper_projection = (
        _integrate_response_components(
            centered_harmonic,
            centered_direction,
            upper,
        )
    )
    gap_integral, overlap_integral, deformation_integral = upper_values
    reconstructed = gap_integral + overlap_integral + deformation_integral
    reconstruction_defect = float(
        np.linalg.norm(endpoint_difference - reconstructed)
    )
    component_differences = tuple(
        float(np.linalg.norm(upper_value - lower_value))
        for upper_value, lower_value in zip(upper_values, lower_values)
    )
    quadrature_difference = max(component_differences)
    reconstruction_relative = float(reconstruction_defect / endpoint_gap)
    quadrature_relative = float(quadrature_difference / endpoint_gap)
    projections = tuple(
        float(values @ endpoint_difference / endpoint_gap**2)
        for values in upper_values
    )
    relative_norms = tuple(
        float(np.linalg.norm(values) / endpoint_gap) for values in upper_values
    )
    relative_tolerance = 1.0e-10
    reconstruction_tolerance = float(
        relative_tolerance * max(1.0, endpoint_gap)
    )
    minimum_gap = min(
        lower_gap,
        upper_gap,
        harmonic_response.dominant_gap,
        nonlinear_response.dominant_gap,
    )
    minimum_subdominant = min(
        lower_subdominant,
        upper_subdominant,
        harmonic_response.subdominant_spacing,
        nonlinear_response.subdominant_spacing,
    )
    minimum_projection = min(
        lower_projection,
        upper_projection,
        harmonic_response.source_projection**2,
        nonlinear_response.source_projection**2,
    )
    diagnostics = (
        endpoint_gap,
        reconstruction_defect,
        reconstruction_relative,
        quadrature_difference,
        quadrature_relative,
        *projections,
        *relative_norms,
        minimum_gap,
        minimum_subdominant,
        minimum_projection,
        reconstruction_tolerance,
        relative_tolerance,
    )
    if any(not np.isfinite(value) for value in diagnostics):
        raise ValueError("homotopy diagnostics must be finite")
    if (
        reconstruction_relative > relative_tolerance
        or quadrature_relative > relative_tolerance
    ):
        raise ValueError("source-resolvent homotopy quadrature did not close")
    return Chapter5WLCSourceResolventHomotopy(
        source_state_count=len(harmonic),
        lower_order=lower,
        upper_order=upper,
        harmonic_generator=_readonly(harmonic),
        nonlinear_generator=_readonly(nonlinear),
        direction=_readonly(direction),
        harmonic_vector=_readonly(harmonic_vector),
        nonlinear_vector=_readonly(nonlinear_vector),
        endpoint_difference=_readonly(endpoint_difference),
        endpoint_vector_gap=endpoint_gap,
        lower_gap_integral=_readonly(lower_values[0]),
        lower_overlap_integral=_readonly(lower_values[1]),
        lower_deformation_integral=_readonly(lower_values[2]),
        gap_integral=_readonly(gap_integral),
        overlap_integral=_readonly(overlap_integral),
        deformation_integral=_readonly(deformation_integral),
        reconstructed_difference=_readonly(reconstructed),
        gap_projection=projections[0],
        overlap_projection=projections[1],
        deformation_projection=projections[2],
        gap_relative_norm=relative_norms[0],
        overlap_relative_norm=relative_norms[1],
        deformation_relative_norm=relative_norms[2],
        reconstruction_absolute_defect=reconstruction_defect,
        reconstruction_relative_defect=reconstruction_relative,
        quadrature_absolute_difference=quadrature_difference,
        quadrature_relative_difference=quadrature_relative,
        minimum_dominant_gap=minimum_gap,
        minimum_subdominant_spacing=minimum_subdominant,
        minimum_source_projection_squared=minimum_projection,
        reconstruction_tolerance=reconstruction_tolerance,
        relative_tolerance=relative_tolerance,
        evidence_label="finite_modal_homotopy_integral",
        status="closed",
    )


def chapter5_wlc_source_resolvent_homotopy_evidence_status(
    result: Chapter5WLCSourceResolventHomotopy,
) -> str:
    """Recompute an integrated source-resolvent homotopy fail-closed."""

    if not isinstance(result, Chapter5WLCSourceResolventHomotopy):
        raise TypeError("result must be a Chapter5WLCSourceResolventHomotopy")
    scalar_fields = (
        "endpoint_vector_gap",
        "gap_projection",
        "overlap_projection",
        "deformation_projection",
        "gap_relative_norm",
        "overlap_relative_norm",
        "deformation_relative_norm",
        "reconstruction_absolute_defect",
        "reconstruction_relative_defect",
        "quadrature_absolute_difference",
        "quadrature_relative_difference",
        "minimum_dominant_gap",
        "minimum_subdominant_spacing",
        "minimum_source_projection_squared",
        "reconstruction_tolerance",
        "relative_tolerance",
    )
    array_fields = (
        "harmonic_generator",
        "nonlinear_generator",
        "direction",
        "harmonic_vector",
        "nonlinear_vector",
        "endpoint_difference",
        "lower_gap_integral",
        "lower_overlap_integral",
        "lower_deformation_integral",
        "gap_integral",
        "overlap_integral",
        "deformation_integral",
        "reconstructed_difference",
    )
    scalars = tuple(float(getattr(result, name)) for name in scalar_fields)
    arrays = tuple(np.asarray(getattr(result, name), dtype=float) for name in array_fields)
    if any(not np.isfinite(value) for value in scalars):
        return "nonfinite"
    if any(np.any(~np.isfinite(values)) for values in arrays):
        return "returned_data_not_closed"
    with np.errstate(over="ignore", invalid="ignore"):
        norms = tuple(float(np.linalg.norm(values)) for values in arrays)
    if any(not np.isfinite(value) for value in norms):
        return "returned_data_not_closed"
    try:
        expected = integrate_chapter5_wlc_source_resolvent_homotopy(
            result.harmonic_generator,
            result.nonlinear_generator,
            lower_order=result.lower_order,
            upper_order=result.upper_order,
        )
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return "source_not_closed"
    if result.source_state_count != expected.source_state_count:
        return "returned_data_not_closed"
    derived_norms = tuple(
        float(np.linalg.norm(values)) for values in arrays[3:]
    )
    comparison_tolerance = float(
        max(
            expected.reconstruction_tolerance,
            4096.0
            * np.finfo(float).eps
            * max(1, result.source_state_count**3)
            * max(1.0, *derived_norms),
        )
    )
    scalar_defects = tuple(
        abs(float(getattr(result, name)) - float(getattr(expected, name)))
        for name in scalar_fields
    )
    array_defects = tuple(
        float(
            np.linalg.norm(
                np.asarray(getattr(result, name), dtype=float)
                - np.asarray(getattr(expected, name), dtype=float)
            )
        )
        for name in array_fields
    )
    if any(
        not np.isfinite(value)
        for value in (*scalar_defects, *array_defects, comparison_tolerance)
    ):
        return "returned_data_not_closed"
    if any(
        value > comparison_tolerance
        for value in (*scalar_defects, *array_defects)
    ):
        return "derived_identity_not_closed"
    if (
        result.evidence_label != "finite_modal_homotopy_integral"
        or result.status != "closed"
    ):
        return "source_not_closed"
    return "closed"
