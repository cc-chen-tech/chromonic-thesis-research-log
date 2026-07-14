"""Differential response of the Chapter 5 source-driven reduced resolvent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc_nonlinear_harmonic_resolvent import (
    evaluate_chapter5_wlc_source_resolvent_vector,
)

__all__ = [
    "Chapter5WLCSourceResolventResponse",
    "chapter5_wlc_source_resolvent_response_evidence_status",
    "evaluate_chapter5_wlc_source_resolvent_response",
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


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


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
    matrix_scale = max(
        1.0,
        float(np.linalg.norm(matrix, ord=2)),
        float(np.linalg.norm(perturbation, ord=2)),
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

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    dominant_index = count - 1
    dominant = np.array(eigenvectors[:, dominant_index], copy=True)
    source_projection = float(dominant[0])
    if source_projection < 0.0:
        dominant = -dominant
        eigenvectors[:, dominant_index] *= -1.0
        source_projection = -source_projection
    dominant_gap = float(eigenvalues[-1] - eigenvalues[-2])
    subdominant_spacing = float(eigenvalues[-2] - eigenvalues[-3])
    if (
        dominant_gap <= spectral_budget
        or subdominant_spacing <= spectral_budget
        or source_projection <= spectral_budget
    ):
        raise ValueError("dominant spectrum and source projection must be resolved")

    gaps = eigenvalues[-1] - eigenvalues[:-1]
    reduced_resolvent = (
        eigenvectors[:, :-1] / gaps[None, :]
    ) @ eigenvectors[:, :-1].T
    reduced_vector = reduced_resolvent[:, 0]
    subdominant = eigenvectors[:, -2]
    lambda_derivative = float(dominant @ perturbation @ dominant)
    dominant_vector_derivative = reduced_resolvent @ (perturbation @ dominant)
    projection_derivative = float(dominant_vector_derivative[0])
    gap_derivative = float(
        lambda_derivative - subdominant @ perturbation @ subdominant
    )
    reduced_vector_derivative = (
        reduced_resolvent
        @ (
            (perturbation - lambda_derivative * np.eye(count)) @ reduced_vector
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
            matrix @ eigenvectors - eigenvectors * eigenvalues[None, :],
            ord=2,
        )
    )
    shifted = eigenvalues[-1] * np.eye(count) - matrix
    source = np.zeros(count)
    source[0] = 1.0
    reduced_rhs = source - source_projection * dominant
    reduced_equation_defect = float(
        np.linalg.norm(shifted @ reduced_vector - reduced_rhs)
    )
    reduced_orthogonality_defect = float(abs(dominant @ reduced_vector))
    dominant_tangent_defect = float(abs(dominant @ dominant_vector_derivative))
    derivative_rhs = (
        (perturbation - lambda_derivative * np.eye(count)) @ reduced_vector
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
        eigenvalues,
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
