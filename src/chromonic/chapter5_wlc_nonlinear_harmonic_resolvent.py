"""Source-resolvent comparison for nonlinear and harmonic WLC generators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCPropagatorState
from chromonic.chapter5_wlc_harmonic_galerkin_resolvent import (
    Chapter5WLCHarmonicGalerkinResolvent,
    chapter5_wlc_harmonic_galerkin_evidence_status,
)
from chromonic.chapter5_wlc_population_resolvent import (
    Chapter5WLCPopulationResolventBound,
    chapter5_wlc_population_resolvent_evidence_status,
)

__all__ = [
    "Chapter5WLCNonlinearHarmonicResolventComparison",
    "Chapter5WLCSourceResolventVector",
    "chapter5_wlc_nonlinear_harmonic_resolvent_evidence_status",
    "compare_chapter5_wlc_nonlinear_harmonic_resolvent",
    "evaluate_chapter5_wlc_source_resolvent_vector",
]


@dataclass(frozen=True)
class Chapter5WLCSourceResolventVector:
    """Normalized source-driven reduced-resolvent vector."""

    source_state_count: int
    dominant_index: int
    top_two_spacing: float
    dominant_projection_squared: float
    vector: np.ndarray
    vector_norm_squared: float
    reduced_resolvent_constant: float
    eigenvector_orthogonality_defect: float
    norm_identity_defect: float
    identity_budget: float
    status: str


@dataclass(frozen=True)
class Chapter5WLCNonlinearHarmonicResolventComparison:
    """Finite-modal nonlinear/harmonic source-resolvent comparison."""

    source_state_count: int
    maximum_degree: int
    quadrature_points: int
    matched_localization_parameter: float
    nonlinear_vector: np.ndarray
    harmonic_vector: np.ndarray
    difference_vector: np.ndarray
    nonlinear_kappa: float
    harmonic_kappa: float
    vector_gap: float
    relative_vector_gap: float
    vector_cosine: float
    polarization_defect: float
    identity_budget: float
    evidence_label: str
    asymptotic_status: str
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def chapter5_wlc_nonlinear_harmonic_resolvent_evidence_status(
    result: Chapter5WLCNonlinearHarmonicResolventComparison,
) -> str:
    """Recompute a finite paired source-resolvent certificate fail-closed."""

    if not isinstance(result, Chapter5WLCNonlinearHarmonicResolventComparison):
        raise TypeError(
            "result must be a Chapter5WLCNonlinearHarmonicResolventComparison"
        )
    scalars = (
        result.matched_localization_parameter,
        result.nonlinear_kappa,
        result.harmonic_kappa,
        result.vector_gap,
        result.relative_vector_gap,
        result.vector_cosine,
        result.polarization_defect,
        result.identity_budget,
    )
    if any(not np.isfinite(value) for value in scalars):
        return "nonfinite"
    count = result.source_state_count
    arrays = tuple(
        np.asarray(values, dtype=float)
        for values in (
            result.nonlinear_vector,
            result.harmonic_vector,
            result.difference_vector,
        )
    )
    if (
        count < 2
        or result.maximum_degree != 2 * (count - 1)
        or result.quadrature_points <= count
        or result.matched_localization_parameter <= 0.0
        or any(values.shape != (count,) for values in arrays)
        or any(np.any(~np.isfinite(values)) for values in arrays)
    ):
        return "returned_data_not_closed"
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        nonlinear, harmonic, difference = arrays
        nonlinear_kappa = float(np.dot(nonlinear, nonlinear))
        harmonic_kappa = float(np.dot(harmonic, harmonic))
        reconstructed_difference = nonlinear - harmonic
        difference_defect = float(np.linalg.norm(difference - reconstructed_difference))
        vector_gap = float(np.linalg.norm(reconstructed_difference))
        relative_gap = float(vector_gap / np.sqrt(nonlinear_kappa))
        cosine = float(
            np.dot(nonlinear, harmonic)
            / np.sqrt(nonlinear_kappa * harmonic_kappa)
        )
        polarization_defect = float(
            abs(
                vector_gap**2
                - (
                    nonlinear_kappa
                    + harmonic_kappa
                    - 2.0
                    * np.sqrt(nonlinear_kappa * harmonic_kappa)
                    * cosine
                )
            )
        )
    recomputed = (
        nonlinear_kappa,
        harmonic_kappa,
        difference_defect,
        vector_gap,
        relative_gap,
        cosine,
        polarization_defect,
    )
    if any(not np.isfinite(value) for value in recomputed):
        return "returned_data_not_closed"
    if nonlinear_kappa <= 0.0 or harmonic_kappa <= 0.0 or not -1.0 <= cosine <= 1.0:
        return "nonphysical"
    identity_budget = float(
        2048.0
        * np.finfo(float).eps
        * max(1, count**3)
        * max(1.0, nonlinear_kappa, harmonic_kappa)
    )
    diagnostics = (
        difference_defect,
        abs(result.nonlinear_kappa - nonlinear_kappa),
        abs(result.harmonic_kappa - harmonic_kappa),
        abs(result.vector_gap - vector_gap),
        abs(result.relative_vector_gap - relative_gap),
        abs(result.vector_cosine - cosine),
        abs(result.polarization_defect - polarization_defect),
        polarization_defect,
        abs(result.identity_budget - identity_budget),
    )
    if any(not np.isfinite(value) for value in (*diagnostics, identity_budget)):
        return "returned_data_not_closed"
    if any(value > identity_budget for value in diagnostics):
        return "derived_identity_not_closed"
    if (
        result.evidence_label != "finite_modal_identity"
        or result.asymptotic_status != "asymptotic_nonconvergence_open"
        or result.status != "closed"
    ):
        return "source_not_closed"
    return "closed"


def evaluate_chapter5_wlc_source_resolvent_vector(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
) -> Chapter5WLCSourceResolventVector:
    """Return ``g R_d Q e_0 / |p_d|`` in the original modal basis."""

    values = np.asarray(eigenvalues, dtype=float)
    vectors = np.asarray(eigenvectors, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("eigenvalues must contain dominant and excited states")
    count = len(values)
    if vectors.shape != (count, count):
        raise ValueError("eigenvectors have the wrong shape")
    if np.any(~np.isfinite(values)) or np.any(~np.isfinite(vectors)):
        raise ValueError("eigensystem must be finite")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError("eigenvalues must be strictly ascending")
    dominant = count - 1
    projections = vectors[0]
    gaps = values[dominant] - values[:dominant]
    spacing = float(gaps[-1])
    dominant_projection_squared = float(projections[dominant] ** 2)
    if spacing <= 0.0 or dominant_projection_squared <= 0.0:
        raise ValueError("dominant gap and source projection must be positive")
    orthogonality_defect = float(
        np.linalg.norm(vectors.T @ vectors - np.eye(count), ord=2)
    )
    vector = vectors[:, :dominant] @ (
        spacing
        * projections[:dominant]
        / (abs(projections[dominant]) * gaps)
    )
    vector_norm_squared = float(np.dot(vector, vector))
    reduced_constant = float(
        spacing**2
        * np.sum(projections[:dominant] ** 2 / gaps**2)
        / dominant_projection_squared
    )
    norm_identity_defect = float(abs(vector_norm_squared - reduced_constant))
    identity_budget = float(
        1024.0
        * np.finfo(float).eps
        * max(1, count**3)
        * max(1.0, vector_norm_squared, reduced_constant)
    )
    diagnostics = (
        orthogonality_defect,
        vector_norm_squared,
        reduced_constant,
        norm_identity_defect,
        identity_budget,
    )
    if any(not np.isfinite(value) for value in diagnostics) or np.any(
        ~np.isfinite(vector)
    ):
        raise ValueError("source-resolvent diagnostics must be finite")
    if orthogonality_defect > identity_budget:
        raise ValueError("eigenvectors must be orthonormal")
    if norm_identity_defect > identity_budget:
        raise ValueError("source-resolvent norm identity did not close")
    return Chapter5WLCSourceResolventVector(
        source_state_count=count,
        dominant_index=dominant,
        top_two_spacing=spacing,
        dominant_projection_squared=dominant_projection_squared,
        vector=_readonly(vector),
        vector_norm_squared=vector_norm_squared,
        reduced_resolvent_constant=reduced_constant,
        eigenvector_orthogonality_defect=orthogonality_defect,
        norm_identity_defect=norm_identity_defect,
        identity_budget=identity_budget,
        status="closed",
    )


def compare_chapter5_wlc_nonlinear_harmonic_resolvent(
    propagator: Chapter5WLCPropagatorState,
    nonlinear_resolvent: Chapter5WLCPopulationResolventBound,
    harmonic_resolvent: Chapter5WLCHarmonicGalerkinResolvent,
    *,
    matched_localization_parameter: float,
) -> Chapter5WLCNonlinearHarmonicResolventComparison:
    """Compare two source-resolvent vectors in one Legendre coefficient space."""

    if not isinstance(propagator, Chapter5WLCPropagatorState):
        raise TypeError("propagator must be a Chapter5WLCPropagatorState")
    if chapter5_wlc_population_resolvent_evidence_status(nonlinear_resolvent) != "closed":
        raise ValueError("nonlinear population resolvent must be closed")
    if chapter5_wlc_harmonic_galerkin_evidence_status(harmonic_resolvent) != "closed":
        raise ValueError("harmonic Galerkin resolvent must be closed")
    alpha = float(matched_localization_parameter)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("matched_localization_parameter must be finite and positive")
    count = len(propagator.eigenvalues)
    degree = propagator.basis.maximum_degree
    if (
        nonlinear_resolvent.source_state_count != count
        or harmonic_resolvent.source_state_count != count
        or harmonic_resolvent.maximum_degree != degree
        or harmonic_resolvent.quadrature_points != len(propagator.basis.grid.nodes)
    ):
        raise ValueError("paired resolvent dimensions and quadrature must match")
    alpha_tolerance = float(
        1024.0 * np.finfo(float).eps * max(1, count**3) * max(1.0, alpha)
    )
    if abs(harmonic_resolvent.localization_parameter - alpha) > alpha_tolerance:
        raise ValueError("harmonic localization does not match alpha_var")

    nonlinear = evaluate_chapter5_wlc_source_resolvent_vector(
        propagator.eigenvalues,
        propagator.eigenvectors,
    )
    harmonic = evaluate_chapter5_wlc_source_resolvent_vector(
        harmonic_resolvent.eigenvalues,
        harmonic_resolvent.eigenvectors,
    )
    identity_budget = float(
        2048.0
        * np.finfo(float).eps
        * max(1, count**3)
        * max(
            1.0,
            nonlinear.reduced_resolvent_constant,
            harmonic.reduced_resolvent_constant,
        )
    )
    if (
        abs(
            nonlinear.reduced_resolvent_constant
            - nonlinear_resolvent.reduced_resolvent_constant
        )
        > identity_budget
        or abs(
            harmonic.reduced_resolvent_constant
            - harmonic_resolvent.reduced_resolvent_constant
        )
        > identity_budget
    ):
        raise ValueError("paired reduced-resolvent constants did not reconstruct")
    difference = np.asarray(nonlinear.vector) - np.asarray(harmonic.vector)
    vector_gap = float(np.linalg.norm(difference))
    nonlinear_kappa = nonlinear.reduced_resolvent_constant
    harmonic_kappa = harmonic.reduced_resolvent_constant
    cosine = float(
        np.dot(nonlinear.vector, harmonic.vector)
        / np.sqrt(nonlinear_kappa * harmonic_kappa)
    )
    cosine = float(np.clip(cosine, -1.0, 1.0))
    relative_gap = float(vector_gap / np.sqrt(nonlinear_kappa))
    expected_gap_squared = float(
        nonlinear_kappa
        + harmonic_kappa
        - 2.0 * np.sqrt(nonlinear_kappa * harmonic_kappa) * cosine
    )
    polarization_defect = float(abs(vector_gap**2 - expected_gap_squared))
    if any(
        not np.isfinite(value)
        for value in (
            vector_gap,
            relative_gap,
            cosine,
            polarization_defect,
            identity_budget,
        )
    ) or polarization_defect > identity_budget:
        raise ValueError("paired source-resolvent identity did not close")
    return Chapter5WLCNonlinearHarmonicResolventComparison(
        source_state_count=count,
        maximum_degree=degree,
        quadrature_points=harmonic_resolvent.quadrature_points,
        matched_localization_parameter=alpha,
        nonlinear_vector=_readonly(nonlinear.vector),
        harmonic_vector=_readonly(harmonic.vector),
        difference_vector=_readonly(difference),
        nonlinear_kappa=nonlinear_kappa,
        harmonic_kappa=harmonic_kappa,
        vector_gap=vector_gap,
        relative_vector_gap=relative_gap,
        vector_cosine=cosine,
        polarization_defect=polarization_defect,
        identity_budget=identity_budget,
        evidence_label="finite_modal_identity",
        asymptotic_status="asymptotic_nonconvergence_open",
        status="closed",
    )
