"""Stability diagnostics for simultaneous Onsager and Maier--Saupe order."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Callable, Optional

import numpy as np

from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCBasis,
    Chapter6SphericalWLCGeometry,
    Chapter6SphericalWLCPhaseResidual,
    Chapter6SphericalWLCCoexistenceRoot,
    classify_chapter6_spherical_wlc_competing_roots,
    Chapter6SphericalWLCAxisymmetricStability,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_isotropic_state,
    evaluate_chapter6_spherical_wlc_reduced_hessian,
    evaluate_chapter6_spherical_wlc_reduced_state,
    solve_chapter6_spherical_wlc_phase,
)


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class CombinedInteractionControls:
    """Independent strengths of the two orientational mechanisms."""

    onsager_scale: float
    maier_saupe_strength: float

    def __post_init__(self) -> None:
        values = (float(self.onsager_scale), float(self.maier_saupe_strength))
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("interaction controls must be finite and nonnegative")
        object.__setattr__(self, "onsager_scale", values[0])
        object.__setattr__(self, "maier_saupe_strength", values[1])


@dataclass(frozen=True)
class MechanismSoftening:
    """Isotropic P2 curvature shifts obtained by paired ablations."""

    onsager_softening: float
    maier_saupe_softening: float
    maier_saupe_fraction: float


@dataclass(frozen=True)
class CombinedIsotropicStability:
    """Fixed-mass isotropic curvature diagnostics for one control point."""

    controls: CombinedInteractionControls
    molecular_density: float
    degrees: tuple[int, ...]
    minimum_curvatures: np.ndarray
    p2_curvature: float
    higher_degree_minimum: float
    hessian_step_difference: float
    hessian_step_sign_consistent: bool
    softening: MechanismSoftening
    locally_stable: bool
    source: Chapter6SphericalWLCPhaseResidual


@dataclass(frozen=True)
class CombinedSpinodalBracket:
    """First sampled positive-to-nonpositive isotropic P2 crossing."""

    controls: CombinedInteractionControls
    lower_density: float
    upper_density: float
    lower_curvature: float
    upper_curvature: float
    bracket_found: bool
    higher_mode_preempted: bool = False
    minimum_sampled_higher_curvature: float = math.inf


@dataclass(frozen=True)
class CombinedMechanicalStability:
    """Step-refined homogeneous pressure derivative on one phase branch."""

    relative_density_steps: tuple[float, float]
    coarse_derivative: float
    fine_derivative: float
    derivative_difference: float
    maximum_signature_step: float
    step_sign_consistent: bool
    mechanically_stable: bool


@dataclass(frozen=True)
class CombinedOrderedStability:
    """Goldstone-reduced angular and mechanical tests of an ordered root."""

    source: Chapter6SphericalWLCPhaseResidual
    coarse_angular: Chapter6SphericalWLCAxisymmetricStability
    fine_angular: Chapter6SphericalWLCAxisymmetricStability
    angular_step_difference: float
    angular_stable: bool
    mechanical: CombinedMechanicalStability


class StabilityLabel(str, Enum):
    """Fail-closed classification of one finite-modal state or tie line."""

    STABLE_ISOTROPIC = "stable_isotropic"
    METASTABLE_ISOTROPIC = "metastable_isotropic"
    LOCALLY_STABLE_NEMATIC = "locally_stable_nematic"
    ANGULAR_SADDLE = "angular_saddle"
    MECHANICALLY_UNSTABLE = "mechanically_unstable"
    CANDIDATE_COEXISTENCE = "candidate_coexistence"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class CombinedAtlasRow:
    """One finite-modal control-point conclusion with bounded claims."""

    maximum_degree: int
    controls: CombinedInteractionControls
    label: StabilityLabel
    isotropic_spinodal_bracket: CombinedSpinodalBracket
    coexistence: Optional[object]
    isotropic_reference: Optional[CombinedIsotropicStability] = None
    finite_modal: bool = True
    continuum_full_sphere: bool = False
    finite_wavevector_stability: bool = False
    global_phase_selection: bool = False


@dataclass(frozen=True)
class CombinedInteractionAtlas:
    """Cutoff-resolved stability rows and explicit open-problem flags."""

    rows: tuple[CombinedAtlasRow, ...]
    finite_modal: bool
    cutoff_labels_agree: bool
    continuum_full_sphere: bool = False
    finite_wavevector_stability: bool = False
    global_phase_selection: bool = False


@dataclass(frozen=True)
class CombinedCoexistenceStability:
    """Thermodynamic closure plus local stability of both tie-line endpoints."""

    controls: CombinedInteractionControls
    root: Chapter6SphericalWLCCoexistenceRoot
    isotropic: CombinedIsotropicStability
    isotropic_mechanical: CombinedMechanicalStability
    nematic: CombinedOrderedStability
    coexistence_closed: bool


def evaluate_mechanism_softening(
    combined_curvature: float,
    onsager_ablated_curvature: float,
    maier_saupe_ablated_curvature: float,
) -> MechanismSoftening:
    """Normalize the two signed softenings when both are nonnegative."""

    combined = float(combined_curvature)
    no_onsager = float(onsager_ablated_curvature)
    no_meanfield = float(maier_saupe_ablated_curvature)
    if any(not math.isfinite(value) for value in (combined, no_onsager, no_meanfield)):
        raise ValueError("curvatures must be finite")
    onsager = no_onsager - combined
    meanfield = no_meanfield - combined
    total = onsager + meanfield
    fraction = (
        meanfield / total
        if onsager >= 0.0 and meanfield >= 0.0 and total > 0.0
        else float("nan")
    )
    return MechanismSoftening(
        onsager_softening=onsager,
        maier_saupe_softening=meanfield,
        maier_saupe_fraction=fraction,
    )


def _isotropic_hessian_by_degree(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    controls: CombinedInteractionControls,
    perturbation_size: float,
    beta: float,
    stacking_energy: float,
    persistence_length: float,
) -> tuple[Chapter6SphericalWLCPhaseResidual, tuple[int, ...], np.ndarray]:
    return _evaluate_isotropic_representative_curvatures(
        basis=basis,
        molecular_density=molecular_density,
        controls=controls,
        perturbation_size=perturbation_size,
        beta=beta,
        stacking_energy=stacking_energy,
        persistence_length=persistence_length,
    )


def _evaluate_isotropic_representative_curvatures(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    controls: CombinedInteractionControls,
    perturbation_size: float,
    beta: float,
    stacking_energy: float,
    persistence_length: float,
) -> tuple[Chapter6SphericalWLCPhaseResidual, tuple[int, ...], np.ndarray]:
    """Use isotropic rotational degeneracy to sample one direction per degree."""

    source = evaluate_chapter6_spherical_wlc_isotropic_state(
        basis=basis,
        molecular_density=molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        geometry=Chapter6SphericalWLCGeometry(
            0.0,
            0.0,
            controls.onsager_scale,
        ),
        persistence_length=persistence_length,
        maier_saupe_strength=controls.maier_saupe_strength,
    )
    step = float(perturbation_size)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("perturbation_size must be finite and positive")
    state = source.state
    field = np.asarray(state.field_coefficients, dtype=float)
    mode_degrees = np.asarray(basis.mode_degrees[1:], dtype=int)
    mode_orders = np.asarray(basis.mode_orders[1:], dtype=int)
    degrees = tuple(int(value) for value in sorted(set(mode_degrees.tolist())))
    arguments = dict(
        basis=basis,
        molecular_density=molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        geometry=state.geometry,
        persistence_length=persistence_length,
        maier_saupe_strength=controls.maier_saupe_strength,
    )
    curvatures = []
    for degree in degrees:
        indices = np.flatnonzero((mode_degrees == degree) & (mode_orders == 0))
        if len(indices) != 1:
            raise ValueError("each retained even degree must have one axial mode")
        direction = np.zeros_like(field)
        direction[indices[0]] = 1.0
        plus = evaluate_chapter6_spherical_wlc_reduced_state(
            field_coefficients=field + step * direction,
            **arguments,
        )
        minus = evaluate_chapter6_spherical_wlc_reduced_state(
            field_coefficients=field - step * direction,
            **arguments,
        )
        if not plus.activity_closed or not minus.activity_closed:
            raise ValueError("perturbed isotropic activity did not close")
        segment_response = (
            plus.result.state.segment_harmonic_coefficients[1:]
            - minus.result.state.segment_harmonic_coefficients[1:]
        ) / (2.0 * step)
        residual_response = (
            plus.result.field_residuals - minus.result.field_residuals
        ) / (2.0 * step)
        curvatures.append(
            -float(molecular_density)
            * float(np.dot(segment_response, residual_response))
        )
    return source, degrees, np.asarray(curvatures, dtype=float)


def _evaluate_isotropic_curvature_family(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    controls: CombinedInteractionControls,
    perturbation_size: float,
    beta: float,
    stacking_energy: float,
    persistence_length: float,
) -> tuple[
    Chapter6SphericalWLCPhaseResidual,
    tuple[int, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Derive combined and paired-ablation curvatures from one WLC response."""

    source = evaluate_chapter6_spherical_wlc_isotropic_state(
        basis=basis,
        molecular_density=molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        geometry=Chapter6SphericalWLCGeometry(
            0.0,
            0.0,
            controls.onsager_scale,
        ),
        persistence_length=persistence_length,
        maier_saupe_strength=controls.maier_saupe_strength,
    )
    step = float(perturbation_size)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("perturbation_size must be finite and positive")
    state = source.state
    field = np.asarray(state.field_coefficients, dtype=float)
    mode_degrees = np.asarray(basis.mode_degrees[1:], dtype=int)
    mode_orders = np.asarray(basis.mode_orders[1:], dtype=int)
    degrees = tuple(int(value) for value in sorted(set(mode_degrees.tolist())))
    arguments = dict(
        basis=basis,
        molecular_density=molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        geometry=state.geometry,
        persistence_length=persistence_length,
        maier_saupe_strength=controls.maier_saupe_strength,
    )
    families = ([], [], [])
    density = float(molecular_density)
    onsager_weights = np.asarray(basis.onsager_eigenvalues[1:], dtype=float)
    degree_two = mode_degrees == 2
    for degree in degrees:
        indices = np.flatnonzero((mode_degrees == degree) & (mode_orders == 0))
        if len(indices) != 1:
            raise ValueError("each retained even degree must have one axial mode")
        direction = np.zeros_like(field)
        direction[indices[0]] = 1.0
        plus = evaluate_chapter6_spherical_wlc_reduced_state(
            field_coefficients=field + step * direction,
            **arguments,
        )
        minus = evaluate_chapter6_spherical_wlc_reduced_state(
            field_coefficients=field - step * direction,
            **arguments,
        )
        if not plus.activity_closed or not minus.activity_closed:
            raise ValueError("perturbed isotropic activity did not close")
        response = (
            plus.result.state.segment_harmonic_coefficients[1:]
            - minus.result.state.segment_harmonic_coefficients[1:]
        ) / (2.0 * step)
        onsager_term = (
            -2.0 * controls.onsager_scale * density * onsager_weights * response
        )
        meanfield_term = np.zeros_like(response)
        meanfield_term[degree_two] = (
            controls.maier_saupe_strength
            * density
            * response[degree_two]
            / 5.0
        )
        residuals = (
            direction + onsager_term + meanfield_term,
            direction + meanfield_term,
            direction + onsager_term,
        )
        for values, residual_response in zip(families, residuals):
            values.append(-density * float(np.dot(response, residual_response)))
    combined, no_onsager, no_meanfield = (
        np.asarray(values, dtype=float) for values in families
    )
    return source, degrees, combined, no_onsager, no_meanfield


def evaluate_combined_isotropic_stability(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    controls: CombinedInteractionControls,
    beta: float = 1.0,
    stacking_energy: float = 0.3,
    persistence_length: float = 10.0,
    perturbation_sizes: tuple[float, float] = (2e-4, 1e-4),
    curvature_tolerance: float = 2e-4,
) -> CombinedIsotropicStability:
    """Evaluate all retained isotropic even-degree curvature blocks."""

    if not isinstance(controls, CombinedInteractionControls):
        raise TypeError("controls must be CombinedInteractionControls")
    if len(perturbation_sizes) != 2:
        raise ValueError("perturbation_sizes must contain coarse and fine steps")
    coarse_step, fine_step = (float(value) for value in perturbation_sizes)
    if any(not math.isfinite(value) or value <= 0.0 for value in (coarse_step, fine_step)):
        raise ValueError("perturbation steps must be finite and positive")
    tolerance = float(curvature_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("curvature_tolerance must be finite and nonnegative")

    _, coarse_degrees, coarse, _, _ = _evaluate_isotropic_curvature_family(
        basis,
        molecular_density,
        controls,
        coarse_step,
        beta,
        stacking_energy,
        persistence_length,
    )
    source, degrees, fine, no_onsager, no_meanfield = (
        _evaluate_isotropic_curvature_family(
            basis,
            molecular_density,
            controls,
            fine_step,
            beta,
            stacking_energy,
            persistence_length,
        )
    )
    if degrees != coarse_degrees or 2 not in degrees:
        raise ValueError("isotropic basis must contain a consistent degree-two block")
    p2_index = degrees.index(2)
    softening = evaluate_mechanism_softening(
        combined_curvature=fine[p2_index],
        onsager_ablated_curvature=no_onsager[p2_index],
        maier_saupe_ablated_curvature=no_meanfield[p2_index],
    )
    stable_coarse = coarse >= -tolerance
    stable_fine = fine >= -tolerance
    sign_consistent = bool(np.array_equal(stable_coarse, stable_fine))
    higher = np.delete(fine, p2_index)
    return CombinedIsotropicStability(
        controls=controls,
        molecular_density=float(molecular_density),
        degrees=degrees,
        minimum_curvatures=_readonly(fine),
        p2_curvature=float(fine[p2_index]),
        higher_degree_minimum=float(np.min(higher)) if len(higher) else math.inf,
        hessian_step_difference=float(np.max(np.abs(coarse - fine))),
        hessian_step_sign_consistent=sign_consistent,
        softening=softening,
        locally_stable=bool(sign_consistent and np.all(stable_fine)),
        source=source,
    )


def scan_combined_isotropic_spinodal(
    basis: Chapter6SphericalWLCBasis,
    molecular_densities: np.ndarray,
    controls: CombinedInteractionControls,
    beta: float = 1.0,
    stacking_energy: float = 0.3,
    persistence_length: float = 10.0,
) -> CombinedSpinodalBracket:
    """Find the first adjacent sampled loss of isotropic P2 stability."""

    densities = np.asarray(molecular_densities, dtype=float)
    if (
        densities.ndim != 1
        or len(densities) < 2
        or np.any(~np.isfinite(densities))
        or np.any(densities <= 0.0)
        or np.any(np.diff(densities) <= 0.0)
    ):
        raise ValueError(
            "molecular_densities must be strictly increasing positive values"
        )
    points = tuple(
        evaluate_combined_isotropic_stability(
            basis=basis,
            molecular_density=float(density),
            controls=controls,
            beta=beta,
            stacking_energy=stacking_energy,
            persistence_length=persistence_length,
        )
        for density in densities
    )
    curvatures = np.array([point.p2_curvature for point in points], dtype=float)
    higher_curvatures = np.array(
        [point.higher_degree_minimum for point in points],
        dtype=float,
    )
    higher_preempted = bool(
        np.any((curvatures > 0.0) & (higher_curvatures < 0.0))
    )
    minimum_higher = float(np.min(higher_curvatures))
    for index in range(len(densities) - 1):
        if curvatures[index] > 0.0 and curvatures[index + 1] <= 0.0:
            return CombinedSpinodalBracket(
                controls=controls,
                lower_density=float(densities[index]),
                upper_density=float(densities[index + 1]),
                lower_curvature=float(curvatures[index]),
                upper_curvature=float(curvatures[index + 1]),
                bracket_found=True,
                higher_mode_preempted=higher_preempted,
                minimum_sampled_higher_curvature=minimum_higher,
            )
    return CombinedSpinodalBracket(
        controls=controls,
        lower_density=math.nan,
        upper_density=math.nan,
        lower_curvature=math.nan,
        upper_curvature=math.nan,
        bracket_found=False,
        higher_mode_preempted=higher_preempted,
        minimum_sampled_higher_curvature=minimum_higher,
    )


def _resolve_same_branch(
    source: Chapter6SphericalWLCPhaseResidual,
    density: float,
    order_threshold: float,
) -> tuple[Chapter6SphericalWLCPhaseResidual, float]:
    state = source.state
    if state.second_rank_order_norm <= order_threshold:
        candidate = evaluate_chapter6_spherical_wlc_isotropic_state(
            basis=state.basis,
            molecular_density=density,
            beta=state.beta,
            stacking_energy=state.stacking_energy,
            geometry=state.geometry,
            persistence_length=state.propagator.persistence_length,
            maier_saupe_strength=state.maier_saupe_strength,
        )
        return candidate, 0.0
    root = solve_chapter6_spherical_wlc_phase(
        basis=state.basis,
        molecular_density=density,
        initial_field_coefficients=state.field_coefficients,
        initial_lambda_effective=state.lambda_effective,
        beta=state.beta,
        stacking_energy=state.stacking_energy,
        geometry=state.geometry,
        persistence_length=state.propagator.persistence_length,
        maier_saupe_strength=state.maier_saupe_strength,
        tolerance=1e-9,
        max_iterations=100,
        finite_difference_step=1e-5,
        require_ordered=True,
    )
    if not root.stationary:
        raise ValueError("density perturbation did not remain stationary")

    def degree_norms(residual: Chapter6SphericalWLCPhaseResidual) -> np.ndarray:
        phase = residual.state
        return np.array(
            [
                np.linalg.norm(
                    phase.segment_harmonic_coefficients[
                        phase.basis.mode_degrees == degree
                    ]
                )
                for degree in range(2, phase.basis.maximum_degree + 1, 2)
            ],
            dtype=float,
        )

    source_signature = degree_norms(source)
    candidate_signature = degree_norms(root.result)
    signature_step = float(
        np.linalg.norm(candidate_signature - source_signature)
        / max(1.0, float(np.linalg.norm(source_signature)))
    )
    if signature_step > 0.35:
        raise ValueError("density perturbation changed branch signature")
    return root.result, signature_step


def evaluate_combined_mechanical_stability(
    source: Chapter6SphericalWLCPhaseResidual,
    relative_density_steps: tuple[float, float] = (1e-3, 5e-4),
    order_threshold: float = 1e-3,
) -> CombinedMechanicalStability:
    """Evaluate `d Pi / d rho` twice after re-solving the same branch."""

    if len(relative_density_steps) != 2:
        raise ValueError("relative_density_steps must contain coarse and fine steps")
    steps = tuple(float(value) for value in relative_density_steps)
    if any(not math.isfinite(value) or value <= 0.0 for value in steps):
        raise ValueError("relative density steps must be finite and positive")
    density = float(source.state.target_molecular_density)
    if not math.isfinite(density) or density <= 0.0:
        raise ValueError("source density must be finite and positive")
    derivatives = []
    signature_steps = []
    for relative_step in steps:
        delta = relative_step * density
        plus, plus_signature = _resolve_same_branch(
            source,
            density + delta,
            order_threshold,
        )
        minus, minus_signature = _resolve_same_branch(
            source,
            density - delta,
            order_threshold,
        )
        derivatives.append(
            (
                plus.state.virial_osmotic_pressure
                - minus.state.virial_osmotic_pressure
            )
            / (2.0 * delta)
        )
        signature_steps.extend((plus_signature, minus_signature))
    coarse, fine = (float(value) for value in derivatives)
    difference = abs(coarse - fine)
    maximum_signature = float(max(signature_steps, default=math.inf))
    sign_consistent = bool(coarse * fine > 0.0)
    drift_tolerance = max(5e-5, 5e-3 * abs(fine))
    stable = bool(
        math.isfinite(coarse)
        and math.isfinite(fine)
        and coarse > 0.0
        and fine > 0.0
        and sign_consistent
        and difference <= drift_tolerance
        and maximum_signature <= 0.35
    )
    return CombinedMechanicalStability(
        relative_density_steps=steps,
        coarse_derivative=coarse,
        fine_derivative=fine,
        derivative_difference=difference,
        maximum_signature_step=maximum_signature,
        step_sign_consistent=sign_consistent,
        mechanically_stable=stable,
    )


def evaluate_combined_ordered_stability(
    source: Chapter6SphericalWLCPhaseResidual,
    perturbation_sizes: tuple[float, float] = (2e-4, 1e-4),
    angular_drift_tolerance: float = 2e-5,
) -> CombinedOrderedStability:
    """Require step-stable Goldstone-quotient and mechanical stability."""

    if len(perturbation_sizes) != 2:
        raise ValueError("perturbation_sizes must contain coarse and fine steps")
    coarse_step, fine_step = (float(value) for value in perturbation_sizes)
    coarse = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=coarse_step,
    )
    fine = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=fine_step,
    )
    difference = abs(
        coarse.minimum_nongoldstone_curvature
        - fine.minimum_nongoldstone_curvature
    )
    drift_tolerance = float(angular_drift_tolerance)
    if not math.isfinite(drift_tolerance) or drift_tolerance < 0.0:
        raise ValueError("angular_drift_tolerance must be finite and nonnegative")
    mechanical = evaluate_combined_mechanical_stability(source)
    return CombinedOrderedStability(
        source=source,
        coarse_angular=coarse,
        fine_angular=fine,
        angular_step_difference=float(difference),
        angular_stable=bool(
            coarse.locally_stable
            and fine.locally_stable
            and difference <= drift_tolerance
        ),
        mechanical=mechanical,
    )


def classify_coexistence_gates(
    *,
    residual_closed: bool,
    tails_normalizable: bool,
    isotropic_angular_stable: bool,
    isotropic_mechanical_stable: bool,
    nematic_angular_stable: bool,
    nematic_mechanical_stable: bool,
) -> bool:
    """Require thermodynamic closure and local stability of both endpoints."""

    return all(
        (
            residual_closed,
            tails_normalizable,
            isotropic_angular_stable,
            isotropic_mechanical_stable,
            nematic_angular_stable,
            nematic_mechanical_stable,
        )
    )


def evaluate_combined_coexistence_stability(
    root: Chapter6SphericalWLCCoexistenceRoot,
    controls: CombinedInteractionControls,
    residual_tolerance: float = 2e-8,
) -> CombinedCoexistenceStability:
    """Recheck thermodynamic closure and stability at both endpoints."""

    tolerance = float(residual_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("residual_tolerance must be finite and positive")
    result = root.result
    isotropic_source = result.isotropic
    isotropic_state = isotropic_source.state
    isotropic = evaluate_combined_isotropic_stability(
        basis=isotropic_state.basis,
        molecular_density=isotropic_state.target_molecular_density,
        controls=controls,
        beta=isotropic_state.beta,
        stacking_energy=isotropic_state.stacking_energy,
        persistence_length=isotropic_state.propagator.persistence_length,
    )
    isotropic_mechanical = evaluate_combined_mechanical_stability(
        isotropic_source
    )
    nematic_source = _canonical_axisymmetric_source(result.nematic.result)
    nematic = evaluate_combined_ordered_stability(nematic_source)
    residual_closed = bool(
        root.converged
        and result.max_abs_residual < tolerance
    )
    closed = classify_coexistence_gates(
        residual_closed=residual_closed,
        tails_normalizable=result.tails_normalizable,
        isotropic_angular_stable=isotropic.locally_stable,
        isotropic_mechanical_stable=(
            isotropic_mechanical.mechanically_stable
        ),
        nematic_angular_stable=nematic.angular_stable,
        nematic_mechanical_stable=nematic.mechanical.mechanically_stable,
    )
    return CombinedCoexistenceStability(
        controls=controls,
        root=root,
        isotropic=isotropic,
        isotropic_mechanical=isotropic_mechanical,
        nematic=nematic,
        coexistence_closed=closed,
    )


def _canonical_axisymmetric_source(
    source: Chapter6SphericalWLCPhaseResidual,
    axisymmetry_tolerance: float = 1e-7,
    free_energy_tolerance: float = 1e-7,
) -> Chapter6SphericalWLCPhaseResidual:
    """Choose the axial representative of a rotationally equivalent root."""

    state = source.state
    orders = np.asarray(state.basis.mode_orders[1:], dtype=int)
    nonaxisymmetric_norm = float(
        np.linalg.norm(state.field_coefficients[orders != 0])
    )
    if nonaxisymmetric_norm <= axisymmetry_tolerance:
        return source
    competition = classify_chapter6_spherical_wlc_competing_roots(
        basis=state.basis,
        molecular_density=state.target_molecular_density,
        beta=state.beta,
        stacking_energy=state.stacking_energy,
        geometry=state.geometry,
        persistence_length=state.propagator.persistence_length,
        maier_saupe_strength=state.maier_saupe_strength,
        continuation_field=state.field_coefficients,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
        perturbation_size=2e-4,
        curvature_tolerance=2e-4,
    )
    candidates = []
    for index in competition.stationary_indices:
        candidate = competition.roots[index].result
        candidate_state = candidate.state
        if candidate_state.second_rank_order_norm <= 1e-3:
            continue
        norm = float(
            np.linalg.norm(candidate_state.field_coefficients[orders != 0])
        )
        energy_error = abs(
            candidate_state.free_energy_density - state.free_energy_density
        )
        if energy_error <= free_energy_tolerance:
            candidates.append((norm, energy_error, candidate))
    if not candidates:
        raise ValueError("no free-energy-equivalent ordered representative was found")
    norm, _, candidate = min(candidates, key=lambda value: (value[0], value[1]))
    if norm > axisymmetry_tolerance:
        raise ValueError("no axisymmetric representative was found")
    return candidate


def evaluate_combined_interaction_atlas(
    maximum_degrees: tuple[int, ...],
    onsager_scales: tuple[float, ...],
    maier_saupe_strengths: tuple[float, ...],
    molecular_densities: np.ndarray,
    row_evaluator: Callable[..., CombinedAtlasRow],
) -> CombinedInteractionAtlas:
    """Assemble the explicit cutoff/control product and fail on label drift."""

    if not maximum_degrees or any(
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < 2
        or value % 2
        for value in maximum_degrees
    ):
        raise ValueError("maximum_degrees must contain positive even cutoffs")
    densities = np.asarray(molecular_densities, dtype=float)
    if (
        densities.ndim != 1
        or len(densities) < 2
        or np.any(~np.isfinite(densities))
        or np.any(densities <= 0.0)
        or np.any(np.diff(densities) <= 0.0)
    ):
        raise ValueError("molecular_densities must be strictly increasing")
    controls = tuple(
        CombinedInteractionControls(onsager, meanfield)
        for onsager in onsager_scales
        for meanfield in maier_saupe_strengths
    )
    if not controls:
        raise ValueError("the raw control product must be nonempty")
    rows = [
        row_evaluator(
            maximum_degree=int(degree),
            controls=control,
            molecular_densities=densities.copy(),
        )
        for degree in maximum_degrees
        for control in controls
    ]
    if any(
        row.continuum_full_sphere
        or row.finite_wavevector_stability
        or row.global_phase_selection
        for row in rows
    ):
        raise ValueError("finite-modal rows cannot close broader claim flags")

    cutoff_labels_agree = True
    if 8 in maximum_degrees and 12 in maximum_degrees:
        for control in controls:
            selected = [
                row
                for row in rows
                if row.controls == control and row.maximum_degree in (8, 12)
            ]
            if len(selected) != 2 or selected[0].label != selected[1].label:
                cutoff_labels_agree = False
                rows = [
                    replace(row, label=StabilityLabel.UNRESOLVED)
                    if row.controls == control and row.maximum_degree in (8, 12)
                    else row
                    for row in rows
                ]
    return CombinedInteractionAtlas(
        rows=tuple(rows),
        finite_modal=bool(all(row.finite_modal for row in rows)),
        cutoff_labels_agree=cutoff_labels_agree,
    )
