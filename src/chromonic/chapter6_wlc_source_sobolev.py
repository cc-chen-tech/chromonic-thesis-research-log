"""Source-specific Sobolev tails for the Chapter 6 WLC contraction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc_infinite import Chapter5WLCInfinitePhaseRoot
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    Chapter6ContinuumOccupationBound,
    Chapter6ContinuumOccupationRadius,
)
from chromonic.chapter6_wlc_source_contraction import (
    Chapter6FixedDensitySusceptibilityBlock,
    chapter6_positive_block_operator_bound,
)


@dataclass(frozen=True)
class Chapter6WLCGradientEnvelope:
    """Global H1 envelope for the projected WLC reference semigroup."""

    source: Chapter5WLCInfinitePhaseRoot
    reference_occupation: Chapter6ContinuumOccupationBound
    smoothing_time: float
    persistence_length: float
    molecular_density: float
    field_absolute_bound: float
    lambda_effective: float
    spectral_decay_rate: float
    potential_magnitude_bound: float
    potential_upper_exponent: float
    short_time_peak: float
    short_time_envelope_constant: float
    long_time_smoothing_operator_bound: float
    long_time_envelope_constant: float
    gradient_decay_constant: float
    semigroup_decay_prefactor: float
    activity_prefactor: float
    geometric_ratio: float
    geometric_first_moment: float
    aggregate_gradient_bound: float
    normalized_gradient_bound: float
    exact_length_sum_closed: bool
    gradient_envelope_closed: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_length_sum_closed
            and self.gradient_envelope_closed
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_gradient_envelope_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCH1InteractionRatio:
    """First-omitted interaction weight relative to the H1 seminorm."""

    maximum_degree: int
    next_even_degree: int
    molecular_density: float
    angular_excluded_scale: float
    first_omitted_onsager_magnitude: float
    recurrence_ratio: float
    interaction_h1_ratio: float
    inverse_fifth_scaled_ratio: float
    recurrence_monotone_closed: bool
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCSobolevSourceTail:
    """Interaction-energy residual of the projected WLC source."""

    envelope: Chapter6WLCGradientEnvelope
    interaction_ratio: Chapter6WLCH1InteractionRatio
    maximum_degree: int
    next_even_degree: int
    molecular_density: float
    angular_excluded_scale: float
    normalized_gradient_bound: float
    inverse_fifth_scaled_ratio: float
    energy_residual_squared_bound: float
    energy_residual_bound: float
    source_specific_residual_closed: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.source_specific_residual_closed
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_sobolev_source_tail_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCSobolevContractionBudget:
    """Corrected center contraction budget using the WLC H1 residual."""

    source_tail: Chapter6WLCSobolevSourceTail
    low_block: Chapter6FixedDensitySusceptibilityBlock
    occupation: Chapter6ContinuumOccupationBound
    occupation_radius: Chapter6ContinuumOccupationRadius
    low_response_bound: float
    high_response_bound: float
    cross_block_bound: float
    center_block_operator_bound: float
    total_interaction_embedding_squared: float
    total_interaction_embedding: float
    candidate_energy_error_bound: float
    candidate_field_error_bound: float
    candidate_multiplier_error_bound: float
    candidate_total_generator_error_bound: float
    certified_occupation_radius: float
    candidate_radius_subordinate: bool
    sobolev_budget_closed: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.sobolev_budget_closed
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_sobolev_budget_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be a positive even integer")
    degree = int(value)
    if degree < 2 or degree % 2:
        raise ValueError(f"{name} must be a positive even integer")
    return degree


def evaluate_chapter6_wlc_gradient_envelope(
    root: Chapter5WLCInfinitePhaseRoot,
    reference_occupation: Chapter6ContinuumOccupationBound,
    smoothing_time: float = 0.6,
) -> Chapter6WLCGradientEnvelope:
    """Bound the normalized all-length WLC source in rotational H1."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not isinstance(reference_occupation, Chapter6ContinuumOccupationBound):
        raise TypeError(
            "reference_occupation must be a Chapter6ContinuumOccupationBound"
        )
    if reference_occupation.source is not root:
        raise ValueError("reference occupation must use the same source")
    if not math.isclose(
        reference_occupation.field_error_bound,
        0.0,
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("reference occupation must be the zero-shift bound")
    if not root.converged or not reference_occupation.reference_transfer_enclosed:
        raise ValueError("source and reference occupation must be closed")

    smoothing = _positive_real(smoothing_time, "smoothing_time")
    state = root.result.state
    persistence = _positive_real(
        state.propagator.persistence_length,
        "persistence_length",
    )
    density = _positive_real(
        state.target_molecular_density,
        "molecular_density",
    )
    field_bound = _positive_real(
        reference_occupation.barta.field_absolute_bound,
        "field_absolute_bound",
    )
    lambda_effective = float(root.result.lambda_effective)
    if not math.isfinite(lambda_effective):
        raise ValueError("lambda_effective must be finite")
    decay = _positive_real(
        reference_occupation.spectral_decay_rate,
        "spectral_decay_rate",
    )
    potential_magnitude = float(field_bound + abs(lambda_effective))
    potential_upper = float(field_bound - lambda_effective)
    alpha = float(potential_upper + decay)
    peak = smoothing
    if alpha < 0.0:
        peak = min(smoothing, -0.5 / alpha)
    short_constant = float(
        2.0
        * potential_magnitude
        * math.sqrt(persistence * peak / math.e)
        * math.exp(alpha * peak)
    )
    smoothing_operator = float(
        math.sqrt(persistence / (math.e * smoothing))
        + 2.0
        * potential_magnitude
        * math.sqrt(persistence * smoothing / math.e)
    )
    long_constant = float(smoothing_operator * math.exp(decay * smoothing))
    gradient_constant = float(max(short_constant, long_constant))
    semigroup_constant = _positive_real(
        reference_occupation.decay_prefactor,
        "semigroup_decay_prefactor",
    )
    activity = _positive_real(
        reference_occupation.activity_prefactor,
        "activity_prefactor",
    )
    ratio = float(math.exp(-decay))
    first_moment = float(ratio / (1.0 - ratio) ** 2)
    aggregate_gradient = float(
        2.0
        * activity
        * gradient_constant
        * semigroup_constant
        * first_moment
    )
    normalized_gradient = float(aggregate_gradient / density)
    diagnostics = (
        potential_magnitude,
        potential_upper,
        peak,
        short_constant,
        smoothing_operator,
        long_constant,
        gradient_constant,
        semigroup_constant,
        activity,
        ratio,
        first_moment,
        aggregate_gradient,
        normalized_gradient,
    )
    exact_sum = bool(0.0 < ratio < 1.0 and first_moment > 0.0)
    closed = bool(
        exact_sum
        and all(math.isfinite(value) for value in diagnostics)
        and peak > 0.0
        and peak <= smoothing
        and short_constant > 0.0
        and long_constant > 0.0
        and normalized_gradient > 0.0
    )
    return Chapter6WLCGradientEnvelope(
        source=root,
        reference_occupation=reference_occupation,
        smoothing_time=smoothing,
        persistence_length=persistence,
        molecular_density=density,
        field_absolute_bound=field_bound,
        lambda_effective=lambda_effective,
        spectral_decay_rate=decay,
        potential_magnitude_bound=potential_magnitude,
        potential_upper_exponent=potential_upper,
        short_time_peak=peak,
        short_time_envelope_constant=short_constant,
        long_time_smoothing_operator_bound=smoothing_operator,
        long_time_envelope_constant=long_constant,
        gradient_decay_constant=gradient_constant,
        semigroup_decay_prefactor=semigroup_constant,
        activity_prefactor=activity,
        geometric_ratio=ratio,
        geometric_first_moment=first_moment,
        aggregate_gradient_bound=aggregate_gradient,
        normalized_gradient_bound=normalized_gradient,
        exact_length_sum_closed=exact_sum,
        gradient_envelope_closed=closed,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_gradient_envelope_closed"
            if closed
            else "chapter6_wlc_gradient_envelope_not_closed"
        ),
    )


def chapter6_wlc_h1_interaction_ratio(
    maximum_degree: int,
    molecular_density: float,
    angular_excluded_scale: float,
) -> Chapter6WLCH1InteractionRatio:
    """Return the exact first-omitted interaction/H1 weight ratio."""

    maximum = _even_degree(maximum_degree, "maximum_degree")
    density = _positive_real(molecular_density, "molecular_density")
    excluded = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    next_degree = maximum + 2
    magnitude = float(
        -chapter6_onsager_even_eigenvalue_closed_form(next_degree)
    )
    half_degree = next_degree // 2
    eigen_recurrence = float(
        (4.0 * half_degree**2 - 1.0)
        / (4.0 * (half_degree + 1.0) * (half_degree + 2.0))
    )
    h1_recurrence = float(
        next_degree
        * (next_degree + 1.0)
        / ((next_degree + 2.0) * (next_degree + 3.0))
    )
    recurrence = float(eigen_recurrence * h1_recurrence)
    interaction_ratio = float(
        2.0
        * excluded
        * density
        * magnitude
        / (next_degree * (next_degree + 1.0))
    )
    scaled = float(interaction_ratio * next_degree**5)
    monotone = bool(0.0 < eigen_recurrence < 1.0 and 0.0 < recurrence < 1.0)
    closed = bool(
        monotone
        and magnitude > 0.0
        and interaction_ratio > 0.0
        and math.isfinite(scaled)
    )
    return Chapter6WLCH1InteractionRatio(
        maximum_degree=maximum,
        next_even_degree=next_degree,
        molecular_density=density,
        angular_excluded_scale=excluded,
        first_omitted_onsager_magnitude=magnitude,
        recurrence_ratio=recurrence,
        interaction_h1_ratio=interaction_ratio,
        inverse_fifth_scaled_ratio=scaled,
        recurrence_monotone_closed=monotone,
        closed=closed,
        status=(
            "chapter6_wlc_h1_interaction_ratio_closed"
            if closed
            else "chapter6_wlc_h1_interaction_ratio_not_closed"
        ),
    )


def evaluate_chapter6_wlc_sobolev_source_tail(
    envelope: Chapter6WLCGradientEnvelope,
    maximum_degree: int,
    angular_excluded_scale: float,
) -> Chapter6WLCSobolevSourceTail:
    """Convert the all-length WLC H1 bound into a source residual."""

    if not isinstance(envelope, Chapter6WLCGradientEnvelope):
        raise TypeError("envelope must be a Chapter6WLCGradientEnvelope")
    if not envelope.closed:
        raise ValueError("gradient envelope must be closed")
    maximum = _even_degree(maximum_degree, "maximum_degree")
    if maximum != envelope.source.result.state.basis.maximum_degree:
        raise ValueError("maximum_degree must match the projected source")
    excluded = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    ratio = chapter6_wlc_h1_interaction_ratio(
        maximum,
        envelope.molecular_density,
        excluded,
    )
    squared = float(
        ratio.interaction_h1_ratio * envelope.normalized_gradient_bound**2
    )
    residual = float(math.sqrt(squared))
    closed = bool(
        ratio.closed
        and squared > 0.0
        and residual > 0.0
        and math.isfinite(residual)
    )
    return Chapter6WLCSobolevSourceTail(
        envelope=envelope,
        interaction_ratio=ratio,
        maximum_degree=maximum,
        next_even_degree=ratio.next_even_degree,
        molecular_density=envelope.molecular_density,
        angular_excluded_scale=excluded,
        normalized_gradient_bound=envelope.normalized_gradient_bound,
        inverse_fifth_scaled_ratio=ratio.inverse_fifth_scaled_ratio,
        energy_residual_squared_bound=squared,
        energy_residual_bound=residual,
        source_specific_residual_closed=closed,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_sobolev_source_tail_closed"
            if closed
            else "chapter6_wlc_sobolev_source_tail_not_closed"
        ),
    )


def evaluate_chapter6_wlc_sobolev_contraction_budget(
    source_tail: Chapter6WLCSobolevSourceTail,
    low_block: Chapter6FixedDensitySusceptibilityBlock,
    occupation: Chapter6ContinuumOccupationBound,
    occupation_radius: Chapter6ContinuumOccupationRadius,
) -> Chapter6WLCSobolevContractionBudget:
    """Combine the WLC H1 source residual with the center contraction."""

    if not isinstance(source_tail, Chapter6WLCSobolevSourceTail):
        raise TypeError("source_tail must be a Chapter6WLCSobolevSourceTail")
    if not isinstance(low_block, Chapter6FixedDensitySusceptibilityBlock):
        raise TypeError(
            "low_block must be a Chapter6FixedDensitySusceptibilityBlock"
        )
    if not isinstance(occupation, Chapter6ContinuumOccupationBound):
        raise TypeError("occupation must be a Chapter6ContinuumOccupationBound")
    if not isinstance(occupation_radius, Chapter6ContinuumOccupationRadius):
        raise TypeError(
            "occupation_radius must be a Chapter6ContinuumOccupationRadius"
        )
    root = source_tail.envelope.source
    if any(
        item is not root
        for item in (
            low_block.source,
            occupation.source,
            occupation_radius.source,
        )
    ):
        raise ValueError("every Sobolev budget input must use the same source")
    if source_tail.maximum_degree != low_block.maximum_degree:
        raise ValueError("Sobolev tail and low block must use the same cutoff")
    if not math.isclose(
        source_tail.angular_excluded_scale,
        low_block.angular_excluded_scale,
        rel_tol=1e-12,
        abs_tol=1e-14,
    ):
        raise ValueError("Sobolev tail and low block excluded scales differ")
    if not math.isclose(
        occupation.field_error_bound,
        0.0,
        rel_tol=0.0,
        abs_tol=1e-15,
    ) or not math.isclose(
        occupation_radius.source_tail_linf_bound,
        0.0,
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("Sobolev budget occupation inputs must be zero-shift")

    low = _positive_real(
        low_block.response_norm_upper_bound,
        "low_response_bound",
    )
    high = _positive_real(
        occupation.contraction_ratio,
        "high_response_bound",
    )
    cross, center = chapter6_positive_block_operator_bound(low, high)
    state = root.result.state
    embedding_squared = float(
        2.0
        * low_block.angular_excluded_scale
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[0]
        + low_block.maier_saupe_strength * state.target_molecular_density
    )
    embedding = float(math.sqrt(embedding_squared))
    if center < 1.0:
        energy_error = float(
            source_tail.energy_residual_bound / (1.0 - center)
        )
        field_error = float(embedding * energy_error)
        multiplier_error = field_error
        generator_error = float(field_error + multiplier_error)
    else:
        energy_error = float("inf")
        field_error = float("inf")
        multiplier_error = float("inf")
        generator_error = float("inf")
    radius = _positive_real(
        occupation_radius.radius_lower_bound,
        "certified_occupation_radius",
    )
    budget_closed = bool(
        source_tail.closed
        and low_block.finite_block_closed
        and occupation.reference_transfer_enclosed
        and occupation_radius.reference_transfer_enclosed
        and center < 1.0
        and all(
            math.isfinite(value)
            for value in (
                embedding_squared,
                embedding,
                energy_error,
                field_error,
                generator_error,
            )
        )
    )
    subordinate = bool(budget_closed and generator_error < radius)
    return Chapter6WLCSobolevContractionBudget(
        source_tail=source_tail,
        low_block=low_block,
        occupation=occupation,
        occupation_radius=occupation_radius,
        low_response_bound=low,
        high_response_bound=high,
        cross_block_bound=cross,
        center_block_operator_bound=center,
        total_interaction_embedding_squared=embedding_squared,
        total_interaction_embedding=embedding,
        candidate_energy_error_bound=energy_error,
        candidate_field_error_bound=field_error,
        candidate_multiplier_error_bound=multiplier_error,
        candidate_total_generator_error_bound=generator_error,
        certified_occupation_radius=radius,
        candidate_radius_subordinate=subordinate,
        sobolev_budget_closed=budget_closed,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_sobolev_budget_closed"
            if budget_closed
            else "chapter6_wlc_sobolev_budget_not_closed"
        ),
    )
