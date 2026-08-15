"""Unified chromonic free-energy ledger for Chapters 3, 5, and 6."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import (
    AngularGrid,
    integrate,
    nematic_order_parameter,
    normalize_odf,
    onsager_field,
    orientational_entropy,
)


@dataclass(frozen=True)
class UnifiedChromonicFreeEnergyState:
    """Separated terms in a switchable chromonic free-energy model."""

    beta: float
    stacking_energy: float
    maier_saupe_strength: float
    cylinder_length_unit: float
    cylinder_diameter: float
    total_aggregate_density: float
    molecular_density: float
    order_parameter: float
    angular_excluded_volume_average: float
    stacking_free_energy_density: float
    mixing_free_energy_density: float
    orientational_entropy_density: float
    excluded_volume_free_energy_density: float
    meanfield_free_energy_density: float
    total_free_energy_density: float


@dataclass(frozen=True)
class UnifiedChromonicThermodynamicState:
    """Length-resolved derivatives from the unified free-energy ledger."""

    free_energy: UnifiedChromonicFreeEnergyState
    lengths: np.ndarray
    aggregate_densities: np.ndarray
    aggregate_chemical_potentials: np.ndarray
    ideal_mixing_pressure: float
    excluded_volume_pressure: float
    meanfield_pressure: float
    osmotic_pressure: float


@dataclass(frozen=True)
class UnifiedOnsagerMaierSaupeCompetition:
    """Fixed-ODF competition between excluded-volume and mean-field length slopes."""

    thermodynamic_state: UnifiedChromonicThermodynamicState
    excluded_length_coefficient: float
    meanfield_length_coefficient: float
    net_length_coefficient: float
    critical_maier_saupe_strength: float
    dominant_length_term: str
    length_trend: str


@dataclass(frozen=True)
class UnifiedOnsagerMaierSaupeLengthTrendScan:
    """Scan of the unified length trend as Maier-Saupe strength varies."""

    scan_kind: str
    points: tuple[UnifiedOnsagerMaierSaupeCompetition, ...]
    maier_saupe_strengths: np.ndarray
    excluded_length_coefficients: np.ndarray
    meanfield_length_coefficients: np.ndarray
    net_length_coefficients: np.ndarray
    trend_labels: tuple[str, ...]
    dominant_terms: tuple[str, ...]
    critical_maier_saupe_strength: float
    predicted_zero_strength: float
    crossover_bracket: tuple[float, float]
    minimum_scanned_strength_favoring_long_aggregates: float
    interpretation: str


@dataclass(frozen=True)
class UnifiedSaltScreenedEffectiveDiameterPoint:
    """One screened-effective-diameter thermodynamic point."""

    screening_length_nm: float
    effective_diameter: float
    salt_rank: str
    thermodynamic_state: UnifiedChromonicThermodynamicState
    excluded_length_coefficient: float
    excluded_pressure: float


@dataclass(frozen=True)
class UnifiedSaltScreenedEffectiveDiameterResponse:
    """Salt-screening response of the Onsager excluded-volume channel."""

    screening_model: str
    hard_core_diameter: float
    screened_diameter_amplitude: float
    screening_decay_length_nm: float
    points: tuple[UnifiedSaltScreenedEffectiveDiameterPoint, ...]
    screening_lengths_nm: np.ndarray
    effective_diameters: np.ndarray
    excluded_length_coefficients: np.ndarray
    excluded_pressures: np.ndarray
    all_excluded_responses_positive: bool
    can_supply_negative_molecular_channel: bool
    salt_trend: str


@dataclass(frozen=True)
class UnifiedCounterionMolecularChannel:
    """Length-linear counterion/free-energy channel in the unified ledger."""

    channel_form: str
    baseline_thermodynamic_state: UnifiedChromonicThermodynamicState
    counterion_molecular_coefficient: float
    molecular_density: float
    counterion_free_energy_density: float
    counterion_chemical_potentials: np.ndarray
    counterion_pressure: float
    corrected_free_energy_density: float
    corrected_chemical_potentials: np.ndarray
    corrected_osmotic_pressure: float
    reservoir_assignment_chemical_potentials: np.ndarray
    reservoir_assignment_pressure_shift: float
    chemical_potential_gap_if_reservoir: np.ndarray
    max_abs_chemical_potential_gap_if_reservoir: float
    reservoir_assignment_preserves_channel: bool
    supplies_negative_molecular_channel: bool


@dataclass(frozen=True)
class UnifiedCounterionBindingDerivedChannel:
    """Unified channel whose molecular coefficient is derived from binding terms."""

    source_model: str
    binding_point: object
    release_entropy_coefficient: float
    langmuir_site_free_energy_difference: float
    occupancy_order_bonus_coefficient: float
    extra_order_bonus_coefficient: float
    derived_molecular_coefficient: float
    target_molecular_coefficient: float
    coefficient_residual: float
    channel: UnifiedCounterionMolecularChannel
    binding_law_is_pressure_neutral: bool


@dataclass(frozen=True)
class UnifiedCloudShadowOsmoticMechanismCandidate:
    """One mechanism scored against a cloud/shadow osmotic-offset target."""

    mechanism_name: str
    mechanism_type: str
    pressure_shift: float
    target_pressure_shift: float
    pressure_direction_matches: bool
    pressure_closure_fraction: float
    changes_length_chemical_potentials: bool
    can_close_target: bool
    status: str


@dataclass(frozen=True)
class UnifiedCloudShadowOsmoticMechanismLedger:
    """Mechanism ledger for a positive cloud osmotic-offset target."""

    target_osmotic_offset_free_energy_density: float
    required_cloud_pressure_shift: float
    candidates: tuple[UnifiedCloudShadowOsmoticMechanismCandidate, ...]
    accepted_pure_offset_mechanism: str
    pressure_neutral_mechanisms: tuple[str, ...]
    pressure_active_mu_coupled_mechanisms: tuple[str, ...]
    next_mechanism_target: str


@dataclass(frozen=True)
class UnifiedReservoirActivityOsmoticOffset:
    """Log-activity reservoir model for a cloud osmotic offset."""

    activity_name: str
    model_form: str
    low_activity: float
    high_activity: float
    log_activity_ratio: float
    target_osmotic_offset_free_energy_density: float
    required_reservoir_susceptibility: float
    low_activity_offset: float
    high_activity_offset: float
    high_activity_pressure_shift: float
    changes_length_chemical_potentials: bool
    can_close_cloud_shadow_pressure_target: bool
    susceptibility_sign: str
    next_derivation_target: str


@dataclass(frozen=True)
class UnifiedLangmuirReservoirOsmoticOffset:
    """Phase-dependent Langmuir reservoir model for a cloud osmotic offset."""

    activity_name: str
    model_form: str
    low_activity: float
    high_activity: float
    isotropic_binding_constant: float
    nematic_binding_constant: float
    required_nematic_binding_multiplier: float
    reservoir_site_density: float
    target_osmotic_offset_free_energy_density: float
    low_activity_offset: float
    high_activity_offset: float
    high_activity_pressure_shift: float
    equivalent_log_activity_susceptibility: float
    changes_length_chemical_potentials: bool
    can_close_cloud_shadow_pressure_target: bool
    mechanism_sign: str
    next_derivation_target: str


@dataclass(frozen=True)
class UnifiedOrderCoupledLangmuirReservoirOsmoticOffset:
    """Order-coupled Langmuir reservoir target for a cloud osmotic offset."""

    langmuir: UnifiedLangmuirReservoirOsmoticOffset
    binding_law: str
    isotropic_order_parameter: float
    nematic_order_parameter: float
    order_parameter_gap: float
    required_order_coupling: float
    required_order_coupling_sign: str
    reconstructed_nematic_binding_multiplier: float
    reconstructed_high_activity_offset: float
    can_close_cloud_shadow_pressure_target: bool
    compatible_with_pressure_only_target: bool
    next_derivation_target: str


@dataclass(frozen=True)
class UnifiedOrderCoupledLangmuirSiteFreeEnergyDerivation:
    """Variational site-free-energy derivation of an order-coupled reservoir."""

    source: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset
    site_free_energy_form: str
    activity_name: str
    baseline_binding_constant: float
    order_coupling: float
    isotropic_binding_constant: float
    nematic_binding_constant: float
    isotropic_low_activity_occupancy: float
    isotropic_high_activity_occupancy: float
    nematic_low_activity_occupancy: float
    nematic_high_activity_occupancy: float
    isotropic_low_activity_site_grand_potential: float
    isotropic_high_activity_site_grand_potential: float
    nematic_low_activity_site_grand_potential: float
    nematic_high_activity_site_grand_potential: float
    site_stationarity_residuals: np.ndarray
    max_abs_stationarity_residual: float
    reconstructed_nematic_binding_multiplier: float
    reconstructed_high_activity_offset: float
    target_high_activity_offset: float
    max_abs_offset_residual: float
    high_activity_pressure_shift: float
    changes_length_chemical_potentials: bool
    free_energy_minimization_derives_binding_law: bool
    next_derivation_target: str


@dataclass(frozen=True)
class UnifiedCrowdingFreeVolumeOrderCoupling:
    """Crowding/free-volume mechanism for the order-coupled reservoir term."""

    source: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset
    site_free_energy_derivation: UnifiedOrderCoupledLangmuirSiteFreeEnergyDerivation
    mechanism_form: str
    crowder_osmotic_pressure: float
    required_free_volume_per_order: float
    required_free_volume_between_phases: float
    nematic_minus_isotropic_binding_bonus: float
    reconstructed_order_coupling: float
    sign: str
    changes_length_chemical_potentials: bool
    can_reproduce_reservoir_offset: bool
    next_derivation_target: str


@dataclass(frozen=True)
class UnifiedCrowdingFreeVolumePressureWindow:
    """Crowder-pressure window for a free-volume reservoir mechanism."""

    source: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset
    points: tuple[UnifiedCrowdingFreeVolumeOrderCoupling, ...]
    crowder_osmotic_pressures: np.ndarray
    required_free_volume_per_order: np.ndarray
    required_free_volume_between_phases: np.ndarray
    max_free_volume_between_phases: float
    feasible_flags: tuple[bool, ...]
    feasibility_rule: str
    minimum_feasible_crowder_osmotic_pressure: float
    best_margin_point: UnifiedCrowdingFreeVolumeOrderCoupling
    infeasible_low_pressure_count: int
    all_points_reproduce_reservoir_offset: bool
    next_derivation_target: str


@dataclass(frozen=True)
class UnifiedIdealCrowderConcentrationWindow:
    """Ideal-crowder concentration map for the free-volume pressure window."""

    source: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset
    pressure_window: UnifiedCrowdingFreeVolumePressureWindow
    concentration_model: str
    site_volume_scale: float
    crowder_concentrations: np.ndarray
    crowder_osmotic_pressures: np.ndarray
    feasible_flags: tuple[bool, ...]
    minimum_feasible_crowder_concentration: float
    minimum_feasible_crowder_osmotic_pressure: float
    max_free_volume_between_phases: float
    next_derivation_target: str


@dataclass(frozen=True)
class UnifiedVirialCrowderConcentrationWindow:
    """Second-virial crowder concentration map for the pressure window."""

    source: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset
    pressure_window: UnifiedCrowdingFreeVolumePressureWindow
    concentration_model: str
    site_volume_scale: float
    second_virial_coefficient: float
    crowder_concentrations: np.ndarray
    ideal_pressure_component: np.ndarray
    virial_pressure_component: np.ndarray
    crowder_osmotic_pressures: np.ndarray
    feasible_flags: tuple[bool, ...]
    minimum_feasible_crowder_concentration: float
    minimum_feasible_crowder_osmotic_pressure: float
    max_free_volume_between_phases: float
    next_derivation_target: str


def _validate_positive_finite(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _validate_nonnegative_finite(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _validate_finite(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _validate_length_state(
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray(lengths, dtype=float)
    aggregate_densities = np.asarray(aggregate_densities, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if aggregate_densities.shape != lengths.shape:
        raise ValueError("aggregate_densities must match lengths")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(~np.isfinite(aggregate_densities)) or np.any(aggregate_densities <= 0.0):
        raise ValueError("aggregate_densities must be finite and positive")
    return lengths, aggregate_densities


def unified_chromonic_free_energy(
    grid: AngularGrid,
    distribution: np.ndarray,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    cylinder_length_unit: float,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    azimuth_points: int = 192,
) -> UnifiedChromonicFreeEnergyState:
    """Compute a first unified Onsager/Maier-Saupe free-energy ledger.

    The model separates:

        F_stack + F_mix + F_orient + F_excluded + F_meanfield.

    The excluded-volume term uses the slender-cylinder Onsager pair volume
    `2 (l L0) (m L0) D |sin gamma|`. The Maier-Saupe term is kept switchable
    and attractive for positive `maier_saupe_strength`.
    """

    beta = _validate_positive_finite(beta, "beta")
    stacking_energy = float(stacking_energy)
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    length_unit = _validate_positive_finite(cylinder_length_unit, "cylinder_length_unit")
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    strength = _validate_nonnegative_finite(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    lengths, aggregate_densities = _validate_length_state(
        lengths,
        aggregate_densities,
    )
    normalized = normalize_odf(grid, distribution)

    total_aggregate_density = float(np.sum(aggregate_densities))
    molecular_density = float(np.dot(lengths, aggregate_densities))
    order_parameter = nematic_order_parameter(grid, normalized)
    field = onsager_field(grid, normalized, azimuth_points=azimuth_points)
    angular_average = integrate(grid, normalized * field)

    stacking = beta * stacking_energy * total_aggregate_density
    mixing = float(np.sum(aggregate_densities * (np.log(aggregate_densities) - 1.0)))
    orientational = total_aggregate_density * orientational_entropy(grid, normalized)
    excluded = diameter * length_unit**2 * angular_average * molecular_density**2
    meanfield = -0.5 * strength * molecular_density**2 * order_parameter**2
    total = stacking + mixing + orientational + excluded + meanfield

    return UnifiedChromonicFreeEnergyState(
        beta=beta,
        stacking_energy=stacking_energy,
        maier_saupe_strength=strength,
        cylinder_length_unit=length_unit,
        cylinder_diameter=diameter,
        total_aggregate_density=total_aggregate_density,
        molecular_density=molecular_density,
        order_parameter=float(order_parameter),
        angular_excluded_volume_average=float(angular_average),
        stacking_free_energy_density=float(stacking),
        mixing_free_energy_density=float(mixing),
        orientational_entropy_density=float(orientational),
        excluded_volume_free_energy_density=float(excluded),
        meanfield_free_energy_density=float(meanfield),
        total_free_energy_density=float(total),
    )


def unified_chromonic_thermodynamic_state(
    grid: AngularGrid,
    distribution: np.ndarray,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    cylinder_length_unit: float,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    azimuth_points: int = 192,
) -> UnifiedChromonicThermodynamicState:
    """Compute fixed-ODF chemical potentials and pressure from the ledger."""

    lengths, aggregate_densities = _validate_length_state(
        lengths,
        aggregate_densities,
    )
    free_energy = unified_chromonic_free_energy(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        beta=beta,
        stacking_energy=stacking_energy,
        cylinder_length_unit=cylinder_length_unit,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=maier_saupe_strength,
        azimuth_points=azimuth_points,
    )
    orientational_entropy_per_aggregate = (
        free_energy.orientational_entropy_density
        / free_energy.total_aggregate_density
    )
    excluded_coefficient = (
        free_energy.cylinder_diameter
        * free_energy.cylinder_length_unit**2
        * free_energy.angular_excluded_volume_average
    )
    meanfield_linear_coefficient = (
        -free_energy.maier_saupe_strength
        * free_energy.molecular_density
        * free_energy.order_parameter**2
    )
    aggregate_chemical_potentials = (
        free_energy.beta * free_energy.stacking_energy
        + np.log(aggregate_densities)
        + orientational_entropy_per_aggregate
        + 2.0 * excluded_coefficient * free_energy.molecular_density * lengths
        + meanfield_linear_coefficient * lengths
    )
    ideal_mixing_pressure = free_energy.total_aggregate_density
    excluded_volume_pressure = free_energy.excluded_volume_free_energy_density
    meanfield_pressure = free_energy.meanfield_free_energy_density
    osmotic_pressure = float(
        np.dot(aggregate_densities, aggregate_chemical_potentials)
        - free_energy.total_free_energy_density
    )
    return UnifiedChromonicThermodynamicState(
        free_energy=free_energy,
        lengths=lengths.copy(),
        aggregate_densities=aggregate_densities.copy(),
        aggregate_chemical_potentials=aggregate_chemical_potentials,
        ideal_mixing_pressure=float(ideal_mixing_pressure),
        excluded_volume_pressure=float(excluded_volume_pressure),
        meanfield_pressure=float(meanfield_pressure),
        osmotic_pressure=osmotic_pressure,
    )


def diagnose_unified_onsager_maier_saupe_competition(
    grid: AngularGrid,
    distribution: np.ndarray,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    cylinder_length_unit: float,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    azimuth_points: int = 192,
) -> UnifiedOnsagerMaierSaupeCompetition:
    """Expose the competing length slopes from Onsager and Maier-Saupe terms."""

    thermo = unified_chromonic_thermodynamic_state(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        beta=beta,
        stacking_energy=stacking_energy,
        cylinder_length_unit=cylinder_length_unit,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=maier_saupe_strength,
        azimuth_points=azimuth_points,
    )
    free = thermo.free_energy
    excluded_coefficient = (
        2.0
        * free.cylinder_diameter
        * free.cylinder_length_unit**2
        * free.angular_excluded_volume_average
        * free.molecular_density
    )
    meanfield_coefficient = (
        -free.maier_saupe_strength
        * free.molecular_density
        * free.order_parameter**2
    )
    if abs(free.order_parameter) > 0.0:
        critical = (
            2.0
            * free.cylinder_diameter
            * free.cylinder_length_unit**2
            * free.angular_excluded_volume_average
            / (free.order_parameter**2)
        )
    else:
        critical = float("inf")
    net = float(excluded_coefficient + meanfield_coefficient)
    if net > 0.0:
        dominant = "excluded_volume"
        trend = "long_aggregates_penalized"
    elif net < 0.0:
        dominant = "maier_saupe"
        trend = "long_aggregates_favored"
    else:
        dominant = "balanced"
        trend = "length_neutral"
    return UnifiedOnsagerMaierSaupeCompetition(
        thermodynamic_state=thermo,
        excluded_length_coefficient=float(excluded_coefficient),
        meanfield_length_coefficient=float(meanfield_coefficient),
        net_length_coefficient=net,
        critical_maier_saupe_strength=float(critical),
        dominant_length_term=dominant,
        length_trend=trend,
    )


def scan_unified_onsager_maier_saupe_length_trends(
    grid: AngularGrid,
    distribution: np.ndarray,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    cylinder_length_unit: float,
    cylinder_diameter: float,
    maier_saupe_strengths: tuple[float, ...],
    azimuth_points: int = 192,
) -> UnifiedOnsagerMaierSaupeLengthTrendScan:
    """Scan when Onsager exclusion or Maier-Saupe attraction controls length."""

    strengths = np.asarray(maier_saupe_strengths, dtype=float)
    if strengths.ndim != 1 or strengths.size == 0:
        raise ValueError("maier_saupe_strengths must be a nonempty sequence")
    if np.any(~np.isfinite(strengths)) or np.any(strengths < 0.0):
        raise ValueError("maier_saupe_strengths must be finite and nonnegative")
    if np.any(np.diff(strengths) < 0.0):
        raise ValueError("maier_saupe_strengths must be sorted")

    points = tuple(
        diagnose_unified_onsager_maier_saupe_competition(
            grid=grid,
            distribution=distribution,
            lengths=lengths,
            aggregate_densities=aggregate_densities,
            beta=beta,
            stacking_energy=stacking_energy,
            cylinder_length_unit=cylinder_length_unit,
            cylinder_diameter=cylinder_diameter,
            maier_saupe_strength=float(strength),
            azimuth_points=azimuth_points,
        )
        for strength in strengths
    )
    excluded = np.asarray(
        [point.excluded_length_coefficient for point in points],
        dtype=float,
    )
    meanfield = np.asarray(
        [point.meanfield_length_coefficient for point in points],
        dtype=float,
    )
    net = np.asarray([point.net_length_coefficient for point in points], dtype=float)
    trends = tuple(point.length_trend for point in points)
    dominant = tuple(point.dominant_length_term for point in points)
    critical = float(points[0].critical_maier_saupe_strength)
    predicted_zero = critical

    bracket = (float("nan"), float("nan"))
    for left, right, left_net, right_net in zip(
        strengths[:-1],
        strengths[1:],
        net[:-1],
        net[1:],
    ):
        if left_net == 0.0:
            bracket = (float(left), float(left))
            break
        if left_net > 0.0 and right_net < 0.0:
            bracket = (float(left), float(right))
            break
        if right_net == 0.0:
            bracket = (float(right), float(right))
            break

    favored = strengths[net < 0.0]
    if favored.size:
        minimum_favored = float(favored[0])
    else:
        minimum_favored = float("nan")

    return UnifiedOnsagerMaierSaupeLengthTrendScan(
        scan_kind="unified_onsager_maier_saupe_length_trend_scan",
        points=points,
        maier_saupe_strengths=strengths.copy(),
        excluded_length_coefficients=excluded,
        meanfield_length_coefficients=meanfield,
        net_length_coefficients=net,
        trend_labels=trends,
        dominant_terms=dominant,
        critical_maier_saupe_strength=critical,
        predicted_zero_strength=predicted_zero,
        crossover_bracket=bracket,
        minimum_scanned_strength_favoring_long_aggregates=minimum_favored,
        interpretation=(
            "The unified free-energy scan separates the excluded-volume "
            "penalty versus Maier-Saupe attraction as length-linear chemical "
            "potential slopes. Positive net slope penalizes long aggregates; "
            "negative net slope favors them."
        ),
    )


def diagnose_unified_salt_screened_effective_diameter_response(
    grid: AngularGrid,
    distribution: np.ndarray,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    cylinder_length_unit: float,
    hard_core_diameter: float,
    screened_diameter_amplitude: float,
    screening_length_nm_values: tuple[float, ...] | list[float] | np.ndarray,
    screening_decay_length_nm: float,
    maier_saupe_strength: float = 0.0,
    azimuth_points: int = 192,
) -> UnifiedSaltScreenedEffectiveDiameterResponse:
    """Check the salt-screened effective-diameter part of the unified free energy.

    The diagnostic keeps the ODF and aggregate distribution fixed, then inserts
    salt through `D_eff(lambda_D) = D_hard + D_screen exp(-a/lambda_D)`.
    Shorter Debye length means higher salt and weaker electrostatic diameter.
    """

    hard_core = _validate_positive_finite(hard_core_diameter, "hard_core_diameter")
    screened_amplitude = _validate_nonnegative_finite(
        screened_diameter_amplitude,
        "screened_diameter_amplitude",
    )
    decay_length = _validate_positive_finite(
        screening_decay_length_nm,
        "screening_decay_length_nm",
    )
    screening_lengths = np.asarray(screening_length_nm_values, dtype=float)
    if screening_lengths.ndim != 1 or len(screening_lengths) == 0:
        raise ValueError(
            "screening_length_nm_values must be a nonempty one-dimensional array"
        )
    if np.any(~np.isfinite(screening_lengths)) or np.any(screening_lengths <= 0.0):
        raise ValueError("screening_length_nm_values must be finite and positive")

    points: list[UnifiedSaltScreenedEffectiveDiameterPoint] = []
    for index, screening_length in enumerate(screening_lengths):
        effective_diameter = hard_core + screened_amplitude * np.exp(
            -decay_length / screening_length
        )
        thermo = unified_chromonic_thermodynamic_state(
            grid=grid,
            distribution=distribution,
            lengths=lengths,
            aggregate_densities=aggregate_densities,
            beta=beta,
            stacking_energy=stacking_energy,
            cylinder_length_unit=cylinder_length_unit,
            cylinder_diameter=float(effective_diameter),
            maier_saupe_strength=maier_saupe_strength,
            azimuth_points=azimuth_points,
        )
        free = thermo.free_energy
        excluded_length_coefficient = (
            2.0
            * free.cylinder_diameter
            * free.cylinder_length_unit**2
            * free.angular_excluded_volume_average
            * free.molecular_density
        )
        if index == 0:
            salt_rank = "low_salt_long_debye"
        elif index == len(screening_lengths) - 1:
            salt_rank = "high_salt_short_debye"
        else:
            salt_rank = "intermediate_salt"
        points.append(
            UnifiedSaltScreenedEffectiveDiameterPoint(
                screening_length_nm=float(screening_length),
                effective_diameter=float(effective_diameter),
                salt_rank=salt_rank,
                thermodynamic_state=thermo,
                excluded_length_coefficient=float(excluded_length_coefficient),
                excluded_pressure=float(thermo.excluded_volume_pressure),
            )
        )

    effective_diameters = np.array([point.effective_diameter for point in points])
    excluded_coefficients = np.array(
        [point.excluded_length_coefficient for point in points]
    )
    excluded_pressures = np.array([point.excluded_pressure for point in points])
    positive = bool(
        np.all(effective_diameters > 0.0)
        and np.all(excluded_coefficients > 0.0)
        and np.all(excluded_pressures > 0.0)
    )
    if (
        len(screening_lengths) > 1
        and np.all(np.diff(screening_lengths) < 0.0)
        and np.all(np.diff(effective_diameters) < 0.0)
        and np.all(np.diff(excluded_coefficients) < 0.0)
        and np.all(np.diff(excluded_pressures) < 0.0)
    ):
        salt_trend = "increasing_salt_reduces_excluded_penalty"
    else:
        salt_trend = "nonmonotone_or_unsorted_screening_response"

    return UnifiedSaltScreenedEffectiveDiameterResponse(
        screening_model="D_eff(lambda)=D_hard + D_screen exp(-a/lambda)",
        hard_core_diameter=float(hard_core),
        screened_diameter_amplitude=float(screened_amplitude),
        screening_decay_length_nm=float(decay_length),
        points=tuple(points),
        screening_lengths_nm=screening_lengths.copy(),
        effective_diameters=effective_diameters,
        excluded_length_coefficients=excluded_coefficients,
        excluded_pressures=excluded_pressures,
        all_excluded_responses_positive=positive,
        can_supply_negative_molecular_channel=False,
        salt_trend=salt_trend,
    )


def diagnose_unified_counterion_molecular_channel(
    grid: AngularGrid,
    distribution: np.ndarray,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    cylinder_length_unit: float,
    cylinder_diameter: float,
    counterion_molecular_coefficient: float,
    maier_saupe_strength: float = 0.0,
    azimuth_points: int = 192,
    tolerance: float = 1e-12,
) -> UnifiedCounterionMolecularChannel:
    """Add a pressure-neutral, length-linear counterion channel to the ledger."""

    coefficient = float(counterion_molecular_coefficient)
    if not np.isfinite(coefficient):
        raise ValueError("counterion_molecular_coefficient must be finite")
    tol = _validate_nonnegative_finite(tolerance, "tolerance")
    thermo = unified_chromonic_thermodynamic_state(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        beta=beta,
        stacking_energy=stacking_energy,
        cylinder_length_unit=cylinder_length_unit,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=maier_saupe_strength,
        azimuth_points=azimuth_points,
    )
    molecular_density = thermo.free_energy.molecular_density
    counterion_mu = coefficient * thermo.lengths
    counterion_free = float(coefficient * molecular_density)
    counterion_pressure = float(
        np.dot(thermo.aggregate_densities, counterion_mu) - counterion_free
    )
    corrected_free = thermo.free_energy.total_free_energy_density + counterion_free
    corrected_mu = thermo.aggregate_chemical_potentials + counterion_mu
    corrected_pressure = float(
        np.dot(thermo.aggregate_densities, corrected_mu) - corrected_free
    )

    reservoir_mu = np.zeros_like(counterion_mu)
    reservoir_pressure = float(-counterion_free)
    gap = counterion_mu - reservoir_mu
    max_gap = float(np.max(np.abs(gap))) if gap.size > 0 else 0.0
    preserves = bool(
        max_gap <= tol and abs(reservoir_pressure - counterion_pressure) <= tol
    )
    return UnifiedCounterionMolecularChannel(
        channel_form="f_counterion = k_c sum_l l rho_l",
        baseline_thermodynamic_state=thermo,
        counterion_molecular_coefficient=coefficient,
        molecular_density=float(molecular_density),
        counterion_free_energy_density=counterion_free,
        counterion_chemical_potentials=counterion_mu,
        counterion_pressure=counterion_pressure,
        corrected_free_energy_density=float(corrected_free),
        corrected_chemical_potentials=corrected_mu,
        corrected_osmotic_pressure=corrected_pressure,
        reservoir_assignment_chemical_potentials=reservoir_mu,
        reservoir_assignment_pressure_shift=reservoir_pressure,
        chemical_potential_gap_if_reservoir=gap,
        max_abs_chemical_potential_gap_if_reservoir=max_gap,
        reservoir_assignment_preserves_channel=preserves,
        supplies_negative_molecular_channel=bool(coefficient < 0.0),
    )


def diagnose_unified_counterion_binding_derived_channel(
    grid: AngularGrid,
    distribution: np.ndarray,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    cylinder_length_unit: float,
    cylinder_diameter: float,
    binding_point: object,
    maier_saupe_strength: float = 0.0,
    azimuth_points: int = 192,
    tolerance: float = 1e-12,
) -> UnifiedCounterionBindingDerivedChannel:
    """Derive the unified counterion molecular coefficient from binding terms."""

    release = _validate_finite(
        getattr(binding_point, "release_entropy_coefficient"),
        "binding_point.release_entropy_coefficient",
    )
    binding = _validate_finite(
        getattr(binding_point, "langmuir_site_free_energy_difference"),
        "binding_point.langmuir_site_free_energy_difference",
    )
    occupancy = _validate_finite(
        getattr(binding_point, "occupancy_order_bonus_coefficient"),
        "binding_point.occupancy_order_bonus_coefficient",
    )
    extra = _validate_finite(
        getattr(binding_point, "extra_order_bonus_coefficient"),
        "binding_point.extra_order_bonus_coefficient",
    )
    target = _validate_finite(
        getattr(binding_point, "target_additional_molecular_coefficient"),
        "binding_point.target_additional_molecular_coefficient",
    )
    derived = release + binding + occupancy + extra
    residual = derived - target
    channel = diagnose_unified_counterion_molecular_channel(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        beta=beta,
        stacking_energy=stacking_energy,
        cylinder_length_unit=cylinder_length_unit,
        cylinder_diameter=cylinder_diameter,
        counterion_molecular_coefficient=derived,
        maier_saupe_strength=maier_saupe_strength,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
    )
    return UnifiedCounterionBindingDerivedChannel(
        source_model="chapter6_two_channel_counterion_binding",
        binding_point=binding_point,
        release_entropy_coefficient=float(release),
        langmuir_site_free_energy_difference=float(binding),
        occupancy_order_bonus_coefficient=float(occupancy),
        extra_order_bonus_coefficient=float(extra),
        derived_molecular_coefficient=float(derived),
        target_molecular_coefficient=float(target),
        coefficient_residual=float(residual),
        channel=channel,
        binding_law_is_pressure_neutral=bool(abs(channel.counterion_pressure) <= tolerance),
    )


def _unified_cloud_shadow_candidate(
    mechanism_name: str,
    mechanism_type: str,
    pressure_shift: float,
    target_pressure_shift: float,
    changes_length_chemical_potentials: bool,
    can_close_target: bool,
    status: str,
) -> UnifiedCloudShadowOsmoticMechanismCandidate:
    shift = float(pressure_shift)
    target = float(target_pressure_shift)
    if abs(target) > 0.0:
        closure_fraction = shift / target
    else:
        closure_fraction = 0.0
    direction_matches = bool(
        abs(target) == 0.0
        or (shift != 0.0 and np.sign(shift) == np.sign(target))
    )
    return UnifiedCloudShadowOsmoticMechanismCandidate(
        mechanism_name=mechanism_name,
        mechanism_type=mechanism_type,
        pressure_shift=shift,
        target_pressure_shift=target,
        pressure_direction_matches=direction_matches,
        pressure_closure_fraction=float(closure_fraction),
        changes_length_chemical_potentials=bool(changes_length_chemical_potentials),
        can_close_target=bool(can_close_target),
        status=status,
    )


def diagnose_unified_cloud_shadow_osmotic_mechanism_targets(
    target_osmotic_offset_free_energy_density: float,
    salt_screened_response: UnifiedSaltScreenedEffectiveDiameterResponse | None = None,
    counterion_molecular_channel: UnifiedCounterionMolecularChannel | None = None,
    tolerance: float = 1e-12,
) -> UnifiedCloudShadowOsmoticMechanismLedger:
    """Score unified mechanisms against the Chapter 5 cloud-shadow offset target.

    The target is a cloud free-energy offset `omega_cloud`.  Since an offset
    lowers that phase pressure by the same amount, the required cloud pressure
    shift is `-omega_cloud`.
    """

    target_offset = _validate_finite(
        target_osmotic_offset_free_energy_density,
        "target_osmotic_offset_free_energy_density",
    )
    tol = _validate_nonnegative_finite(tolerance, "tolerance")
    target_pressure_shift = -target_offset
    candidates = [
        _unified_cloud_shadow_candidate(
            mechanism_name="reservoir_grand_potential_offset",
            mechanism_type="pure_osmotic_offset",
            pressure_shift=target_pressure_shift,
            target_pressure_shift=target_pressure_shift,
            changes_length_chemical_potentials=False,
            can_close_target=True,
            status="exact_pressure_offset",
        )
    ]

    if counterion_molecular_channel is not None:
        channel_shift = float(counterion_molecular_channel.counterion_pressure)
        changes_mu = bool(
            np.max(np.abs(counterion_molecular_channel.counterion_chemical_potentials))
            > tol
        )
        candidates.append(
            _unified_cloud_shadow_candidate(
                mechanism_name="counterion_molecular_channel",
                mechanism_type="length_linear_counterion_free_energy",
                pressure_shift=channel_shift,
                target_pressure_shift=target_pressure_shift,
                changes_length_chemical_potentials=changes_mu,
                can_close_target=False,
                status="pressure_neutral"
                if abs(channel_shift) <= tol
                else "pressure_active_counterion_channel",
            )
        )

    if salt_screened_response is not None:
        if len(salt_screened_response.points) < 2:
            raise ValueError("salt_screened_response must contain at least two points")
        pressure_shift = float(
            salt_screened_response.excluded_pressures[-1]
            - salt_screened_response.excluded_pressures[0]
        )
        coefficient_shift = float(
            salt_screened_response.excluded_length_coefficients[-1]
            - salt_screened_response.excluded_length_coefficients[0]
        )
        changes_mu = bool(abs(coefficient_shift) > tol)
        candidates.append(
            _unified_cloud_shadow_candidate(
                mechanism_name="salt_screened_effective_diameter",
                mechanism_type="excluded_volume_screening",
                pressure_shift=pressure_shift,
                target_pressure_shift=target_pressure_shift,
                changes_length_chemical_potentials=changes_mu,
                can_close_target=False,
                status="pressure_active_but_mu_coupled"
                if changes_mu
                else "pressure_active_without_mu_coupling",
            )
        )

    pressure_neutral = tuple(
        candidate.mechanism_name
        for candidate in candidates
        if candidate.status == "pressure_neutral"
    )
    pressure_active_mu_coupled = tuple(
        candidate.mechanism_name
        for candidate in candidates
        if candidate.status == "pressure_active_but_mu_coupled"
    )

    return UnifiedCloudShadowOsmoticMechanismLedger(
        target_osmotic_offset_free_energy_density=float(target_offset),
        required_cloud_pressure_shift=float(target_pressure_shift),
        candidates=tuple(candidates),
        accepted_pure_offset_mechanism="reservoir_grand_potential_offset",
        pressure_neutral_mechanisms=pressure_neutral,
        pressure_active_mu_coupled_mechanisms=pressure_active_mu_coupled,
        next_mechanism_target="derive_positive_nematic_cloud_osmotic_offset",
    )


def diagnose_unified_reservoir_activity_osmotic_offset(
    target_osmotic_offset_free_energy_density: float,
    low_activity: float,
    high_activity: float,
    activity_name: str = "activity",
) -> UnifiedReservoirActivityOsmoticOffset:
    """Map a cloud osmotic offset onto an ideal log-activity reservoir response."""

    target = _validate_finite(
        target_osmotic_offset_free_energy_density,
        "target_osmotic_offset_free_energy_density",
    )
    low = _validate_positive_finite(low_activity, "low_activity")
    high = _validate_positive_finite(high_activity, "high_activity")
    if high <= low:
        raise ValueError("high_activity must be greater than low_activity")
    name = str(activity_name)
    if not name:
        raise ValueError("activity_name must be nonempty")
    log_ratio = float(np.log(high / low))
    susceptibility = float(target / log_ratio)
    low_offset = 0.0
    high_offset = float(susceptibility * log_ratio)
    pressure_shift = -high_offset
    if susceptibility > 0.0:
        sign = "positive_offset_increases_with_activity"
    elif susceptibility < 0.0:
        sign = "negative_offset_decreases_with_activity"
    else:
        sign = "zero_offset"

    return UnifiedReservoirActivityOsmoticOffset(
        activity_name=name,
        model_form="omega_cloud = chi_res log(a/a0)",
        low_activity=float(low),
        high_activity=float(high),
        log_activity_ratio=log_ratio,
        target_osmotic_offset_free_energy_density=float(target),
        required_reservoir_susceptibility=susceptibility,
        low_activity_offset=float(low_offset),
        high_activity_offset=high_offset,
        high_activity_pressure_shift=float(pressure_shift),
        changes_length_chemical_potentials=False,
        can_close_cloud_shadow_pressure_target=bool(np.isclose(high_offset, target)),
        susceptibility_sign=sign,
        next_derivation_target=(
            "derive_reservoir_susceptibility_from_solvent_counterion_or_crowding"
        ),
    )


def diagnose_unified_langmuir_reservoir_osmotic_offset(
    target_osmotic_offset_free_energy_density: float,
    low_activity: float,
    high_activity: float,
    isotropic_binding_constant: float,
    reservoir_site_density: float,
    activity_name: str = "activity",
) -> UnifiedLangmuirReservoirOsmoticOffset:
    """Solve a phase-dependent Langmuir reservoir model for the osmotic target."""

    target = _validate_finite(
        target_osmotic_offset_free_energy_density,
        "target_osmotic_offset_free_energy_density",
    )
    low = _validate_positive_finite(low_activity, "low_activity")
    high = _validate_positive_finite(high_activity, "high_activity")
    if high <= low:
        raise ValueError("high_activity must be greater than low_activity")
    k_i = _validate_positive_finite(
        isotropic_binding_constant,
        "isotropic_binding_constant",
    )
    gamma = _validate_positive_finite(reservoir_site_density, "reservoir_site_density")
    name = str(activity_name)
    if not name:
        raise ValueError("activity_name must be nonempty")

    reduced_target = target / gamma
    ratio = float(np.exp(reduced_target) * (1.0 + k_i * high) / (1.0 + k_i * low))
    denominator = k_i * (high - ratio * low)
    if denominator <= 0.0:
        raise ValueError("target cannot be reached with a positive nematic binding constant")
    multiplier = float((ratio - 1.0) / denominator)
    if multiplier <= 0.0:
        raise ValueError("target implies a nonpositive nematic binding multiplier")
    k_n = float(multiplier * k_i)

    def offset(activity: float) -> float:
        raw = gamma * np.log((1.0 + k_n * activity) / (1.0 + k_i * activity))
        reference = gamma * np.log((1.0 + k_n * low) / (1.0 + k_i * low))
        return float(raw - reference)

    low_offset = offset(low)
    high_offset = offset(high)
    if multiplier > 1.0:
        sign = "nematic_reservoir_binding_stronger"
    elif multiplier < 1.0:
        sign = "nematic_reservoir_binding_weaker"
    else:
        sign = "phase_independent_binding"

    return UnifiedLangmuirReservoirOsmoticOffset(
        activity_name=name,
        model_form="omega = Gamma log[(1 + K_N a)/(1 + K_I a)]",
        low_activity=float(low),
        high_activity=float(high),
        isotropic_binding_constant=float(k_i),
        nematic_binding_constant=k_n,
        required_nematic_binding_multiplier=multiplier,
        reservoir_site_density=float(gamma),
        target_osmotic_offset_free_energy_density=float(target),
        low_activity_offset=low_offset,
        high_activity_offset=high_offset,
        high_activity_pressure_shift=float(-high_offset),
        equivalent_log_activity_susceptibility=float(target / np.log(high / low)),
        changes_length_chemical_potentials=False,
        can_close_cloud_shadow_pressure_target=bool(np.isclose(high_offset, target)),
        mechanism_sign=sign,
        next_derivation_target=(
            "derive_phase_dependent_binding_multiplier_from_counterion_solvent_or_crowding"
        ),
    )


def diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
    target_osmotic_offset_free_energy_density: float,
    low_activity: float,
    high_activity: float,
    isotropic_binding_constant: float,
    reservoir_site_density: float,
    isotropic_order_parameter: float,
    nematic_order_parameter: float,
    activity_name: str = "activity",
) -> UnifiedOrderCoupledLangmuirReservoirOsmoticOffset:
    """Map the Langmuir reservoir multiplier onto an order-coupled binding law."""

    s_i = _validate_finite(isotropic_order_parameter, "isotropic_order_parameter")
    s_n = _validate_finite(nematic_order_parameter, "nematic_order_parameter")
    if s_n <= s_i:
        raise ValueError("nematic_order_parameter must exceed isotropic_order_parameter")
    langmuir = diagnose_unified_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=(
            target_osmotic_offset_free_energy_density
        ),
        low_activity=low_activity,
        high_activity=high_activity,
        isotropic_binding_constant=isotropic_binding_constant,
        reservoir_site_density=reservoir_site_density,
        activity_name=activity_name,
    )
    gap = float(s_n - s_i)
    coupling = float(np.log(langmuir.required_nematic_binding_multiplier) / gap)
    reconstructed_multiplier = float(np.exp(coupling * gap))
    k_i = langmuir.isotropic_binding_constant
    k_n = k_i * reconstructed_multiplier
    high = langmuir.high_activity
    low = langmuir.low_activity
    gamma = langmuir.reservoir_site_density

    def offset(activity: float) -> float:
        raw = gamma * np.log((1.0 + k_n * activity) / (1.0 + k_i * activity))
        reference = gamma * np.log((1.0 + k_n * low) / (1.0 + k_i * low))
        return float(raw - reference)

    reconstructed_offset = offset(high)
    if coupling > 0.0:
        sign = "positive_nematic_binding_coupling"
    elif coupling < 0.0:
        sign = "negative_nematic_binding_coupling"
    else:
        sign = "zero_order_coupling"

    return UnifiedOrderCoupledLangmuirReservoirOsmoticOffset(
        langmuir=langmuir,
        binding_law="ln K_alpha = ln K0 + epsilon_res S_alpha",
        isotropic_order_parameter=float(s_i),
        nematic_order_parameter=float(s_n),
        order_parameter_gap=gap,
        required_order_coupling=coupling,
        required_order_coupling_sign=sign,
        reconstructed_nematic_binding_multiplier=reconstructed_multiplier,
        reconstructed_high_activity_offset=reconstructed_offset,
        can_close_cloud_shadow_pressure_target=bool(
            np.isclose(
                reconstructed_offset,
                langmuir.target_osmotic_offset_free_energy_density,
            )
        ),
        compatible_with_pressure_only_target=(
            not langmuir.changes_length_chemical_potentials
        ),
        next_derivation_target="derive_small_positive_order_coupled_reservoir_binding",
    )


def derive_unified_order_coupled_langmuir_site_free_energy(
    reservoir: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset,
    tolerance: float = 1e-10,
) -> UnifiedOrderCoupledLangmuirSiteFreeEnergyDerivation:
    """Derive the order-coupled Langmuir offset from site free-energy minima."""

    tol = _validate_nonnegative_finite(tolerance, "tolerance")
    epsilon = float(reservoir.required_order_coupling)
    s_i = float(reservoir.isotropic_order_parameter)
    s_n = float(reservoir.nematic_order_parameter)
    low = reservoir.langmuir.low_activity
    high = reservoir.langmuir.high_activity
    gamma = reservoir.langmuir.reservoir_site_density
    k_i = reservoir.langmuir.isotropic_binding_constant
    k0 = float(k_i / np.exp(epsilon * s_i))
    if not np.isfinite(k0) or k0 <= 0.0:
        raise ValueError("derived baseline binding constant must be positive")

    def binding_constant(order_parameter: float) -> float:
        return float(k0 * np.exp(epsilon * order_parameter))

    def occupancy(activity: float, order_parameter: float) -> float:
        ka = binding_constant(order_parameter) * activity
        return float(ka / (1.0 + ka))

    def site_grand_potential(activity: float, order_parameter: float) -> float:
        ka = binding_constant(order_parameter) * activity
        return float(-np.log1p(ka))

    def stationarity_residual(
        activity: float,
        order_parameter: float,
        occupation: float,
    ) -> float:
        return float(
            np.log(occupation / (1.0 - occupation))
            - np.log(k0 * activity)
            - epsilon * order_parameter
        )

    iso_low_occ = occupancy(low, s_i)
    iso_high_occ = occupancy(high, s_i)
    nem_low_occ = occupancy(low, s_n)
    nem_high_occ = occupancy(high, s_n)
    iso_low_gp = site_grand_potential(low, s_i)
    iso_high_gp = site_grand_potential(high, s_i)
    nem_low_gp = site_grand_potential(low, s_n)
    nem_high_gp = site_grand_potential(high, s_n)
    stationarity = np.array(
        [
            stationarity_residual(low, s_i, iso_low_occ),
            stationarity_residual(high, s_i, iso_high_occ),
            stationarity_residual(low, s_n, nem_low_occ),
            stationarity_residual(high, s_n, nem_high_occ),
        ],
        dtype=float,
    )
    k_n = binding_constant(s_n)
    multiplier = float(k_n / k_i)
    reconstructed_offset = float(
        gamma
        * (
            (iso_high_gp - nem_high_gp)
            - (iso_low_gp - nem_low_gp)
        )
    )
    target = float(reservoir.reconstructed_high_activity_offset)
    offset_residual = float(reconstructed_offset - target)
    max_stationarity = float(np.max(np.abs(stationarity)))
    derives = bool(
        max_stationarity <= tol
        and abs(offset_residual) <= tol
        and np.isclose(multiplier, reservoir.reconstructed_nematic_binding_multiplier)
    )

    return UnifiedOrderCoupledLangmuirSiteFreeEnergyDerivation(
        source=reservoir,
        site_free_energy_form=(
            "x log x + (1 - x) log(1 - x) - x log(K0 a) - epsilon_res S x"
        ),
        activity_name=reservoir.langmuir.activity_name,
        baseline_binding_constant=k0,
        order_coupling=epsilon,
        isotropic_binding_constant=float(k_i),
        nematic_binding_constant=float(k_n),
        isotropic_low_activity_occupancy=iso_low_occ,
        isotropic_high_activity_occupancy=iso_high_occ,
        nematic_low_activity_occupancy=nem_low_occ,
        nematic_high_activity_occupancy=nem_high_occ,
        isotropic_low_activity_site_grand_potential=iso_low_gp,
        isotropic_high_activity_site_grand_potential=iso_high_gp,
        nematic_low_activity_site_grand_potential=nem_low_gp,
        nematic_high_activity_site_grand_potential=nem_high_gp,
        site_stationarity_residuals=stationarity,
        max_abs_stationarity_residual=max_stationarity,
        reconstructed_nematic_binding_multiplier=multiplier,
        reconstructed_high_activity_offset=reconstructed_offset,
        target_high_activity_offset=target,
        max_abs_offset_residual=abs(offset_residual),
        high_activity_pressure_shift=float(-reconstructed_offset),
        changes_length_chemical_potentials=False,
        free_energy_minimization_derives_binding_law=derives,
        next_derivation_target=(
            "derive_epsilon_res_from_specific_solvent_counterion_or_crowding_microphysics"
        ),
    )


def derive_unified_crowding_free_volume_order_coupling(
    reservoir: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset,
    crowder_osmotic_pressure: float,
    tolerance: float = 1e-10,
) -> UnifiedCrowdingFreeVolumeOrderCoupling:
    """Map the required order coupling onto a crowding free-volume bonus."""

    pressure = _validate_positive_finite(
        crowder_osmotic_pressure,
        "crowder_osmotic_pressure",
    )
    site = derive_unified_order_coupled_langmuir_site_free_energy(
        reservoir,
        tolerance=tolerance,
    )
    required_per_order = float(reservoir.required_order_coupling / pressure)
    required_between_phases = float(
        required_per_order * reservoir.order_parameter_gap
    )
    bonus = float(reservoir.required_order_coupling * reservoir.order_parameter_gap)
    reconstructed = float(pressure * required_per_order)
    if required_per_order > 0.0:
        sign = "nematic_binding_strengthened_by_free_volume_release"
    elif required_per_order < 0.0:
        sign = "nematic_binding_weakened_by_free_volume_cost"
    else:
        sign = "no_order_dependent_free_volume"

    can_reproduce = bool(
        np.isclose(reconstructed, reservoir.required_order_coupling)
        and site.free_energy_minimization_derives_binding_law
    )

    return UnifiedCrowdingFreeVolumeOrderCoupling(
        source=reservoir,
        site_free_energy_derivation=site,
        mechanism_form=(
            "epsilon_res = beta_Pi_crowder * delta_free_volume_per_order"
        ),
        crowder_osmotic_pressure=float(pressure),
        required_free_volume_per_order=required_per_order,
        required_free_volume_between_phases=required_between_phases,
        nematic_minus_isotropic_binding_bonus=bonus,
        reconstructed_order_coupling=reconstructed,
        sign=sign,
        changes_length_chemical_potentials=False,
        can_reproduce_reservoir_offset=can_reproduce,
        next_derivation_target=(
            "estimate_crowder_osmotic_pressure_and_site_free_volume_anisotropy"
        ),
    )


def scan_unified_crowding_free_volume_pressure_window(
    reservoir: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset,
    crowder_osmotic_pressures: tuple[float, ...],
    max_free_volume_between_phases: float,
    tolerance: float = 1e-10,
) -> UnifiedCrowdingFreeVolumePressureWindow:
    """Scan whether a crowding pressure window can supply the reservoir coupling."""

    pressures = np.asarray(crowder_osmotic_pressures, dtype=float)
    if pressures.ndim != 1 or len(pressures) == 0:
        raise ValueError("crowder_osmotic_pressures must be a nonempty sequence")
    if np.any(~np.isfinite(pressures)) or np.any(pressures <= 0.0):
        raise ValueError("crowder_osmotic_pressures must be finite and positive")
    limit = _validate_positive_finite(
        max_free_volume_between_phases,
        "max_free_volume_between_phases",
    )

    points = tuple(
        derive_unified_crowding_free_volume_order_coupling(
            reservoir,
            crowder_osmotic_pressure=float(pressure),
            tolerance=tolerance,
        )
        for pressure in pressures
    )
    per_order = np.array(
        [point.required_free_volume_per_order for point in points],
        dtype=float,
    )
    between = np.array(
        [point.required_free_volume_between_phases for point in points],
        dtype=float,
    )
    feasible = tuple(bool(value <= limit) for value in between)
    feasible_pressures = pressures[np.asarray(feasible, dtype=bool)]
    minimum = (
        float(np.min(feasible_pressures))
        if len(feasible_pressures) > 0
        else float("nan")
    )
    margins = limit - between
    best_index = int(np.argmax(margins))
    infeasible_count = int(np.sum(~np.asarray(feasible, dtype=bool)))

    return UnifiedCrowdingFreeVolumePressureWindow(
        source=reservoir,
        points=points,
        crowder_osmotic_pressures=pressures.copy(),
        required_free_volume_per_order=per_order,
        required_free_volume_between_phases=between,
        max_free_volume_between_phases=float(limit),
        feasible_flags=feasible,
        feasibility_rule=(
            "required_free_volume_between_phases <= max_free_volume_between_phases"
        ),
        minimum_feasible_crowder_osmotic_pressure=minimum,
        best_margin_point=points[best_index],
        infeasible_low_pressure_count=infeasible_count,
        all_points_reproduce_reservoir_offset=all(
            point.can_reproduce_reservoir_offset for point in points
        ),
        next_derivation_target=(
            "map_crowder_osmotic_pressure_window_to_solvent_or_crowder_concentration"
        ),
    )


def scan_unified_ideal_crowder_concentration_window(
    reservoir: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset,
    crowder_concentrations: tuple[float, ...],
    site_volume_scale: float,
    max_free_volume_between_phases: float,
    tolerance: float = 1e-10,
) -> UnifiedIdealCrowderConcentrationWindow:
    """Map ideal crowder concentration to the free-volume pressure window."""

    concentrations = np.asarray(crowder_concentrations, dtype=float)
    if concentrations.ndim != 1 or len(concentrations) == 0:
        raise ValueError("crowder_concentrations must be a nonempty sequence")
    if np.any(~np.isfinite(concentrations)) or np.any(concentrations < 0.0):
        raise ValueError("crowder_concentrations must be finite and nonnegative")
    scale = _validate_positive_finite(site_volume_scale, "site_volume_scale")
    pressures = concentrations * scale
    if np.any(pressures <= 0.0):
        raise ValueError("crowder_concentrations must map to positive pressures")

    pressure_window = scan_unified_crowding_free_volume_pressure_window(
        reservoir,
        crowder_osmotic_pressures=tuple(float(value) for value in pressures),
        max_free_volume_between_phases=max_free_volume_between_phases,
        tolerance=tolerance,
    )
    feasible = pressure_window.feasible_flags
    feasible_concentrations = concentrations[np.asarray(feasible, dtype=bool)]
    minimum_concentration = (
        float(np.min(feasible_concentrations))
        if len(feasible_concentrations) > 0
        else float("nan")
    )

    return UnifiedIdealCrowderConcentrationWindow(
        source=reservoir,
        pressure_window=pressure_window,
        concentration_model="beta_Pi_crowder = c_crowder * v_site",
        site_volume_scale=float(scale),
        crowder_concentrations=concentrations.copy(),
        crowder_osmotic_pressures=pressures.copy(),
        feasible_flags=feasible,
        minimum_feasible_crowder_concentration=minimum_concentration,
        minimum_feasible_crowder_osmotic_pressure=(
            pressure_window.minimum_feasible_crowder_osmotic_pressure
        ),
        max_free_volume_between_phases=(
            pressure_window.max_free_volume_between_phases
        ),
        next_derivation_target=(
            "calibrate_crowder_concentration_or_site_volume_from_physical_system"
        ),
    )


def scan_unified_virial_crowder_concentration_window(
    reservoir: UnifiedOrderCoupledLangmuirReservoirOsmoticOffset,
    crowder_concentrations: tuple[float, ...],
    site_volume_scale: float,
    second_virial_coefficient: float,
    max_free_volume_between_phases: float,
    tolerance: float = 1e-10,
) -> UnifiedVirialCrowderConcentrationWindow:
    """Map a second-virial crowder EOS to the free-volume pressure window."""

    concentrations = np.asarray(crowder_concentrations, dtype=float)
    if concentrations.ndim != 1 or len(concentrations) == 0:
        raise ValueError("crowder_concentrations must be a nonempty sequence")
    if np.any(~np.isfinite(concentrations)) or np.any(concentrations < 0.0):
        raise ValueError("crowder_concentrations must be finite and nonnegative")
    scale = _validate_positive_finite(site_volume_scale, "site_volume_scale")
    b2 = _validate_nonnegative_finite(
        second_virial_coefficient,
        "second_virial_coefficient",
    )
    ideal = concentrations * scale
    virial = b2 * concentrations**2
    pressures = ideal + virial
    if np.any(pressures <= 0.0):
        raise ValueError("crowder_concentrations must map to positive pressures")

    pressure_window = scan_unified_crowding_free_volume_pressure_window(
        reservoir,
        crowder_osmotic_pressures=tuple(float(value) for value in pressures),
        max_free_volume_between_phases=max_free_volume_between_phases,
        tolerance=tolerance,
    )
    feasible = pressure_window.feasible_flags
    feasible_concentrations = concentrations[np.asarray(feasible, dtype=bool)]
    minimum_concentration = (
        float(np.min(feasible_concentrations))
        if len(feasible_concentrations) > 0
        else float("nan")
    )

    return UnifiedVirialCrowderConcentrationWindow(
        source=reservoir,
        pressure_window=pressure_window,
        concentration_model="beta_Pi_crowder = c v_site + B2 c^2",
        site_volume_scale=float(scale),
        second_virial_coefficient=float(b2),
        crowder_concentrations=concentrations.copy(),
        ideal_pressure_component=ideal.copy(),
        virial_pressure_component=virial.copy(),
        crowder_osmotic_pressures=pressures.copy(),
        feasible_flags=feasible,
        minimum_feasible_crowder_concentration=minimum_concentration,
        minimum_feasible_crowder_osmotic_pressure=(
            pressure_window.minimum_feasible_crowder_osmotic_pressure
        ),
        max_free_volume_between_phases=(
            pressure_window.max_free_volume_between_phases
        ),
        next_derivation_target=(
            "calibrate_second_virial_crowder_eos_against_solvent_or_polymer_data"
        ),
    )
