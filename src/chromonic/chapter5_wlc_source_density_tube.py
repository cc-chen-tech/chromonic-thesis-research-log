"""Algebraic density-parameter tube for the continuum Chapter 5 source."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_source_completion import (
    Chapter5WLCSourceCompletionCertificate,
)


@dataclass(frozen=True)
class Chapter5WLCMassTargetScalingIdentity:
    """Audit the density derivative after eliminating the mass multiplier."""

    molecular_density: float
    source_dimension: int
    field_scaling_derivative_norm: float
    mass_target_correction_norm: float
    corrected_derivative_norm: float
    uncorrected_identity_defect: float
    corrected_identity_defect: float
    mass_target_scaling_identity_closed: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCDensityIntervalResponseEvidence:
    """Typed response evidence over one density/source product rectangle."""

    center_molecular_density: float
    density_half_width: float
    evidence_signature: str
    low_mass_multiplier_gradient_upper: float
    high_mass_multiplier_gradient_upper: float
    density_interval_mass_newton_enclosed: bool
    center_low_response_enclosed: bool
    combined_low_response_uniform: bool
    high_response_uniform: bool
    mass_target_density_correction_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            math.isfinite(self.center_molecular_density)
            and self.center_molecular_density > 0.0
            and math.isfinite(self.density_half_width)
            and 0.0
            < self.density_half_width
            < self.center_molecular_density
            and len(self.evidence_signature) == 64
            and all(
                character in "0123456789abcdef"
                for character in self.evidence_signature
            )
            and math.isfinite(self.low_mass_multiplier_gradient_upper)
            and self.low_mass_multiplier_gradient_upper > 0.0
            and math.isfinite(self.high_mass_multiplier_gradient_upper)
            and self.high_mass_multiplier_gradient_upper > 0.0
            and all(
                isinstance(flag, (bool, np.bool_))
                for flag in (
                    self.density_interval_mass_newton_enclosed,
                    self.center_low_response_enclosed,
                    self.combined_low_response_uniform,
                    self.high_response_uniform,
                    self.mass_target_density_correction_enclosed,
                )
            )
            and self.density_interval_mass_newton_enclosed
            and self.center_low_response_enclosed
            and self.combined_low_response_uniform
            and self.high_response_uniform
            and self.mass_target_density_correction_enclosed
            and self.status
            == "chapter5_wlc_density_interval_response_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCDensityLowResponseTransfer:
    """Low-block response enclosure on density times source rectangle."""

    source_completion: Chapter5WLCSourceCompletionCertificate
    center_molecular_density: float
    density_half_width: float
    density_interval: tuple[float, float]
    center_low_response_upper: float
    fixed_density_low_variation_upper: float
    fixed_density_low_response_upper: float
    radial_response_derivative_upper: float
    density_response_derivative_upper: float
    density_response_charge_upper: float
    product_low_response_upper: float
    center_low_block_certified: bool
    low_variation_certified: bool
    combined_low_response_uniform: bool
    complete_high_response_uniform: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.source_completion.source_enclosed
            and self.density_interval[0] > 0.0
            and self.density_interval[0]
            < self.center_molecular_density
            < self.density_interval[1]
            and self.fixed_density_low_response_upper < 1.0
            and self.density_response_charge_upper >= 0.0
            and self.product_low_response_upper < 1.0
            and self.center_low_block_certified
            and self.low_variation_certified
            and self.combined_low_response_uniform
            and not self.complete_high_response_uniform
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_density_low_response_product_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCDensityHighResponseTransfer:
    """High-block response enclosure on density times source rectangle."""

    source_completion: Chapter5WLCSourceCompletionCertificate
    center_molecular_density: float
    density_half_width: float
    center_low_energy_norm: float
    center_high_energy_norm: float
    density_scaling_factor_upper: float
    response_scaling_factor_upper: float
    scaled_low_radius_upper: float
    scaled_high_radius_upper: float
    tensor_domain_low_radius: float
    tensor_domain_high_radius: float
    fixed_density_high_response_upper: float
    product_high_response_upper: float
    scaled_rectangle_inside_tensor_domain: bool
    high_block_certified: bool
    complete_high_response_uniform: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.source_completion.source_enclosed
            and self.center_molecular_density > self.density_half_width > 0.0
            and self.scaled_low_radius_upper
            <= self.tensor_domain_low_radius
            and self.scaled_high_radius_upper
            <= self.tensor_domain_high_radius
            and self.fixed_density_high_response_upper >= 0.0
            and self.product_high_response_upper < 1.0
            and self.scaled_rectangle_inside_tensor_domain
            and self.high_block_certified
            and self.complete_high_response_uniform
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_density_high_response_product_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCSourceDensityTubeCertificate:
    """Uniform source rectangle over one target-density interval."""

    source_completion: Chapter5WLCSourceCompletionCertificate
    center_molecular_density: float
    density_half_width: float
    density_interval: tuple[float, float]
    center_low_energy_norm: float
    center_high_energy_norm: float
    absolute_low_energy_bound: float
    absolute_high_energy_bound: float
    low_mass_target_correction_upper: float
    high_mass_target_correction_upper: float
    low_density_derivative_bound: float
    high_density_derivative_bound: float
    low_density_image_charge: float
    high_density_image_charge: float
    low_invariance_slack_before_density: float
    high_invariance_slack_before_density: float
    low_invariance_slack_after_density: float
    high_invariance_slack_after_density: float
    density_scaling_factor_upper: float
    scaled_low_radius_upper: float
    scaled_high_radius_upper: float
    density_response_evidence: Chapter5WLCDensityIntervalResponseEvidence
    density_interval_mass_newton_enclosed: bool
    response_uniform_over_density_interval: bool
    mass_target_density_correction_enclosed: bool
    scaled_rectangle_inside_tensor_domain: bool
    density_parameterized_source_tube: bool
    continuum_goldstone_quotient: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.source_completion.source_enclosed
            and self.density_interval[0] > 0.0
            and self.density_interval[0]
            < self.center_molecular_density
            < self.density_interval[1]
            and self.low_density_image_charge >= 0.0
            and self.high_density_image_charge >= 0.0
            and self.low_mass_target_correction_upper >= 0.0
            and self.high_mass_target_correction_upper >= 0.0
            and self.low_invariance_slack_after_density > 0.0
            and self.high_invariance_slack_after_density > 0.0
            and self.density_interval_mass_newton_enclosed
            and self.response_uniform_over_density_interval
            and self.mass_target_density_correction_enclosed
            and self.scaled_rectangle_inside_tensor_domain
            and self.density_parameterized_source_tube
            and not self.continuum_goldstone_quotient
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_source_density_tube_certified"
        )


@dataclass(frozen=True)
class Chapter5WLCStationarySourceDensityDerivative:
    """Norm envelope for the derivative of the stationary continuum source."""

    density_interval: tuple[float, float]
    preconditioned_low_charge_upper: float
    high_charge_upper: float
    majorant_determinant_lower: float
    low_stationary_derivative_upper: float
    high_stationary_derivative_upper: float
    stationary_density_derivative_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.density_interval[0] > 0.0
            and self.density_interval[0] < self.density_interval[1]
            and self.preconditioned_low_charge_upper >= 0.0
            and self.high_charge_upper >= 0.0
            and self.majorant_determinant_lower > 0.0
            and self.low_stationary_derivative_upper >= 0.0
            and self.high_stationary_derivative_upper >= 0.0
            and self.stationary_density_derivative_enclosed
            and self.status
            == "chapter5_wlc_stationary_source_density_derivative_enclosed"
        )


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _positive(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _nonnegative(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def _lower(value: Decimal) -> float:
    return math.nextafter(float(value), -math.inf)


def evaluate_chapter5_wlc_mass_target_scaling_identity(
    *,
    molecular_density: float,
    source_coordinates: object,
    fixed_mass_response: object,
    fixed_mass_multiplier_gradient: object,
    independently_differentiated_source: object,
    tolerance: float = 1e-12,
) -> Chapter5WLCMassTargetScalingIdentity:
    """Check the exact density-scaling identity with a moving mass target.

    Write the fixed-mass source map in interaction-energy coordinates as
    ``Phi(rho,x)`` and let ``a=D_x lambda``.  Differentiating the mass
    equation ``M(rho,x,lambda)=rho`` as well as the square-root field scaling
    gives

    ``partial_rho Phi = (Phi + D_x Phi x)/(2 rho) + (a-x)/rho``.

    The final term is absent only when the target molecular density is held
    fixed, which is not the physical coexistence derivative.
    """

    density = _positive(molecular_density, "molecular_density")
    tol = _positive(tolerance, "tolerance")
    source = np.asarray(source_coordinates, dtype=float)
    response = np.asarray(fixed_mass_response, dtype=float)
    gradient = np.asarray(fixed_mass_multiplier_gradient, dtype=float)
    derivative = np.asarray(
        independently_differentiated_source,
        dtype=float,
    )
    if (
        source.ndim != 1
        or source.size == 0
        or response.shape != (source.size, source.size)
        or gradient.shape != source.shape
        or derivative.shape != source.shape
        or np.any(~np.isfinite(source))
        or np.any(~np.isfinite(response))
        or np.any(~np.isfinite(gradient))
        or np.any(~np.isfinite(derivative))
    ):
        raise ValueError("mass-target scaling arrays must be finite and aligned")
    scaling = (source + response @ source) / (2.0 * density)
    correction = (gradient - source) / density
    corrected = scaling + correction
    uncorrected_defect = float(np.linalg.norm(derivative - scaling))
    corrected_defect = float(np.linalg.norm(derivative - corrected))
    closed = bool(corrected_defect <= tol)
    return Chapter5WLCMassTargetScalingIdentity(
        molecular_density=density,
        source_dimension=int(source.size),
        field_scaling_derivative_norm=float(np.linalg.norm(scaling)),
        mass_target_correction_norm=float(np.linalg.norm(correction)),
        corrected_derivative_norm=float(np.linalg.norm(corrected)),
        uncorrected_identity_defect=uncorrected_defect,
        corrected_identity_defect=corrected_defect,
        mass_target_scaling_identity_closed=closed,
        status=(
            "chapter5_wlc_mass_target_scaling_identity_closed"
            if closed
            else "chapter5_wlc_mass_target_scaling_identity_open"
        ),
    )


def certify_chapter5_wlc_stationary_source_density_derivative(
    source_density_tube: Chapter5WLCSourceDensityTubeCertificate,
) -> Chapter5WLCStationarySourceDensityDerivative:
    """Solve the two-block positive majorant for ``d x_*/d rho``.

    The source-tube certificate bounds the density derivative of the
    *preconditioned map* by ``q`` and its field derivative by the nonnegative
    matrix ``M``.  Differentiating the fixed-point equation gives

    ``u <= q + M u``.

    Directed inversion of the two-by-two M-matrix ``I-M`` therefore encloses
    the low/high norms of the stationary-source derivative.
    """

    if not isinstance(
        source_density_tube,
        Chapter5WLCSourceDensityTubeCertificate,
    ):
        raise TypeError("source_density_tube must be a typed certificate")
    if not source_density_tube.closed:
        raise ValueError("source_density_tube must be closed")
    matrix = np.asarray(
        source_density_tube
        .source_completion
        .radii_certificate
        .majorant_matrix,
        dtype=float,
    )
    if (
        matrix.shape != (2, 2)
        or np.any(~np.isfinite(matrix))
        or np.any(matrix < 0.0)
    ):
        raise ValueError("source majorant matrix must be finite and nonnegative")
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_FLOOR
        one = Decimal(1)
        m00 = Decimal.from_float(float(matrix[0, 0]))
        m01 = Decimal.from_float(float(matrix[0, 1]))
        m10 = Decimal.from_float(float(matrix[1, 0]))
        m11 = Decimal.from_float(float(matrix[1, 1]))
        determinant = (one - m00) * (one - m11) - m01 * m10
        determinant_lower = _lower(determinant)
        if determinant_lower <= 0.0:
            raise ValueError("source derivative majorant is not invertible")
        context.rounding = ROUND_CEILING
        q0 = Decimal.from_float(
            source_density_tube.low_density_derivative_bound
        )
        q1 = Decimal.from_float(
            source_density_tube.high_density_derivative_bound
        )
        low = ((one - m11) * q0 + m01 * q1) / determinant
        high = (m10 * q0 + (one - m00) * q1) / determinant
    return Chapter5WLCStationarySourceDensityDerivative(
        density_interval=source_density_tube.density_interval,
        preconditioned_low_charge_upper=(
            source_density_tube.low_density_derivative_bound
        ),
        high_charge_upper=(
            source_density_tube.high_density_derivative_bound
        ),
        majorant_determinant_lower=determinant_lower,
        low_stationary_derivative_upper=_upper(low),
        high_stationary_derivative_upper=_upper(high),
        stationary_density_derivative_enclosed=True,
        status=(
            "chapter5_wlc_stationary_source_density_derivative_enclosed"
        ),
    )


def certify_chapter5_wlc_density_low_response_transfer(
    *,
    source_completion: Chapter5WLCSourceCompletionCertificate,
    center_molecular_density: float,
    density_half_width: float,
) -> Chapter5WLCDensityLowResponseTransfer:
    """Transfer the fixed-density low response to a density/source product.

    In interaction-energy coordinates the fixed-mass source response ``B``
    obeys the same square-root density scaling as the source map.  Along a
    radial source segment,

    ``|partial_rho B| <= (|B| + |D B[x]|) / (2 rho)``.

    The certified Taylor variation has the positive form

    ``V = C3_L R_L + C3_H R_H + 1/2 C4_L R_L^2``

    ``    + C4_1 R_L R_H + 1/2 C4_2 R_H^2``.

    Differentiating that radial polynomial costs at most ``2 V``.  Hence the
    fixed-density response bound ``B0+V`` transfers across the density
    interval with the directed charge computed below.  This closes only the
    retained-low response; the complete high response remains a separate
    gate.
    """

    if not isinstance(
        source_completion,
        Chapter5WLCSourceCompletionCertificate,
    ):
        raise TypeError(
            "source_completion must be a source completion certificate"
        )
    if not source_completion.source_enclosed:
        raise ValueError("source_completion must enclose the stationary source")
    density = _positive(
        center_molecular_density,
        "center_molecular_density",
    )
    half_width = _positive(density_half_width, "density_half_width")
    if half_width >= density:
        raise ValueError("density_half_width must be smaller than the density")
    radii = source_completion.radii_certificate

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        rho = Decimal.from_float(density)
        delta = Decimal.from_float(half_width)
        rho_lower = rho - delta
        center = Decimal.from_float(radii.center_low_response_bound)
        variation = Decimal.from_float(radii.low_response_variation_bound)
        fixed_response = center + variation
        radial_derivative = Decimal(2) * variation
        density_derivative = (
            fixed_response + radial_derivative
        ) / (Decimal(2) * rho_lower)
        density_charge = delta * density_derivative
        product_response = fixed_response + density_charge

    density_interval = (
        math.nextafter(density - half_width, -math.inf),
        math.nextafter(density + half_width, math.inf),
    )
    fixed_response_upper = _upper(fixed_response)
    density_charge_upper = _upper(density_charge)
    product_response_upper = _upper(product_response)
    center_certified = bool(radii.center_low_block_certified)
    variation_certified = bool(
        radii.low_variation_certified
        and source_completion.taylor_inputs_certified
    )
    combined = bool(
        center_certified
        and variation_certified
        and product_response_upper < 1.0
    )
    return Chapter5WLCDensityLowResponseTransfer(
        source_completion=source_completion,
        center_molecular_density=density,
        density_half_width=half_width,
        density_interval=density_interval,
        center_low_response_upper=_upper(center),
        fixed_density_low_variation_upper=_upper(variation),
        fixed_density_low_response_upper=fixed_response_upper,
        radial_response_derivative_upper=_upper(radial_derivative),
        density_response_derivative_upper=_upper(density_derivative),
        density_response_charge_upper=density_charge_upper,
        product_low_response_upper=product_response_upper,
        center_low_block_certified=center_certified,
        low_variation_certified=variation_certified,
        combined_low_response_uniform=combined,
        complete_high_response_uniform=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_density_low_response_product_enclosed"
            if combined
            else "chapter5_wlc_density_low_response_product_open"
        ),
    )


def certify_chapter5_wlc_density_high_response_transfer(
    *,
    source_completion: Chapter5WLCSourceCompletionCertificate,
    center_molecular_density: float,
    density_half_width: float,
    center_low_energy_norm: float,
    center_high_energy_norm: float,
) -> Chapter5WLCDensityHighResponseTransfer:
    """Transfer the complete high response by the exact density scaling.

    The source-map identity integrated in density is

    ``Phi(rho, x) = s Phi(rho_0, s x)``,
    ``s = sqrt(rho/rho_0)``.

    Therefore its field derivative satisfies

    ``D Phi(rho, x) = (rho/rho_0) D Phi(rho_0, s x)``.

    The fixed-density high-response certificate is uniform on the declared
    tensor rectangle.  It remains valid on the density interval when the
    scaled source ball stays in that rectangle, with the response multiplied
    by the outward density ratio below.
    """

    if not isinstance(
        source_completion,
        Chapter5WLCSourceCompletionCertificate,
    ):
        raise TypeError(
            "source_completion must be a source completion certificate"
        )
    if not source_completion.source_enclosed:
        raise ValueError("source_completion must enclose the stationary source")
    density = _positive(
        center_molecular_density,
        "center_molecular_density",
    )
    half_width = _positive(density_half_width, "density_half_width")
    if half_width >= density:
        raise ValueError("density_half_width must be smaller than the density")
    low_center = _nonnegative(
        center_low_energy_norm,
        "center_low_energy_norm",
    )
    high_center = _nonnegative(
        center_high_energy_norm,
        "center_high_energy_norm",
    )
    radii = source_completion.radii_certificate

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        rho = Decimal.from_float(density)
        delta = Decimal.from_float(half_width)
        rho_lower = rho - delta
        rho_upper = rho + delta
        low_radius = Decimal.from_float(source_completion.low_radius)
        high_radius = Decimal.from_float(source_completion.high_radius)
        low_absolute = Decimal.from_float(low_center) + low_radius
        high_absolute = Decimal.from_float(high_center) + high_radius
        lower_ratio = (rho_lower / rho).sqrt()
        upper_ratio = (rho_upper / rho).sqrt()
        coordinate_scaling = max(
            abs(Decimal(1) - lower_ratio),
            abs(upper_ratio - Decimal(1)),
        )
        response_scaling = rho_upper / rho
        scaled_low = low_radius + coordinate_scaling * low_absolute
        scaled_high = high_radius + coordinate_scaling * high_absolute
        high_response = Decimal.from_float(radii.high_response_on_ball)
        product_high = response_scaling * high_response

    scaled_low_upper = _upper(scaled_low)
    scaled_high_upper = _upper(scaled_high)
    product_high_upper = _upper(product_high)
    inside = bool(
        scaled_low_upper <= source_completion.tensor_domain_low_radius
        and scaled_high_upper <= source_completion.tensor_domain_high_radius
    )
    high_certified = bool(radii.high_block_certified)
    complete = bool(
        inside
        and high_certified
        and product_high_upper < 1.0
    )
    return Chapter5WLCDensityHighResponseTransfer(
        source_completion=source_completion,
        center_molecular_density=density,
        density_half_width=half_width,
        center_low_energy_norm=low_center,
        center_high_energy_norm=high_center,
        density_scaling_factor_upper=_upper(coordinate_scaling),
        response_scaling_factor_upper=_upper(response_scaling),
        scaled_low_radius_upper=scaled_low_upper,
        scaled_high_radius_upper=scaled_high_upper,
        tensor_domain_low_radius=source_completion.tensor_domain_low_radius,
        tensor_domain_high_radius=source_completion.tensor_domain_high_radius,
        fixed_density_high_response_upper=_upper(high_response),
        product_high_response_upper=product_high_upper,
        scaled_rectangle_inside_tensor_domain=inside,
        high_block_certified=high_certified,
        complete_high_response_uniform=complete,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_density_high_response_product_enclosed"
            if complete
            else "chapter5_wlc_density_high_response_product_open"
        ),
    )


def certify_chapter5_wlc_source_density_tube(
    *,
    source_completion: Chapter5WLCSourceCompletionCertificate,
    center_molecular_density: float,
    density_half_width: float,
    center_low_energy_norm: float,
    center_high_energy_norm: float,
    density_response_evidence: Chapter5WLCDensityIntervalResponseEvidence,
) -> Chapter5WLCSourceDensityTubeCertificate:
    """Charge density variation against the existing source invariance slack.

    In interaction-energy coordinates the Onsager weight is proportional to
    density.  Both that weight and the target of the mass constraint vary
    when the physical density varies.  If ``a = D_x lambda`` is the
    fixed-mass multiplier gradient, the exact mass-elimination identity is

    ``partial_rho Phi = (Phi + D Phi x)/(2 rho) + (a-x)/rho``.

    The second term is essential: omitting it differentiates the field
    scaling while incorrectly holding the target molecular density fixed.
    The typed response evidence supplies uniform low/high bounds on ``a``.
    Consequently

    ``|(a-x)/rho| <= (|a|+|x|)/rho_lower``.

    The certified low/high response blocks and their positive cross-block
    majorant turn this identity into the two component bounds below.  This
    algebra is sufficient only when the mass interval Newton step and the
    response bounds have independently been enclosed over the same density
    interval.
    """

    if not isinstance(
        source_completion,
        Chapter5WLCSourceCompletionCertificate,
    ):
        raise TypeError(
            "source_completion must be a source completion certificate"
        )
    if not source_completion.source_enclosed:
        raise ValueError("source_completion must enclose the stationary source")
    density = _positive(
        center_molecular_density,
        "center_molecular_density",
    )
    half_width = _positive(density_half_width, "density_half_width")
    if half_width >= density:
        raise ValueError("density_half_width must be smaller than the density")
    low_center = _nonnegative(
        center_low_energy_norm,
        "center_low_energy_norm",
    )
    high_center = _nonnegative(
        center_high_energy_norm,
        "center_high_energy_norm",
    )
    if not isinstance(
        density_response_evidence,
        Chapter5WLCDensityIntervalResponseEvidence,
    ):
        raise TypeError(
            "density_response_evidence must be typed interval response evidence"
        )
    if (
        density_response_evidence.center_molecular_density != density
        or density_response_evidence.density_half_width != half_width
    ):
        raise ValueError(
            "density response evidence does not match the requested interval"
        )
    mass_newton = bool(
        density_response_evidence.density_interval_mass_newton_enclosed
    )
    response_uniform = bool(
        density_response_evidence.combined_low_response_uniform
        and density_response_evidence.high_response_uniform
    )
    mass_target_correction = bool(
        density_response_evidence.mass_target_density_correction_enclosed
    )
    radii = source_completion.radii_certificate
    slacks = np.asarray(radii.invariance_slacks, dtype=float)
    if slacks.shape != (2,) or np.any(~np.isfinite(slacks)):
        raise ValueError("source invariance slacks are invalid")

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        rho = Decimal.from_float(density)
        delta = Decimal.from_float(half_width)
        rho_lower = rho - delta
        rho_upper = rho + delta
        low_radius = Decimal.from_float(source_completion.low_radius)
        high_radius = Decimal.from_float(source_completion.high_radius)
        low_absolute = Decimal.from_float(low_center) + low_radius
        high_absolute = Decimal.from_float(high_center) + high_radius
        low_on_ball = (
            Decimal.from_float(radii.center_low_response_bound)
            + Decimal.from_float(radii.low_response_variation_bound)
        )
        high_on_ball = Decimal.from_float(radii.high_response_on_ball)
        cross = Decimal.from_float(radii.cross_block_bound)
        inverse = Decimal.from_float(radii.low_inverse_norm_bound)
        two_rho_lower = Decimal(2) * rho_lower
        low_scaling_derivative = (
            inverse
            * (
                (Decimal(1) + low_on_ball) * low_absolute
                + cross * high_absolute
            )
            / two_rho_lower
        )
        high_scaling_derivative = (
            cross * low_absolute
            + (Decimal(1) + high_on_ball) * high_absolute
        ) / two_rho_lower
        low_mass_target = (
            Decimal.from_float(
                density_response_evidence.low_mass_multiplier_gradient_upper
            )
            + low_absolute
        ) / rho_lower
        high_mass_target = (
            Decimal.from_float(
                density_response_evidence.high_mass_multiplier_gradient_upper
            )
            + high_absolute
        ) / rho_lower
        low_derivative = (
            low_scaling_derivative + inverse * low_mass_target
        )
        high_derivative = high_scaling_derivative + high_mass_target
        low_charge = delta * low_derivative
        high_charge = delta * high_derivative
        lower_ratio = (rho_lower / rho).sqrt()
        upper_ratio = (rho_upper / rho).sqrt()
        scaling = max(
            abs(Decimal(1) - lower_ratio),
            abs(upper_ratio - Decimal(1)),
        )
        scaled_low = low_radius + scaling * low_absolute
        scaled_high = high_radius + scaling * high_absolute

        context.rounding = ROUND_FLOOR
        low_slack_after = Decimal.from_float(float(slacks[0])) - low_charge
        high_slack_after = Decimal.from_float(float(slacks[1])) - high_charge

    density_interval = (
        math.nextafter(density - half_width, -math.inf),
        math.nextafter(density + half_width, math.inf),
    )
    low_absolute_float = _upper(low_absolute)
    high_absolute_float = _upper(high_absolute)
    low_mass_target_float = _upper(low_mass_target)
    high_mass_target_float = _upper(high_mass_target)
    low_derivative_float = _upper(low_derivative)
    high_derivative_float = _upper(high_derivative)
    low_charge_float = _upper(low_charge)
    high_charge_float = _upper(high_charge)
    scaling_float = _upper(scaling)
    scaled_low_float = _upper(scaled_low)
    scaled_high_float = _upper(scaled_high)
    low_slack_after_float = _lower(low_slack_after)
    high_slack_after_float = _lower(high_slack_after)
    inside_domain = bool(
        scaled_low_float <= source_completion.tensor_domain_low_radius
        and scaled_high_float <= source_completion.tensor_domain_high_radius
    )
    certified = bool(
        density_response_evidence.closed
        and mass_newton
        and response_uniform
        and mass_target_correction
        and inside_domain
        and low_slack_after_float > 0.0
        and high_slack_after_float > 0.0
    )
    return Chapter5WLCSourceDensityTubeCertificate(
        source_completion=source_completion,
        center_molecular_density=density,
        density_half_width=half_width,
        density_interval=density_interval,
        center_low_energy_norm=low_center,
        center_high_energy_norm=high_center,
        absolute_low_energy_bound=low_absolute_float,
        absolute_high_energy_bound=high_absolute_float,
        low_mass_target_correction_upper=low_mass_target_float,
        high_mass_target_correction_upper=high_mass_target_float,
        low_density_derivative_bound=low_derivative_float,
        high_density_derivative_bound=high_derivative_float,
        low_density_image_charge=low_charge_float,
        high_density_image_charge=high_charge_float,
        low_invariance_slack_before_density=float(slacks[0]),
        high_invariance_slack_before_density=float(slacks[1]),
        low_invariance_slack_after_density=low_slack_after_float,
        high_invariance_slack_after_density=high_slack_after_float,
        density_scaling_factor_upper=scaling_float,
        scaled_low_radius_upper=scaled_low_float,
        scaled_high_radius_upper=scaled_high_float,
        density_response_evidence=density_response_evidence,
        density_interval_mass_newton_enclosed=mass_newton,
        response_uniform_over_density_interval=response_uniform,
        mass_target_density_correction_enclosed=mass_target_correction,
        scaled_rectangle_inside_tensor_domain=inside_domain,
        density_parameterized_source_tube=certified,
        continuum_goldstone_quotient=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_source_density_tube_certified"
            if certified
            else "chapter5_wlc_source_density_tube_open"
        ),
    )
