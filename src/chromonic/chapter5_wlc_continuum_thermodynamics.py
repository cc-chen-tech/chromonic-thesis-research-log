"""Joint thermodynamic ledger for continuous-angle Chapter 5 coexistence.

Pressure cannot be transported by dropping the fixed-mass multiplier
variation.  This module instead keeps the multiplier and reduced free energy
together.  It first records the exact on-shell triangular transformation
between multiplier/pressure and multiplier/common-tangent residuals.  It then
quantifies the source-ball contribution to all three thermodynamic rows.

The currently available multiplier derivative evidence is a center-source
audit, not a density-uniform certificate.  The preliminary envelope therefore
remains fail closed for the final thermodynamic-transfer and joint-root gates.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_continuum_multiplier_budget import (
    Chapter5WLCContinuumMultiplierPrecisionBudget,
)
from chromonic.chapter5_wlc_source_density_tube import (
    Chapter5WLCSourceDensityTubeCertificate,
)


@dataclass(frozen=True)
class Chapter5WLCJointThermodynamicIdentity:
    """Exact residual transformation, with explicit off-shell defects."""

    isotropic_density: float
    nematic_density: float
    multiplier_residual: float
    pressure_residual: float
    tangent_residual: float
    transformed_tangent_residual: float
    isotropic_on_shell_defect: float
    nematic_on_shell_defect: float
    identity_defect: float
    pressure_tangent_transform: np.ndarray
    transform_determinant: float
    on_shell_identity_closed: bool
    common_tangent_equivalent_to_multiplier_pressure: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCPreliminaryThermodynamicEnvelope:
    """Source-ball thermodynamic bounds before density-uniform multiplier work."""

    density_interval: tuple[float, float]
    source_low_radius: float
    source_high_radius: float
    source_total_radius_upper: float
    response_operator_norm_upper: float
    reduced_hessian_norm_upper: float
    low_multiplier_lipschitz: float
    high_multiplier_lipschitz: float
    multiplier_tail_upper: float
    reduced_free_energy_tail_upper: float
    tangent_tail_upper: float
    pressure_tail_upper: float
    fixed_mass_free_energy_identity_applied: bool
    source_density_tube_closed: bool
    center_multiplier_budget_audited: bool
    source_evidence_matched: bool
    multiplier_uniform_over_density: bool
    thermodynamic_tail_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCDensityMultiplierLipschitzEvidence:
    """Uniform multiplier derivatives on one density/source product rectangle."""

    density_interval: tuple[float, float]
    source_signature: str
    low_multiplier_affine_norm: float
    low_multiplier_remainder_frobenius_upper: float
    high_generator_lipschitz: float
    mass_interval_newton_enclosed: bool
    low_multiplier_derivative_enclosed: bool
    high_generator_embedding_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        lower, upper = self.density_interval
        flags = (
            self.mass_interval_newton_enclosed,
            self.low_multiplier_derivative_enclosed,
            self.high_generator_embedding_enclosed,
        )
        return bool(
            math.isfinite(lower)
            and math.isfinite(upper)
            and 0.0 < lower < upper
            and len(self.source_signature) == 64
            and all(
                character in "0123456789abcdef"
                for character in self.source_signature
            )
            and math.isfinite(self.low_multiplier_affine_norm)
            and self.low_multiplier_affine_norm >= 0.0
            and math.isfinite(
                self.low_multiplier_remainder_frobenius_upper
            )
            and self.low_multiplier_remainder_frobenius_upper >= 0.0
            and math.isfinite(self.high_generator_lipschitz)
            and self.high_generator_lipschitz > 0.0
            and all(isinstance(flag, (bool, np.bool_)) for flag in flags)
            and all(flags)
            and self.status
            == "chapter5_wlc_density_multiplier_lipschitz_enclosed"
        )


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def evaluate_chapter5_wlc_joint_thermodynamic_identity(
    *,
    isotropic_density: float,
    nematic_density: float,
    isotropic_physical_lambda: float,
    nematic_physical_lambda: float,
    isotropic_pressure: float,
    nematic_pressure: float,
    isotropic_free_energy_density: float,
    nematic_free_energy_density: float,
    on_shell_tolerance: float = 1e-12,
) -> Chapter5WLCJointThermodynamicIdentity:
    """Evaluate the exact common-tangent/pressure residual identity.

    With the Chapter 5 sign convention ``mu=-lambda``, define

    ``L = lambda_I-lambda_N`` and ``P = Pi_I-Pi_N``.

    For on-shell phases ``F_alpha=-lambda_alpha rho_alpha-Pi_alpha``.
    Consequently the common-tangent residual

    ``T = F_N-F_I+lambda_I(rho_N-rho_I)``

    obeys the exact algebraic relation

    ``T = P + rho_N L``.

    Off shell, the discrepancy is exactly the nematic shell defect minus the
    isotropic shell defect.  The transformation from ``(L,P)`` to ``(L,T)``
    is triangular with determinant one, so the two zero systems are
    equivalent whenever both phase identities hold.
    """

    rho_i = _finite(isotropic_density, "isotropic_density")
    rho_n = _finite(nematic_density, "nematic_density")
    if rho_i <= 0.0 or rho_n <= 0.0:
        raise ValueError("phase densities must be positive")
    lambda_i = _finite(
        isotropic_physical_lambda,
        "isotropic_physical_lambda",
    )
    lambda_n = _finite(
        nematic_physical_lambda,
        "nematic_physical_lambda",
    )
    pressure_i = _finite(isotropic_pressure, "isotropic_pressure")
    pressure_n = _finite(nematic_pressure, "nematic_pressure")
    free_i = _finite(
        isotropic_free_energy_density,
        "isotropic_free_energy_density",
    )
    free_n = _finite(
        nematic_free_energy_density,
        "nematic_free_energy_density",
    )
    tolerance = _finite(on_shell_tolerance, "on_shell_tolerance")
    if tolerance <= 0.0:
        raise ValueError("on_shell_tolerance must be positive")

    multiplier = lambda_i - lambda_n
    pressure = pressure_i - pressure_n
    tangent = free_n - free_i + lambda_i * (rho_n - rho_i)
    transformed = pressure + rho_n * multiplier
    shell_i = free_i + lambda_i * rho_i + pressure_i
    shell_n = free_n + lambda_n * rho_n + pressure_n
    defect = tangent - transformed
    expected_defect = shell_n - shell_i
    arithmetic_allowance = 16.0 * max(
        math.ulp(value)
        for value in (
            multiplier,
            pressure,
            tangent,
            transformed,
            shell_i,
            shell_n,
            defect,
            expected_defect,
        )
    )
    if abs(defect - expected_defect) > arithmetic_allowance:
        raise ArithmeticError("thermodynamic residual identity is inconsistent")
    on_shell = bool(
        abs(shell_i) <= tolerance
        and abs(shell_n) <= tolerance
        and abs(defect) <= tolerance
    )
    transform = np.asarray([[1.0, 0.0], [rho_n, 1.0]], dtype=float)
    return Chapter5WLCJointThermodynamicIdentity(
        isotropic_density=rho_i,
        nematic_density=rho_n,
        multiplier_residual=multiplier,
        pressure_residual=pressure,
        tangent_residual=tangent,
        transformed_tangent_residual=transformed,
        isotropic_on_shell_defect=shell_i,
        nematic_on_shell_defect=shell_n,
        identity_defect=defect,
        pressure_tangent_transform=_readonly(transform),
        transform_determinant=1.0,
        on_shell_identity_closed=on_shell,
        common_tangent_equivalent_to_multiplier_pressure=on_shell,
        status=(
            "chapter5_wlc_joint_thermodynamic_identity_closed"
            if on_shell
            else "chapter5_wlc_joint_thermodynamic_identity_off_shell"
        ),
    )


def _same_source_enclosure(
    source_density_tube: Chapter5WLCSourceDensityTubeCertificate,
    center_multiplier_budget: Chapter5WLCContinuumMultiplierPrecisionBudget,
) -> bool:
    completion = source_density_tube.source_completion
    radii = completion.radii_certificate
    return bool(
        completion.low_radius
        == center_multiplier_budget.proposed_source_radii[0]
        and completion.high_radius
        == center_multiplier_budget.proposed_source_radii[1]
        and np.array_equal(
            radii.majorant_matrix,
            center_multiplier_budget.source_majorant_matrix,
        )
        and tuple(float(value) for value in radii.preconditioned_residual_vector)
        == center_multiplier_budget.source_preconditioned_residual
    )


def evaluate_chapter5_wlc_preliminary_thermodynamic_envelope(
    *,
    source_density_tube: Chapter5WLCSourceDensityTubeCertificate,
    center_multiplier_budget: Chapter5WLCContinuumMultiplierPrecisionBudget,
) -> Chapter5WLCPreliminaryThermodynamicEnvelope:
    """Bound joint thermodynamic source-tail corrections, fail closed.

    In interaction-energy coordinates the fixed-density reduced free energy
    has gradient ``rho (x-Phi(x))`` and Hessian ``rho (I-B(x))``.  The exact
    continuum stationary source lies in the certified low/high rectangle.
    Integrating the Hessian from that stationary point to the finite center
    therefore gives

    ``|delta F| <= rho_max (1+||B||) ||delta x||^2 / 2``.

    At fixed density, the exact triangular thermodynamic identity then gives

    ``|delta T| <= |delta F|``,
    ``|delta P| <= |delta F| + rho_max |delta lambda|``.

    The available multiplier Lipschitz constants were audited only for the
    center source.  The numerical bounds are useful targets for the next
    interval calculation, but the density-uniform multiplier and final
    thermodynamic-transfer gates intentionally remain false.
    """

    if not isinstance(
        source_density_tube,
        Chapter5WLCSourceDensityTubeCertificate,
    ):
        raise TypeError("source_density_tube must be a typed certificate")
    if not source_density_tube.closed:
        raise ValueError("source_density_tube must be closed")
    if not isinstance(
        center_multiplier_budget,
        Chapter5WLCContinuumMultiplierPrecisionBudget,
    ):
        raise TypeError(
            "center_multiplier_budget must be a typed precision budget"
        )
    if not (
        center_multiplier_budget.audited
        and center_multiplier_budget.source_displacement_inside_certified_ball
    ):
        raise ValueError("center_multiplier_budget must be audited")
    matched = _same_source_enclosure(
        source_density_tube,
        center_multiplier_budget,
    )
    if not matched:
        raise ValueError(
            "source tube and multiplier budget must use the same source enclosure"
        )

    completion = source_density_tube.source_completion
    radii = completion.radii_certificate
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        low_radius = Decimal.from_float(completion.low_radius)
        high_radius = Decimal.from_float(completion.high_radius)
        total_squared = low_radius * low_radius + high_radius * high_radius
        total_radius = total_squared.sqrt()
        low_response = (
            Decimal.from_float(radii.center_low_response_bound)
            + Decimal.from_float(radii.low_response_variation_bound)
        )
        high_response = Decimal.from_float(radii.high_response_on_ball)
        cross = Decimal.from_float(radii.cross_block_bound)
        trace = low_response + high_response
        discriminant = (
            (low_response - high_response)
            * (low_response - high_response)
            + Decimal(4) * cross * cross
        ).sqrt()
        response_norm = (trace + discriminant) / Decimal(2)
        hessian_norm = Decimal(1) + response_norm
        rho_upper = Decimal.from_float(source_density_tube.density_interval[1])
        free_energy = (
            rho_upper
            * hessian_norm
            * total_squared
            / Decimal(2)
        )
        low_lipschitz = Decimal.from_float(
            center_multiplier_budget.low_multiplier_lipschitz
        )
        high_lipschitz = Decimal.from_float(
            center_multiplier_budget.high_generator_lipschitz
        )
        multiplier = (
            low_lipschitz * low_radius
            + high_lipschitz * high_radius
        )
        pressure = free_energy + rho_upper * multiplier

    free_energy_upper = _upper(free_energy)
    multiplier_upper = _upper(multiplier)
    pressure_upper = max(
        _upper(pressure),
        math.nextafter(
            free_energy_upper
            + source_density_tube.density_interval[1] * multiplier_upper,
            math.inf,
        ),
    )
    return Chapter5WLCPreliminaryThermodynamicEnvelope(
        density_interval=source_density_tube.density_interval,
        source_low_radius=completion.low_radius,
        source_high_radius=completion.high_radius,
        source_total_radius_upper=_upper(total_radius),
        response_operator_norm_upper=_upper(response_norm),
        reduced_hessian_norm_upper=_upper(hessian_norm),
        low_multiplier_lipschitz=(
            center_multiplier_budget.low_multiplier_lipschitz
        ),
        high_multiplier_lipschitz=(
            center_multiplier_budget.high_generator_lipschitz
        ),
        multiplier_tail_upper=multiplier_upper,
        reduced_free_energy_tail_upper=free_energy_upper,
        tangent_tail_upper=free_energy_upper,
        pressure_tail_upper=pressure_upper,
        fixed_mass_free_energy_identity_applied=True,
        source_density_tube_closed=True,
        center_multiplier_budget_audited=True,
        source_evidence_matched=matched,
        multiplier_uniform_over_density=False,
        thermodynamic_tail_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_preliminary_thermodynamic_envelope_audited",
    )


def certify_chapter5_wlc_thermodynamic_tail_transfer(
    *,
    source_density_tube: Chapter5WLCSourceDensityTubeCertificate,
    multiplier_lipschitz_evidence: (
        Chapter5WLCDensityMultiplierLipschitzEvidence
    ),
) -> Chapter5WLCPreliminaryThermodynamicEnvelope:
    """Close the joint value transfer on a density/source rectangle.

    This uses the same reduced-free-energy Hessian integration as the
    preliminary envelope, but replaces its center-only multiplier audit by a
    typed density-uniform Lipschitz certificate.  The pressure bound is then
    derived from the exact triangular identity; pressure is never transported
    on its own.

    The result closes thermodynamic *value* transfer only.  Derivative
    envelopes and the coexistence interval Newton step remain separate gates.
    """

    if not isinstance(
        source_density_tube,
        Chapter5WLCSourceDensityTubeCertificate,
    ):
        raise TypeError("source_density_tube must be a typed certificate")
    if not source_density_tube.closed:
        raise ValueError("source_density_tube must be closed")
    if not isinstance(
        multiplier_lipschitz_evidence,
        Chapter5WLCDensityMultiplierLipschitzEvidence,
    ):
        raise TypeError(
            "multiplier_lipschitz_evidence must be typed multiplier evidence"
        )
    if not multiplier_lipschitz_evidence.closed:
        raise ValueError("density-uniform multiplier evidence must be closed")
    if (
        multiplier_lipschitz_evidence.density_interval
        != source_density_tube.density_interval
    ):
        raise ValueError(
            "multiplier evidence and source tube must use the same density interval"
        )

    completion = source_density_tube.source_completion
    radii = completion.radii_certificate
    low_total = math.nextafter(
        multiplier_lipschitz_evidence.low_multiplier_affine_norm
        + (
            multiplier_lipschitz_evidence
            .low_multiplier_remainder_frobenius_upper
        ),
        math.inf,
    )
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        low_radius = Decimal.from_float(completion.low_radius)
        high_radius = Decimal.from_float(completion.high_radius)
        total_squared = low_radius * low_radius + high_radius * high_radius
        total_radius = total_squared.sqrt()
        low_response = (
            Decimal.from_float(radii.center_low_response_bound)
            + Decimal.from_float(radii.low_response_variation_bound)
        )
        high_response = Decimal.from_float(radii.high_response_on_ball)
        cross = Decimal.from_float(radii.cross_block_bound)
        trace = low_response + high_response
        discriminant = (
            (low_response - high_response)
            * (low_response - high_response)
            + Decimal(4) * cross * cross
        ).sqrt()
        response_norm = (trace + discriminant) / Decimal(2)
        hessian_norm = Decimal(1) + response_norm
        rho_upper = Decimal.from_float(source_density_tube.density_interval[1])
        free_energy = (
            rho_upper
            * hessian_norm
            * total_squared
            / Decimal(2)
        )
        multiplier = (
            Decimal.from_float(low_total) * low_radius
            + Decimal.from_float(
                multiplier_lipschitz_evidence.high_generator_lipschitz
            )
            * high_radius
        )
        pressure = free_energy + rho_upper * multiplier

    free_energy_upper = _upper(free_energy)
    multiplier_upper = _upper(multiplier)
    pressure_upper = max(
        _upper(pressure),
        math.nextafter(
            free_energy_upper
            + source_density_tube.density_interval[1] * multiplier_upper,
            math.inf,
        ),
    )
    return Chapter5WLCPreliminaryThermodynamicEnvelope(
        density_interval=source_density_tube.density_interval,
        source_low_radius=completion.low_radius,
        source_high_radius=completion.high_radius,
        source_total_radius_upper=_upper(total_radius),
        response_operator_norm_upper=_upper(response_norm),
        reduced_hessian_norm_upper=_upper(hessian_norm),
        low_multiplier_lipschitz=low_total,
        high_multiplier_lipschitz=(
            multiplier_lipschitz_evidence.high_generator_lipschitz
        ),
        multiplier_tail_upper=multiplier_upper,
        reduced_free_energy_tail_upper=free_energy_upper,
        tangent_tail_upper=free_energy_upper,
        pressure_tail_upper=pressure_upper,
        fixed_mass_free_energy_identity_applied=True,
        source_density_tube_closed=True,
        center_multiplier_budget_audited=False,
        source_evidence_matched=True,
        multiplier_uniform_over_density=True,
        thermodynamic_tail_transfer=True,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_thermodynamic_tail_transfer_enclosed",
    )
