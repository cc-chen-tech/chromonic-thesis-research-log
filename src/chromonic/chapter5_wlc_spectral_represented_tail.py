"""Exact-center represented-tail bound from isolated WLC spectral components.

The finite P22--P400 Arb calculation is an arithmetic cross-check, not an
infinite-operator theorem.  This module closes the missing operator step
directly.  Six isolated eigencomponents carry essentially all of the constant
source.  Their finite Ritz representatives are corrected a posteriori, while
every remaining spectral component is bounded at once by its source
projection and the seventh-component spectral gap.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_arb_represented_tail import (
    _contract_population_modes,
    _exact_negative_onsager,
)
from chromonic.chapter5_wlc_h4_semigroup import (
    Chapter5WLCH4SemigroupEnvelope,
    Chapter5WLCP20H4RemoteTailCertificate,
    _arb_abs_upper,
    _arb_column,
    _arb_matrix_center,
    _arb_submatrix,
    _exact_generator,
    _field_signature,
    _load_flint,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_enclose_binary64,
)


@dataclass(frozen=True)
class Chapter5WLCSpectralRepresentedTailCertificate:
    """Exact infinite-generator P22--P400 bound at one P20 center."""

    retained_maximum_degree: int
    represented_maximum_degree: int
    leading_component_count: int
    precision_bits: int
    molecular_density_lower: float
    trial_molecular_density_lower: float
    trial_molecular_density_upper: float
    trial_normalized_mode_lower: np.ndarray
    trial_normalized_mode_upper: np.ndarray
    source_projection_remainder_upper: float
    remainder_spectral_gap_lower: float
    leading_trial_energy_upper: float
    leading_kernel_nuclear_error_upper: float
    leading_kernel_correction_energy_upper: float
    spectral_remainder_kernel_upper: float
    spectral_remainder_energy_upper: float
    exact_represented_energy_upper: float
    remote_energy_tail_upper: float
    complete_center_high_residual_upper: float
    required_high_residual_upper: float
    exact_leading_components_enclosed: bool
    spectral_remainder_enclosed: bool
    infinite_represented_tail_enclosed: bool
    center_high_residual_sufficient: bool
    source_rectangle_transferred: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.retained_maximum_degree > 0
            and self.retained_maximum_degree
            < self.represented_maximum_degree
            and self.leading_component_count >= 2
            and self.precision_bits >= 96
            and self.molecular_density_lower > 0.0
            and 0.0
            < self.trial_molecular_density_lower
            <= self.trial_molecular_density_upper
            and self.trial_normalized_mode_lower.shape
            == (self.represented_maximum_degree // 2 + 1,)
            and self.trial_normalized_mode_upper.shape
            == self.trial_normalized_mode_lower.shape
            and np.all(
                self.trial_normalized_mode_lower
                <= self.trial_normalized_mode_upper
            )
            and 0.0 <= self.source_projection_remainder_upper < 1.0
            and self.remainder_spectral_gap_lower > 0.0
            and self.leading_trial_energy_upper >= 0.0
            and self.leading_kernel_nuclear_error_upper >= 0.0
            and self.leading_kernel_correction_energy_upper >= 0.0
            and self.spectral_remainder_kernel_upper >= 0.0
            and self.spectral_remainder_energy_upper >= 0.0
            and self.exact_represented_energy_upper
            >= self.leading_trial_energy_upper
            and self.complete_center_high_residual_upper
            >= (
                self.exact_represented_energy_upper
                + self.remote_energy_tail_upper
            )
            and self.complete_center_high_residual_upper
            < self.required_high_residual_upper
            and self.exact_leading_components_enclosed
            and self.spectral_remainder_enclosed
            and self.infinite_represented_tail_enclosed
            and self.center_high_residual_sufficient
            and not self.source_rectangle_transferred
            and not self.thermodynamic_derivative_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and self.status
            == "chapter5_wlc_spectral_represented_tail_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCCompleteCenterResidualCertificate:
    """Complete exact-center source residual in the two-block source norm."""

    low_maximum_degree: int
    retained_maximum_degree: int
    represented_maximum_degree: int
    low_preconditioned_residual_upper: float
    retained_high_residual_upper: float
    represented_high_residual_upper: float
    remote_high_residual_upper: float
    complete_high_residual_upper: float
    required_high_residual_upper: float
    low_residual_enclosed: bool
    high_residual_enclosed: bool
    center_residual_sufficient: bool
    source_rectangle_transferred: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.low_maximum_degree == 8
            and self.low_maximum_degree
            < self.retained_maximum_degree
            < self.represented_maximum_degree
            and self.low_preconditioned_residual_upper >= 0.0
            and self.retained_high_residual_upper >= 0.0
            and self.represented_high_residual_upper >= 0.0
            and self.remote_high_residual_upper >= 0.0
            and self.complete_high_residual_upper
            >= (
                self.retained_high_residual_upper
                + self.represented_high_residual_upper
                + self.remote_high_residual_upper
            )
            and self.complete_high_residual_upper
            < self.required_high_residual_upper
            and self.low_residual_enclosed
            and self.high_residual_enclosed
            and self.center_residual_sufficient
            and not self.source_rectangle_transferred
            and not self.thermodynamic_derivative_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and self.status
            == "chapter5_wlc_complete_center_residual_enclosed"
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


def _even_degree(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer")
    degree = int(value)
    if degree < minimum or degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def _precision(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("precision_bits must be an integer")
    precision = int(value)
    if precision < 96:
        raise ValueError("precision_bits must be at least 96")
    return precision


def _upper_decimal(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


def _remainder_kernel_bound(
    *,
    source_projection_remainder_upper: float,
    leading_gap_lower: float,
    remainder_gap_lower: float,
) -> float:
    """Bound every term of the population kernel with a remainder index."""

    if not (
        0.0 <= source_projection_remainder_upper < 1.0
        and 0.0 < leading_gap_lower < remainder_gap_lower
    ):
        raise ValueError("spectral projection and gap data are inconsistent")
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        epsilon = Decimal.from_float(source_projection_remainder_upper)
        tau = Decimal.from_float(leading_gap_lower)
        gamma = Decimal.from_float(remainder_gap_lower)
        exp_tau = (-tau).exp()
        exp_gamma = (-gamma).exp()
        leading_resolvent = Decimal(1) / (Decimal(1) - exp_tau)
        remainder_resolvent = epsilon.sqrt() / (
            Decimal(1) - exp_gamma
        )
        # The exact integral is smaller than exp(-tau)/(gamma-tau).
        cross_integral = exp_tau / (gamma - tau)
        kernel = (
            Decimal(2)
            * leading_resolvent
            * remainder_resolvent
            * cross_integral
            + remainder_resolvent
            * remainder_resolvent
            * exp_gamma
        )
    return _upper_decimal(kernel)


def _interaction_factor_upper(
    *,
    molecular_density: float,
    molecular_density_lower: float,
    retained_maximum_degree: int,
    represented_maximum_degree: int,
    arb: Any,
) -> float:
    weight_sum = arb(0)
    for degree in range(
        retained_maximum_degree + 2,
        represented_maximum_degree + 1,
        2,
    ):
        weight_sum += (
            _exact_negative_onsager(degree, arb)
            * arb(2 * degree + 1)
        )
    weight_upper = math.nextafter(
        float(weight_sum.upper()),
        math.inf,
    )
    factor = (
        math.sqrt(
            math.nextafter(
                2.0 * molecular_density * weight_upper,
                math.inf,
            )
        )
        / molecular_density_lower
    )
    return math.nextafter(factor, math.inf)


def certify_chapter5_wlc_spectral_represented_tail(
    *,
    field_coefficients: object,
    persistence_length: float,
    lambda_effective: float,
    molecular_density: float,
    retained_maximum_degree: int,
    represented_maximum_degree: int,
    semigroup: Chapter5WLCH4SemigroupEnvelope,
    remote_tail: Chapter5WLCP20H4RemoteTailCertificate,
    required_high_residual_upper: float,
    precision_bits: int = 128,
) -> Chapter5WLCSpectralRepresentedTailCertificate:
    """Close the exact represented tail by an isolated-spectrum split."""

    field = np.asarray(field_coefficients, dtype=float)
    if (
        field.ndim != 1
        or len(field) == 0
        or np.any(~np.isfinite(field))
    ):
        raise ValueError("field_coefficients must be a finite nonempty vector")
    persistence = _positive_real(persistence_length, "persistence_length")
    multiplier = _finite_real(lambda_effective, "lambda_effective")
    density = _positive_real(molecular_density, "molecular_density")
    retained = _even_degree(
        retained_maximum_degree,
        "retained_maximum_degree",
        2,
    )
    represented = _even_degree(
        represented_maximum_degree,
        "represented_maximum_degree",
        retained + 2,
    )
    precision = _precision(precision_bits)
    required = _positive_real(
        required_high_residual_upper,
        "required_high_residual_upper",
    )
    if not isinstance(semigroup, Chapter5WLCH4SemigroupEnvelope):
        raise TypeError("semigroup must be a typed H4 envelope")
    if not semigroup.closed:
        raise ValueError("semigroup must be closed")
    if semigroup.source_maximum_degree != 2 * len(field):
        raise ValueError("semigroup and field source degrees do not match")
    if semigroup.field_signature != _field_signature(field):
        raise ValueError("semigroup and field source do not match")
    if (
        semigroup.persistence_length != persistence
        or semigroup.lambda_effective != multiplier
    ):
        raise ValueError("semigroup and center parameters do not match")
    if not isinstance(remote_tail, Chapter5WLCP20H4RemoteTailCertificate):
        raise TypeError("remote_tail must be a typed H4 tail certificate")
    if not remote_tail.closed or remote_tail.semigroup is not semigroup:
        raise ValueError("remote_tail must consume the supplied semigroup")
    if represented != remote_tail.target.represented_maximum_degree:
        raise ValueError("represented cutoff must match the remote-tail target")

    component_count = semigroup.spectral_component_count
    arb, arb_mat, ctx = _load_flint()
    previous_precision = ctx.prec
    ctx.prec = precision
    try:
        exact_degree = semigroup.exact_generator_maximum_degree
        ritz_dimension = semigroup.ritz_maximum_degree // 2 + 1
        generator = _exact_generator(
            maximum_degree=exact_degree,
            field_coefficients=field,
            persistence_length=persistence,
            arb=arb,
            arb_mat=arb_mat,
        )
        finite = _arb_submatrix(
            generator,
            0,
            ritz_dimension,
            0,
            ritz_dimension,
            arb_mat,
        )
        finite_center = _arb_matrix_center(finite)
        finite_values, finite_vectors = np.linalg.eigh(finite_center)
        order = np.argsort(finite_values)[::-1]
        lambda_ball = chapter6_enclose_binary64(multiplier)

        trial_vectors = arb_mat(ritz_dimension, component_count)
        h_balls: list[list[Any]] = [
            [arb(0) for _ in range(component_count)]
            for _ in range(component_count)
        ]
        shifted_eigenvalues = []
        source_projections = []
        for rank, component in enumerate(semigroup.components):
            vector_index = int(order[rank])
            trial_values = finite_vectors[:, vector_index]
            padded_values = np.zeros(exact_degree // 2 + 1)
            padded_values[:ritz_dimension] = trial_values
            trial = _arb_column(
                padded_values,
                normalize=True,
                arb=arb,
                arb_mat=arb_mat,
            )
            for row in range(ritz_dimension):
                trial_vectors[row, rank] = trial[row, 0]
            rayleigh = (trial.transpose() * generator * trial)[0, 0]
            shifted_eigenvalues.append(
                rayleigh
                - lambda_ball
                + arb(
                    "0",
                    repr(component.residual_norm_upper),
                )
            )
            source_projections.append(
                trial[0, 0]
                + arb(
                    "0",
                    repr(component.eigenvector_l2_error_upper),
                )
            )

        for row in range(component_count):
            b_row = shifted_eigenvalues[row]
            exp_row = b_row.exp()
            z_row = source_projections[row] / (arb(1) - exp_row)
            for column in range(component_count):
                b_column = shifted_eigenvalues[column]
                exp_column = b_column.exp()
                z_column = source_projections[column] / (
                    arb(1) - exp_column
                )
                divided = (
                    exp_row
                    if row == column
                    else (
                        (exp_row - exp_column)
                        / (b_row - b_column)
                    )
                )
                h_balls[row][column] = z_row * z_column * divided

        molecular_leading = arb(0)
        for index in range(component_count):
            molecular_leading += h_balls[index][index]
        molecular_lower = math.nextafter(
            float(molecular_leading.lower()),
            -math.inf,
        )
        if molecular_lower <= 0.0:
            raise RuntimeError(
                "leading molecular density was not enclosed away from zero"
            )

        h_mid = arb_mat(component_count, component_count)
        h_mid_frobenius_squared = 0.0
        h_error_frobenius_squared = 0.0
        for row in range(component_count):
            for column in range(component_count):
                midpoint = float(h_balls[row][column].mid())
                midpoint_ball = chapter6_enclose_binary64(midpoint)
                h_mid[row, column] = midpoint_ball
                h_mid_frobenius_squared = math.nextafter(
                    h_mid_frobenius_squared
                    + _arb_abs_upper(midpoint_ball) ** 2,
                    math.inf,
                )
                radius = _arb_abs_upper(
                    h_balls[row][column] - midpoint_ball
                )
                h_error_frobenius_squared = math.nextafter(
                    h_error_frobenius_squared + radius**2,
                    math.inf,
                )
        h_mid_frobenius = math.nextafter(
            math.sqrt(h_mid_frobenius_squared),
            math.inf,
        )
        h_error_frobenius = math.nextafter(
            math.sqrt(h_error_frobenius_squared),
            math.inf,
        )
        basis_error = math.nextafter(
            math.sqrt(
                math.fsum(
                    component.eigenvector_l2_error_upper**2
                    for component in semigroup.components
                )
            ),
            math.inf,
        )
        leading_kernel_error = math.nextafter(
            math.sqrt(component_count) * h_error_frobenius
            + 2.0 * basis_error * h_mid_frobenius,
            math.inf,
        )

        trial_population = trial_vectors * h_mid * trial_vectors.transpose()
        trial_modes = _contract_population_modes(
            population_matrix=trial_population,
            retained_maximum_degree=-2,
            represented_maximum_degree=represented,
            arb=arb,
        )
        trial_molecular = arb(0)
        for index in range(component_count):
            trial_molecular += h_mid[index, index]
        trial_molecular_lower = math.nextafter(
            float(trial_molecular.lower()),
            -math.inf,
        )
        trial_molecular_upper = math.nextafter(
            float(trial_molecular.upper()),
            math.inf,
        )
        if trial_molecular_lower <= 0.0:
            raise RuntimeError(
                "trial molecular density was not enclosed away from zero"
            )
        trial_mode_lower = np.zeros(represented // 2 + 1, dtype=float)
        trial_mode_upper = np.zeros(represented // 2 + 1, dtype=float)
        for index, raw_mode in enumerate(trial_modes):
            normalized = raw_mode / trial_molecular
            trial_mode_lower[index] = math.nextafter(
                float(normalized.lower()),
                -math.inf,
            )
            trial_mode_upper[index] = math.nextafter(
                float(normalized.upper()),
                math.inf,
            )
        trial_energy_squared = arb(0)
        density_ball = chapter6_enclose_binary64(density)
        for degree in range(retained + 2, represented + 1, 2):
            raw_mode = trial_modes[degree // 2]
            trial_energy_squared += (
                arb(2)
                * density_ball
                * _exact_negative_onsager(degree, arb)
                * raw_mode
                * raw_mode
            )
        trial_raw_energy_upper = math.nextafter(
            math.sqrt(
                max(0.0, float(trial_energy_squared.upper()))
            ),
            math.inf,
        )
        interaction_factor = _interaction_factor_upper(
            molecular_density=density,
            molecular_density_lower=molecular_lower,
            retained_maximum_degree=retained,
            represented_maximum_degree=represented,
            arb=arb,
        )
    finally:
        ctx.prec = previous_precision

    leading_trial_energy = math.nextafter(
        trial_raw_energy_upper / molecular_lower,
        math.inf,
    )
    leading_correction_energy = math.nextafter(
        interaction_factor * leading_kernel_error,
        math.inf,
    )
    remainder_kernel = _remainder_kernel_bound(
        source_projection_remainder_upper=(
            semigroup.source_projection_remainder_upper
        ),
        leading_gap_lower=semigroup.tail_gap_lower,
        remainder_gap_lower=semigroup.remainder_spectral_gap_lower,
    )
    remainder_energy = math.nextafter(
        interaction_factor * remainder_kernel,
        math.inf,
    )
    represented_upper = math.nextafter(
        leading_trial_energy
        + leading_correction_energy
        + remainder_energy,
        math.inf,
    )
    complete = math.nextafter(
        represented_upper + remote_tail.remote_energy_tail_upper,
        math.inf,
    )
    sufficient = bool(complete < required)
    return Chapter5WLCSpectralRepresentedTailCertificate(
        retained_maximum_degree=retained,
        represented_maximum_degree=represented,
        leading_component_count=component_count,
        precision_bits=precision,
        molecular_density_lower=molecular_lower,
        trial_molecular_density_lower=trial_molecular_lower,
        trial_molecular_density_upper=trial_molecular_upper,
        trial_normalized_mode_lower=_readonly(trial_mode_lower),
        trial_normalized_mode_upper=_readonly(trial_mode_upper),
        source_projection_remainder_upper=(
            semigroup.source_projection_remainder_upper
        ),
        remainder_spectral_gap_lower=(
            semigroup.remainder_spectral_gap_lower
        ),
        leading_trial_energy_upper=leading_trial_energy,
        leading_kernel_nuclear_error_upper=leading_kernel_error,
        leading_kernel_correction_energy_upper=leading_correction_energy,
        spectral_remainder_kernel_upper=remainder_kernel,
        spectral_remainder_energy_upper=remainder_energy,
        exact_represented_energy_upper=represented_upper,
        remote_energy_tail_upper=remote_tail.remote_energy_tail_upper,
        complete_center_high_residual_upper=complete,
        required_high_residual_upper=required,
        exact_leading_components_enclosed=True,
        spectral_remainder_enclosed=True,
        infinite_represented_tail_enclosed=sufficient,
        center_high_residual_sufficient=sufficient,
        source_rectangle_transferred=False,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status=(
            "chapter5_wlc_spectral_represented_tail_enclosed"
            if sufficient
            else "chapter5_wlc_spectral_represented_tail_not_enclosed"
        ),
    )


def certify_chapter5_wlc_complete_center_residual(
    *,
    field_coefficients: object,
    molecular_density: float,
    spectral_tail: Chapter5WLCSpectralRepresentedTailCertificate,
    low_maximum_degree: int = 8,
    precision_bits: int = 128,
) -> Chapter5WLCCompleteCenterResidualCertificate:
    """Convert the spectral population theorem to the full source residual."""

    field = np.asarray(field_coefficients, dtype=float)
    if (
        field.ndim != 1
        or len(field) == 0
        or np.any(~np.isfinite(field))
    ):
        raise ValueError("field_coefficients must be a finite nonempty vector")
    density = _positive_real(molecular_density, "molecular_density")
    low_degree = _even_degree(
        low_maximum_degree,
        "low_maximum_degree",
        2,
    )
    precision = _precision(precision_bits)
    if not isinstance(
        spectral_tail,
        Chapter5WLCSpectralRepresentedTailCertificate,
    ):
        raise TypeError("spectral_tail must be a typed certificate")
    if not spectral_tail.closed:
        raise ValueError("spectral_tail must be closed")
    retained = spectral_tail.retained_maximum_degree
    represented = spectral_tail.represented_maximum_degree
    source_degree = 2 * len(field)
    if source_degree != retained or low_degree >= retained:
        raise ValueError(
            "field source degree and low/high split are inconsistent"
        )

    total_kernel_error = math.nextafter(
        spectral_tail.leading_kernel_nuclear_error_upper
        + spectral_tail.spectral_remainder_kernel_upper,
        math.inf,
    )
    arb, _, ctx = _load_flint()
    previous_precision = ctx.prec
    ctx.prec = precision
    try:
        density_ball = chapter6_enclose_binary64(density)
        density_lower = math.nextafter(
            float(density_ball.lower()),
            -math.inf,
        )
        low_squares = []
        retained_high_energy_terms = []
        for degree in range(2, retained + 1, 2):
            index = degree // 2
            q_lower = float(
                spectral_tail.trial_normalized_mode_lower[index]
            )
            q_upper = float(
                spectral_tail.trial_normalized_mode_upper[index]
            )
            q_absolute = math.nextafter(
                max(abs(q_lower), abs(q_upper)),
                math.inf,
            )
            mode_error = math.nextafter(
                total_kernel_error
                * (
                    math.sqrt(2.0 * degree + 1.0)
                    + q_absolute
                )
                / spectral_tail.molecular_density_lower,
                math.inf,
            )
            kappa = _exact_negative_onsager(degree, arb)
            kappa_lower = math.nextafter(
                float(kappa.lower()),
                -math.inf,
            )
            kappa_upper = math.nextafter(
                float(kappa.upper()),
                math.inf,
            )
            scale_lower = math.nextafter(
                2.0 * density_lower * kappa_lower,
                -math.inf,
            )
            scale_upper = math.nextafter(
                2.0
                * math.nextafter(float(density_ball.upper()), math.inf)
                * kappa_upper,
                math.inf,
            )
            products = (
                scale_lower * q_lower,
                scale_lower * q_upper,
                scale_upper * q_lower,
                scale_upper * q_upper,
            )
            response_lower = math.nextafter(min(products), -math.inf)
            response_upper = math.nextafter(max(products), math.inf)
            field_ball = chapter6_enclose_binary64(
                float(field[index - 1])
            )
            residual_lower = math.nextafter(
                float(field_ball.lower()) + response_lower,
                -math.inf,
            )
            residual_upper = math.nextafter(
                float(field_ball.upper()) + response_upper,
                math.inf,
            )
            trial_residual_absolute = math.nextafter(
                max(abs(residual_lower), abs(residual_upper)),
                math.inf,
            )
            correction = math.nextafter(
                scale_upper * mode_error,
                math.inf,
            )
            residual_absolute = math.nextafter(
                trial_residual_absolute + correction,
                math.inf,
            )
            if degree <= low_degree:
                low_squares.append(residual_absolute**2)
            else:
                retained_high_energy_terms.append(
                    residual_absolute**2
                    / (
                        2.0
                        * density_lower
                        * kappa_lower
                    )
                )
    finally:
        ctx.prec = previous_precision

    low_residual = math.nextafter(
        math.sqrt(math.fsum(low_squares)),
        math.inf,
    )
    retained_high = math.nextafter(
        math.sqrt(math.fsum(retained_high_energy_terms)),
        math.inf,
    )
    complete_high = math.nextafter(
        retained_high
        + spectral_tail.exact_represented_energy_upper
        + spectral_tail.remote_energy_tail_upper,
        math.inf,
    )
    sufficient = bool(
        complete_high < spectral_tail.required_high_residual_upper
    )
    return Chapter5WLCCompleteCenterResidualCertificate(
        low_maximum_degree=low_degree,
        retained_maximum_degree=retained,
        represented_maximum_degree=represented,
        low_preconditioned_residual_upper=low_residual,
        retained_high_residual_upper=retained_high,
        represented_high_residual_upper=(
            spectral_tail.exact_represented_energy_upper
        ),
        remote_high_residual_upper=spectral_tail.remote_energy_tail_upper,
        complete_high_residual_upper=complete_high,
        required_high_residual_upper=(
            spectral_tail.required_high_residual_upper
        ),
        low_residual_enclosed=True,
        high_residual_enclosed=True,
        center_residual_sufficient=sufficient,
        source_rectangle_transferred=False,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status=(
            "chapter5_wlc_complete_center_residual_enclosed"
            if sufficient
            else "chapter5_wlc_complete_center_residual_not_enclosed"
        ),
    )
