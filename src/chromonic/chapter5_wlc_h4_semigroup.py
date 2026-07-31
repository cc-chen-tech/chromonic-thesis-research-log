"""All-time H4 semigroup envelope for the finite-band Chapter 5 source.

The P20 field makes the axisymmetric WLC generator banded in even Legendre
degree.  This module combines:

* exact Arb Gaunt coefficients for a finite Ritz block;
* min--max bounds that isolate the leading infinite-operator eigenvalues;
* a posteriori eigenvector graph-norm corrections; and
* an analytic high-energy spectral-measure tail using ``A^5 1``.

The result is a center-source theorem.  It does not transport the envelope
over the density/source rectangle and therefore does not certify the final
continuous coexistence root.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from functools import lru_cache
import hashlib
import math
from numbers import Integral, Real
from typing import Optional

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter5_wlc_p20_relative_tail import (
    Chapter5WLCP20H4TailTarget,
    evaluate_chapter5_wlc_h4_product_algebra_bound,
)


@dataclass(frozen=True)
class Chapter5WLCH4SpectralComponentBound:
    """One isolated infinite-generator spectral contribution."""

    descending_rank: int
    ritz_value_lower: float
    ritz_value_upper: float
    infinite_eigenvalue_upper: float
    spectral_separation_lower: float
    residual_norm_upper: float
    residual_image_norm_upper: float
    trial_projection_lower: float
    trial_projection_upper: float
    trial_value_linf_upper: float
    trial_gradient_linf_upper: float
    trial_laplacian_linf_upper: float
    trial_h2_graph_norm_upper: float
    trial_h4_graph_norm_upper: float
    eigenvector_l2_error_upper: float
    eigenvector_h2_graph_error_upper: float
    eigenvector_h4_graph_error_upper: float
    eigen_projection_upper: float
    eigen_value_linf_upper: float
    eigen_gradient_linf_upper: float
    eigen_laplacian_linf_upper: float
    eigen_h2_graph_norm_upper: float
    eigen_h4_graph_norm_upper: float
    h2_component_upper: float
    value_component_upper: float
    gradient_component_upper: float
    laplacian_component_upper: float
    component_upper: float
    isolated: bool


@dataclass(frozen=True)
class Chapter5WLCH4SemigroupEnvelope:
    """Uniform source-specific H4 envelope at one exact P20 center."""

    source_maximum_degree: int
    ritz_maximum_degree: int
    exact_generator_maximum_degree: int
    first_tail_degree: int
    spectral_component_count: int
    precision_bits: int
    field_signature: str
    persistence_length: float
    lambda_effective: float
    field_linf_upper: float
    field_gradient_linf_upper: float
    field_laplacian_linf_upper: float
    low_high_cross_norm_upper: float
    high_block_spectral_upper: float
    tail_gap_lower: float
    remainder_spectral_gap_lower: float
    source_projection_remainder_upper: float
    components: tuple[Chapter5WLCH4SpectralComponentBound, ...]
    finite_h2_component_sum_upper: float
    finite_component_sum_upper: float
    generator_fifth_source_norm_upper: float
    analytic_h2_component_tail_upper: float
    analytic_component_tail_upper: float
    semigroup_h2_prefactor_upper: float
    semigroup_h4_prefactor_upper: float
    semigroup_value_linf_prefactor_upper: float
    semigroup_gradient_linf_prefactor_upper: float
    semigroup_laplacian_linf_prefactor_upper: float
    required_semigroup_h4_prefactor_upper: float
    exact_gaunt_enclosed: bool
    leading_spectrum_isolated: bool
    high_energy_tail_enclosed: bool
    semigroup_h4_envelope_enclosed: bool
    source_rectangle_transferred: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.source_maximum_degree > 0
            and self.source_maximum_degree % 2 == 0
            and self.ritz_maximum_degree >= self.source_maximum_degree
            and self.exact_generator_maximum_degree
            >= max(
                5 * self.source_maximum_degree,
                self.ritz_maximum_degree + self.source_maximum_degree,
            )
            and self.first_tail_degree == 2 * self.spectral_component_count
            and self.precision_bits >= 96
            and len(self.field_signature) == 64
            and self.tail_gap_lower > 0.0
            and self.remainder_spectral_gap_lower > self.tail_gap_lower
            and 0.0 <= self.source_projection_remainder_upper < 1.0
            and len(self.components) == self.spectral_component_count
            and all(component.isolated for component in self.components)
            and self.exact_gaunt_enclosed
            and self.leading_spectrum_isolated
            and self.high_energy_tail_enclosed
            and self.semigroup_h4_envelope_enclosed
            and 0.0 < self.semigroup_h2_prefactor_upper
            <= self.semigroup_h4_prefactor_upper
            and self.semigroup_value_linf_prefactor_upper > 0.0
            and self.semigroup_gradient_linf_prefactor_upper > 0.0
            and self.semigroup_laplacian_linf_prefactor_upper > 0.0
            and self.semigroup_h4_prefactor_upper
            < self.required_semigroup_h4_prefactor_upper
            and not self.source_rectangle_transferred
            and not self.thermodynamic_derivative_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and self.status
            == "chapter5_wlc_h4_center_semigroup_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCH4AffineSemigroupEnvelope:
    """H4 semigroup enclosure on one affine log-persistence box.

    The operator box deliberately forgets correlations between the affine
    field, persistence length, and mass multiplier.  It therefore encloses
    the requested affine segment, but remains only an operator-level input:
    neither the nonlinear source rectangle nor a coexistence branch tube is
    certified here.
    """

    baseline_persistence_length: float
    log_persistence_half_width: float
    persistence_length_interval: tuple[float, float]
    lambda_effective_interval: tuple[float, float]
    field_coefficient_radii: np.ndarray
    interval_semigroup: Chapter5WLCH4SemigroupEnvelope
    uniform_tail_gap_lower: float
    uniform_semigroup_h2_prefactor_upper: float
    uniform_semigroup_h4_prefactor_upper: float
    affine_operator_interval_enclosed: bool
    source_rectangle_transferred: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        persistence_lower, persistence_upper = self.persistence_length_interval
        lambda_lower, lambda_upper = self.lambda_effective_interval
        return bool(
            self.baseline_persistence_length > 0.0
            and self.log_persistence_half_width > 0.0
            and 0.0 < persistence_lower
            < self.baseline_persistence_length
            < persistence_upper
            and lambda_lower < lambda_upper
            and self.field_coefficient_radii.ndim == 1
            and len(self.field_coefficient_radii) > 0
            and np.all(np.isfinite(self.field_coefficient_radii))
            and np.all(self.field_coefficient_radii >= 0.0)
            and self.interval_semigroup.closed
            and self.uniform_tail_gap_lower
            == self.interval_semigroup.tail_gap_lower
            and self.uniform_semigroup_h2_prefactor_upper
            == self.interval_semigroup.semigroup_h2_prefactor_upper
            and self.uniform_semigroup_h4_prefactor_upper
            == self.interval_semigroup.semigroup_h4_prefactor_upper
            and self.affine_operator_interval_enclosed
            and not self.source_rectangle_transferred
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_h4_affine_operator_interval_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCH4AffineSemigroupFieldTail:
    """Duhamel transfer of a fixed high-degree field tail."""

    affine_semigroup: Chapter5WLCH4AffineSemigroupEnvelope
    first_tail_degree: int
    tail_field_coefficient_count: int
    tail_field_value_linf_upper: float
    tail_field_gradient_linf_upper: float
    tail_field_laplacian_linf_upper: float
    tail_field_h4_norm_upper: float
    h2_multiplication_norm_upper: float
    h4_multiplication_norm_upper: float
    h2_gap_charge_upper: float
    h4_gap_charge_upper: float
    uniform_tail_gap_lower: float
    uniform_semigroup_h2_prefactor_upper: float
    uniform_semigroup_h4_prefactor_upper: float
    full_field_linf_upper: float
    operator_semigroup_bound_available: bool
    fixed_high_field_tail_transferred: bool
    source_rectangle_transferred: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.affine_semigroup.closed
            and self.first_tail_degree
            == self.affine_semigroup.interval_semigroup.source_maximum_degree + 2
            and self.tail_field_coefficient_count > 0
            and self.tail_field_h4_norm_upper > 0.0
            and self.h2_multiplication_norm_upper > 0.0
            and self.h4_multiplication_norm_upper > 0.0
            and self.h2_gap_charge_upper > 0.0
            and self.h4_gap_charge_upper > 0.0
            and 0.0 < self.uniform_tail_gap_lower
            < self.affine_semigroup.uniform_tail_gap_lower
            and self.uniform_semigroup_h2_prefactor_upper
            == self.affine_semigroup.uniform_semigroup_h2_prefactor_upper
            and self.uniform_semigroup_h4_prefactor_upper
            == self.affine_semigroup.uniform_semigroup_h4_prefactor_upper
            and self.full_field_linf_upper
            >= self.affine_semigroup.interval_semigroup.field_linf_upper
            and self.operator_semigroup_bound_available
            and self.fixed_high_field_tail_transferred
            and not self.source_rectangle_transferred
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_h4_affine_field_tail_transferred"
        )


@dataclass(frozen=True)
class Chapter5WLCP20H4RemoteTailCertificate:
    """P402+ interaction tail closed at the exact finite P20 center."""

    target: Chapter5WLCP20H4TailTarget
    semigroup: Chapter5WLCH4SemigroupEnvelope
    population_h4_graph_norm_upper: float
    remote_energy_tail_upper: float
    source_center_remote_tail_enclosed: bool
    source_rectangle_transferred: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.target.conditional_h4_route_feasible
            and self.semigroup.closed
            and self.population_h4_graph_norm_upper
            < self.target.total_h4_graph_norm_ceiling_lower
            and self.remote_energy_tail_upper
            < self.target.required_energy_residual_upper
            and self.source_center_remote_tail_enclosed
            and not self.source_rectangle_transferred
            and not self.thermodynamic_derivative_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and self.status
            == "chapter5_wlc_p20_h4_center_remote_tail_enclosed"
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


def _field_signature(field: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(field, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _even_degree(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer")
    degree = int(value)
    if degree < minimum or degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


@lru_cache(maxsize=None)
def _legendre_triple_fraction(
    first: int,
    second: int,
    third: int,
) -> Fraction:
    total = first + second + third
    if total % 2 or max(first, second, third) > total // 2:
        return Fraction(0)
    half = total // 2
    numerator = (
        math.factorial(half) ** 2
        * math.factorial(2 * (half - first))
        * math.factorial(2 * (half - second))
        * math.factorial(2 * (half - third))
    )
    denominator = (
        math.factorial(half - first) ** 2
        * math.factorial(half - second) ** 2
        * math.factorial(half - third) ** 2
        * math.factorial(2 * half + 1)
    )
    return Fraction(numerator, denominator)


def _arb_gaunt(first: int, second: int, third: int, arb: object) -> object:
    integral = _legendre_triple_fraction(first, second, third)
    if integral == 0:
        return arb(0)  # type: ignore[operator]
    rational = (
        arb(integral.numerator) / arb(integral.denominator)  # type: ignore[operator]
    )
    normalization = arb(  # type: ignore[operator]
        (2 * first + 1) * (2 * second + 1) * (2 * third + 1)
    ).sqrt()
    return rational * normalization


def _exact_generator(
    *,
    maximum_degree: int,
    field_coefficients: np.ndarray,
    persistence_length: float,
    arb: object,
    arb_mat: object,
    field_coefficient_radii: Optional[np.ndarray] = None,
    persistence_length_radius: float = 0.0,
) -> object:
    dimension = maximum_degree // 2 + 1
    generator = arb_mat(dimension, dimension)  # type: ignore[operator]
    persistence = chapter6_enclose_binary64(persistence_length) + arb(  # type: ignore[operator]
        "0",
        repr(math.nextafter(persistence_length_radius, math.inf)),
    )
    radii = (
        np.zeros_like(field_coefficients)
        if field_coefficient_radii is None
        else field_coefficient_radii
    )
    fields = tuple(
        chapter6_enclose_binary64(float(value))
        + arb("0", repr(math.nextafter(float(radius), math.inf)))  # type: ignore[operator]
        for value, radius in zip(field_coefficients, radii)
    )
    for row in range(dimension):
        row_degree = 2 * row
        generator[row, row] = -arb(  # type: ignore[index,operator]
            row_degree * (row_degree + 1)
        ) / (arb(2) * persistence)
    for field_index, field in enumerate(fields):
        field_degree = 2 * (field_index + 1)
        for row in range(dimension):
            row_degree = 2 * row
            column_lower = max(0, row - field_degree // 2)
            column_upper = min(
                dimension - 1,
                row + field_degree // 2,
            )
            for column in range(column_lower, column_upper + 1):
                column_degree = 2 * column
                generator[row, column] -= field * _arb_gaunt(  # type: ignore[index,operator]
                    field_degree,
                    row_degree,
                    column_degree,
                    arb,
                )
    return generator


def _real_midpoint(value: object) -> float:
    return float(value.real.mid())  # type: ignore[attr-defined]


def _real_lower(value: object) -> float:
    return math.nextafter(float(value.real.lower()), -math.inf)  # type: ignore[attr-defined]


def _real_upper(value: object) -> float:
    return math.nextafter(float(value.real.upper()), math.inf)  # type: ignore[attr-defined]


def _arb_abs_upper(value: object) -> float:
    return math.nextafter(float(abs(value).upper()), math.inf)  # type: ignore[attr-defined]


def _arb_vector_norm_upper(vector: object) -> float:
    squares = math.fsum(
        _arb_abs_upper(vector[index, 0]) ** 2  # type: ignore[index]
        for index in range(vector.nrows())  # type: ignore[attr-defined]
    )
    return math.nextafter(math.sqrt(squares), math.inf)


def _arb_matrix_center(matrix: object) -> np.ndarray:
    return np.asarray(
        [
            [
                float(matrix[row, column].mid())  # type: ignore[index]
                for column in range(matrix.ncols())  # type: ignore[attr-defined]
            ]
            for row in range(matrix.nrows())  # type: ignore[attr-defined]
        ],
        dtype=float,
    )


def _arb_submatrix(
    matrix: object,
    row_start: int,
    row_stop: int,
    column_start: int,
    column_stop: int,
    arb_mat: object,
) -> object:
    result = arb_mat(
        row_stop - row_start,
        column_stop - column_start,
    )
    for row in range(row_start, row_stop):
        for column in range(column_start, column_stop):
            result[row - row_start, column - column_start] = matrix[
                row,
                column,
            ]
    return result


def _arb_column(
    values: np.ndarray,
    *,
    normalize: bool,
    arb: object,
    arb_mat: object,
) -> object:
    vector = arb_mat(len(values), 1)  # type: ignore[operator]
    for index, value in enumerate(values):
        scalar = float(value)
        vector[index, 0] = (
            arb(0)
            if scalar == 0.0
            else chapter6_enclose_binary64(scalar)
        )
    if normalize:
        squared = arb(0)  # type: ignore[operator]
        for index in range(len(values)):
            squared += vector[index, 0] ** 2
        norm = squared.sqrt()
        vector /= norm
    return vector


def _induced_norm_upper(matrix: object) -> float:
    rows = matrix.nrows()  # type: ignore[attr-defined]
    columns = matrix.ncols()  # type: ignore[attr-defined]
    row_sum = max(
        (
            math.fsum(
                _arb_abs_upper(matrix[row, column])
                for column in range(columns)
            )
            for row in range(rows)
        ),
        default=0.0,
    )
    column_sum = max(
        (
            math.fsum(
                _arb_abs_upper(matrix[row, column])
                for row in range(rows)
            )
            for column in range(columns)
        ),
        default=0.0,
    )
    return math.nextafter(math.sqrt(row_sum * column_sum), math.inf)


def _two_block_upper(
    finite_upper: float,
    high_upper: float,
    cross_upper: float,
) -> float:
    return math.nextafter(
        0.5
        * (
            finite_upper
            + high_upper
            + math.sqrt(
                (finite_upper - high_upper) ** 2
                + 4.0 * cross_upper**2
            )
        ),
        math.inf,
    )


def _field_derivative_bounds(
    field: np.ndarray,
) -> tuple[float, float, float]:
    value_terms = []
    gradient_terms = []
    laplacian_terms = []
    for index, coefficient in enumerate(field):
        degree = 2 * (index + 1)
        scale = abs(float(coefficient)) * math.sqrt(2 * degree + 1)
        laplacian = degree * (degree + 1)
        value_terms.append(scale)
        # Markov's exact endpoint bound max |P_l'|=l(l+1)/2 is
        # conservative after multiplication by sqrt(1-mu^2).
        gradient_terms.append(0.5 * laplacian * scale)
        laplacian_terms.append(laplacian * scale)
    return tuple(
        math.nextafter(math.fsum(terms), math.inf)
        for terms in (
            value_terms,
            gradient_terms,
            laplacian_terms,
        )
    )


def _h4_eigenvector_graph_bound(
    *,
    eigenvalue_absolute_upper: float,
    field_linf_upper: float,
    field_gradient_linf_upper: float,
    field_laplacian_linf_upper: float,
    diffusion: float,
) -> float:
    x = eigenvalue_absolute_upper
    first = (x + field_linf_upper) / diffusion
    second = (
        x**2
        + 2.0 * x * field_linf_upper
        + field_linf_upper**2
        + diffusion
        * (
            field_laplacian_linf_upper
            + 2.0
            * field_gradient_linf_upper
            * math.sqrt(first)
        )
    ) / diffusion**2
    return math.nextafter(1.0 + 2.0 * first + second, math.inf)


def _analytic_tail_factor_upper(
    *,
    first_tail_degree: int,
    summation_terminal_degree: int,
    persistence_length: float,
    field_linf_upper: float,
    field_gradient_linf_upper: float,
    field_laplacian_linf_upper: float,
    moment_power: int,
) -> float:
    if moment_power != 5:
        raise ValueError("the current analytic tail theorem uses moment_power=5")
    diffusion = 1.0 / (2.0 * persistence_length)
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        d = Decimal.from_float(diffusion)
        w0 = Decimal.from_float(field_linf_upper)
        w1 = Decimal.from_float(field_gradient_linf_upper)
        w2 = Decimal.from_float(field_laplacian_linf_upper)
        total = Decimal(0)
        for degree in range(
            first_tail_degree,
            summation_terminal_degree + 1,
            2,
        ):
            laplacian = Decimal(degree * (degree + 1))
            x = d * laplacian - w0
            if x <= 0:
                raise ValueError("high-energy eigenvalue lower bound is not positive")
            graph = (
                (Decimal(1) + laplacian) ** 2
                + w2 / d
                + Decimal(2) * w1 / d * laplacian.sqrt()
            )
            term = graph / x**moment_power
            total += term * term

        terminal = Decimal(summation_terminal_degree)
        graph_coefficient = (
            Decimal(9)
            + w2 / (d * terminal**4)
            + Decimal(2)
            * Decimal(2).sqrt()
            * w1
            / (d * terminal**3)
        )
        decay_coefficient = graph_coefficient / (d / Decimal(2)) ** 5
        remainder = (
            decay_coefficient**2
            / (Decimal(11) * terminal**11)
        )
        root = (total + remainder).sqrt()
    return math.nextafter(float(root), math.inf)


def _analytic_h2_tail_factor_upper(
    *,
    first_tail_degree: int,
    summation_terminal_degree: int,
    persistence_length: float,
    field_linf_upper: float,
    moment_power: int,
) -> float:
    """High-energy ``H2`` spectral-measure factor from ``A^5 1``.

    For an eigenvector of ``A=-d(-Delta)-W`` with unit L2 norm,
    ``||(1-Delta)u|| <= 1+(|alpha|+||W||inf)/d``.  The fifth
    generator moment controls its constant-source projection by
    ``||A^5 1||/|alpha|^5``.  The explicit sum and integral tail below
    therefore enclose the unisolated H2 contributions.
    """

    if moment_power != 5:
        raise ValueError("the current analytic tail theorem uses moment_power=5")
    diffusion = 1.0 / (2.0 * persistence_length)
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        d = Decimal.from_float(diffusion)
        w0 = Decimal.from_float(field_linf_upper)
        total = Decimal(0)
        for degree in range(
            first_tail_degree,
            summation_terminal_degree + 1,
            2,
        ):
            laplacian = Decimal(degree * (degree + 1))
            x = d * laplacian - w0
            if x <= 0:
                raise ValueError("high-energy eigenvalue lower bound is not positive")
            graph = Decimal(1) + laplacian + Decimal(2) * w0 / d
            term = graph / x**moment_power
            total += term * term

        terminal = Decimal(summation_terminal_degree)
        graph_coefficient = Decimal(3) + Decimal(2) * w0 / (d * terminal**2)
        decay_coefficient = graph_coefficient / (d / Decimal(2)) ** 5
        remainder = decay_coefficient**2 / (Decimal(15) * terminal**15)
        root = (total + remainder).sqrt()
    return math.nextafter(float(root), math.inf)


def certify_chapter5_wlc_h4_center_semigroup(
    *,
    field_coefficients: object,
    persistence_length: float,
    lambda_effective: float,
    required_semigroup_h4_prefactor_upper: float,
    ritz_maximum_degree: int = 40,
    spectral_component_count: int = 6,
    exact_generator_maximum_degree: int = 100,
    summation_terminal_degree: int = 2000,
    precision_bits: int = 128,
    _field_coefficient_radii: Optional[object] = None,
    _persistence_length_radius: float = 0.0,
    _lambda_effective_radius: float = 0.0,
) -> Chapter5WLCH4SemigroupEnvelope:
    """Certify ``||exp[s(A-lambda)]1||_H4 <= C exp(-tau s)``."""

    field = np.asarray(field_coefficients, dtype=float)
    if field.ndim != 1 or len(field) == 0 or np.any(~np.isfinite(field)):
        raise ValueError("field_coefficients must be a finite nonempty vector")
    source_degree = 2 * len(field)
    ritz_degree = _even_degree(
        ritz_maximum_degree,
        "ritz_maximum_degree",
        source_degree,
    )
    exact_degree = _even_degree(
        exact_generator_maximum_degree,
        "exact_generator_maximum_degree",
        max(5 * source_degree, ritz_degree + source_degree),
    )
    terminal = _even_degree(
        summation_terminal_degree,
        "summation_terminal_degree",
        exact_degree + 2,
    )
    if (
        isinstance(spectral_component_count, bool)
        or not isinstance(spectral_component_count, Integral)
    ):
        raise TypeError("spectral_component_count must be an integer")
    component_count = int(spectral_component_count)
    ritz_dimension = ritz_degree // 2 + 1
    if not 2 <= component_count < ritz_dimension:
        raise ValueError("spectral_component_count must fit inside the Ritz block")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, Integral)
        or int(precision_bits) < 96
    ):
        raise ValueError("precision_bits must be an integer of at least 96")
    precision = int(precision_bits)
    persistence = _positive_real(persistence_length, "persistence_length")
    if _field_coefficient_radii is None:
        field_radii = np.zeros_like(field)
    else:
        field_radii = np.asarray(_field_coefficient_radii, dtype=float)
        if (
            field_radii.shape != field.shape
            or np.any(~np.isfinite(field_radii))
            or np.any(field_radii < 0.0)
        ):
            raise ValueError(
                "_field_coefficient_radii must be matching finite "
                "nonnegative radii"
            )
    persistence_radius = float(_persistence_length_radius)
    if (
        not math.isfinite(persistence_radius)
        or persistence_radius < 0.0
        or persistence_radius >= persistence
    ):
        raise ValueError(
            "_persistence_length_radius must be finite, nonnegative, "
            "and smaller than persistence_length"
        )
    multiplier = float(lambda_effective)
    if not math.isfinite(multiplier):
        raise ValueError("lambda_effective must be finite")
    multiplier_radius = float(_lambda_effective_radius)
    if not math.isfinite(multiplier_radius) or multiplier_radius < 0.0:
        raise ValueError(
            "_lambda_effective_radius must be finite and nonnegative"
        )
    required = _positive_real(
        required_semigroup_h4_prefactor_upper,
        "required_semigroup_h4_prefactor_upper",
    )

    field_absolute_upper = np.abs(field) + field_radii
    w0, w1, w2 = _field_derivative_bounds(field_absolute_upper)
    embeddings = evaluate_chapter5_wlc_h4_product_algebra_bound()
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        generator = _exact_generator(
            maximum_degree=exact_degree,
            field_coefficients=field,
            persistence_length=persistence,
            arb=arb,
            arb_mat=arb_mat,
            field_coefficient_radii=field_radii,
            persistence_length_radius=persistence_radius,
        )
        finite = _arb_submatrix(
            generator,
            0,
            ritz_dimension,
            0,
            ritz_dimension,
            arb_mat,
        )
        interval_operator = bool(
            persistence_radius > 0.0 or np.any(field_radii > 0.0)
        )
        if interval_operator:
            center_generator = _exact_generator(
                maximum_degree=exact_degree,
                field_coefficients=field,
                persistence_length=persistence,
                arb=arb,
                arb_mat=arb_mat,
            )
            center_finite = _arb_submatrix(
                center_generator,
                0,
                ritz_dimension,
                0,
                ritz_dimension,
                arb_mat,
            )
            center_eigenvalue_balls = tuple(center_finite.eig())
            if len(center_eigenvalue_balls) != ritz_dimension:
                raise RuntimeError(
                    "Arb did not enclose every center Ritz eigenvalue"
                )
            ordered_center_balls = tuple(
                sorted(
                    center_eigenvalue_balls,
                    key=_real_midpoint,
                    reverse=True,
                )
            )
            finite_perturbation = finite - center_finite
            finite_perturbation_upper = _induced_norm_upper(
                finite_perturbation
            )
            ordered_bounds = tuple(
                (
                    math.nextafter(
                        _real_lower(ball) - finite_perturbation_upper,
                        -math.inf,
                    ),
                    math.nextafter(
                        _real_upper(ball) + finite_perturbation_upper,
                        math.inf,
                    ),
                )
                for ball in ordered_center_balls
            )
            finite_center = _arb_matrix_center(center_finite)
        else:
            eigenvalue_balls = tuple(finite.eig())
            if len(eigenvalue_balls) != ritz_dimension:
                raise RuntimeError(
                    "Arb did not enclose every finite Ritz eigenvalue"
                )
            ordered_balls = tuple(
                sorted(
                    eigenvalue_balls,
                    key=_real_midpoint,
                    reverse=True,
                )
            )
            ordered_bounds = tuple(
                (_real_lower(ball), _real_upper(ball))
                for ball in ordered_balls
            )
            finite_center = _arb_matrix_center(finite)
        finite_values, finite_vectors = np.linalg.eigh(finite_center)
        order = np.argsort(finite_values)[::-1]

        cross_rows = source_degree // 2
        cross = _arb_submatrix(
            generator,
            ritz_dimension,
            ritz_dimension + cross_rows,
            0,
            ritz_dimension,
            arb_mat,
        )
        cross_upper = _induced_norm_upper(cross)
        next_degree = ritz_degree + 2
        diffusion = 1.0 / (2.0 * (persistence + persistence_radius))
        high_upper = math.nextafter(
            -diffusion * next_degree * (next_degree + 1) + w0,
            math.inf,
        )
        full_uppers = tuple(
            _two_block_upper(
                upper,
                high_upper,
                cross_upper,
            )
            for _, upper in ordered_bounds[: component_count + 1]
        )

        components = []
        for rank in range(component_count):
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
            rayleigh = (trial.transpose() * generator * trial)[0, 0]
            residual = generator * trial - trial * rayleigh
            residual_norm = _arb_vector_norm_upper(residual)
            residual_image_norm = _arb_vector_norm_upper(
                generator * residual
            )
            rayleigh_lower = math.nextafter(
                float(rayleigh.lower()),
                -math.inf,
            )
            rayleigh_upper = math.nextafter(
                float(rayleigh.upper()),
                math.inf,
            )
            separations = []
            if rank > 0:
                separations.append(
                    ordered_bounds[rank - 1][0]
                    - rayleigh_upper
                )
            separations.append(
                rayleigh_lower - full_uppers[rank + 1]
            )
            separation = math.nextafter(min(separations), -math.inf)
            isolated = bool(
                separation > 0.0
                and residual_norm < separation
                and ordered_bounds[rank][0]
                <= full_uppers[rank]
                and (
                    rank == component_count - 1
                    or full_uppers[rank + 1]
                    < ordered_bounds[rank][0]
                )
            )
            if not isolated:
                raise RuntimeError(
                    f"infinite spectral component {rank} did not isolate"
                )

            l2_error = math.nextafter(
                math.sqrt(2.0) * residual_norm / separation,
                math.inf,
            )
            eigenvalue_abs = max(
                abs(ordered_bounds[rank][0]),
                abs(full_uppers[rank]),
            )
            rayleigh_abs = max(
                abs(rayleigh_lower),
                abs(rayleigh_upper),
            )
            laplacian_error = math.nextafter(
                (
                    (eigenvalue_abs + w0) * l2_error
                    + residual_norm
                    + residual_norm
                )
                / diffusion,
                math.inf,
            )
            gradient_error = math.sqrt(
                max(0.0, l2_error * laplacian_error)
            )
            a2_error = (
                eigenvalue_abs**2 * l2_error
                + residual_norm
                * (eigenvalue_abs + rayleigh_abs)
                + rayleigh_abs * residual_norm
                + residual_image_norm
            )
            laplacian_squared_error = math.nextafter(
                (
                    a2_error
                    + 2.0
                    * w0
                    * (
                        eigenvalue_abs * l2_error
                        + 2.0 * residual_norm
                    )
                    + w0**2 * l2_error
                    + diffusion
                    * (
                        w2 * l2_error
                        + 2.0 * w1 * gradient_error
                    )
                )
                / diffusion**2,
                math.inf,
            )
            h4_error = math.nextafter(
                l2_error
                + 2.0 * laplacian_error
                + laplacian_squared_error,
                math.inf,
            )
            h2_error = math.nextafter(
                l2_error + laplacian_error,
                math.inf,
            )

            h2_weights = np.asarray(
                [
                    1 + (2 * index) * (2 * index + 1)
                    for index in range(len(padded_values))
                ],
                dtype=float,
            )
            h4_weights = np.asarray(
                [
                    (1 + (2 * index) * (2 * index + 1)) ** 2
                    for index in range(len(padded_values))
                ],
                dtype=float,
            )
            weighted_h2 = arb_mat(len(padded_values), 1)
            weighted_h4 = arb_mat(len(padded_values), 1)
            for index, (h2_weight, h4_weight) in enumerate(
                zip(h2_weights, h4_weights)
            ):
                weighted_h2[index, 0] = trial[index, 0] * arb(int(h2_weight))
                weighted_h4[index, 0] = trial[index, 0] * arb(int(h4_weight))
            trial_h2 = _arb_vector_norm_upper(weighted_h2)
            trial_h4 = _arb_vector_norm_upper(weighted_h4)
            trial_value = math.nextafter(
                math.fsum(
                    _arb_abs_upper(trial[index, 0])
                    * math.sqrt(4 * index + 1)
                    for index in range(len(padded_values))
                ),
                math.inf,
            )
            trial_gradient = math.nextafter(
                math.fsum(
                    _arb_abs_upper(trial[index, 0])
                    * math.sqrt(4 * index + 1)
                    * (2 * index) * (2 * index + 1)
                    / 2.0
                    for index in range(len(padded_values))
                ),
                math.inf,
            )
            trial_laplacian = math.nextafter(
                math.fsum(
                    _arb_abs_upper(trial[index, 0])
                    * math.sqrt(4 * index + 1)
                    * (2 * index) * (2 * index + 1)
                    for index in range(len(padded_values))
                ),
                math.inf,
            )
            trial_projection_lower = max(
                0.0,
                math.nextafter(
                    float(abs(trial[0, 0]).lower()),
                    -math.inf,
                ),
            )
            trial_projection = _arb_abs_upper(trial[0, 0])
            eigen_projection = math.nextafter(
                trial_projection + l2_error,
                math.inf,
            )
            eigen_h2 = math.nextafter(trial_h2 + h2_error, math.inf)
            eigen_h4 = math.nextafter(trial_h4 + h4_error, math.inf)
            eigen_value = math.nextafter(
                trial_value
                + embeddings.value_embedding_upper * h4_error,
                math.inf,
            )
            eigen_gradient = math.nextafter(
                trial_gradient
                + embeddings.gradient_embedding_upper * h4_error,
                math.inf,
            )
            eigen_laplacian = math.nextafter(
                trial_laplacian
                + embeddings.laplacian_embedding_upper * h4_error,
                math.inf,
            )
            h2_component_upper = math.nextafter(
                eigen_projection * eigen_h2,
                math.inf,
            )
            value_component_upper = math.nextafter(
                eigen_projection * eigen_value,
                math.inf,
            )
            gradient_component_upper = math.nextafter(
                eigen_projection * eigen_gradient,
                math.inf,
            )
            laplacian_component_upper = math.nextafter(
                eigen_projection * eigen_laplacian,
                math.inf,
            )
            component_upper = math.nextafter(
                eigen_projection * eigen_h4,
                math.inf,
            )
            components.append(
                Chapter5WLCH4SpectralComponentBound(
                    descending_rank=rank,
                    ritz_value_lower=ordered_bounds[rank][0],
                    ritz_value_upper=ordered_bounds[rank][1],
                    infinite_eigenvalue_upper=full_uppers[rank],
                    spectral_separation_lower=separation,
                    residual_norm_upper=residual_norm,
                    residual_image_norm_upper=residual_image_norm,
                    trial_projection_lower=trial_projection_lower,
                    trial_projection_upper=trial_projection,
                    trial_value_linf_upper=trial_value,
                    trial_gradient_linf_upper=trial_gradient,
                    trial_laplacian_linf_upper=trial_laplacian,
                    trial_h2_graph_norm_upper=trial_h2,
                    trial_h4_graph_norm_upper=trial_h4,
                    eigenvector_l2_error_upper=l2_error,
                    eigenvector_h2_graph_error_upper=h2_error,
                    eigenvector_h4_graph_error_upper=h4_error,
                    eigen_projection_upper=eigen_projection,
                    eigen_value_linf_upper=eigen_value,
                    eigen_gradient_linf_upper=eigen_gradient,
                    eigen_laplacian_linf_upper=eigen_laplacian,
                    eigen_h2_graph_norm_upper=eigen_h2,
                    eigen_h4_graph_norm_upper=eigen_h4,
                    h2_component_upper=h2_component_upper,
                    value_component_upper=value_component_upper,
                    gradient_component_upper=gradient_component_upper,
                    laplacian_component_upper=laplacian_component_upper,
                    component_upper=component_upper,
                    isolated=isolated,
                )
            )

        source = arb_mat(exact_degree // 2 + 1, 1)
        source[0, 0] = arb(1)
        moment = source
        for _ in range(5):
            moment = generator * moment
        moment_norm = _arb_vector_norm_upper(moment)
    finally:
        ctx.prec = previous

    first_tail_degree = 2 * component_count
    analytic_factor = _analytic_tail_factor_upper(
        first_tail_degree=first_tail_degree,
        summation_terminal_degree=terminal,
        persistence_length=persistence,
        field_linf_upper=w0,
        field_gradient_linf_upper=w1,
        field_laplacian_linf_upper=w2,
        moment_power=5,
    )
    analytic_h2_factor = _analytic_h2_tail_factor_upper(
        first_tail_degree=first_tail_degree,
        summation_terminal_degree=terminal,
        persistence_length=persistence,
        field_linf_upper=w0,
        moment_power=5,
    )
    analytic_h2_tail = math.nextafter(
        moment_norm * analytic_h2_factor,
        math.inf,
    )
    analytic_tail = math.nextafter(
        moment_norm * analytic_factor,
        math.inf,
    )
    finite_h2_sum = math.nextafter(
        math.fsum(component.h2_component_upper for component in components),
        math.inf,
    )
    finite_sum = math.nextafter(
        math.fsum(component.component_upper for component in components),
        math.inf,
    )
    h2_prefactor = math.nextafter(
        finite_h2_sum + analytic_h2_tail,
        math.inf,
    )
    prefactor = math.nextafter(finite_sum + analytic_tail, math.inf)
    value_prefactor = math.nextafter(
        math.fsum(component.value_component_upper for component in components)
        + embeddings.value_embedding_upper * analytic_tail,
        math.inf,
    )
    gradient_prefactor = math.nextafter(
        math.fsum(
            component.gradient_component_upper for component in components
        )
        + embeddings.gradient_embedding_upper * analytic_tail,
        math.inf,
    )
    laplacian_prefactor = math.nextafter(
        math.fsum(
            component.laplacian_component_upper for component in components
        )
        + embeddings.laplacian_embedding_upper * analytic_tail,
        math.inf,
    )
    tail_gap = math.nextafter(
        multiplier - multiplier_radius - full_uppers[0],
        -math.inf,
    )
    remainder_gap = math.nextafter(
        multiplier - multiplier_radius - full_uppers[component_count],
        -math.inf,
    )
    with localcontext() as projection_context:
        projection_context.prec = 80
        projection_context.rounding = ROUND_FLOOR
        captured_projection = sum(
            Decimal.from_float(
                max(
                    0.0,
                    component.trial_projection_lower
                    - component.eigenvector_l2_error_upper,
                )
            )
            ** 2
            for component in components
        )
        projection_remainder_decimal = (
            Decimal(1) - captured_projection
        )
    projection_remainder = math.nextafter(
        max(0.0, float(projection_remainder_decimal)),
        math.inf,
    )
    enclosed = bool(
        tail_gap > 0.0
        and remainder_gap > tail_gap
        and projection_remainder < 1.0
        and prefactor < required
        and all(component.isolated for component in components)
    )
    result = Chapter5WLCH4SemigroupEnvelope(
        source_maximum_degree=source_degree,
        ritz_maximum_degree=ritz_degree,
        exact_generator_maximum_degree=exact_degree,
        first_tail_degree=first_tail_degree,
        spectral_component_count=component_count,
        precision_bits=precision,
        field_signature=_field_signature(field),
        persistence_length=persistence,
        lambda_effective=multiplier,
        field_linf_upper=w0,
        field_gradient_linf_upper=w1,
        field_laplacian_linf_upper=w2,
        low_high_cross_norm_upper=cross_upper,
        high_block_spectral_upper=high_upper,
        tail_gap_lower=tail_gap,
        remainder_spectral_gap_lower=remainder_gap,
        source_projection_remainder_upper=projection_remainder,
        components=tuple(components),
        finite_h2_component_sum_upper=finite_h2_sum,
        finite_component_sum_upper=finite_sum,
        generator_fifth_source_norm_upper=moment_norm,
        analytic_h2_component_tail_upper=analytic_h2_tail,
        analytic_component_tail_upper=analytic_tail,
        semigroup_h2_prefactor_upper=h2_prefactor,
        semigroup_h4_prefactor_upper=prefactor,
        semigroup_value_linf_prefactor_upper=value_prefactor,
        semigroup_gradient_linf_prefactor_upper=gradient_prefactor,
        semigroup_laplacian_linf_prefactor_upper=laplacian_prefactor,
        required_semigroup_h4_prefactor_upper=required,
        exact_gaunt_enclosed=True,
        leading_spectrum_isolated=all(
            component.isolated for component in components
        ),
        high_energy_tail_enclosed=True,
        semigroup_h4_envelope_enclosed=enclosed,
        source_rectangle_transferred=False,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status=(
            "chapter5_wlc_h4_center_semigroup_enclosed"
            if enclosed
            else "chapter5_wlc_h4_center_semigroup_not_enclosed"
        ),
    )
    return result


def certify_chapter5_wlc_h4_affine_semigroup(
    *,
    field_coefficients: object,
    field_log_persistence_tangent: object,
    field_remainder_radii: object,
    persistence_length: float,
    lambda_effective: float,
    lambda_log_persistence_tangent: float,
    log_persistence_half_width: float,
    lambda_remainder_radius: float,
    required_semigroup_h4_prefactor_upper: float,
    ritz_maximum_degree: int = 40,
    spectral_component_count: int = 6,
    exact_generator_maximum_degree: int = 100,
    summation_terminal_degree: int = 2000,
    precision_bits: int = 128,
) -> Chapter5WLCH4AffineSemigroupEnvelope:
    """Enclose the H4 semigroup over an affine log-persistence segment.

    The affine predictors are converted to an independent product box before
    the Arb spectral calculation.  This loses correlation but is rigorous and
    intentionally does not assert nonlinear source or coexistence transfer.
    """

    field = np.asarray(field_coefficients, dtype=float)
    tangent = np.asarray(field_log_persistence_tangent, dtype=float)
    if (
        field.ndim != 1
        or len(field) == 0
        or tangent.shape != field.shape
        or np.any(~np.isfinite(field))
        or np.any(~np.isfinite(tangent))
    ):
        raise ValueError(
            "field coefficients and tangent must be matching finite vectors"
        )
    remainder_radii = np.asarray(field_remainder_radii, dtype=float)
    if (
        remainder_radii.shape != field.shape
        or np.any(~np.isfinite(remainder_radii))
        or np.any(remainder_radii < 0.0)
    ):
        raise ValueError(
            "field_remainder_radii must be matching finite nonnegative radii"
        )
    persistence = _positive_real(persistence_length, "persistence_length")
    half_width = _positive_real(
        log_persistence_half_width,
        "log_persistence_half_width",
    )
    multiplier = float(lambda_effective)
    multiplier_tangent = float(lambda_log_persistence_tangent)
    multiplier_remainder = float(lambda_remainder_radius)
    if not math.isfinite(multiplier):
        raise ValueError("lambda_effective must be finite")
    if not math.isfinite(multiplier_tangent):
        raise ValueError("lambda_log_persistence_tangent must be finite")
    if not math.isfinite(multiplier_remainder) or multiplier_remainder < 0.0:
        raise ValueError(
            "lambda_remainder_radius must be finite and nonnegative"
        )

    persistence_lower = math.nextafter(
        persistence * math.exp(-half_width),
        -math.inf,
    )
    persistence_upper = math.nextafter(
        persistence * math.exp(half_width),
        math.inf,
    )
    persistence_radius = math.nextafter(
        max(
            persistence - persistence_lower,
            persistence_upper - persistence,
        ),
        math.inf,
    )
    field_radii = np.nextafter(
        np.abs(tangent) * half_width + remainder_radii,
        np.full_like(field, math.inf),
    )
    field_radii.setflags(write=False)
    multiplier_radius = math.nextafter(
        abs(multiplier_tangent) * half_width + multiplier_remainder,
        math.inf,
    )
    lambda_interval = (
        math.nextafter(multiplier - multiplier_radius, -math.inf),
        math.nextafter(multiplier + multiplier_radius, math.inf),
    )

    interval_semigroup = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=field,
        persistence_length=persistence,
        lambda_effective=multiplier,
        required_semigroup_h4_prefactor_upper=(
            required_semigroup_h4_prefactor_upper
        ),
        ritz_maximum_degree=ritz_maximum_degree,
        spectral_component_count=spectral_component_count,
        exact_generator_maximum_degree=exact_generator_maximum_degree,
        summation_terminal_degree=summation_terminal_degree,
        precision_bits=precision_bits,
        _field_coefficient_radii=field_radii,
        _persistence_length_radius=persistence_radius,
        _lambda_effective_radius=multiplier_radius,
    )
    enclosed = bool(interval_semigroup.closed)
    return Chapter5WLCH4AffineSemigroupEnvelope(
        baseline_persistence_length=persistence,
        log_persistence_half_width=half_width,
        persistence_length_interval=(
            persistence_lower,
            persistence_upper,
        ),
        lambda_effective_interval=lambda_interval,
        field_coefficient_radii=field_radii,
        interval_semigroup=interval_semigroup,
        uniform_tail_gap_lower=interval_semigroup.tail_gap_lower,
        uniform_semigroup_h2_prefactor_upper=(
            interval_semigroup.semigroup_h2_prefactor_upper
        ),
        uniform_semigroup_h4_prefactor_upper=(
            interval_semigroup.semigroup_h4_prefactor_upper
        ),
        affine_operator_interval_enclosed=enclosed,
        source_rectangle_transferred=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_h4_affine_operator_interval_enclosed"
            if enclosed
            else "chapter5_wlc_h4_affine_operator_interval_not_enclosed"
        ),
    )


def certify_chapter5_wlc_h4_affine_semigroup_field_tail(
    *,
    affine_semigroup: Chapter5WLCH4AffineSemigroupEnvelope,
    first_tail_degree: int,
    tail_field_coefficients: object,
) -> Chapter5WLCH4AffineSemigroupFieldTail:
    """Diagnose a fixed field tail against source-specific prefactors.

    The axisymmetric coefficient convention is the orthonormal basis
    ``sqrt(2l+1) P_l`` with normalized spherical measure, hence

    ``||V||_H4^2 = sum_l |v_l|^2 (1+l(l+1))^4``.

    The H4 multiplication charge uses the existing full-sphere product
    algebra.  On H2, the product rule gives the conservative multiplier
    bound ``2||V||inf + 2||grad V||inf + ||Delta V||inf``.  The available
    semigroup prefactors control the single source ``1`` rather than an
    operator norm on H2/H4, so the formal Gronwall charges are diagnostic
    only.  This routine therefore remains fail closed until an independent
    operator semigroup bound is supplied.
    """

    if not isinstance(
        affine_semigroup,
        Chapter5WLCH4AffineSemigroupEnvelope,
    ):
        raise TypeError("affine_semigroup must be typed")
    if not affine_semigroup.closed:
        raise ValueError("affine_semigroup must be closed")
    if (
        isinstance(first_tail_degree, bool)
        or not isinstance(first_tail_degree, Integral)
    ):
        raise TypeError("first_tail_degree must be an even integer")
    first_degree = int(first_tail_degree)
    expected = affine_semigroup.interval_semigroup.source_maximum_degree + 2
    if first_degree != expected or first_degree % 2:
        raise ValueError("first_tail_degree must immediately follow the base field")
    coefficients = np.asarray(tail_field_coefficients, dtype=float)
    if (
        coefficients.ndim != 1
        or len(coefficients) == 0
        or np.any(~np.isfinite(coefficients))
    ):
        raise ValueError("tail_field_coefficients must be a finite vector")
    degrees = np.arange(
        first_degree,
        first_degree + 2 * len(coefficients),
        2,
        dtype=int,
    )
    laplacians = degrees.astype(float) * (degrees.astype(float) + 1.0)
    absolute = np.abs(coefficients)
    pointwise_scales = absolute * np.sqrt(2.0 * degrees + 1.0)
    value_linf = math.nextafter(
        math.fsum(pointwise_scales.tolist()),
        math.inf,
    )
    gradient_linf = math.nextafter(
        math.fsum((0.5 * pointwise_scales * laplacians).tolist()),
        math.inf,
    )
    laplacian_linf = math.nextafter(
        math.fsum((pointwise_scales * laplacians).tolist()),
        math.inf,
    )
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        h4_squared = Decimal(0)
        for coefficient, degree, laplacian in zip(
            coefficients,
            degrees,
            laplacians,
        ):
            coefficient_decimal = Decimal.from_float(abs(float(coefficient)))
            graph = Decimal(1) + Decimal.from_float(float(laplacian))
            h4_squared += (
                coefficient_decimal
                * coefficient_decimal
                * graph**4
            )
        h4_norm_decimal = h4_squared.sqrt()
        h2_multiplier_decimal = (
            Decimal(2) * Decimal.from_float(value_linf)
            + Decimal(2) * Decimal.from_float(gradient_linf)
            + Decimal.from_float(laplacian_linf)
        )
        algebra = evaluate_chapter5_wlc_h4_product_algebra_bound()
        h4_multiplier_decimal = (
            Decimal.from_float(algebra.product_constant_upper)
            * h4_norm_decimal
        )
        h2_charge_decimal = (
            Decimal.from_float(
                affine_semigroup.uniform_semigroup_h2_prefactor_upper
            )
            * h2_multiplier_decimal
        )
        h4_charge_decimal = (
            Decimal.from_float(
                affine_semigroup.uniform_semigroup_h4_prefactor_upper
            )
            * h4_multiplier_decimal
        )
        maximum_charge = max(h2_charge_decimal, h4_charge_decimal)
        context.rounding = ROUND_FLOOR
        gap_decimal = (
            Decimal.from_float(affine_semigroup.uniform_tail_gap_lower)
            - maximum_charge
        )

    h4_norm = math.nextafter(float(h4_norm_decimal), math.inf)
    h2_multiplier = math.nextafter(float(h2_multiplier_decimal), math.inf)
    h4_multiplier = math.nextafter(float(h4_multiplier_decimal), math.inf)
    h2_charge = math.nextafter(float(h2_charge_decimal), math.inf)
    h4_charge = math.nextafter(float(h4_charge_decimal), math.inf)
    gap = math.nextafter(float(gap_decimal), -math.inf)
    operator_bound_available = False
    transferred = False
    return Chapter5WLCH4AffineSemigroupFieldTail(
        affine_semigroup=affine_semigroup,
        first_tail_degree=first_degree,
        tail_field_coefficient_count=len(coefficients),
        tail_field_value_linf_upper=value_linf,
        tail_field_gradient_linf_upper=gradient_linf,
        tail_field_laplacian_linf_upper=laplacian_linf,
        tail_field_h4_norm_upper=h4_norm,
        h2_multiplication_norm_upper=h2_multiplier,
        h4_multiplication_norm_upper=h4_multiplier,
        h2_gap_charge_upper=h2_charge,
        h4_gap_charge_upper=h4_charge,
        uniform_tail_gap_lower=gap,
        uniform_semigroup_h2_prefactor_upper=(
            affine_semigroup.uniform_semigroup_h2_prefactor_upper
        ),
        uniform_semigroup_h4_prefactor_upper=(
            affine_semigroup.uniform_semigroup_h4_prefactor_upper
        ),
        full_field_linf_upper=math.nextafter(
            affine_semigroup.interval_semigroup.field_linf_upper + value_linf,
            math.inf,
        ),
        operator_semigroup_bound_available=operator_bound_available,
        fixed_high_field_tail_transferred=transferred,
        source_rectangle_transferred=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_h4_affine_field_tail_open"
        ),
    )


def certify_chapter5_wlc_p20_h4_center_remote_tail(
    *,
    target: Chapter5WLCP20H4TailTarget,
    semigroup: Chapter5WLCH4SemigroupEnvelope,
) -> Chapter5WLCP20H4RemoteTailCertificate:
    """Consume the semigroup theorem and close the center P402+ tail."""

    if not isinstance(target, Chapter5WLCP20H4TailTarget):
        raise TypeError("target must be a P20 H4 tail target")
    if not target.conditional_h4_route_feasible:
        raise ValueError("target must have a feasible conditional H4 route")
    if not isinstance(semigroup, Chapter5WLCH4SemigroupEnvelope):
        raise TypeError("semigroup must be a typed H4 envelope")
    if not semigroup.closed:
        raise ValueError("semigroup H4 envelope must be closed")
    tolerance = float(
        1024.0
        * np.finfo(float).eps
        * max(
            1.0,
            abs(target.annealed_tail_gap),
            abs(semigroup.tail_gap_lower),
        )
    )
    if semigroup.tail_gap_lower > target.annealed_tail_gap + tolerance:
        raise ValueError(
            "semigroup tail gap must not exceed the target center gap"
        )
    if (
        semigroup.required_semigroup_h4_prefactor_upper
        != target.semigroup_h4_prefactor_ceiling_lower
    ):
        raise ValueError(
            "semigroup envelope and H4 target must use one threshold"
        )

    population = math.nextafter(
        (
            target.activity_prefactor
            * target.product_algebra.product_constant_upper
            * semigroup.semigroup_h4_prefactor_upper**2
            * target.geometric_first_moment_upper
            / target.molecular_density
        ),
        math.inf,
    )
    energy = math.nextafter(
        math.sqrt(target.interaction_h4_ratio_upper) * population,
        math.inf,
    )
    enclosed = bool(
        population < target.total_h4_graph_norm_ceiling_lower
        and energy < target.required_energy_residual_upper
    )
    return Chapter5WLCP20H4RemoteTailCertificate(
        target=target,
        semigroup=semigroup,
        population_h4_graph_norm_upper=population,
        remote_energy_tail_upper=energy,
        source_center_remote_tail_enclosed=enclosed,
        source_rectangle_transferred=False,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status=(
            "chapter5_wlc_p20_h4_center_remote_tail_enclosed"
            if enclosed
            else "chapter5_wlc_p20_h4_center_remote_tail_not_enclosed"
        ),
    )
