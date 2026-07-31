"""Finite-modal mass-multiplier gradients for the annealed WLC model.

The mass constraint is differentiated at fixed target molecular density.
For an interaction-energy coordinate ``x_l`` the generator perturbation is
``-sqrt(w_l) G_l``.  If ``chi=-partial_lambda M`` and ``K_l`` is the
mass-weighted divided-difference contraction, then

``partial_x_l lambda = -sqrt(w_l) K_l / chi``.

This module evaluates that identity for every supplied angular direction in
one spectral decomposition.  It is a finite-modal identity; a separate tail
certificate is required before promoting it to the continuous-angle model.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
from numbers import Integral, Real
from typing import Sequence

import numpy as np

from chromonic.chapter5_wlc import _orthogonal_similarity_transform
from chromonic.odf import onsager_legendre_eigenvalue


@dataclass(frozen=True)
class Chapter5WLCFiniteMassMultiplierGradient:
    """One exact-in-length, finite-angular multiplier-gradient vector."""

    angular_dimension: int
    direction_count: int
    low_mode_count: int
    lambda_effective: float
    dominant_exponent: float
    mass_susceptibility: float
    mass_field_derivatives: np.ndarray
    multiplier_gradient: np.ndarray
    low_gradient_norm: float
    high_gradient_norm: float
    exact_length_sum_closed: bool
    finite_angular_gradient_closed: bool
    continuous_angular_gradient_closed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.angular_dimension > 0
            and self.direction_count > 0
            and 0 <= self.low_mode_count <= self.direction_count
            and self.dominant_exponent < 0.0
            and self.mass_susceptibility > 0.0
            and self.mass_field_derivatives.shape == (self.direction_count,)
            and self.multiplier_gradient.shape == (self.direction_count,)
            and np.all(np.isfinite(self.mass_field_derivatives))
            and np.all(np.isfinite(self.multiplier_gradient))
            and self.low_gradient_norm >= 0.0
            and self.high_gradient_norm >= 0.0
            and self.exact_length_sum_closed
            and self.finite_angular_gradient_closed
            and not self.continuous_angular_gradient_closed
            and self.status
            == "chapter5_wlc_finite_mass_multiplier_gradient_closed"
        )


@dataclass(frozen=True)
class Chapter5WLCAxisymmetricMassMultiplierSpectrum:
    """All even finite-modal multiplier-gradient coefficients."""

    angular_dimension: int
    maximum_degree: int
    degrees: tuple[int, ...]
    low_mode_count: int
    lambda_effective: float
    molecular_density: float
    mass_susceptibility: float
    multiplier_gradient: np.ndarray
    low_gradient_norm: float
    high_gradient_norm: float
    exact_legendre_contraction_closed: bool
    finite_angular_gradient_closed: bool
    continuous_angular_gradient_closed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.angular_dimension == self.maximum_degree // 2 + 1
            and self.maximum_degree >= 2
            and self.maximum_degree % 2 == 0
            and self.degrees == tuple(range(2, self.maximum_degree + 1, 2))
            and self.multiplier_gradient.shape == (len(self.degrees),)
            and np.all(np.isfinite(self.multiplier_gradient))
            and 0 <= self.low_mode_count <= len(self.degrees)
            and self.lambda_effective > -math.inf
            and self.molecular_density > 0.0
            and self.mass_susceptibility > 0.0
            and self.low_gradient_norm >= 0.0
            and self.high_gradient_norm >= 0.0
            and self.exact_legendre_contraction_closed
            and self.finite_angular_gradient_closed
            and not self.continuous_angular_gradient_closed
            and self.status
            == "chapter5_wlc_axisymmetric_mass_multiplier_spectrum_closed"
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


def _positive(value: object, name: str) -> float:
    scalar = _finite(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _low_mode_count(value: object, direction_count: int) -> int:
    if isinstance(value, bool) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError("low_mode_count must be an integer")
    count = int(value)
    if not 0 <= count <= direction_count:
        raise ValueError("low_mode_count must lie between zero and direction_count")
    return count


def _mass_moment_kernel(exponents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``sum n^2 q^n`` and its first divided difference.

    ``m(e)=sum n exp(n e)`` is the molecular-density scalar for one spectral
    component.  Its divided difference is the mixed mass/field response; on
    the diagonal it is ``m'(e)=sum n^2 exp(n e)``.
    """

    ratios = np.exp(exponents)
    denominators = 1.0 - ratios
    masses = ratios / denominators**2
    second = ratios * (1.0 + ratios) / denominators**3
    gaps = exponents[:, None] - exponents[None, :]
    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(exponents[:, None]),
            np.abs(exponents[None, :]),
        ),
    )
    near = np.abs(gaps) <= 1e-11 * scale
    kernel = np.empty_like(gaps)
    numerator = masses[:, None] - masses[None, :]
    np.divide(numerator, gaps, out=kernel, where=~near)
    midpoints = 0.5 * (exponents[:, None] + exponents[None, :])
    midpoint_ratios = np.exp(midpoints[near])
    kernel[near] = (
        midpoint_ratios
        * (1.0 + midpoint_ratios)
        / (1.0 - midpoint_ratios) ** 3
    )
    return second, kernel


@lru_cache(maxsize=None)
def _initial_product_integral(
    first: int,
    second: int,
) -> Fraction:
    larger = max(first, second)
    smaller = min(first, second)
    difference = larger - smaller
    return Fraction(
        math.factorial(larger) ** 2
        * math.factorial(2 * difference)
        * math.factorial(2 * smaller),
        math.factorial(difference) ** 2
        * math.factorial(smaller) ** 2
        * math.factorial(2 * larger + 1),
    )


@lru_cache(maxsize=None)
def _next_product_integral_ratio(
    first: int,
    second: int,
    third: int,
) -> Fraction:
    half_sum = (first + second + third) // 2
    first_gap = half_sum - first
    second_gap = half_sum - second
    third_gap = half_sum - third
    if third_gap <= 0:
        raise ValueError("Legendre product recurrence has reached its end")
    return Fraction(
        (half_sum + 1) ** 2
        * third_gap**2
        * (2 * first_gap + 2)
        * (2 * first_gap + 1)
        * (2 * second_gap + 2)
        * (2 * second_gap + 1),
        (2 * third_gap)
        * (2 * third_gap - 1)
        * (first_gap + 1) ** 2
        * (second_gap + 1) ** 2
        * (2 * half_sum + 3)
        * (2 * half_sum + 2),
    )


def _contract_even_legendre_modes(
    matrix: np.ndarray,
    maximum_degree: int,
) -> np.ndarray:
    """Contract ``Tr(matrix G_l)`` without materializing the Gaunt tensor."""

    dimension = matrix.shape[0]
    normalizations = np.sqrt(
        np.asarray(
            [4 * index + 1 for index in range(dimension)],
            dtype=float,
        )
    )
    modes = np.zeros(maximum_degree // 2 + 1, dtype=float)
    for row in range(dimension):
        first = 2 * row
        for column in range(row, dimension):
            second = 2 * column
            third = abs(first - second)
            terminal = min(first + second, maximum_degree)
            integral = float(_initial_product_integral(first, second))
            matrix_weight = (
                matrix[row, column]
                if row == column
                else matrix[row, column] + matrix[column, row]
            )
            common = (
                matrix_weight
                * normalizations[row]
                * normalizations[column]
            )
            while third <= terminal:
                modes[third // 2] += (
                    common
                    * normalizations[third // 2]
                    * integral
                )
                if third + 2 > terminal:
                    break
                integral *= float(
                    _next_product_integral_ratio(
                        first,
                        second,
                        third,
                    )
                )
                third += 2
    return modes


def evaluate_chapter5_wlc_axisymmetric_mass_multiplier_spectrum(
    *,
    generator: object,
    lambda_effective: float,
    molecular_density: float,
    maximum_degree: int,
    activity_prefactor: float = 1.0,
    low_mode_count: int = 4,
) -> Chapter5WLCAxisymmetricMassMultiplierSpectrum:
    """Contract every even multiplier-gradient coefficient through ``L``."""

    matrix = np.asarray(generator, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
        or np.any(~np.isfinite(matrix))
        or not np.allclose(matrix, matrix.T, rtol=0.0, atol=2e-13)
    ):
        raise ValueError("generator must be a finite symmetric square matrix")
    if isinstance(maximum_degree, bool) or not isinstance(
        maximum_degree,
        (Integral, np.integer),
    ):
        raise TypeError("maximum_degree must be an even integer")
    maximum = int(maximum_degree)
    if maximum < 2 or maximum % 2:
        raise ValueError("maximum_degree must be an even integer at least two")
    if matrix.shape[0] != maximum // 2 + 1:
        raise ValueError(
            "generator dimension must equal maximum_degree / 2 + 1"
        )
    multiplier = _finite(lambda_effective, "lambda_effective")
    density = _positive(molecular_density, "molecular_density")
    activity = _positive(activity_prefactor, "activity_prefactor")
    direction_count = maximum // 2
    low_count = _low_mode_count(low_mode_count, direction_count)

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    exponents = eigenvalues - multiplier
    if float(np.max(exponents)) >= 0.0:
        raise ValueError("the annealed spectrum must be normalizable")
    second_moments, mass_kernel = _mass_moment_kernel(exponents)
    projections = np.asarray(eigenvectors[0, :], dtype=float)
    susceptibility = float(
        activity * np.dot(projections * projections, second_moments)
    )
    if not math.isfinite(susceptibility) or susceptibility <= 0.0:
        raise ValueError("mass susceptibility must be finite and positive")
    eigenbasis_kernel = (
        activity
        * projections[:, None]
        * projections[None, :]
        * mass_kernel
    )
    physical_kernel = _orthogonal_similarity_transform(
        eigenvectors.T,
        eigenbasis_kernel,
    )
    modes = _contract_even_legendre_modes(physical_kernel, maximum)[1:]
    degrees = tuple(range(2, maximum + 1, 2))
    weights = np.asarray(
        [
            -2.0 * density * onsager_legendre_eigenvalue(degree)
            for degree in degrees
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise RuntimeError("axisymmetric interaction weights must be positive")
    gradient = -np.sqrt(weights) * modes / susceptibility
    result = Chapter5WLCAxisymmetricMassMultiplierSpectrum(
        angular_dimension=matrix.shape[0],
        maximum_degree=maximum,
        degrees=degrees,
        low_mode_count=low_count,
        lambda_effective=multiplier,
        molecular_density=density,
        mass_susceptibility=susceptibility,
        multiplier_gradient=_readonly(gradient),
        low_gradient_norm=float(np.linalg.norm(gradient[:low_count])),
        high_gradient_norm=float(np.linalg.norm(gradient[low_count:])),
        exact_legendre_contraction_closed=True,
        finite_angular_gradient_closed=True,
        continuous_angular_gradient_closed=False,
        status="chapter5_wlc_axisymmetric_mass_multiplier_spectrum_closed",
    )
    if not result.closed:
        raise RuntimeError("axisymmetric multiplier spectrum did not close")
    return result


def evaluate_chapter5_wlc_finite_mass_multiplier_gradient(
    *,
    generator: object,
    lambda_effective: float,
    gaunt_matrices: Sequence[object],
    interaction_weights: Sequence[float],
    activity_prefactor: float = 1.0,
    low_mode_count: int | None = None,
) -> Chapter5WLCFiniteMassMultiplierGradient:
    """Evaluate all fixed-mass multiplier derivatives in one eigensystem."""

    matrix = np.asarray(generator, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
        or np.any(~np.isfinite(matrix))
    ):
        raise ValueError("generator must be a finite nonempty square matrix")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=2e-13):
        raise ValueError("generator must be symmetric")
    multiplier = _finite(lambda_effective, "lambda_effective")
    activity = _positive(activity_prefactor, "activity_prefactor")
    try:
        gaunts = tuple(np.asarray(value, dtype=float) for value in gaunt_matrices)
        raw_weights = tuple(interaction_weights)
    except TypeError as error:
        raise TypeError(
            "gaunt_matrices and interaction_weights must be finite sequences"
        ) from error
    if len(gaunts) == 0 or len(gaunts) != len(raw_weights):
        raise ValueError(
            "gaunt_matrices and interaction_weights must have the same nonzero length"
        )
    dimension = matrix.shape[0]
    if any(
        gaunt.shape != matrix.shape
        or np.any(~np.isfinite(gaunt))
        or not np.allclose(gaunt, gaunt.T, rtol=0.0, atol=2e-13)
        for gaunt in gaunts
    ):
        raise ValueError(
            "every gaunt matrix must be finite, symmetric, and match the generator"
        )
    weights = np.asarray(
        [
            _positive(value, f"interaction_weights[{index}]")
            for index, value in enumerate(raw_weights)
        ],
        dtype=float,
    )
    low_count = (
        min(4, len(gaunts))
        if low_mode_count is None
        else _low_mode_count(low_mode_count, len(gaunts))
    )

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    exponents = eigenvalues - multiplier
    dominant = float(np.max(exponents))
    if dominant >= 0.0:
        raise ValueError("the annealed spectrum must be normalizable")
    second_moments, mass_kernel = _mass_moment_kernel(exponents)
    projections = np.asarray(eigenvectors[0, :], dtype=float)
    susceptibility = float(
        activity * np.dot(projections * projections, second_moments)
    )
    if not math.isfinite(susceptibility) or susceptibility <= 0.0:
        raise ValueError("mass susceptibility must be finite and positive")

    contractions = []
    for gaunt in gaunts:
        transformed = _orthogonal_similarity_transform(
            eigenvectors,
            gaunt,
        )
        contractions.append(
            float(
                activity
                * np.einsum(
                    "i,j,ij,ij->",
                    projections,
                    projections,
                    mass_kernel,
                    transformed,
                    optimize=False,
                )
            )
        )
    contracted = np.asarray(contractions, dtype=float)
    mass_field = -np.sqrt(weights) * contracted
    gradient = mass_field / susceptibility
    low_norm = float(np.linalg.norm(gradient[:low_count]))
    high_norm = float(np.linalg.norm(gradient[low_count:]))
    finite = bool(
        np.all(np.isfinite(contracted))
        and np.all(np.isfinite(mass_field))
        and np.all(np.isfinite(gradient))
    )
    result = Chapter5WLCFiniteMassMultiplierGradient(
        angular_dimension=dimension,
        direction_count=len(gaunts),
        low_mode_count=low_count,
        lambda_effective=multiplier,
        dominant_exponent=dominant,
        mass_susceptibility=susceptibility,
        mass_field_derivatives=_readonly(mass_field),
        multiplier_gradient=_readonly(gradient),
        low_gradient_norm=low_norm,
        high_gradient_norm=high_norm,
        exact_length_sum_closed=finite,
        finite_angular_gradient_closed=finite,
        continuous_angular_gradient_closed=False,
        status=(
            "chapter5_wlc_finite_mass_multiplier_gradient_closed"
            if finite
            else "chapter5_wlc_finite_mass_multiplier_gradient_open"
        ),
    )
    if not result.closed:
        raise RuntimeError("finite mass-multiplier gradient did not close")
    return result
