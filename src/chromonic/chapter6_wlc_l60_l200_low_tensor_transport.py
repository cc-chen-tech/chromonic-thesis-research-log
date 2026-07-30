"""Fail-closed angular Galerkin transport bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Chapter6WLCL60L200SourceIdentity:
    """Identity of the projected source used by the L60 and L200 generators."""

    low_maximum_degree: int
    high_maximum_degree: int
    low_molecular_density: float
    high_molecular_density: float
    low_lambda_effective: float
    high_lambda_effective: float
    low_field_coefficients: np.ndarray
    high_field_coefficients: np.ndarray
    density_absolute_difference: float
    lambda_absolute_difference: float
    low_field_max_absolute_difference: float
    high_field_tail_l2_norm: float
    same_projected_source: bool
    zero_high_field_tail: bool
    angular_galerkin_transport_only: bool
    nonzero_high_base_transport: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.low_maximum_degree == 60
            and self.high_maximum_degree == 200
            and self.density_absolute_difference == 0.0
            and self.lambda_absolute_difference == 0.0
            and self.low_field_max_absolute_difference == 0.0
            and self.high_field_tail_l2_norm == 0.0
            and self.same_projected_source
            and self.zero_high_field_tail
            and self.angular_galerkin_transport_only
            and not self.nonzero_high_base_transport
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_wlc_l60_l200_source_identity_closed"
        )


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer")
    degree = int(value)
    if degree < 2 or degree % 2:
        raise ValueError(f"{name} must be an even integer")
    return degree


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar


def _field_coefficients(
    values: object,
    *,
    maximum_degree: int,
    name: str,
) -> np.ndarray:
    coefficients = np.asarray(values, dtype=float)
    if coefficients.shape != (maximum_degree // 2,):
        raise ValueError(
            f"{name} must have shape ({maximum_degree // 2},)"
        )
    if np.any(~np.isfinite(coefficients)):
        raise ValueError(f"{name} must contain only finite values")
    result = coefficients.copy()
    result.setflags(write=False)
    return result


def evaluate_chapter6_wlc_l60_l200_source_identity(
    *,
    low_maximum_degree: int,
    high_maximum_degree: int,
    low_molecular_density: float,
    high_molecular_density: float,
    low_lambda_effective: float,
    high_lambda_effective: float,
    low_field_coefficients: object,
    high_field_coefficients: object,
) -> Chapter6WLCL60L200SourceIdentity:
    """Verify that the two Galerkin generators use exactly one P60 source."""

    low_degree = _even_degree(
        low_maximum_degree,
        "low_maximum_degree",
    )
    high_degree = _even_degree(
        high_maximum_degree,
        "high_maximum_degree",
    )
    if low_degree != 60 or high_degree != 200:
        raise ValueError(
            "the current source identity requires L60 and L200"
        )
    low_density = _finite_real(
        low_molecular_density,
        "low_molecular_density",
    )
    high_density = _finite_real(
        high_molecular_density,
        "high_molecular_density",
    )
    low_lambda = _finite_real(
        low_lambda_effective,
        "low_lambda_effective",
    )
    high_lambda = _finite_real(
        high_lambda_effective,
        "high_lambda_effective",
    )
    low_field = _field_coefficients(
        low_field_coefficients,
        maximum_degree=low_degree,
        name="low_field_coefficients",
    )
    high_field = _field_coefficients(
        high_field_coefficients,
        maximum_degree=high_degree,
        name="high_field_coefficients",
    )

    projected_high = high_field[: low_degree // 2]
    high_tail = high_field[low_degree // 2 :]
    density_difference = float(abs(high_density - low_density))
    lambda_difference = float(abs(high_lambda - low_lambda))
    low_field_difference = float(
        np.max(np.abs(projected_high - low_field), initial=0.0)
    )
    high_tail_norm = float(np.linalg.norm(high_tail))
    same_source = bool(
        density_difference == 0.0
        and lambda_difference == 0.0
        and np.array_equal(projected_high, low_field)
    )
    zero_tail = bool(np.count_nonzero(high_tail) == 0)
    transport_only = bool(same_source and zero_tail)
    return Chapter6WLCL60L200SourceIdentity(
        low_maximum_degree=low_degree,
        high_maximum_degree=high_degree,
        low_molecular_density=low_density,
        high_molecular_density=high_density,
        low_lambda_effective=low_lambda,
        high_lambda_effective=high_lambda,
        low_field_coefficients=low_field,
        high_field_coefficients=high_field,
        density_absolute_difference=density_difference,
        lambda_absolute_difference=lambda_difference,
        low_field_max_absolute_difference=low_field_difference,
        high_field_tail_l2_norm=high_tail_norm,
        same_projected_source=same_source,
        zero_high_field_tail=zero_tail,
        angular_galerkin_transport_only=transport_only,
        nonzero_high_base_transport=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_wlc_l60_l200_source_identity_closed"
            if transport_only
            else "chapter6_wlc_l60_l200_source_identity_open"
        ),
    )
