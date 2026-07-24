"""Correlated all-length one-high response identities for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Chapter6WLCOneHighAllLengthResponse:
    """Exact derivative of the all-length aggregate resolvent."""

    dimension: int
    activity_prefactor: float
    molecular_density: float
    transfer_spectral_radius_upper: float
    aggregate_resolvent_norm: float
    normalized_one_high_response: float
    all_length_resolvent_identity_closed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.all_length_resolvent_identity_closed
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_one_high_all_length_response_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCOneHighEnvelopeThirdResponse:
    """Third common derivative after one envelope-theorem derivative."""

    multiplier_derivatives: tuple[float, float, float]
    signed_contributions: tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    ]
    response: float
    high_multiplier_derivatives_required: int
    one_high_envelope_identity_closed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.high_multiplier_derivatives_required == 0
            and self.one_high_envelope_identity_closed
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_one_high_envelope_third_response_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _symmetric_matrix(value: object, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
        or np.any(~np.isfinite(matrix))
    ):
        raise ValueError(f"{name} must be a finite nonempty square matrix")
    scale = max(1.0, float(np.linalg.norm(matrix, ord=2)))
    defect = float(np.linalg.norm(matrix - matrix.T, ord=2))
    if defect > 64.0 * np.finfo(float).eps * scale:
        raise ValueError(f"{name} must be symmetric")
    return np.asarray(0.5 * (matrix + matrix.T), dtype=float)


def evaluate_chapter6_one_high_all_length_response(
    *,
    one_step_transfer: object,
    one_step_high_derivative: object,
    activity_prefactor: float,
    molecular_density: float,
) -> Chapter6WLCOneHighAllLengthResponse:
    """Evaluate the exact all-length one-high aggregate derivative.

    If ``B=exp(G-lambda I)`` and ``R=(I-B)^(-1)``, then

    ``sum_(n>=1) B^n = B R = R-I``.

    Differentiating the latter identity gives

    ``D_h sum_(n>=1) B^n = R (D_h B) R``.

    This sums every annealed chain length before taking absolute values.
    """

    transfer = _symmetric_matrix(one_step_transfer, "one_step_transfer")
    high = _symmetric_matrix(
        one_step_high_derivative,
        "one_step_high_derivative",
    )
    if high.shape != transfer.shape:
        raise ValueError(
            "one_step_high_derivative must match one_step_transfer"
        )
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    spectral_radius = float(
        np.max(np.abs(np.linalg.eigvalsh(transfer)))
    )
    if spectral_radius >= 1.0:
        raise ValueError(
            "one_step_transfer spectral radius must be below one"
        )
    identity = np.eye(len(transfer))
    resolvent = np.linalg.inv(identity - transfer)
    axis = np.zeros(len(transfer))
    axis[0] = 1.0
    response = float(
        activity * axis @ resolvent @ high @ resolvent @ axis / density
    )
    resolvent_norm = float(np.linalg.norm(resolvent, ord=2))
    finite = bool(
        math.isfinite(spectral_radius)
        and 0.0 <= spectral_radius < 1.0
        and math.isfinite(resolvent_norm)
        and resolvent_norm > 0.0
        and math.isfinite(response)
    )
    return Chapter6WLCOneHighAllLengthResponse(
        dimension=len(transfer),
        activity_prefactor=activity,
        molecular_density=density,
        transfer_spectral_radius_upper=spectral_radius,
        aggregate_resolvent_norm=resolvent_norm,
        normalized_one_high_response=response,
        all_length_resolvent_identity_closed=finite,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_one_high_all_length_response_closed"
            if finite
            else "chapter6_wlc_one_high_all_length_response_not_closed"
        ),
    )


def chapter6_one_high_envelope_third_response(
    *,
    h_fff: float,
    h_ff_lambda: float,
    h_f_lambda2: float,
    h_lambda3: float,
    h_f_lambda: float,
    h_lambda2: float,
    h_lambda: float,
    multiplier_f: float,
    multiplier_ff: float,
    multiplier_fff: float,
) -> Chapter6WLCOneHighEnvelopeThirdResponse:
    """Apply the exact fixed-mass envelope identity.

    For ``F(f)=A(f,lambda(f))+rho lambda(f)`` with
    ``A_lambda=-rho``, the first high derivative is simply ``A_h``.
    Three subsequent common derivatives therefore use only the pure-common
    multiplier derivatives.  No derivative of ``lambda`` containing the high
    direction occurs.
    """

    partials = tuple(
        _finite_real(value, name)
        for value, name in (
            (h_fff, "h_fff"),
            (h_ff_lambda, "h_ff_lambda"),
            (h_f_lambda2, "h_f_lambda2"),
            (h_lambda3, "h_lambda3"),
            (h_f_lambda, "h_f_lambda"),
            (h_lambda2, "h_lambda2"),
            (h_lambda, "h_lambda"),
        )
    )
    multiplier = tuple(
        _finite_real(value, name)
        for value, name in (
            (multiplier_f, "multiplier_f"),
            (multiplier_ff, "multiplier_ff"),
            (multiplier_fff, "multiplier_fff"),
        )
    )
    (
        value_h_fff,
        value_h_ff_lambda,
        value_h_f_lambda2,
        value_h_lambda3,
        value_h_f_lambda,
        value_h_lambda2,
        value_h_lambda,
    ) = partials
    lambda_f, lambda_ff, lambda_fff = multiplier
    contributions = (
        value_h_fff,
        3.0 * value_h_ff_lambda * lambda_f,
        3.0 * value_h_f_lambda2 * lambda_f**2,
        value_h_lambda3 * lambda_f**3,
        3.0 * value_h_f_lambda * lambda_ff,
        3.0 * value_h_lambda2 * lambda_f * lambda_ff,
        value_h_lambda * lambda_fff,
    )
    response = float(math.fsum(contributions))
    closed = bool(
        math.isfinite(response)
        and all(math.isfinite(value) for value in contributions)
    )
    return Chapter6WLCOneHighEnvelopeThirdResponse(
        multiplier_derivatives=multiplier,  # type: ignore[arg-type]
        signed_contributions=contributions,
        response=response,
        high_multiplier_derivatives_required=0,
        one_high_envelope_identity_closed=closed,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_one_high_envelope_third_response_closed"
            if closed
            else "chapter6_wlc_one_high_envelope_third_response_not_closed"
        ),
    )
