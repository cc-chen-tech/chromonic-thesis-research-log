"""Conditional source-to-ball transport for the Chapter 6 two-high C2 block."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class Chapter6NeumannJetIncrementBound:
    """One marked-jet resolvent increment from a geometric Neumann tail."""

    source_resolvent_jet_norm: float
    lifted_transfer_increment_jet_norm: float
    activity_density_ratio: float
    neumann_ratio: float
    geometric_tail_factor: float
    increment_upper_bound: float
    marked_jet_neumann_transport_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            0.0 <= self.neumann_ratio < 1.0
            and self.geometric_tail_factor >= 1.0
            and self.increment_upper_bound >= 0.0
            and self.marked_jet_neumann_transport_enclosed
            and self.status == "chapter6_neumann_jet_increment_closed"
        )


@dataclass(frozen=True)
class Chapter6C2SchurTransport:
    """Conditional P16/P18 C2 transport retaining the full Schur quartet."""

    jet_radius: float
    source_fixed_slot_frobenius_upper: float
    high_generator_product_lower: float
    normalized_c2_target: float
    source_first_high_mass_jet_norm: float
    source_second_high_mass_jet_norm: float
    source_mass_susceptibility_inverse_jet_norm: float
    direct_two_high_increment_upper: float
    first_high_mass_increment_upper: float
    second_high_mass_increment_upper: float
    mass_susceptibility_increment_upper: float
    schur_inverse_ratio: float
    transported_susceptibility_inverse_jet_norm: float
    schur_increment_jet_norm_upper: float
    transported_fixed_slot_frobenius_upper: float
    transported_normalized_c2_upper: float
    schur_quartet_transport_enclosed: bool
    uniform_p16_p18_c2_enclosed: bool
    uniform_all_degree_c2_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            0.0 <= self.schur_inverse_ratio < 1.0
            and self.schur_quartet_transport_enclosed
            and self.uniform_p16_p18_c2_enclosed
            and self.transported_normalized_c2_upper
            < self.normalized_c2_target
            and not self.uniform_all_degree_c2_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_p16_p18_c2_schur_transport_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def chapter6_neumann_jet_increment_bound(
    *,
    source_resolvent_jet_norm: float,
    lifted_transfer_increment_jet_norm: float,
    activity_density_ratio: float,
) -> Chapter6NeumannJetIncrementBound:
    """Bound ``s R0 DeltaB Rx`` in a submultiplicative marked-jet norm."""

    resolvent = _positive_real(
        source_resolvent_jet_norm,
        "source_resolvent_jet_norm",
    )
    increment = _nonnegative_real(
        lifted_transfer_increment_jet_norm,
        "lifted_transfer_increment_jet_norm",
    )
    scale = _positive_real(
        activity_density_ratio,
        "activity_density_ratio",
    )
    ratio = math.nextafter(resolvent * increment, math.inf)
    if ratio >= 1.0:
        raise ValueError("the marked-jet Neumann ratio must be below one")
    tail = math.nextafter(1.0 / (1.0 - ratio), math.inf)
    upper = math.nextafter(
        scale * resolvent * resolvent * increment * tail,
        math.inf,
    )
    return Chapter6NeumannJetIncrementBound(
        source_resolvent_jet_norm=resolvent,
        lifted_transfer_increment_jet_norm=increment,
        activity_density_ratio=scale,
        neumann_ratio=ratio,
        geometric_tail_factor=tail,
        increment_upper_bound=upper,
        marked_jet_neumann_transport_enclosed=True,
        status="chapter6_neumann_jet_increment_closed",
    )


def evaluate_chapter6_c2_schur_transport(
    *,
    jet_radius: float,
    source_fixed_slot_frobenius_upper: float,
    high_generator_product_lower: float,
    normalized_c2_target: float,
    source_first_high_mass_jet_norm: float,
    source_second_high_mass_jet_norm: float,
    source_mass_susceptibility_inverse_jet_norm: float,
    direct_two_high_increment_upper: float,
    first_high_mass_increment_upper: float,
    second_high_mass_increment_upper: float,
    mass_susceptibility_increment_upper: float,
) -> Chapter6C2SchurTransport:
    """Transport ``X-Y S^-1 Z`` in the symmetric second-jet norm."""

    tau = _positive_real(jet_radius, "jet_radius")
    source_tensor = _nonnegative_real(
        source_fixed_slot_frobenius_upper,
        "source_fixed_slot_frobenius_upper",
    )
    high_product = _positive_real(
        high_generator_product_lower,
        "high_generator_product_lower",
    )
    target = _positive_real(normalized_c2_target, "normalized_c2_target")
    y0 = _nonnegative_real(
        source_first_high_mass_jet_norm,
        "source_first_high_mass_jet_norm",
    )
    z0 = _nonnegative_real(
        source_second_high_mass_jet_norm,
        "source_second_high_mass_jet_norm",
    )
    inverse0 = _positive_real(
        source_mass_susceptibility_inverse_jet_norm,
        "source_mass_susceptibility_inverse_jet_norm",
    )
    dx = _nonnegative_real(
        direct_two_high_increment_upper,
        "direct_two_high_increment_upper",
    )
    dy = _nonnegative_real(
        first_high_mass_increment_upper,
        "first_high_mass_increment_upper",
    )
    dz = _nonnegative_real(
        second_high_mass_increment_upper,
        "second_high_mass_increment_upper",
    )
    ds = _nonnegative_real(
        mass_susceptibility_increment_upper,
        "mass_susceptibility_increment_upper",
    )

    inverse_ratio = math.nextafter(inverse0 * ds, math.inf)
    if inverse_ratio >= 1.0:
        raise ValueError(
            "the mass susceptibility inverse perturbation must be below one"
        )
    transported_inverse = math.nextafter(
        inverse0 / (1.0 - inverse_ratio),
        math.inf,
    )
    schur_error = math.nextafter(
        dx
        + dy * (z0 + dz) * transported_inverse
        + y0 * dz * transported_inverse
        + y0 * z0 * inverse0 * ds * transported_inverse,
        math.inf,
    )
    transported_tensor = math.nextafter(
        source_tensor + 8.0 * schur_error / (tau * tau),
        math.inf,
    )
    normalized = math.nextafter(
        transported_tensor / high_product,
        math.inf,
    )
    enclosed = bool(normalized < target)
    return Chapter6C2SchurTransport(
        jet_radius=tau,
        source_fixed_slot_frobenius_upper=source_tensor,
        high_generator_product_lower=high_product,
        normalized_c2_target=target,
        source_first_high_mass_jet_norm=y0,
        source_second_high_mass_jet_norm=z0,
        source_mass_susceptibility_inverse_jet_norm=inverse0,
        direct_two_high_increment_upper=dx,
        first_high_mass_increment_upper=dy,
        second_high_mass_increment_upper=dz,
        mass_susceptibility_increment_upper=ds,
        schur_inverse_ratio=inverse_ratio,
        transported_susceptibility_inverse_jet_norm=transported_inverse,
        schur_increment_jet_norm_upper=schur_error,
        transported_fixed_slot_frobenius_upper=transported_tensor,
        transported_normalized_c2_upper=normalized,
        schur_quartet_transport_enclosed=enclosed,
        uniform_p16_p18_c2_enclosed=enclosed,
        uniform_all_degree_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_p16_p18_c2_schur_transport_closed"
            if enclosed
            else "chapter6_p16_p18_c2_schur_transport_open"
        ),
    )
