"""Fail-closed bridge from the P20 binodal to a continuum nematic source.

This module deliberately certifies interface compatibility before it certifies
a continuous-angle coexistence root.  A stationary source at one density is
not a density-parameterized source tube, and neither center agreement nor
finite-modal uniqueness supplies the missing thermodynamic tail transfer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_arb_coexistence import (
    Chapter5WLCArbLocalRootCertificate,
)
from chromonic.chapter5_wlc_source_density_tube import (
    Chapter5WLCSourceDensityTubeCertificate,
)


_BASELINE_BETA = 1.0
_BASELINE_STACKING_ENERGY = 0.0
_BASELINE_ANGULAR_EXCLUDED_SCALE = 1.0
_BASELINE_MAIER_SAUPE_STRENGTH = 0.0
_BASELINE_PERSISTENCE_LENGTH = 10.0
_BASELINE_MAXIMUM_DEGREE = 20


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


def _positive_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _looks_like_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True)
class Chapter5WLCContinuumSourcePointEvidence:
    """One fixed-density continuous angular stationary-source enclosure."""

    beta: float
    stacking_energy: float
    angular_excluded_scale: float
    maier_saupe_strength: float
    persistence_length: float
    molecular_density: float
    lambda_effective: float
    low_energy_radius: float
    high_energy_radius: float
    source_signature: str
    source_radii_closed: bool
    continuum_source_enclosed: bool
    status: str
    density_parameterized_source_tube: bool = False

    @property
    def closed(self) -> bool:
        scalars = (
            self.beta,
            self.stacking_energy,
            self.angular_excluded_scale,
            self.maier_saupe_strength,
            self.persistence_length,
            self.molecular_density,
            self.lambda_effective,
            self.low_energy_radius,
            self.high_energy_radius,
        )
        return bool(
            all(math.isfinite(float(value)) for value in scalars)
            and self.beta > 0.0
            and self.angular_excluded_scale > 0.0
            and self.persistence_length > 0.0
            and self.molecular_density > 0.0
            and self.low_energy_radius > 0.0
            and self.high_energy_radius > 0.0
            and _looks_like_sha256(self.source_signature)
            and self.source_radii_closed
            and self.continuum_source_enclosed
            and not self.density_parameterized_source_tube
            and self.status
            == "chapter5_wlc_continuum_source_point_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCContinuumCoexistenceBridge:
    """Audited P20--S24 interface with every continuum-root gap exposed."""

    finite_root: Chapter5WLCArbLocalRootCertificate
    source_point: Chapter5WLCContinuumSourcePointEvidence
    finite_root_maximum_degree: int
    persistence_length: float
    isotropic_density_interval: tuple[float, float]
    nematic_density_interval: tuple[float, float]
    nematic_multiplier_interval: tuple[float, float]
    source_density_offset_from_root_center: float
    source_lambda_offset_from_root_center: float
    endpoint_density_gap_lower: float
    parent_position: float
    parent_density_center: float
    phase_fraction_jacobian_lower: float
    finite_modal_unique_root: bool
    finite_length_tails_normalizable: bool
    continuum_source_point_enclosed: bool
    source_density_strictly_inside_root_box: bool
    source_lambda_strictly_inside_root_box: bool
    exact_parent_lever_reduction: bool
    interface_compatible: bool
    density_parameterized_source_tube: bool
    thermodynamic_tail_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    continuum_goldstone_quotient: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        """Return whether the compatibility ledger, not the final root, closes."""

        return bool(
            self.finite_root_maximum_degree == _BASELINE_MAXIMUM_DEGREE
            and self.persistence_length == _BASELINE_PERSISTENCE_LENGTH
            and self.endpoint_density_gap_lower > 0.0
            and self.phase_fraction_jacobian_lower
            == self.endpoint_density_gap_lower
            and self.finite_modal_unique_root
            and self.finite_length_tails_normalizable
            and self.continuum_source_point_enclosed
            and self.source_density_strictly_inside_root_box
            and self.source_lambda_strictly_inside_root_box
            and self.exact_parent_lever_reduction
            and self.interface_compatible
            and not self.thermodynamic_tail_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and not self.continuum_goldstone_quotient
            and not self.continuum_coercivity
            and (
                (
                    not self.density_parameterized_source_tube
                    and self.status
                    == "chapter5_wlc_continuum_coexistence_bridge_ready"
                )
                or (
                    self.density_parameterized_source_tube
                    and self.status
                    == (
                        "chapter5_wlc_continuum_coexistence_"
                        "density_tube_ready"
                    )
                )
            )
        )


def _strictly_inside(value: float, interval: tuple[float, float]) -> bool:
    return bool(interval[0] < value < interval[1])


def evaluate_chapter5_wlc_continuum_coexistence_bridge(
    *,
    finite_root: Chapter5WLCArbLocalRootCertificate,
    source_point: Chapter5WLCContinuumSourcePointEvidence,
    parent_position: float,
) -> Chapter5WLCContinuumCoexistenceBridge:
    """Check that the P20 root and S24 point can seed one joint theorem.

    The return value intentionally leaves the density tube, thermodynamic
    transfer, and joint interval Newton gates false.  Those gates require new
    typed interval evidence and cannot be enabled by caller-supplied booleans.
    """

    if not isinstance(finite_root, Chapter5WLCArbLocalRootCertificate):
        raise TypeError("finite_root must be a P20 Arb local-root certificate")
    if not finite_root.certified_unique:
        raise ValueError("finite-modal root must be certified unique")
    root_box = finite_root.root_box_enclosure
    if (
        root_box.maximum_degree != _BASELINE_MAXIMUM_DEGREE
        or root_box.persistence_length != _BASELINE_PERSISTENCE_LENGTH
        or root_box.center.shape != (13,)
        or root_box.radii.shape != (13,)
    ):
        raise ValueError("finite_root must be the baseline P20 root box")
    if not root_box.tails_normalizable:
        raise ValueError("finite-modal aggregate-length tails must normalize")
    if not isinstance(source_point, Chapter5WLCContinuumSourcePointEvidence):
        raise TypeError(
            "source_point must be fixed-density continuum source evidence"
        )
    if source_point.density_parameterized_source_tube:
        raise ValueError(
            "point evidence cannot claim a density-parameterized source tube"
        )
    if not source_point.closed:
        raise ValueError("continuum source point must be enclosed")
    model = (
        source_point.beta,
        source_point.stacking_energy,
        source_point.angular_excluded_scale,
        source_point.maier_saupe_strength,
        source_point.persistence_length,
    )
    expected_model = (
        _BASELINE_BETA,
        _BASELINE_STACKING_ENERGY,
        _BASELINE_ANGULAR_EXCLUDED_SCALE,
        _BASELINE_MAIER_SAUPE_STRENGTH,
        _BASELINE_PERSISTENCE_LENGTH,
    )
    if model != expected_model:
        raise ValueError("source point does not use the baseline model")
    position = _finite_real(parent_position, "parent_position")
    if not 0.0 <= position <= 1.0:
        raise ValueError("parent_position must lie in the closed unit interval")

    center = np.asarray(root_box.center, dtype=float)
    radii = np.asarray(root_box.radii, dtype=float)
    if (
        np.any(~np.isfinite(center))
        or np.any(~np.isfinite(radii))
        or np.any(radii <= 0.0)
    ):
        raise ValueError("finite root box must have finite positive radii")
    rho_i_interval = (
        math.nextafter(float(center[0] - radii[0]), -math.inf),
        math.nextafter(float(center[0] + radii[0]), math.inf),
    )
    rho_n_interval = (
        math.nextafter(float(center[1] - radii[1]), -math.inf),
        math.nextafter(float(center[1] + radii[1]), math.inf),
    )
    lambda_interval = (
        math.nextafter(float(center[-1] - radii[-1]), -math.inf),
        math.nextafter(float(center[-1] + radii[-1]), math.inf),
    )
    density_inside = _strictly_inside(
        source_point.molecular_density,
        rho_n_interval,
    )
    if not density_inside:
        raise ValueError("continuum source density lies outside the P20 root box")
    lambda_inside = _strictly_inside(
        source_point.lambda_effective,
        lambda_interval,
    )
    if not lambda_inside:
        raise ValueError(
            "continuum source multiplier lies outside the P20 root box"
        )

    density_gap_lower = math.nextafter(
        rho_n_interval[0] - rho_i_interval[1],
        -math.inf,
    )
    if not math.isfinite(density_gap_lower) or density_gap_lower <= 0.0:
        raise ValueError("endpoint density intervals are not strictly ordered")
    parent_center = float(
        (1.0 - position) * center[0] + position * center[1]
    )
    exact_lever = bool(
        0.0 <= position <= 1.0
        and density_gap_lower > 0.0
        and math.isfinite(parent_center)
    )
    compatible = bool(
        finite_root.certified_unique
        and root_box.tails_normalizable
        and source_point.closed
        and density_inside
        and lambda_inside
        and exact_lever
    )
    return Chapter5WLCContinuumCoexistenceBridge(
        finite_root=finite_root,
        source_point=source_point,
        finite_root_maximum_degree=root_box.maximum_degree,
        persistence_length=root_box.persistence_length,
        isotropic_density_interval=rho_i_interval,
        nematic_density_interval=rho_n_interval,
        nematic_multiplier_interval=lambda_interval,
        source_density_offset_from_root_center=float(
            source_point.molecular_density - center[1]
        ),
        source_lambda_offset_from_root_center=float(
            source_point.lambda_effective - center[-1]
        ),
        endpoint_density_gap_lower=density_gap_lower,
        parent_position=position,
        parent_density_center=parent_center,
        phase_fraction_jacobian_lower=density_gap_lower,
        finite_modal_unique_root=finite_root.certified_unique,
        finite_length_tails_normalizable=root_box.tails_normalizable,
        continuum_source_point_enclosed=source_point.closed,
        source_density_strictly_inside_root_box=density_inside,
        source_lambda_strictly_inside_root_box=lambda_inside,
        exact_parent_lever_reduction=exact_lever,
        interface_compatible=compatible,
        density_parameterized_source_tube=False,
        thermodynamic_tail_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        continuum_goldstone_quotient=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_continuum_coexistence_bridge_ready"
            if compatible
            else "chapter5_wlc_continuum_coexistence_bridge_open"
        ),
    )


def attach_chapter5_wlc_source_density_tube(
    bridge: Chapter5WLCContinuumCoexistenceBridge,
    source_density_tube: Chapter5WLCSourceDensityTubeCertificate,
) -> Chapter5WLCContinuumCoexistenceBridge:
    """Promote the interface ledger with one typed density-source tube."""

    if not isinstance(bridge, Chapter5WLCContinuumCoexistenceBridge):
        raise TypeError("bridge must be a continuum coexistence bridge")
    if not bridge.closed or bridge.density_parameterized_source_tube:
        raise ValueError("bridge must be the open-density compatible ledger")
    if not isinstance(
        source_density_tube,
        Chapter5WLCSourceDensityTubeCertificate,
    ):
        raise TypeError(
            "source_density_tube must be a typed source-density certificate"
        )
    if not source_density_tube.closed:
        raise ValueError("source_density_tube must be certified")
    if (
        source_density_tube.center_molecular_density
        != bridge.source_point.molecular_density
        or source_density_tube.density_interval[0]
        <= bridge.nematic_density_interval[0]
        or source_density_tube.density_interval[1]
        >= bridge.nematic_density_interval[1]
    ):
        raise ValueError(
            "source density tube must lie strictly inside the P20 density box"
        )
    if (
        source_density_tube.source_completion.low_radius
        != bridge.source_point.low_energy_radius
        or source_density_tube.source_completion.high_radius
        != bridge.source_point.high_energy_radius
    ):
        raise ValueError("source density tube radii do not match S24 evidence")
    return replace(
        bridge,
        density_parameterized_source_tube=True,
        status="chapter5_wlc_continuum_coexistence_density_tube_ready",
    )
