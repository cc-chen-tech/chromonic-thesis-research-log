"""Finite-wavevector diagnostics and spatial-kernel identifiability for Chapter 5.

The homogeneous WLC--Onsager closure contains only the spatially integrated
excluded-volume kernel.  It therefore fixes the zero-wavevector interaction
but not its Fourier transform at nonzero wavevector.  This module makes an
additional spatial extension explicit and refuses an all-q verdict when none
is supplied.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


FourierFactor = Callable[[float, float], float]
LargeWavevectorBound = Callable[[float], float]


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


def _sinc(value: float) -> float:
    return 1.0 if value == 0.0 else float(math.sin(value) / value)


@dataclass(frozen=True)
class Chapter5WLCSpatialKernelExtension:
    """Explicit normalized spatial extension absent from the homogeneous model."""

    name: str
    fourier_factor: FourierFactor
    large_wavevector_bound: LargeWavevectorBound
    fourier_factor_lower_bound: float = -1.0
    fourier_factor_upper_bound: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("spatial kernel extension must have a name")
        if not callable(self.fourier_factor) or not callable(
            self.large_wavevector_bound
        ):
            raise TypeError("spatial kernel extension functions must be callable")
        factors = tuple(
            _finite_real(self.fourier_factor(0.0, angle), "zero-wavevector factor")
            for angle in (0.0, math.pi / 4.0, math.pi / 2.0)
        )
        if any(abs(value - 1.0) > 1e-12 for value in factors):
            raise ValueError("spatial kernel lacks zero-wavevector normalization")
        bound = _finite_real(
            self.large_wavevector_bound(1.0),
            "large-wavevector bound",
        )
        if bound < 0.0:
            raise ValueError("large-wavevector bound must be nonnegative")
        lower = _finite_real(
            self.fourier_factor_lower_bound,
            "Fourier factor lower bound",
        )
        upper = _finite_real(
            self.fourier_factor_upper_bound,
            "Fourier factor upper bound",
        )
        if not (-1.0 <= lower <= upper <= 1.0) or not (
            lower <= 1.0 <= upper
        ):
            raise ValueError("Fourier factor bounds must enclose one inside [-1,1]")

    @classmethod
    def gaussian(
        cls,
        *,
        width_parallel: float,
        width_perpendicular: float | None = None,
    ) -> "Chapter5WLCSpatialKernelExtension":
        """Positive anisotropic Gaussian real-space kernel of unit integral."""

        parallel = _positive_real(width_parallel, "width_parallel")
        perpendicular = _positive_real(
            parallel if width_perpendicular is None else width_perpendicular,
            "width_perpendicular",
        )
        minimum_width = min(parallel, perpendicular)

        def factor(wavevector: float, polar_angle: float) -> float:
            q = _finite_real(wavevector, "wavevector")
            angle = _finite_real(polar_angle, "polar_angle")
            exponent = -0.5 * q * q * (
                parallel**2 * math.cos(angle) ** 2
                + perpendicular**2 * math.sin(angle) ** 2
            )
            return float(math.exp(exponent))

        def bound(wavevector: float) -> float:
            q = abs(_finite_real(wavevector, "wavevector"))
            return float(math.exp(-0.5 * minimum_width**2 * q**2))

        return cls(
            "normalized_anisotropic_gaussian",
            factor,
            bound,
            fourier_factor_lower_bound=0.0,
            fourier_factor_upper_bound=1.0,
        )

    @classmethod
    def slab(
        cls,
        *,
        width_parallel: float,
        width_perpendicular: float | None = None,
    ) -> "Chapter5WLCSpatialKernelExtension":
        """Positive anisotropic box kernel whose Fourier transform oscillates."""

        parallel = _positive_real(width_parallel, "width_parallel")
        perpendicular = _positive_real(
            parallel if width_perpendicular is None else width_perpendicular,
            "width_perpendicular",
        )
        minimum_width = min(parallel, perpendicular)

        def factor(wavevector: float, polar_angle: float) -> float:
            q = _finite_real(wavevector, "wavevector")
            angle = _finite_real(polar_angle, "polar_angle")
            return float(
                _sinc(parallel * q * math.cos(angle))
                * _sinc(perpendicular * q * math.sin(angle))
            )

        def bound(wavevector: float) -> float:
            q = abs(_finite_real(wavevector, "wavevector"))
            if q == 0.0:
                return 1.0
            # At least one of |q cos(theta)| and |q sin(theta)| is q/sqrt(2).
            # Bound that sinc factor and leave the other one below unity.
            return float(min(1.0, math.sqrt(2.0) / (minimum_width * q)))

        return cls(
            "normalized_anisotropic_slab",
            factor,
            bound,
            fourier_factor_lower_bound=-1.0,
            fourier_factor_upper_bound=1.0,
        )


@dataclass(frozen=True)
class Chapter5WLCWavevectorHessian:
    """One scalar Hessian sector for a declared spatial kernel extension."""

    ideal_curvature: float
    interaction_curvature: float
    wavevector: float
    polar_angle: float
    direction: str
    kernel_name: str
    kernel_fourier_factor: float
    curvature: float
    locally_stable: bool


@dataclass(frozen=True)
class Chapter5WLCAllQStability:
    """Grid counterexample search plus analytic declared-kernel bounds."""

    samples: tuple[Chapter5WLCWavevectorHessian, ...]
    model_identified: bool
    minimum_curvature: float
    minimum_wavevector: float
    minimum_polar_angle: float
    first_unstable_wavevector: float
    negative_mode_found: bool
    large_wavevector_lower_bound: float
    large_wavevector_certified: bool
    global_curvature_lower_bound: float
    global_curvature_certified: bool
    locally_stable_all_q: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCSpatialIdentifiabilityCertificate:
    """Two positive normalized kernels witnessing finite-q underdetermination."""

    homogeneous_curvature: float
    gaussian_minimum_curvature: float
    slab_minimum_curvature: float
    slab_first_unstable_wavevector: float
    same_q_zero_hessian: bool
    finite_q_stability_identified: bool
    status: str


def _direction(polar_angle: float) -> str:
    reduced = abs(float(polar_angle)) % math.pi
    reduced = min(reduced, math.pi - reduced)
    if abs(reduced) <= 1e-10:
        return "parallel"
    if abs(reduced - math.pi / 2.0) <= 1e-10:
        return "perpendicular"
    return "oblique"


def evaluate_chapter5_wlc_wavevector_stability(
    *,
    ideal_curvature: float,
    interaction_curvature: float,
    wavevector: float,
    polar_angle: float,
    kernel_extension: Chapter5WLCSpatialKernelExtension,
) -> Chapter5WLCWavevectorHessian:
    """Evaluate ``H(q)=H_ideal+Bhat(q) H_interaction`` for one extension."""

    ideal = _positive_real(ideal_curvature, "ideal_curvature")
    interaction = _finite_real(interaction_curvature, "interaction_curvature")
    q = _finite_real(wavevector, "wavevector")
    if q < 0.0:
        raise ValueError("wavevector must be nonnegative")
    angle = _finite_real(polar_angle, "polar_angle")
    if not isinstance(kernel_extension, Chapter5WLCSpatialKernelExtension):
        raise TypeError("kernel_extension must be explicitly supplied")
    factor = _finite_real(
        kernel_extension.fourier_factor(q, angle),
        "kernel Fourier factor",
    )
    curvature = float(ideal + interaction * factor)
    return Chapter5WLCWavevectorHessian(
        ideal_curvature=ideal,
        interaction_curvature=interaction,
        wavevector=q,
        polar_angle=angle,
        direction=_direction(angle),
        kernel_name=kernel_extension.name,
        kernel_fourier_factor=factor,
        curvature=curvature,
        locally_stable=bool(curvature > 0.0),
    )


def scan_chapter5_wlc_all_q_stability(
    *,
    ideal_curvature: float,
    interaction_curvature: float,
    polar_angles: Sequence[float],
    maximum_wavevector: float,
    kernel_extension: Chapter5WLCSpatialKernelExtension | None,
    wavevector_points: int = 2401,
) -> Chapter5WLCAllQStability:
    """Scan a supplied extension and fail closed when the spatial kernel is absent."""

    ideal = _positive_real(ideal_curvature, "ideal_curvature")
    interaction = _finite_real(interaction_curvature, "interaction_curvature")
    maximum = _positive_real(maximum_wavevector, "maximum_wavevector")
    if isinstance(wavevector_points, (bool, np.bool_)) or not isinstance(
        wavevector_points,
        (Integral, np.integer),
    ):
        raise TypeError("wavevector_points must be an integer at least three")
    if int(wavevector_points) < 3:
        raise ValueError("wavevector_points must be an integer at least three")
    angles = tuple(_finite_real(value, "polar_angle") for value in polar_angles)
    if not angles:
        raise ValueError("at least one polar angle is required")
    if kernel_extension is None:
        return Chapter5WLCAllQStability(
            samples=(),
            model_identified=False,
            minimum_curvature=math.nan,
            minimum_wavevector=math.nan,
            minimum_polar_angle=math.nan,
            first_unstable_wavevector=math.nan,
            negative_mode_found=False,
            large_wavevector_lower_bound=math.nan,
            large_wavevector_certified=False,
            global_curvature_lower_bound=math.nan,
            global_curvature_certified=False,
            locally_stable_all_q=False,
            status="wavevector_kernel_extension_required",
        )
    wavevectors = np.linspace(0.0, maximum, int(wavevector_points))
    samples = tuple(
        evaluate_chapter5_wlc_wavevector_stability(
            ideal_curvature=ideal,
            interaction_curvature=interaction,
            wavevector=float(q),
            polar_angle=angle,
            kernel_extension=kernel_extension,
        )
        for angle in angles
        for q in wavevectors
    )
    curvatures = np.asarray([sample.curvature for sample in samples])
    minimum_index = int(np.argmin(curvatures))
    minimum = samples[minimum_index]
    negative = tuple(sample for sample in samples if sample.curvature < 0.0)
    first_unstable = (
        min(sample.wavevector for sample in negative) if negative else math.nan
    )
    tail_bound = _finite_real(
        kernel_extension.large_wavevector_bound(maximum),
        "large-wavevector bound",
    )
    lower_bound = float(ideal - abs(interaction) * tail_bound)
    tail_certified = bool(lower_bound > 0.0)
    factor_extreme = (
        kernel_extension.fourier_factor_lower_bound
        if interaction >= 0.0
        else kernel_extension.fourier_factor_upper_bound
    )
    global_lower = float(ideal + interaction * factor_extreme)
    global_certified = bool(global_lower > 0.0)
    stable = bool(not negative and global_certified)
    if negative:
        status = "negative_discrete_wavevector_mode_found"
    elif stable:
        status = "declared_spatial_extension_locally_stable_all_q"
    else:
        status = "finite_wavevector_intervals_not_enclosed"
    return Chapter5WLCAllQStability(
        samples=samples,
        model_identified=True,
        minimum_curvature=float(minimum.curvature),
        minimum_wavevector=float(minimum.wavevector),
        minimum_polar_angle=float(minimum.polar_angle),
        first_unstable_wavevector=float(first_unstable),
        negative_mode_found=bool(negative),
        large_wavevector_lower_bound=lower_bound,
        large_wavevector_certified=tail_certified,
        global_curvature_lower_bound=global_lower,
        global_curvature_certified=global_certified,
        locally_stable_all_q=stable,
        status=status,
    )


def evaluate_chapter5_wlc_spatial_identifiability(
    *,
    ideal_curvature: float,
    interaction_curvature: float,
) -> Chapter5WLCSpatialIdentifiabilityCertificate:
    """Prove that the homogeneous q=0 data do not identify finite-q stability."""

    ideal = _positive_real(ideal_curvature, "ideal_curvature")
    interaction = _positive_real(
        interaction_curvature,
        "interaction_curvature",
    )
    gaussian = Chapter5WLCSpatialKernelExtension.gaussian(width_parallel=1.0)
    slab = Chapter5WLCSpatialKernelExtension.slab(width_parallel=1.0)
    angles = (0.0,)
    gaussian_scan = scan_chapter5_wlc_all_q_stability(
        ideal_curvature=ideal,
        interaction_curvature=interaction,
        polar_angles=angles,
        maximum_wavevector=12.0,
        kernel_extension=gaussian,
    )
    slab_scan = scan_chapter5_wlc_all_q_stability(
        ideal_curvature=ideal,
        interaction_curvature=interaction,
        polar_angles=angles,
        maximum_wavevector=12.0,
        kernel_extension=slab,
    )
    slab_witness = evaluate_chapter5_wlc_wavevector_stability(
        ideal_curvature=ideal,
        interaction_curvature=interaction,
        wavevector=1.5 * math.pi,
        polar_angle=0.0,
        kernel_extension=slab,
    )
    homogeneous = float(ideal + interaction)
    same = bool(
        abs(
            gaussian_scan.samples[0].curvature
            - slab_scan.samples[0].curvature
        )
        <= 1e-12
        and abs(gaussian_scan.samples[0].curvature - homogeneous) <= 1e-12
    )
    witness = bool(
        same
        and gaussian_scan.locally_stable_all_q
        and slab_witness.curvature < 0.0
    )
    return Chapter5WLCSpatialIdentifiabilityCertificate(
        homogeneous_curvature=homogeneous,
        gaussian_minimum_curvature=gaussian_scan.minimum_curvature,
        slab_minimum_curvature=slab_scan.minimum_curvature,
        slab_first_unstable_wavevector=(
            slab_scan.first_unstable_wavevector
        ),
        same_q_zero_hessian=same,
        finite_q_stability_identified=False,
        status=(
            "finite_q_stability_not_identified_by_homogeneous_model"
            if witness
            else "spatial_identifiability_witness_not_closed"
        ),
    )
