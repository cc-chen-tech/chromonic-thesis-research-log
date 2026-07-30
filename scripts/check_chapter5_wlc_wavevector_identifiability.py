#!/usr/bin/env python3
"""Prove that the homogeneous Chapter 5 model does not identify finite-q stability."""

from __future__ import annotations

import math

from chromonic.chapter5_wlc_wavevector_stability import (
    Chapter5WLCSpatialKernelExtension,
    evaluate_chapter5_wlc_spatial_identifiability,
    scan_chapter5_wlc_all_q_stability,
)


def main() -> int:
    ideal_curvature = 0.1
    interaction_curvature = 1.0
    certificate = evaluate_chapter5_wlc_spatial_identifiability(
        ideal_curvature=ideal_curvature,
        interaction_curvature=interaction_curvature,
    )
    missing = scan_chapter5_wlc_all_q_stability(
        ideal_curvature=ideal_curvature,
        interaction_curvature=interaction_curvature,
        polar_angles=(0.0, math.pi / 2.0, math.pi / 4.0),
        maximum_wavevector=12.0,
        kernel_extension=None,
    )
    anisotropic = scan_chapter5_wlc_all_q_stability(
        ideal_curvature=ideal_curvature,
        interaction_curvature=interaction_curvature,
        polar_angles=(0.0, math.pi / 2.0, math.pi / 4.0),
        maximum_wavevector=12.0,
        kernel_extension=Chapter5WLCSpatialKernelExtension.slab(
            width_parallel=1.0,
            width_perpendicular=1.5,
        ),
    )
    print(f"homogeneous_curvature={certificate.homogeneous_curvature:.12g}")
    print(f"gaussian_minimum_curvature={certificate.gaussian_minimum_curvature:.12g}")
    print(f"slab_minimum_curvature={certificate.slab_minimum_curvature:.12g}")
    print(
        "slab_first_unstable_wavevector="
        f"{certificate.slab_first_unstable_wavevector:.12g}"
    )
    minimum_sample = min(anisotropic.samples, key=lambda sample: sample.curvature)
    print(f"anisotropic_minimum_direction={minimum_sample.direction}")
    gates = {
        "same_q_zero_hessian": certificate.same_q_zero_hessian,
        "gaussian_extension_stable_all_q": (
            certificate.gaussian_minimum_curvature > 0.0
        ),
        "slab_extension_negative_mode": (
            certificate.slab_minimum_curvature < 0.0
            and certificate.slab_first_unstable_wavevector > 0.0
        ),
        "parallel_perpendicular_oblique_scanned": (
            {sample.direction for sample in anisotropic.samples}
            == {"parallel", "perpendicular", "oblique"}
        ),
        "missing_kernel_fails_closed": (
            not missing.model_identified
            and not missing.locally_stable_all_q
            and missing.status == "wavevector_kernel_extension_required"
        ),
        "finite_q_stability_identified": (
            certificate.finite_q_stability_identified
        ),
    }
    for name, value in gates.items():
        print(f"{name}={str(value).lower()}")
    required = (
        gates["same_q_zero_hessian"],
        gates["gaussian_extension_stable_all_q"],
        gates["slab_extension_negative_mode"],
        gates["parallel_perpendicular_oblique_scanned"],
        gates["missing_kernel_fails_closed"],
        not gates["finite_q_stability_identified"],
    )
    if not all(required):
        print("check=failed: spatial-kernel identifiability witness did not close")
        return 1
    print("check=passed: finite-q stability is not identified by the homogeneous model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
