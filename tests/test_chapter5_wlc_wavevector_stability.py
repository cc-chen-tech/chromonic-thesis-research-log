import math

import numpy as np
import pytest

from chromonic.chapter5_wlc_wavevector_stability import (
    Chapter5WLCSpatialKernelExtension,
    evaluate_chapter5_wlc_spatial_identifiability,
    evaluate_chapter5_wlc_wavevector_stability,
    scan_chapter5_wlc_all_q_stability,
)


def test_q_zero_reproduces_same_homogeneous_hessian_for_distinct_kernels():
    gaussian = Chapter5WLCSpatialKernelExtension.gaussian(width_parallel=1.0)
    slab = Chapter5WLCSpatialKernelExtension.slab(width_parallel=1.0)

    left = evaluate_chapter5_wlc_wavevector_stability(
        ideal_curvature=0.1,
        interaction_curvature=1.0,
        wavevector=0.0,
        polar_angle=0.0,
        kernel_extension=gaussian,
    )
    right = evaluate_chapter5_wlc_wavevector_stability(
        ideal_curvature=0.1,
        interaction_curvature=1.0,
        wavevector=0.0,
        polar_angle=0.0,
        kernel_extension=slab,
    )

    assert left.curvature == pytest.approx(1.1)
    assert right.curvature == pytest.approx(left.curvature)
    assert left.kernel_fourier_factor == pytest.approx(1.0)
    assert right.kernel_fourier_factor == pytest.approx(1.0)


def test_same_homogeneous_model_has_stable_and_unstable_spatial_extensions():
    result = evaluate_chapter5_wlc_spatial_identifiability(
        ideal_curvature=0.1,
        interaction_curvature=1.0,
    )

    assert result.homogeneous_curvature == pytest.approx(1.1)
    assert result.gaussian_minimum_curvature > 0.0
    assert result.slab_minimum_curvature < 0.0
    assert result.slab_first_unstable_wavevector > 0.0
    assert result.same_q_zero_hessian
    assert not result.finite_q_stability_identified
    assert result.status == "finite_q_stability_not_identified_by_homogeneous_model"


@pytest.mark.parametrize("angle", (0.0, math.pi / 2.0, math.pi / 4.0))
def test_parallel_perpendicular_and_oblique_wavevectors_are_evaluated(angle):
    kernel = Chapter5WLCSpatialKernelExtension.slab(
        width_parallel=1.0,
        width_perpendicular=2.0,
    )
    result = evaluate_chapter5_wlc_wavevector_stability(
        ideal_curvature=0.2,
        interaction_curvature=0.8,
        wavevector=3.0,
        polar_angle=angle,
        kernel_extension=kernel,
    )

    assert np.isfinite(result.curvature)
    assert result.direction in {"parallel", "perpendicular", "oblique"}


def test_all_q_scan_fails_closed_without_kernel_and_finds_supplied_negative_mode():
    unidentified = scan_chapter5_wlc_all_q_stability(
        ideal_curvature=0.1,
        interaction_curvature=1.0,
        polar_angles=(0.0, math.pi / 2.0, math.pi / 4.0),
        maximum_wavevector=12.0,
        kernel_extension=None,
    )
    unstable = scan_chapter5_wlc_all_q_stability(
        ideal_curvature=0.1,
        interaction_curvature=1.0,
        polar_angles=(0.0, math.pi / 2.0, math.pi / 4.0),
        maximum_wavevector=12.0,
        kernel_extension=Chapter5WLCSpatialKernelExtension.slab(
            width_parallel=1.0,
            width_perpendicular=1.5,
        ),
    )

    assert not unidentified.model_identified
    assert not unidentified.locally_stable_all_q
    assert unidentified.status == "wavevector_kernel_extension_required"
    assert unstable.model_identified
    assert unstable.negative_mode_found
    assert not unstable.locally_stable_all_q
    assert unstable.first_unstable_wavevector > 0.0


def test_kernel_extension_requires_q_zero_normalization():
    with pytest.raises(ValueError, match="zero-wavevector normalization"):
        Chapter5WLCSpatialKernelExtension(
            name="bad",
            fourier_factor=lambda wavevector, polar_angle: 0.5,
            large_wavevector_bound=lambda wavevector: 1.0,
        )


def test_finite_grid_without_negative_sample_cannot_certify_all_q_stability():
    def narrow_dip(wavevector, polar_angle):
        if wavevector == 0.0:
            return 1.0
        return 1.0 - 2.0 * math.exp(-((wavevector - 0.5) / 0.01) ** 2)

    extension = Chapter5WLCSpatialKernelExtension(
        name="narrow_unresolved_dip",
        fourier_factor=narrow_dip,
        large_wavevector_bound=lambda wavevector: 1.0,
        fourier_factor_lower_bound=-1.0,
        fourier_factor_upper_bound=1.0,
    )
    result = scan_chapter5_wlc_all_q_stability(
        ideal_curvature=0.1,
        interaction_curvature=1.0,
        polar_angles=(0.0,),
        maximum_wavevector=2.0,
        wavevector_points=3,
        kernel_extension=extension,
    )

    assert not result.negative_mode_found
    assert result.large_wavevector_lower_bound < 0.0
    assert not result.global_curvature_certified
    assert not result.locally_stable_all_q
    assert result.status == "finite_wavevector_intervals_not_enclosed"


def test_gaussian_global_fourier_bound_certifies_all_q_stability():
    result = scan_chapter5_wlc_all_q_stability(
        ideal_curvature=0.1,
        interaction_curvature=1.0,
        polar_angles=(0.0, math.pi / 2.0, math.pi / 4.0),
        maximum_wavevector=4.0,
        wavevector_points=5,
        kernel_extension=Chapter5WLCSpatialKernelExtension.gaussian(
            width_parallel=1.0,
            width_perpendicular=2.0,
        ),
    )

    assert result.global_curvature_lower_bound == pytest.approx(0.1)
    assert result.global_curvature_certified
    assert result.locally_stable_all_q


def test_wavevector_grid_size_must_be_an_integer():
    with pytest.raises(TypeError, match="wavevector_points"):
        scan_chapter5_wlc_all_q_stability(
            ideal_curvature=0.1,
            interaction_curvature=1.0,
            polar_angles=(0.0,),
            maximum_wavevector=2.0,
            wavevector_points=3.5,
            kernel_extension=Chapter5WLCSpatialKernelExtension.gaussian(
                width_parallel=1.0,
            ),
        )
