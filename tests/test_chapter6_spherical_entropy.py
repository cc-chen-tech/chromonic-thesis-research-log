import numpy as np
import pytest

from chromonic.chapter6_spherical_entropy import (
    chapter6_aligned_cell_virial_bridge,
    chapter6_full_sphere_quadrature,
    chapter6_spherical_onsager_actions,
    chapter6_spherical_orientation_tensors,
    chapter6_spherical_p2_pair_averages,
)


def test_aligned_cell_bridge_has_predicted_cubic_remainder():
    ratios = []
    for placement_cells in (2.0e5, 4.0e5):
        bridge = chapter6_aligned_cell_virial_bridge(
            cylinder_count=20.0,
            placement_cells=placement_cells,
            excluded_cells=7.0,
        )
        ratios.append(bridge.cubic_remainder_ratio)

    assert ratios[0] == pytest.approx(1.0, rel=5e-4)
    assert abs(ratios[1] - 1.0) < abs(ratios[0] - 1.0)


@pytest.mark.parametrize(
    ("cylinder_count", "placement_cells", "excluded_cells", "message"),
    [
        (0.0, 50.0, 5.0, "cylinder_count"),
        (10.0, 0.0, 5.0, "placement_cells"),
        (10.0, 50.0, 0.0, "excluded_cells"),
        (10.0, 50.0, 5.0, "remaining placement"),
    ],
)
def test_aligned_cell_bridge_rejects_invalid_or_overlap_states(
    cylinder_count,
    placement_cells,
    excluded_cells,
    message,
):
    with pytest.raises(ValueError, match=message):
        chapter6_aligned_cell_virial_bridge(
            cylinder_count=cylinder_count,
            placement_cells=placement_cells,
            excluded_cells=excluded_cells,
        )


def test_full_sphere_quadrature_has_exact_antipodal_map():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=18,
        azimuth_points=36,
    )

    assert np.sum(sphere.weights) == pytest.approx(1.0, abs=2e-15)
    assert np.max(
        np.abs(np.linalg.norm(sphere.directions, axis=1) - 1.0)
    ) < 2e-15
    assert np.array_equal(
        sphere.antipodal_indices[sphere.antipodal_indices],
        np.arange(len(sphere.weights)),
    )
    assert np.max(
        np.abs(
            sphere.directions[sphere.antipodal_indices]
            + sphere.directions
        )
    ) < 3e-15
    assert np.max(
        np.abs(
            sphere.weights[sphere.antipodal_indices] - sphere.weights
        )
    ) < 2e-15


def test_isotropic_full_sphere_onsager_average_is_pi_over_four():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=32,
        azimuth_points=96,
    )
    isotropic = np.ones((1, len(sphere.weights)))
    action = chapter6_spherical_onsager_actions(
        sphere,
        isotropic,
        block_size=96,
    )[0]

    assert np.dot(sphere.weights, action) == pytest.approx(
        np.pi / 4.0,
        abs=3e-5,
    )
    assert np.max(action) - np.min(action) < 2e-5


def test_nonaxisymmetric_y22_has_full_sphere_kernel_eigenvalues():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=32,
        azimuth_points=96,
    )
    x, y, _ = sphere.directions.T
    y22 = 0.5 * np.sqrt(15.0) * (x**2 - y**2)
    action = chapter6_spherical_onsager_actions(
        sphere,
        y22[None, :],
        block_size=96,
    )[0]
    projection = np.dot(sphere.weights, y22 * action)
    tensors = chapter6_spherical_orientation_tensors(
        sphere,
        y22[None, :],
    )

    assert np.dot(sphere.weights, y22) == pytest.approx(0.0, abs=2e-15)
    assert np.dot(sphere.weights, y22**2) == pytest.approx(
        1.0,
        abs=2e-13,
    )
    assert projection == pytest.approx(-np.pi / 32.0, abs=2e-5)
    assert chapter6_spherical_p2_pair_averages(tensors)[0, 0] == (
        pytest.approx(1.0 / 5.0, abs=2e-13)
    )


@pytest.mark.parametrize(
    ("polar_points", "azimuth_points", "message"),
    [
        (1, 36, "polar_points"),
        (18, 1, "azimuth_points"),
        (18, 35, "even"),
        (18.5, 36, "integer"),
    ],
)
def test_full_sphere_quadrature_rejects_invalid_orders(
    polar_points,
    azimuth_points,
    message,
):
    with pytest.raises((TypeError, ValueError), match=message):
        chapter6_full_sphere_quadrature(
            polar_points=polar_points,
            azimuth_points=azimuth_points,
        )
