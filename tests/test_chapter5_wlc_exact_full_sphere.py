import numpy as np
import pytest

from chromonic.chapter5_wlc_exact_full_sphere import (
    evaluate_chapter5_wlc_exact_axial_source_directions,
    evaluate_chapter5_wlc_exact_source_generator_tube,
    evaluate_chapter5_wlc_exact_retained_axial_operator,
    evaluate_chapter5_wlc_exact_real_gaunt_atlas,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    chapter6_real_apolar_wlc_basis,
)


def test_exact_real_gaunt_atlas_contains_every_degree_four_coefficient():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)

    atlas = evaluate_chapter5_wlc_exact_real_gaunt_atlas(
        mode_degrees=basis.mode_degrees,
        mode_orders=basis.mode_orders,
        precision_bits=128,
        input_ulps=2,
    )

    assert atlas.closed
    assert atlas.maximum_degree == 4
    assert atlas.dimension == len(basis.mode_degrees)
    assert atlas.unique_coefficient_count == 680
    assert atlas.every_exact_coefficient_enclosed
    assert atlas.exact_retained_gaunt_transferred
    assert not atlas.exact_stationary_source_transferred
    assert not atlas.continuum_high_tail_enclosed
    assert not atlas.continuum_coercivity
    assert atlas.maximum_imaginary_residual_upper < 1e-35
    assert (
        np.max(np.abs(atlas.midpoint_tensors - basis.gaunt_tensors))
        < 3e-13
    )
    assert np.array_equal(
        atlas.midpoint_tensors,
        np.transpose(atlas.midpoint_tensors, (1, 0, 2)),
    )
    assert np.array_equal(
        atlas.midpoint_tensors,
        np.transpose(atlas.midpoint_tensors, (2, 1, 0)),
    )


def test_exact_retained_axial_operator_encloses_generator_and_weights():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    exact_gaunt = evaluate_chapter5_wlc_exact_real_gaunt_atlas(
        mode_degrees=basis.mode_degrees,
        mode_orders=basis.mode_orders,
        precision_bits=128,
        input_ulps=1,
    )
    field = np.zeros(len(basis.mode_degrees) - 1)
    field[basis.axisymmetric_indices[1:] - 1] = [-0.8, 0.1]

    operator = evaluate_chapter5_wlc_exact_retained_axial_operator(
        mode_degrees=basis.mode_degrees,
        mode_orders=basis.mode_orders,
        field_coefficients=field,
        molecular_density=2.365,
        persistence_length=10.0,
        gaunt_atlas=exact_gaunt,
        precision_bits=128,
        input_ulps=1,
    )

    diffusion = -basis.mode_degrees * (basis.mode_degrees + 1.0) / 20.0
    expected_generator = np.diag(diffusion) - np.einsum(
        "c,cab->ab",
        field,
        exact_gaunt.midpoint_tensors[1:],
        optimize=True,
    )
    assert operator.closed
    assert operator.every_generator_entry_enclosed
    assert operator.every_interaction_weight_enclosed
    assert operator.exact_retained_operator_transferred
    assert not operator.exact_stationary_source_transferred
    assert not operator.continuum_high_tail_enclosed
    assert not operator.continuum_coercivity
    assert np.max(
        np.abs(operator.generator_midpoint - expected_generator)
    ) < 2e-15
    assert np.array_equal(
        operator.generator_midpoint,
        operator.generator_midpoint.T,
    )
    assert operator.interaction_weight_midpoints.shape == (
        len(basis.mode_degrees) - 1,
    )
    assert np.all(operator.interaction_weight_midpoints > 0.0)


def test_exact_source_generator_tube_maps_low_and_high_energy_balls():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)

    tube = evaluate_chapter5_wlc_exact_source_generator_tube(
        mode_degrees=basis.mode_degrees,
        mode_orders=basis.mode_orders,
        molecular_density=2.365,
        low_energy_radius=0.001195,
        high_energy_radius=0.001695,
        low_maximum_degree=2,
        high_minimum_degree=4,
        continuum_source_rectangle_certified=True,
        precision_bits=128,
    )
    doubled = evaluate_chapter5_wlc_exact_source_generator_tube(
        mode_degrees=basis.mode_degrees,
        mode_orders=basis.mode_orders,
        molecular_density=2.365,
        low_energy_radius=2 * 0.001195,
        high_energy_radius=2 * 0.001695,
        low_maximum_degree=2,
        high_minimum_degree=4,
        continuum_source_rectangle_certified=True,
        precision_bits=128,
    )

    assert tube.closed
    assert tube.maximum_source_degree == 8
    assert tube.low_source_degrees == (2,)
    assert tube.high_source_degrees == (4, 6, 8)
    assert tube.every_exact_source_coefficient_enclosed
    assert tube.exact_stationary_source_to_retained_generator_transferred
    assert not tube.continuum_high_response_tail_enclosed
    assert not tube.continuum_coercivity
    assert tube.generator_absolute_error_bounds.shape == (
        len(basis.mode_degrees),
        len(basis.mode_degrees),
    )
    assert np.array_equal(
        tube.generator_absolute_error_bounds,
        tube.generator_absolute_error_bounds.T,
    )
    cross_order = (
        basis.mode_orders[:, None] != basis.mode_orders[None, :]
    )
    assert np.all(tube.generator_absolute_error_bounds[cross_order] == 0.0)
    assert tube.maximum_generator_absolute_error > 0.0
    assert tube.generator_error_row_sum_upper > 0.0
    assert np.all(
        doubled.generator_absolute_error_bounds
        >= 2 * tube.generator_absolute_error_bounds
    )
    assert doubled.maximum_generator_absolute_error == pytest.approx(
        2 * tube.maximum_generator_absolute_error,
        rel=2e-14,
    )


def test_exact_axial_source_directions_include_triangle_support():
    directions = evaluate_chapter5_wlc_exact_axial_source_directions(
        mode_degrees=np.array([0, 2, 4]),
        mode_orders=np.array([0, 0, 0]),
        source_degrees=(2, 4, 6, 8),
        molecular_density=2.3,
        precision_bits=128,
        input_ulps=1,
    )

    assert directions.closed
    assert directions.source_degrees == (2, 4, 6, 8)
    assert directions.midpoint_matrices.shape == (4, 3, 3)
    assert directions.interaction_weight_midpoints.shape == (4,)
    assert np.all(directions.interaction_weight_midpoints > 0.0)
    # P8 can only couple retained P4 to P4 in this degree-four target.
    assert np.count_nonzero(directions.midpoint_matrices[3]) == 1
    assert directions.midpoint_matrices[3, 2, 2] != 0.0
    assert directions.every_exact_direction_coefficient_enclosed
    assert directions.exact_axial_source_directions_transferred


def test_exact_axial_source_directions_preserve_signed_order():
    directions = evaluate_chapter5_wlc_exact_axial_source_directions(
        mode_degrees=np.array([0, 2, 2]),
        mode_orders=np.array([0, 0, 1]),
        source_degrees=(2,),
        molecular_density=2.3,
    )

    assert directions.closed
    assert directions.midpoint_matrices[0, 0, 2] == 0.0
    assert directions.midpoint_matrices[0, 1, 2] == 0.0


def test_exact_axial_source_directions_match_retained_gaunt_slice():
    directions = evaluate_chapter5_wlc_exact_axial_source_directions(
        mode_degrees=np.array([0, 2, 4]),
        mode_orders=np.array([0, 1, 1]),
        source_degrees=(2,),
        molecular_density=2.3,
    )
    atlas = evaluate_chapter5_wlc_exact_real_gaunt_atlas(
        mode_degrees=np.array([0, 2, 2, 4]),
        mode_orders=np.array([0, 0, 1, 1]),
    )

    assert directions.closed
    np.testing.assert_array_equal(
        directions.midpoint_matrices[0],
        atlas.midpoint_tensors[1][np.ix_([0, 2, 3], [0, 2, 3])],
    )


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("source_degrees", (), ValueError),
        ("source_degrees", (2, 2), ValueError),
        ("source_degrees", (2, 3), ValueError),
        ("molecular_density", 0.0, ValueError),
        ("precision_bits", 63, ValueError),
        ("input_ulps", True, TypeError),
    ],
)
def test_exact_axial_source_directions_reject_invalid_controls(
    name,
    value,
    error,
):
    arguments = {
        "mode_degrees": np.array([0, 2]),
        "mode_orders": np.array([0, 0]),
        "source_degrees": (2, 4),
        "molecular_density": 2.3,
        "precision_bits": 128,
        "input_ulps": 1,
    }
    arguments[name] = value

    with pytest.raises(error):
        evaluate_chapter5_wlc_exact_axial_source_directions(**arguments)


@pytest.mark.parametrize(
    ("degrees", "orders", "message"),
    [
        ([0, 2], [0], "same shape"),
        ([0, 2], [0, 3], "orders"),
        ([0, 3], [0, 0], "even"),
    ],
)
def test_exact_real_gaunt_atlas_rejects_invalid_mode_tables(
    degrees,
    orders,
    message,
):
    with pytest.raises(ValueError, match=message):
        evaluate_chapter5_wlc_exact_real_gaunt_atlas(
            mode_degrees=degrees,
            mode_orders=orders,
        )


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("precision_bits", 63, ValueError),
        ("precision_bits", True, TypeError),
        ("input_ulps", 0, ValueError),
        ("input_ulps", 1.5, TypeError),
    ],
)
def test_exact_real_gaunt_atlas_rejects_invalid_interval_controls(
    name,
    value,
    error,
):
    arguments = {
        "mode_degrees": [0],
        "mode_orders": [0],
        name: value,
    }
    with pytest.raises(error, match=name):
        evaluate_chapter5_wlc_exact_real_gaunt_atlas(**arguments)
