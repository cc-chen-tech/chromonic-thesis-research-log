import numpy as np


def odf_module():
    from chromonic import odf

    return odf


def test_axisymmetric_grid_integrates_normalized_odfs():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=64)

    assert grid.nodes.shape == (64,)
    assert grid.weights.shape == (64,)
    assert np.all(grid.nodes > 0)
    assert np.all(grid.nodes < 1)
    assert np.isclose(np.sum(grid.weights), 1.0)


def test_uniform_odf_has_zero_nematic_order_and_entropy():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=64)
    distribution = odf.uniform_odf(grid)

    assert np.isclose(odf.integrate(grid, distribution), 1.0)
    assert abs(odf.nematic_order_parameter(grid, distribution)) < 1e-14
    assert abs(odf.orientational_entropy(grid, distribution)) < 1e-14


def test_boltzmann_odf_normalizes_and_orders_rods():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=96)
    potential = -4.0 * odf.legendre_p2(grid.nodes)
    distribution = odf.boltzmann_odf(grid, potential)

    assert np.isclose(odf.integrate(grid, distribution), 1.0)
    assert odf.nematic_order_parameter(grid, distribution) > 0.4
    assert odf.orientational_entropy(grid, distribution) > 0
