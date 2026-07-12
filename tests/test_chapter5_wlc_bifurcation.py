import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_bifurcation import (
    wlc_single_chain_susceptibility,
)


def test_single_chain_susceptibility_has_controlled_limits():
    lengths = np.array([1.0, 3.0, 10.0])
    rigid = wlc_single_chain_susceptibility(
        lengths=lengths,
        angular_degree=2,
        persistence_length=1e10,
    )
    flexible = wlc_single_chain_susceptibility(
        lengths=np.array([10.0, 100.0, 1000.0]),
        angular_degree=2,
        persistence_length=3.0,
    )

    assert np.allclose(rigid, lengths, rtol=2e-9)
    assert flexible[-1] == pytest.approx(2.0, rel=2e-3)
    assert np.all(np.diff(flexible) > 0.0)


def test_single_chain_susceptibility_matches_partition_second_derivative():
    basis = even_legendre_wlc_basis(8, 128)
    lengths = np.array([1.0, 3.0, 7.0])
    step = 2e-4
    plus = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=np.array([step, 0.0, 0.0, 0.0]),
        persistence_length=5.0,
    )
    zero = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=np.zeros(4),
        persistence_length=5.0,
    )
    minus = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=np.array([-step, 0.0, 0.0, 0.0]),
        persistence_length=5.0,
    )
    second_derivative = (
        plus.log_partition_factors
        - 2.0 * zero.log_partition_factors
        + minus.log_partition_factors
    ) / step**2
    expected = lengths * wlc_single_chain_susceptibility(
        lengths=lengths,
        angular_degree=2,
        persistence_length=5.0,
    )

    assert np.allclose(
        second_derivative,
        expected,
        rtol=2e-5,
        atol=2e-8,
    )


@pytest.mark.parametrize(
    ("lengths", "degree", "persistence_length"),
    [
        (np.array([]), 2, 1.0),
        (np.array([1.0, 0.0]), 2, 1.0),
        (np.array([1.0]), 3, 1.0),
        (np.array([1.0]), 0, 1.0),
        (np.array([1.0]), 2, 0.0),
    ],
)
def test_single_chain_susceptibility_rejects_invalid_inputs(
    lengths,
    degree,
    persistence_length,
):
    with pytest.raises(ValueError):
        wlc_single_chain_susceptibility(
            lengths=lengths,
            angular_degree=degree,
            persistence_length=persistence_length,
        )
