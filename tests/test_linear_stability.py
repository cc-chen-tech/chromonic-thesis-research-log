import numpy as np
import pytest


def test_chapter5_isotropic_p2_gain_recovers_known_alpha():
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    beta = 1.0
    d_rho = 0.4
    lmax = 5
    known_alpha = 0.8
    lengths = np.arange(1, lmax + 1, dtype=float)
    weights = np.exp(-known_alpha * lengths)
    s0 = np.sum(weights)
    m1 = np.sum(lengths * weights) / s0
    m2 = np.sum(lengths * lengths * weights) / s0
    stacking_energy = d_rho * (np.pi / 4.0) * m1 * m1 + np.log(s0)

    diagnostic = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )

    assert np.isclose(diagnostic.alpha, known_alpha)
    assert np.isclose(diagnostic.mean_length, m1)
    assert np.isclose(diagnostic.second_length_moment, m2)
    assert np.isclose(diagnostic.isotropic_field, (np.pi / 4.0) * m1)
    assert np.isclose(diagnostic.beta_lambda_1, known_alpha - 2.0 * d_rho * diagnostic.isotropic_field)
    assert np.isclose(diagnostic.p2_gain, d_rho * np.pi * m2 / 16.0)
    assert diagnostic.is_p2_unstable == (diagnostic.p2_gain > 1.0)


def test_chapter5_isotropic_p2_gain_rejects_invalid_inputs():
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    with pytest.raises(ValueError, match="beta"):
        diagnose_chapter5_p2_isotropic_branch(beta=0.0, stacking_energy=1.0, d_rho=0.4, lmax=5)
    with pytest.raises(ValueError, match="d_rho"):
        diagnose_chapter5_p2_isotropic_branch(beta=1.0, stacking_energy=1.0, d_rho=-0.1, lmax=5)
    with pytest.raises(ValueError, match="lmax"):
        diagnose_chapter5_p2_isotropic_branch(beta=1.0, stacking_energy=1.0, d_rho=0.4, lmax=0)
