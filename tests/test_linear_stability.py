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


def test_chapter5_critical_p2_d_rho_brackets_stability_boundary():
    from chromonic.linear_stability import solve_chapter5_critical_p2_d_rho

    critical = solve_chapter5_critical_p2_d_rho(
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
    )

    assert np.isclose(critical.branch.p2_gain, 1.0)
    assert abs(critical.gain_residual) < 1e-10
    assert critical.lower_branch.p2_gain < 1.0
    assert critical.upper_branch.p2_gain > 1.0
    assert critical.lower_branch.d_rho < critical.d_rho < critical.upper_branch.d_rho
    assert 3.0 < critical.d_rho < 4.0


def test_chapter5_critical_p2_d_rho_rejects_invalid_inputs():
    from chromonic.linear_stability import solve_chapter5_critical_p2_d_rho

    with pytest.raises(ValueError, match="beta"):
        solve_chapter5_critical_p2_d_rho(beta=0.0, stacking_energy=1.4, lmax=12)
    with pytest.raises(ValueError, match="lmax"):
        solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=0)


def test_chapter5_p2_linearized_update_decays_below_and_grows_above_threshold():
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_linearized_update,
        solve_chapter5_critical_p2_d_rho,
    )

    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    initial_amplitude = 1e-3
    below = diagnose_chapter5_p2_linearized_update(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=0.95 * critical.d_rho,
        lmax=12,
        initial_amplitude=initial_amplitude,
    )
    above = diagnose_chapter5_p2_linearized_update(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=1.05 * critical.d_rho,
        lmax=12,
        initial_amplitude=initial_amplitude,
    )

    assert below.updated_amplitude < initial_amplitude
    assert above.updated_amplitude > initial_amplitude
    assert np.isclose(below.updated_amplitude, below.branch.p2_gain * initial_amplitude)
    assert np.isclose(above.updated_amplitude, above.branch.p2_gain * initial_amplitude)
    assert below.growth_factor < 1.0
    assert above.growth_factor > 1.0


def test_chapter5_p2_linearized_update_rejects_invalid_amplitude():
    from chromonic.linear_stability import diagnose_chapter5_p2_linearized_update

    with pytest.raises(ValueError, match="initial_amplitude"):
        diagnose_chapter5_p2_linearized_update(
            beta=1.0,
            stacking_energy=1.4,
            d_rho=1.0,
            lmax=12,
            initial_amplitude=np.nan,
        )


def test_chapter5_legendre_mode_stability_identifies_p2_as_first_unstable_mode():
    from chromonic.linear_stability import (
        diagnose_chapter5_legendre_mode_stability,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import onsager_legendre_eigenvalue

    critical = solve_chapter5_critical_p2_d_rho(
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
    )
    ledger = diagnose_chapter5_legendre_mode_stability(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=critical.d_rho,
        lmax=12,
        degrees=(2, 4, 6, 8),
    )

    by_degree = {point.degree: point for point in ledger.points}

    assert ledger.leading_degree == 2
    assert ledger.first_unstable_degree == 2
    assert ledger.all_higher_modes_stable
    assert np.isclose(by_degree[2].kernel_eigenvalue, -np.pi / 32.0)
    assert np.isclose(by_degree[4].kernel_eigenvalue, -np.pi / 256.0)
    assert np.isclose(
        by_degree[6].kernel_eigenvalue,
        onsager_legendre_eigenvalue(6),
    )
    assert np.isclose(by_degree[2].update_gain, 1.0)
    assert by_degree[2].residual_jacobian_coefficient == pytest.approx(0.0, abs=1e-10)
    assert 0.0 < by_degree[8].update_gain < by_degree[6].update_gain
    assert 0.0 < by_degree[6].update_gain < by_degree[4].update_gain
    assert 0.0 < by_degree[4].update_gain < by_degree[2].update_gain
    assert all(point.eigenfunction_family == "even Legendre P_l(mu)" for point in ledger.points)
