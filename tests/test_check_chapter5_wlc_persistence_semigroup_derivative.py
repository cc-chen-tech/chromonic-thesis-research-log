from scripts.check_chapter5_wlc_persistence_semigroup_derivative import (
    Chapter5WLCPersistenceSemigroupDerivativeRow,
    main,
)


def _row(**changes):
    values = dict(
        first_unretained_degree=22,
        derivative_spectral_component_count=10,
        derivative_remainder_gap_lower=21.0,
        leading_leading_h2_prefactor_upper=76.0,
        leading_source_remainder_h2_prefactor_upper=1.4,
        projected_output_remainder_h2_prefactor_upper=0.009,
        output_remainder_h2_prefactor_upper=0.03,
        double_remainder_h2_prefactor_upper=2e-8,
        semigroup_derivative_h2_prefactor_upper=78.0,
        remote_energy_derivative_upper=0.0011,
        required_remote_energy_derivative_upper=0.005,
        unretained_energy_derivative_upper=25.6,
        unretained_integrated_charge_upper=2.56e-4,
        exact_leading_direction_enclosed=True,
        spectral_remainder_enclosed=True,
        center_parameter_derivative_transfer=True,
        source_rectangle_transferred=False,
        continuum_branch_tube_certified=False,
        status="chapter5_wlc_center_persistence_derivative_enclosed",
    )
    values.update(changes)
    return Chapter5WLCPersistenceSemigroupDerivativeRow(**values)


def test_checker_accepts_the_center_derivative_boundary():
    assert main([], evaluator=lambda: _row()) == 0


def test_checker_fails_closed_if_the_product_rectangle_is_overclaimed():
    assert main([], evaluator=lambda: _row(source_rectangle_transferred=True)) == 1


def test_checker_fails_closed_if_the_tail_budget_is_missed():
    assert main([], evaluator=lambda: _row(remote_energy_derivative_upper=0.006)) == 1
