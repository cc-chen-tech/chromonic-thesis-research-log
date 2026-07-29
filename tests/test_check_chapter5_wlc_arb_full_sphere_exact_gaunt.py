from types import SimpleNamespace

from scripts import (
    check_chapter5_wlc_arb_full_sphere_exact_gaunt as checker,
)


def _source(*, exact_gaunt: bool = True, source_transferred: bool = False):
    block = SimpleNamespace(
        signed_order=0,
        field_indices=(0, 1),
        direction_count=3,
        maximum_interval_radius=1e-12,
        generator_cross_order_defect=0.0,
        first_insertion_selection_defect=0.0,
    )
    curvature = SimpleNamespace(
        signed_order=0,
        rotation_reduced_curvature_lower_bound=0.4,
        closed=True,
    )
    atlas = SimpleNamespace(
        maximum_degree=12,
        signed_order_count=1,
        total_direction_count=3,
        trial_lower_ratio=0.4,
        maximum_interval_radius=1e-12,
        maximum_selection_defect=0.0,
        response_blocks=(block,),
        curvature_certificates=(curvature,),
        finite_center_rotation_reduced_atlas_certified=True,
        exact_stationary_source_transferred=False,
        exact_continuum_gaunt_transferred=False,
        continuum_high_tail_enclosed=False,
        continuum_coercivity=False,
        closed=True,
    )
    gaunt = SimpleNamespace(
        maximum_degree=12,
        dimension=91,
        unique_coefficient_count=129766,
        maximum_exact_interval_radius=1e-38,
        maximum_binary64_input_radius=3e-16,
        every_exact_coefficient_enclosed=exact_gaunt,
        exact_retained_gaunt_transferred=exact_gaunt,
        closed=exact_gaunt,
    )
    operator = SimpleNamespace(
        maximum_generator_exact_radius=2e-37,
        maximum_generator_input_radius=3e-16,
        maximum_weight_exact_radius=2e-38,
        maximum_weight_input_radius=1e-16,
        every_generator_entry_enclosed=exact_gaunt,
        every_interaction_weight_enclosed=exact_gaunt,
        exact_retained_operator_transferred=exact_gaunt,
        exact_stationary_source_transferred=source_transferred,
        continuum_high_tail_enclosed=False,
        continuum_coercivity=False,
        closed=exact_gaunt and not source_transferred,
    )
    return checker.Chapter5WLCArbExactGauntSource(
        atlas=atlas,
        exact_gaunt_atlas=gaunt,
        exact_operator=operator,
        field_coefficients=(0.0,) * 90,
        lambda_effective=2.1,
        activity_prefactor=1.0,
        source_cache_signature="a" * 64,
        source_maximum_degree=400,
        activity_closed=True,
        activity_residual=1e-12,
        projected_field_residual=1e-7,
        quadrature_gaunt_maximum_defect=6e-14,
        molecular_density=2.36,
        spectral_gap_lower=0.36,
    )


def test_checker_certifies_exact_retained_gaunt_without_promoting_source(
    capsys,
):
    assert checker.main([], source_evaluator=_source) == 0

    output = capsys.readouterr().out
    assert "exact_retained_gaunt_transferred=true" in output
    assert "exact_retained_operator_transferred=true" in output
    assert "exact_stationary_source_transferred=false" in output
    assert "continuum_high_tail_enclosed=false" in output
    assert "continuum_coercivity=false" in output
    assert "lambda_effective=2.1" in output
    assert "activity_prefactor=1" in output
    assert "check=passed: exact retained full-sphere Gaunt transfer" in output


def test_checker_fails_closed_when_exact_gaunt_transfer_is_open(capsys):
    def open_source():
        return _source(exact_gaunt=False)

    assert checker.main([], source_evaluator=open_source) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=exact_retained_gaunt" in output


def test_checker_fails_closed_if_source_transfer_is_promoted(capsys):
    def promoted_source():
        return _source(source_transferred=True)

    assert checker.main([], source_evaluator=promoted_source) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=claim_boundary" in output
