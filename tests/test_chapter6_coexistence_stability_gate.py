import pytest

from chromonic.chapter6_coexistence_stability_gate import (
    evaluate_chapter6_coexistence_stability_gate,
)


def _closed_arguments():
    maximum_c1 = 2098.76995175086
    target = 2701.73608171408
    return dict(
        coexistence_maximum_degree=12,
        certificate_source_maximum_degree=60,
        isotropic_density=1.62546316,
        nematic_density=2.74598459,
        certificate_source_density=2.74598459,
        certificate_source_residual=2e-11,
        certificate_source_converged=True,
        multiplier_residual=2e-10,
        pressure_residual=-3e-10,
        coexistence_solver_converged=True,
        isotropic_tail_normalizable=True,
        nematic_tail_normalizable=True,
        source_signature_matches=True,
        p2468_artifact_integrity=True,
        c1_source_leaf_count=478,
        c1_enclosed_leaf_count=478,
        c1_failed_leaf_count=0,
        c1_source_keys_exactly_once=True,
        c1_full_p2468_ball_enclosed=True,
        maximum_complete_c1_upper=maximum_c1,
        mixed_fourth_target=target,
        minimum_target_margin_factor=target / maximum_c1,
        minimum_projected_spectral_gap_lower=0.176772956602084,
        coexistence_tolerance=5e-8,
        source_density_tolerance=5e-8,
    )


def test_closed_candidate_and_c1_certificate_close_only_finite_gate():
    row = evaluate_chapter6_coexistence_stability_gate(
        **_closed_arguments()
    )

    assert row.coexistence_chemical_potential_closed
    assert row.coexistence_pressure_closed
    assert row.coexistence_tails_normalizable
    assert row.coexistence_candidate_closed
    assert row.certificate_source_identified
    assert row.p2468_artifact_integrity
    assert row.c1_cover_closed
    assert row.finite_axisymmetric_zero_high_c1_gate_closed
    assert row.status == "chapter6_coexistence_c1_gate_closed"

    assert not row.nonzero_p10_base
    assert not row.nonzero_p12_plus_base
    assert not row.continuum_source
    assert not row.continuum_coercivity
    assert not row.full_sphere
    assert not row.global_phase_selection
    assert not row.modal_converged_binodal


@pytest.mark.parametrize(
    ("updates", "open_field"),
    [
        (
            {"multiplier_residual": 1e-4},
            "coexistence_chemical_potential_closed",
        ),
        (
            {"pressure_residual": 1e-4},
            "coexistence_pressure_closed",
        ),
        (
            {"nematic_tail_normalizable": False},
            "coexistence_tails_normalizable",
        ),
        (
            {"coexistence_solver_converged": False},
            "coexistence_candidate_closed",
        ),
        (
            {"certificate_source_density": 2.8},
            "certificate_source_identified",
        ),
        (
            {"source_signature_matches": False},
            "certificate_source_identified",
        ),
        (
            {"certificate_source_converged": False},
            "certificate_source_identified",
        ),
        (
            {"certificate_source_residual": 1e-4},
            "certificate_source_identified",
        ),
        (
            {"p2468_artifact_integrity": False},
            "p2468_artifact_integrity",
        ),
        (
            {
                "c1_enclosed_leaf_count": 477,
                "c1_failed_leaf_count": 1,
            },
            "c1_cover_closed",
        ),
        (
            {"c1_source_keys_exactly_once": False},
            "c1_cover_closed",
        ),
        (
            {"c1_full_p2468_ball_enclosed": False},
            "c1_cover_closed",
        ),
        (
            {"maximum_complete_c1_upper": 2800.0},
            "c1_cover_closed",
        ),
        (
            {"minimum_projected_spectral_gap_lower": 0.0},
            "c1_cover_closed",
        ),
    ],
)
def test_each_independent_gate_fails_closed(updates, open_field):
    arguments = _closed_arguments()
    arguments.update(updates)
    if "maximum_complete_c1_upper" in updates:
        arguments["minimum_target_margin_factor"] = (
            arguments["mixed_fourth_target"]
            / arguments["maximum_complete_c1_upper"]
        )
    row = evaluate_chapter6_coexistence_stability_gate(**arguments)

    assert not getattr(row, open_field)
    assert not row.finite_axisymmetric_zero_high_c1_gate_closed
    assert row.status == "chapter6_coexistence_c1_gate_open"


def test_margin_must_match_leafwise_c1_summary():
    arguments = _closed_arguments()
    arguments["minimum_target_margin_factor"] = 2.0

    with pytest.raises(ValueError, match="margin"):
        evaluate_chapter6_coexistence_stability_gate(**arguments)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("coexistence_maximum_degree", 11),
        ("certificate_source_maximum_degree", 10),
        ("isotropic_density", 0.0),
        ("coexistence_tolerance", 0.0),
    ],
)
def test_invalid_domains_are_rejected(name, value):
    arguments = _closed_arguments()
    arguments[name] = value

    with pytest.raises((TypeError, ValueError)):
        evaluate_chapter6_coexistence_stability_gate(**arguments)
