import math
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_chapter5_combined_stability as combined_checker
from chromonic import chapter5_combined_stability as combined_stability
from chromonic.chapter5_combined_stability import (
    CombinedAtlasRow,
    CombinedInteractionAtlas,
    CombinedInteractionControls,
    CombinedSpinodalBracket,
    StabilityLabel,
    classify_coexistence_gates,
    evaluate_combined_coexistence_stability,
    evaluate_combined_interaction_atlas,
    evaluate_combined_mechanical_stability,
    evaluate_combined_ordered_stability,
    evaluate_combined_isotropic_stability,
    evaluate_mechanism_softening,
    scan_combined_isotropic_spinodal,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import chapter6_real_apolar_wlc_basis
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    classify_chapter6_spherical_wlc_competing_roots,
    evaluate_chapter6_spherical_wlc_reduced_hessian,
    scan_chapter6_spherical_wlc_coexistence_bracket,
    solve_chapter6_spherical_wlc_coexistence,
)


@pytest.fixture(scope="module")
def degree_four_basis():
    return chapter6_real_apolar_wlc_basis(
        4,
        chapter6_full_sphere_quadrature(20, 48),
    )


@pytest.fixture(scope="module")
def degree_four_mixed_competition(degree_four_basis):
    return classify_chapter6_spherical_wlc_competing_roots(
        basis=degree_four_basis,
        molecular_density=2.26104370,
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
        perturbation_size=2e-4,
        curvature_tolerance=2e-4,
    )


@pytest.fixture(scope="module")
def degree_four_mixed_coexistence(degree_four_basis):
    scan = scan_chapter6_spherical_wlc_coexistence_bracket(
        basis=degree_four_basis,
        nematic_molecular_densities=np.array([2.3, 2.1]),
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
    )
    assert scan.pressure_bracket_found
    return solve_chapter6_spherical_wlc_coexistence(
        scan=scan,
        coexistence_tolerance=2e-8,
        phase_tolerance=1e-9,
        phase_max_iterations=100,
        coexistence_max_iterations=60,
    )


def aligned_ordered_source(competition):
    orders = competition.preferred_root.result.state.basis.mode_orders[1:]
    candidates = []
    for index in competition.stationary_indices:
        state = competition.roots[index].result.state
        if state.second_rank_order_norm <= 0.2:
            continue
        nonaxisymmetric_norm = np.linalg.norm(
            state.field_coefficients[orders != 0]
        )
        candidates.append((nonaxisymmetric_norm, index))
    return competition.roots[min(candidates)[1]].result


def fake_closed_atlas():
    controls = CombinedInteractionControls(0.7, 0.4)
    coexistence_result = SimpleNamespace(
        multiplier_residual=1e-10,
        pressure_residual=2e-10,
        nematic_order_parameter=0.7,
        sampled_preferred=True,
        isotropic=SimpleNamespace(
            state=SimpleNamespace(target_molecular_density=1.6)
        ),
        nematic=SimpleNamespace(
            result=SimpleNamespace(
                state=SimpleNamespace(target_molecular_density=2.7)
            )
        ),
    )
    coexistence = SimpleNamespace(
        coexistence_closed=True,
        root=SimpleNamespace(result=coexistence_result),
        isotropic_mechanical=SimpleNamespace(fine_derivative=1.2),
        nematic=SimpleNamespace(
            fine_angular=SimpleNamespace(minimum_nongoldstone_curvature=0.25),
            angular_step_difference=1e-7,
            mechanical=SimpleNamespace(fine_derivative=0.9),
        ),
    )
    return CombinedInteractionAtlas(
        rows=(
            CombinedAtlasRow(
                maximum_degree=4,
                controls=controls,
                label=StabilityLabel.CANDIDATE_COEXISTENCE,
                isotropic_spinodal_bracket=CombinedSpinodalBracket(
                    controls=controls,
                    lower_density=1.0,
                    upper_density=1.5,
                    lower_curvature=0.1,
                    upper_curvature=-0.1,
                    bracket_found=True,
                ),
                coexistence=coexistence,
                isotropic_reference=SimpleNamespace(
                    molecular_density=0.5,
                    p2_curvature=0.3,
                    higher_degree_minimum=0.8,
                    hessian_step_difference=1e-8,
                    hessian_step_sign_consistent=True,
                    locally_stable=True,
                    softening=SimpleNamespace(
                        onsager_softening=0.2,
                        maier_saupe_softening=0.1,
                        maier_saupe_fraction=1.0 / 3.0,
                    ),
                ),
            ),
        ),
        finite_modal=True,
        cutoff_labels_agree=True,
    )


def fake_phase_source(density, pressure, ordered):
    state = SimpleNamespace(
        basis=object(),
        beta=1.0,
        stacking_energy=0.3,
        geometry=object(),
        propagator=SimpleNamespace(persistence_length=10.0),
        maier_saupe_strength=0.4,
        target_molecular_density=float(density),
        virial_osmotic_pressure=float(pressure),
        second_rank_order_norm=0.5 if ordered else 0.0,
    )
    return SimpleNamespace(state=state)


def test_mechanism_softening_uses_paired_ablations():
    result = evaluate_mechanism_softening(
        combined_curvature=0.2,
        onsager_ablated_curvature=0.5,
        maier_saupe_ablated_curvature=0.3,
    )

    assert result.onsager_softening == pytest.approx(0.3)
    assert result.maier_saupe_softening == pytest.approx(0.1)
    assert result.maier_saupe_fraction == pytest.approx(0.25)

    null = evaluate_mechanism_softening(
        combined_curvature=0.7,
        onsager_ablated_curvature=0.7,
        maier_saupe_ablated_curvature=0.7,
    )
    assert math.isnan(null.maier_saupe_fraction)


def test_interaction_controls_require_finite_nonnegative_values():
    controls = CombinedInteractionControls(
        onsager_scale=0.7,
        maier_saupe_strength=0.4,
    )
    assert controls.onsager_scale == 0.7
    assert controls.maier_saupe_strength == 0.4

    with pytest.raises(ValueError, match="finite and nonnegative"):
        CombinedInteractionControls(-0.1, 0.4)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        CombinedInteractionControls(0.7, math.inf)


def test_isotropic_stability_reports_all_even_degree_blocks(degree_four_basis):
    point = evaluate_combined_isotropic_stability(
        basis=degree_four_basis,
        molecular_density=1.0,
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert point.degrees == (2, 4)
    assert point.minimum_curvatures.shape == (2,)
    assert point.p2_curvature == point.minimum_curvatures[0]
    assert np.isfinite(point.higher_degree_minimum)
    assert point.hessian_step_sign_consistent
    assert point.softening.onsager_softening >= 0.0
    assert point.softening.maier_saupe_softening >= 0.0
    assert point.source.max_abs_residual < 1e-10
    assert not point.minimum_curvatures.flags.writeable


def test_isotropic_representative_curvatures_match_complete_hessian(
    degree_four_basis,
):
    source, degrees, representative = (
        combined_stability._evaluate_isotropic_representative_curvatures(
            basis=degree_four_basis,
            molecular_density=1.0,
            controls=CombinedInteractionControls(0.7, 0.4),
            perturbation_size=1e-4,
            beta=1.0,
            stacking_energy=0.3,
            persistence_length=10.0,
        )
    )
    complete = evaluate_chapter6_spherical_wlc_reduced_hessian(
        source,
        perturbation_size=1e-4,
    )
    mode_degrees = degree_four_basis.mode_degrees[1:]
    complete_minima = np.array(
        [
            np.min(
                np.linalg.eigvalsh(
                    complete.reduced_hessian[
                        np.ix_(mode_degrees == degree, mode_degrees == degree)
                    ]
                )
            )
            for degree in degrees
        ]
    )

    assert np.allclose(representative, complete_minima, rtol=0.0, atol=1e-8)


def test_isotropic_curvature_family_reuses_one_wlc_response(degree_four_basis):
    controls = CombinedInteractionControls(0.7, 0.4)
    _, degrees, combined, no_onsager, no_meanfield = (
        combined_stability._evaluate_isotropic_curvature_family(
            basis=degree_four_basis,
            molecular_density=1.0,
            controls=controls,
            perturbation_size=1e-4,
            beta=1.0,
            stacking_energy=0.3,
            persistence_length=10.0,
        )
    )
    expected = []
    for ablated in (
        controls,
        CombinedInteractionControls(0.0, 0.4),
        CombinedInteractionControls(0.7, 0.0),
    ):
        _, expected_degrees, curvatures = (
            combined_stability._evaluate_isotropic_representative_curvatures(
                basis=degree_four_basis,
                molecular_density=1.0,
                controls=ablated,
                perturbation_size=1e-4,
                beta=1.0,
                stacking_energy=0.3,
                persistence_length=10.0,
            )
        )
        assert expected_degrees == degrees
        expected.append(curvatures)

    for actual, reference in zip(
        (combined, no_onsager, no_meanfield),
        expected,
    ):
        assert np.allclose(actual, reference, rtol=0.0, atol=2e-10)


def test_spinodal_scan_requires_adjacent_positive_to_nonpositive_crossing(
    monkeypatch,
):
    samples = iter((0.4, 0.1, -0.2))
    monkeypatch.setattr(
        combined_stability,
        "evaluate_combined_isotropic_stability",
        lambda **kwargs: SimpleNamespace(
            p2_curvature=next(samples),
            higher_degree_minimum=1.0,
        ),
    )

    result = scan_combined_isotropic_spinodal(
        basis=object(),
        molecular_densities=np.array([1.0, 1.5, 2.0]),
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert result.bracket_found
    assert result.lower_density == 1.5
    assert result.upper_density == 2.0
    assert result.lower_curvature == 0.1
    assert result.upper_curvature == -0.2
    assert not result.higher_mode_preempted


def test_spinodal_scan_flags_a_higher_mode_that_turns_negative_first(monkeypatch):
    samples = iter(((0.4, 0.2), (0.1, -0.05), (-0.2, -0.1)))

    def evaluator(**kwargs):
        p2, higher = next(samples)
        return SimpleNamespace(
            p2_curvature=p2,
            higher_degree_minimum=higher,
        )

    monkeypatch.setattr(
        combined_stability,
        "evaluate_combined_isotropic_stability",
        evaluator,
    )
    result = scan_combined_isotropic_spinodal(
        basis=object(),
        molecular_densities=np.array([1.0, 1.5, 2.0]),
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert result.bracket_found
    assert result.higher_mode_preempted
    assert result.minimum_sampled_higher_curvature == -0.1


@pytest.mark.parametrize(
    ("controls", "zero_channel"),
    (
        (CombinedInteractionControls(0.0, 0.0), "both"),
        (CombinedInteractionControls(0.7, 0.0), "meanfield"),
        (CombinedInteractionControls(0.0, 0.4), "onsager"),
        (CombinedInteractionControls(0.7, 0.4), "neither"),
    ),
)
def test_isotropic_mechanism_endpoints_do_not_invent_missing_channels(
    degree_four_basis,
    controls,
    zero_channel,
):
    point = evaluate_combined_isotropic_stability(
        basis=degree_four_basis,
        molecular_density=1.0,
        controls=controls,
    )

    tolerance = 2e-7
    if zero_channel in ("both", "onsager"):
        assert abs(point.softening.onsager_softening) < tolerance
    if zero_channel in ("both", "meanfield"):
        assert abs(point.softening.maier_saupe_softening) < tolerance
    if zero_channel == "neither":
        assert point.softening.onsager_softening > 0.0
        assert point.softening.maier_saupe_softening > 0.0


def test_higher_degree_instability_overrides_positive_p2(monkeypatch):
    calls = 0

    def fake_blocks(*args, **kwargs):
        nonlocal calls
        calls += 1
        return (
            SimpleNamespace(max_abs_residual=0.0),
            (2, 4),
            np.array([0.3, -0.1]),
            np.array([0.5, -0.1]),
            np.array([0.4, -0.1]),
        )

    monkeypatch.setattr(
        combined_stability,
        "_evaluate_isotropic_curvature_family",
        fake_blocks,
    )
    point = evaluate_combined_isotropic_stability(
        basis=object(),
        molecular_density=1.0,
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert calls == 2
    assert point.p2_curvature > 0.0
    assert point.higher_degree_minimum < 0.0
    assert not point.locally_stable


def test_centered_pressure_derivative_refines_on_same_branch(monkeypatch):
    source = fake_phase_source(density=2.0, pressure=4.0, ordered=True)
    monkeypatch.setattr(
        combined_stability,
        "_resolve_same_branch",
        lambda source, density, order_threshold: (
            fake_phase_source(density=density, pressure=density**2, ordered=True),
            0.0,
        ),
    )

    result = evaluate_combined_mechanical_stability(source)

    assert result.coarse_derivative == pytest.approx(4.0, rel=1e-6)
    assert result.fine_derivative == pytest.approx(4.0, rel=1e-6)
    assert result.maximum_signature_step == 0.0
    assert result.mechanically_stable


def test_negative_pressure_derivative_is_mechanically_unstable(monkeypatch):
    source = fake_phase_source(density=2.0, pressure=-4.0, ordered=True)
    monkeypatch.setattr(
        combined_stability,
        "_resolve_same_branch",
        lambda source, density, order_threshold: (
            fake_phase_source(density=density, pressure=-(density**2), ordered=True),
            0.0,
        ),
    )

    result = evaluate_combined_mechanical_stability(source)

    assert result.coarse_derivative < 0.0
    assert result.fine_derivative < 0.0
    assert result.step_sign_consistent
    assert not result.mechanically_stable


def test_mixed_ordered_root_has_positive_refined_compressibility(
    degree_four_mixed_competition,
):
    source = aligned_ordered_source(degree_four_mixed_competition)

    result = evaluate_combined_mechanical_stability(source)

    assert result.coarse_derivative > 0.0
    assert result.fine_derivative > 0.0
    assert result.step_sign_consistent
    assert result.maximum_signature_step < 0.01
    assert result.mechanically_stable


def test_mixed_ordered_root_closes_goldstone_quotient_at_both_steps(
    degree_four_mixed_competition,
):
    source = aligned_ordered_source(degree_four_mixed_competition)

    result = evaluate_combined_ordered_stability(source)

    assert result.coarse_angular.minimum_nongoldstone_curvature > 0.1
    assert result.fine_angular.minimum_nongoldstone_curvature > 0.1
    assert result.angular_step_difference < 2e-5
    assert result.angular_stable
    assert result.mechanical.mechanically_stable


def test_physical_negative_angular_mode_is_not_discarded(monkeypatch):
    source = fake_phase_source(density=2.0, pressure=4.0, ordered=True)
    certificates = iter(
        (
            SimpleNamespace(
                minimum_nongoldstone_curvature=-1e-3,
                locally_stable=False,
            ),
            SimpleNamespace(
                minimum_nongoldstone_curvature=-1.1e-3,
                locally_stable=False,
            ),
        )
    )
    monkeypatch.setattr(
        combined_stability,
        "evaluate_chapter6_spherical_wlc_axisymmetric_stability",
        lambda source, perturbation_size: next(certificates),
    )
    monkeypatch.setattr(
        combined_stability,
        "evaluate_combined_mechanical_stability",
        lambda source: SimpleNamespace(mechanically_stable=True),
    )

    result = evaluate_combined_ordered_stability(
        source,
        angular_drift_tolerance=2e-4,
    )

    assert result.angular_step_difference == pytest.approx(1e-4)
    assert not result.angular_stable


def test_coexistence_requires_both_stable_endpoints():
    assert classify_coexistence_gates(
        residual_closed=True,
        tails_normalizable=True,
        isotropic_angular_stable=True,
        isotropic_mechanical_stable=True,
        nematic_angular_stable=True,
        nematic_mechanical_stable=True,
    )
    assert not classify_coexistence_gates(
        residual_closed=True,
        tails_normalizable=True,
        isotropic_angular_stable=True,
        isotropic_mechanical_stable=False,
        nematic_angular_stable=True,
        nematic_mechanical_stable=True,
    )


def test_atlas_records_keep_broad_claims_false():
    controls = CombinedInteractionControls(0.7, 0.4)
    bracket = CombinedSpinodalBracket(
        controls=controls,
        lower_density=1.0,
        upper_density=1.5,
        lower_curvature=0.1,
        upper_curvature=-0.1,
        bracket_found=True,
    )
    row = CombinedAtlasRow(
        maximum_degree=4,
        controls=controls,
        label=StabilityLabel.LOCALLY_STABLE_NEMATIC,
        isotropic_spinodal_bracket=bracket,
        coexistence=None,
    )
    atlas = CombinedInteractionAtlas(
        rows=(row,),
        finite_modal=True,
        cutoff_labels_agree=True,
    )

    assert atlas.finite_modal
    assert not atlas.continuum_full_sphere
    assert not atlas.finite_wavevector_stability
    assert not atlas.global_phase_selection
    assert not row.global_phase_selection


def test_coexistence_evaluator_rechecks_both_endpoints(monkeypatch):
    isotropic_source = fake_phase_source(density=1.6, pressure=1.0, ordered=False)
    nematic_source = fake_phase_source(density=2.7, pressure=1.0, ordered=True)
    root = SimpleNamespace(
        converged=True,
        result=SimpleNamespace(
            max_abs_residual=1e-10,
            tails_normalizable=True,
            sampled_preferred=False,
            tested_local_minimum=False,
            isotropic=isotropic_source,
            nematic=SimpleNamespace(result=nematic_source),
        ),
    )
    calls = []
    monkeypatch.setattr(
        combined_stability,
        "evaluate_combined_isotropic_stability",
        lambda **kwargs: calls.append("isotropic-angular")
        or SimpleNamespace(locally_stable=True),
    )
    monkeypatch.setattr(
        combined_stability,
        "_canonical_axisymmetric_source",
        lambda source: source,
    )
    mechanical = iter(
        (
            SimpleNamespace(mechanically_stable=True),
            SimpleNamespace(mechanically_stable=True),
        )
    )
    monkeypatch.setattr(
        combined_stability,
        "evaluate_combined_mechanical_stability",
        lambda source: calls.append("mechanical") or next(mechanical),
    )
    monkeypatch.setattr(
        combined_stability,
        "evaluate_combined_ordered_stability",
        lambda source: calls.append("nematic-angular")
        or SimpleNamespace(
            angular_stable=True,
            mechanical=SimpleNamespace(mechanically_stable=True),
        ),
    )

    result = evaluate_combined_coexistence_stability(
        root=root,
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert calls == ["isotropic-angular", "mechanical", "nematic-angular"]
    assert result.coexistence_closed


def test_degree_four_mixed_coexistence_has_two_stable_endpoints(
    degree_four_mixed_coexistence,
):
    result = evaluate_combined_coexistence_stability(
        root=degree_four_mixed_coexistence,
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert result.root.result.max_abs_residual < 2e-8
    assert result.isotropic.locally_stable
    assert result.isotropic_mechanical.mechanically_stable
    assert result.nematic.angular_stable
    assert result.nematic.mechanical.mechanically_stable
    assert result.coexistence_closed


def test_atlas_assembles_full_control_product_and_fails_closed_on_cutoff_drift():
    calls = []

    def row_evaluator(maximum_degree, controls, molecular_densities):
        calls.append(
            (
                maximum_degree,
                controls.onsager_scale,
                controls.maier_saupe_strength,
            )
        )
        label = StabilityLabel.STABLE_ISOTROPIC
        if maximum_degree == 12 and controls == CombinedInteractionControls(0.7, 0.4):
            label = StabilityLabel.LOCALLY_STABLE_NEMATIC
        return CombinedAtlasRow(
            maximum_degree=maximum_degree,
            controls=controls,
            label=label,
            isotropic_spinodal_bracket=CombinedSpinodalBracket(
                controls=controls,
                lower_density=math.nan,
                upper_density=math.nan,
                lower_curvature=math.nan,
                upper_curvature=math.nan,
                bracket_found=False,
            ),
            coexistence=None,
        )

    atlas = evaluate_combined_interaction_atlas(
        maximum_degrees=(8, 12),
        onsager_scales=(0.0, 0.35, 0.7),
        maier_saupe_strengths=(0.0, 0.2, 0.4),
        molecular_densities=np.array([0.5, 1.0]),
        row_evaluator=row_evaluator,
    )

    assert len(calls) == 18
    assert len(set(calls)) == 18
    assert not atlas.cutoff_labels_agree
    conflicting = [
        row
        for row in atlas.rows
        if row.controls == CombinedInteractionControls(0.7, 0.4)
    ]
    assert {row.label for row in conflicting} == {StabilityLabel.UNRESOLVED}


def test_checker_smoke_is_truthful(capsys):
    status = combined_checker.main(
        ["--mode", "smoke"],
        atlas_evaluator=lambda **kwargs: fake_closed_atlas(),
    )
    output = capsys.readouterr().out

    assert status == 0
    assert "authoritative_atlas=SKIPPED/NOT RUN" in output
    assert "global_phase_selection=OPEN/NOT PROVED" in output
    assert output.splitlines()[-1] == "check=passed: smoke validation only"


def test_checker_full_writes_stable_json_and_csv_schema(tmp_path):
    json_path = tmp_path / "atlas.json"
    csv_path = tmp_path / "atlas.csv"

    status = combined_checker.main(
        [
            "--mode",
            "full",
            "--json",
            str(json_path),
            "--csv",
            str(csv_path),
        ],
        atlas_evaluator=lambda **kwargs: fake_closed_atlas(),
    )
    payload = json.loads(json_path.read_text())

    assert status == 0
    assert payload["schema_version"] == 1
    assert payload["model"]["beta"] == 1.0
    assert payload["claims"]["global_phase_selection"] is False
    assert payload["rows"][0]["label"] == "candidate_coexistence"
    assert payload["rows"][0]["p2_curvature"] == 0.3
    assert payload["rows"][0]["maier_saupe_fraction"] == pytest.approx(1.0 / 3.0)
    assert payload["rows"][0]["coexistence_isotropic_density"] == 1.6
    assert payload["rows"][0]["coexistence_nematic_density"] == 2.7
    assert payload["rows"][0]["nematic_minimum_curvature"] == 0.25
    assert csv_path.read_text().splitlines()[0].startswith("maximum_degree,")


def test_full_mixed_row_attaches_authoritative_stable_coexistence(monkeypatch):
    controls = CombinedInteractionControls(0.7, 0.4)
    point = SimpleNamespace(locally_stable=True)
    coexistence = SimpleNamespace(coexistence_closed=True)
    monkeypatch.setattr(combined_checker, "_basis", lambda degree: object())
    monkeypatch.setattr(
        combined_checker,
        "scan_combined_isotropic_spinodal",
        lambda **kwargs: CombinedSpinodalBracket(
            controls=controls,
            lower_density=2.0,
            upper_density=3.0,
            lower_curvature=0.1,
            upper_curvature=-0.1,
            bracket_found=True,
        ),
    )
    monkeypatch.setattr(
        combined_checker,
        "evaluate_combined_isotropic_stability",
        lambda **kwargs: point,
    )
    monkeypatch.setattr(
        combined_checker,
        "_evaluate_authoritative_mixed_coexistence",
        lambda maximum_degree: coexistence,
        raising=False,
    )

    row = combined_checker._evaluate_isotropic_row(
        maximum_degree=4,
        controls=controls,
        molecular_densities=np.array([0.5, 1.0, 2.0]),
    )

    assert row.coexistence is coexistence
    assert row.label is StabilityLabel.CANDIDATE_COEXISTENCE
