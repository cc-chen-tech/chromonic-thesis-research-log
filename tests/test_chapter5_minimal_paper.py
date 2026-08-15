from pathlib import Path
import importlib
import re
from types import SimpleNamespace

import pytest

from scripts import build_chapter5_minimal_paper as builder
from scripts.build_chapter5_minimal_paper import (
    parse_bifurcation_output,
    parse_fractionation_output,
    parse_parent_branch_output,
    parse_rigid_output,
    render_paper_artifacts,
    validate_branch_certificate_output,
    validate_common_tangent_output,
    validate_distinct_high_center_output,
    validate_q0_continuum_output,
    validate_wavevector_identifiability_output,
)


BIFURCATION_OUTPUT = """\
lp rho_spinodal ratio mean_length chi_bar p2_gain rho_high_stiffness relative_asymptotic_error leading_degree
3 2.4 0.4 1.7 1.2 1 2.3 -0.04 2
10 2.0 0.5 2.0 1.5 1 1.95 -0.025 2
lp Lmax rho_spinodal relative_to_infinite
rigid_rho=1.78505624826 rigid_mean=1.92756059684
leading_p2=true
spinodal_residuals_closed=true
length_cutoff_closed=true
rigid_equation_closed=true
check=passed
"""


FRACTIONATION_OUTPUT = """\
parent_lp parent_degree parent_rho0 parent_rho_I parent_rho_N phi_I phi_N reconstructed_parent parent_S_N parent_mean_I parent_mean_N parent_tail_I parent_tail_N parent_phase_residual parent_multiplier_residual parent_pressure_residual parent_lever_residual parent_unified_residual parent_modal_error parent_crossing parent_status
10 20 2 1.9 2.4 0.8 0.2 2 0.61 2.0 2.8 0.5 0.3 1e-9 1e-12 1e-6 0 1e-6 1e-5 isotropic_to_nematic chapter5_wlc_infinite_parent_branch_point_closed
30 28 2 1.8 2.5 0.714285714286 0.285714285714 2 0.73 2.1 4.0 0.4 0.2 2e-9 2e-12 2e-6 0 2e-6 2e-5 isotropic_to_nematic chapter5_wlc_infinite_parent_branch_point_closed
lp degree rho_I rho_N mean_I mean_N mean_ratio tail_I tail_N relative_tail sampled_crossover spectral_crossover predicted_crossover sampled_over_mean spectral_over_mean modal_error fractionation_modal_error crossing reconstruction
10 20 1.9 2.4 2.0 2.8 1.4 -0.5 -0.3 0.2 4 3.8 4.1 1.4 1.35 1e-5 2e-5 isotropic_to_nematic 1e-12
30 28 1.8 2.5 2.1 4.0 1.9 -0.4 -0.2 0.2 5 4.5 4.8 1.25 1.125 2e-5 3e-5 isotropic_to_nematic 2e-12
window=100_to_300 mean_ratio_power=0.5 power_error=0 left_tail_error=0.1 right_tail_error=0.05 status=closed
finite_roots=true
tails_normalizable=true
physical_crossings=true
modal_cutoff_converged=true
fractionation_modal_converged=true
reconstruction_closed=true
relative_enrichment=true
crossover_scale_separation=true
mean_ratio_exponent=true
exponent_improvement=true
relative_tail_approach=true
parent_branch_closed=true
prefactors_converged=false
check=passed: mean-ratio exponent converged; crossover scale separation verified
"""


RIGID_OUTPUT = """\
lp degree rho_I rho_N mean_N S_N delta modal_error rho_scaled mean_scaled delta_scaled defect_scaled delta_mean crossing
10 18 1.9 2.3 2.7 0.60 0.31 2e-4 1.45 0.85 0.98 1.1 0.84 isotropic_to_nematic
10 20 1.9 2.4 2.8 0.61 0.30 1e-5 1.51 0.89 0.95 1.0 0.84 isotropic_to_nematic
30 26 1.8 2.6 3.8 0.72 0.22 2e-4 1.32 0.69 1.20 0.9 0.84 isotropic_to_nematic
30 28 1.8 2.7 4.0 0.73 0.20 2e-5 1.37 0.73 1.10 0.85 0.80 isotropic_to_nematic
window=100_to_300 density_power=0.2 mean_power=0.5 delta_power=-0.5 defect_power=-0.8 status=closed
finite_roots=true
tails_normalizable=true
physical_crossings=true
modal_cutoff_converged=true
high_window_exponents=true
exponent_improvement=true
pointwise_regularization=true
prescribed_angular_schedule_grows=true
prefactors_converged=false
check=passed: exponents converged; prefactors remain preasymptotic
"""


COMMON_TANGENT_OUTPUT = """\
stable_jacobian_min_singular_value=0.2
stable_jacobian_condition_number=12
constrained_p2_mode_response=-0.3
constrained_modes_closed=true
stable_jacobian_invertible=true
constrained_p2_response_nonzero=true
amplitude_stationary=true
multiplier_equal=true
pressure_equal=true
common_tangent_closed=true
tails_normalizable=true
check=passed
"""


BRANCH_CERTIFICATE_OUTPUT = """\
lp degree residual sigma_min condition jacobian_step_error angular_error tail_I_gap tail_N_gap certified
10 20 1e-6 0.03 300 1e-8 1e-4 0.7 0.3 true
300 62 1e-5 0.01 10000 2e-7 2e-5 0.9 0.08 true
atlas_minimum_overlap=0.04
atlas_uncovered_intervals=0
atlas_geometric_coverage_complete=true
atlas_neighborhood_radii_certified=false
bounded_multistart_candidates=1
bounded_physical_candidates=1
bounded_search_coordinate_box=rho_I:[1,2.2],rho_N:[2,3.5],w2:[-3,-0.05],higher_w:[-1,1],lambda:[0.05,5]
bounded_physical_filter=S_N:[0.3,0.999),tail_gap:[0.02,inf)
bounded_unresolved_cells=1
bounded_extra_branches=unavailable
bounded_status=interval_extension_unavailable
convex_hull_status=convex_hull_coverage_incomplete
finite_roots=true
local_points_certified=true
sampled_atlas_geometrically_covered=true
uniform_local_uniqueness=false
local_claim_fail_closed=true
bounded_multistart_finds_physical_candidates=true
bounded_arithmetic=float64_diagnostic
bounded_distinct_branch_count_available=false
bounded_interval_extension_available=false
bounded_global_uniqueness=false
bounded_claim_fail_closed=true
check=passed: sampled local roots certified; uniform and bounded claims fail closed
"""


Q0_CONTINUUM_OUTPUT = """\
finite_q0_rows_closed=true
missing_enclosures=finite_interval,source,high_tail,low_block,goldstone_quotient
continuum_q0_coercivity=false
continuum_status=continuum_coercivity_open
check=passed: Chapter 5 q=0 finite Fredholm rows closed; continuum open
"""


WAVEVECTOR_OUTPUT = """\
same_q_zero_hessian=true
gaussian_extension_stable_all_q=true
slab_extension_negative_mode=true
parallel_perpendicular_oblique_scanned=true
missing_kernel_fails_closed=true
finite_q_stability_identified=false
check=passed: finite-q stability is not identified by the homogeneous model
"""


DISTINCT_HIGH_CENTER_OUTPUT = """\
high_degrees=14,16
completed_directions=21/21
every_direction_jet_closed=true
exact_infinite_length=true
prerequisite_same_high_sectors_closed=true
distinct_high_frobenius_upper=0.00105655403034674
distinct_high_sector_target=46.5
distinct_high_sector_certified=true
only_p14_p16_pair_enclosed=true
uniform_all_degree_comparison=false
full_p2468_ball_enclosed=false
continuum_source_enclosed=false
continuum_coercivity=false
check=passed: exact-in-length P14/P16 distinct-high center sector certified
"""


def test_production_grid_rejects_duplicate_or_wrong_persistence_points():
    expected = builder.CHAPTER5_COEXISTENCE_PERSISTENCE_GRID
    valid = [SimpleNamespace(persistence_length=value) for value in expected]
    duplicate = valid[:-1] + [SimpleNamespace(persistence_length=expected[-2])]
    wrong = valid[:-1] + [SimpleNamespace(persistence_length=250.0)]

    builder._require_production_persistence_grid(valid, "valid")
    with pytest.raises(ValueError, match="persistence grid"):
        builder._require_production_persistence_grid(duplicate, "duplicate")
    with pytest.raises(ValueError, match="persistence grid"):
        builder._require_production_persistence_grid(wrong, "wrong")


def test_default_production_target_rejects_short_injected_transcripts(tmp_path):
    outputs = {
        "bifurcation": BIFURCATION_OUTPUT,
        "fractionation": FRACTIONATION_OUTPUT,
        "rigid": RIGID_OUTPUT,
        "common-tangent": COMMON_TANGENT_OUTPUT,
        "branch-certificate": BRANCH_CERTIFICATE_OUTPUT,
        "q0-continuum": Q0_CONTINUUM_OUTPUT,
        "wavevector": WAVEVECTOR_OUTPUT,
        "distinct-high-center": DISTINCT_HIGH_CENTER_OUTPUT,
    }
    arguments = ["--check"]
    for label, output in outputs.items():
        path = tmp_path / f"{label}.txt"
        path.write_text(output, encoding="utf-8")
        arguments.extend([f"--{label}-output", str(path)])

    with pytest.raises(ValueError, match="production endpoint counts"):
        builder.main(arguments)


def test_parse_authoritative_chapter5_outputs():
    spinodal = parse_bifurcation_output(BIFURCATION_OUTPUT)
    fractionation = parse_fractionation_output(FRACTIONATION_OUTPUT)
    parent_branch = parse_parent_branch_output(FRACTIONATION_OUTPUT)
    rigid = parse_rigid_output(RIGID_OUTPUT)
    validate_common_tangent_output(COMMON_TANGENT_OUTPUT)
    validate_branch_certificate_output(BRANCH_CERTIFICATE_OUTPUT)
    validate_q0_continuum_output(Q0_CONTINUUM_OUTPUT)
    validate_wavevector_identifiability_output(WAVEVECTOR_OUTPUT)
    validate_distinct_high_center_output(DISTINCT_HIGH_CENTER_OUTPUT)

    assert [row.persistence_length for row in spinodal] == [3.0, 10.0]
    assert all(row.leading_degree == 2 for row in spinodal)
    assert all(row.rigid_limit_density == pytest.approx(1.78505624826) for row in spinodal)
    assert [row.mean_length_ratio for row in fractionation] == [1.4, 1.9]
    assert all(row.relative_tail_exponent > 0.0 for row in fractionation)
    assert [row.nematic_fraction for row in parent_branch] == pytest.approx(
        [0.2, 2.0 / 7.0]
    )
    assert all(row.reconstructed_parent_density == pytest.approx(2.0) for row in parent_branch)
    assert [(row.persistence_length, row.maximum_degree) for row in rigid] == [
        (10.0, 20),
        (30.0, 28),
    ]
    assert all(row.tail_gap > 0.0 for row in rigid)


def test_distinct_high_center_output_requires_the_locked_pair_and_open_boundaries():
    validate_distinct_high_center_output(DISTINCT_HIGH_CENTER_OUTPUT)

    for broken in (
        DISTINCT_HIGH_CENTER_OUTPUT.replace("high_degrees=14,16", "high_degrees=14,18"),
        DISTINCT_HIGH_CENTER_OUTPUT.replace(
            "completed_directions=21/21",
            "completed_directions=20/21",
        ),
        DISTINCT_HIGH_CENTER_OUTPUT.replace(
            "uniform_all_degree_comparison=false",
            "uniform_all_degree_comparison=true",
        ),
        DISTINCT_HIGH_CENTER_OUTPUT.replace(
            "distinct_high_frobenius_upper=0.00105655403034674",
            "distinct_high_frobenius_upper=50",
        ),
    ):
        with pytest.raises(ValueError):
            validate_distinct_high_center_output(broken)


def test_checker_runner_forwards_required_production_mode(monkeypatch):
    commands = []

    def fake_run(command, **kwargs):
        commands.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="production-output", stderr="")

    monkeypatch.setattr(builder.subprocess, "run", fake_run)

    assert (
        builder._run_checker(
            "check_chapter5_wlc_p14_p16_distinct_center.py",
            "--mode",
            "full",
        )
        == "production-output"
    )
    assert commands[0][0][-2:] == ["--mode", "full"]


@pytest.mark.parametrize(
    "broken",
    (
        COMMON_TANGENT_OUTPUT.replace(
            "stable_jacobian_invertible=true\n",
            "",
        ),
        COMMON_TANGENT_OUTPUT.replace(
            "stable_jacobian_min_singular_value=0.2",
            "stable_jacobian_min_singular_value=0",
        ),
        COMMON_TANGENT_OUTPUT.replace(
            "constrained_p2_mode_response=-0.3",
            "constrained_p2_mode_response=0",
        ),
    ),
)
def test_common_tangent_gate_fails_closed(broken):
    with pytest.raises(ValueError):
        validate_common_tangent_output(broken)


@pytest.mark.parametrize(
    "broken",
    (
        BRANCH_CERTIFICATE_OUTPUT.replace("local_claim_fail_closed=true\n", ""),
        BRANCH_CERTIFICATE_OUTPUT.replace(
            "bounded_global_uniqueness=false",
            "bounded_global_uniqueness=true",
        ),
        BRANCH_CERTIFICATE_OUTPUT.replace(
            "bounded_search_coordinate_box=",
            "bounded_search_box_drifted=",
        ),
        BRANCH_CERTIFICATE_OUTPUT.replace(
            "bounded_extra_branches=unavailable",
            "bounded_extra_branches=false",
        ),
        BRANCH_CERTIFICATE_OUTPUT.replace(" 0.03 300 ", " 0 300 ", 1),
        BRANCH_CERTIFICATE_OUTPUT.replace(" true\n", " false\n", 1),
    ),
)
def test_branch_certificate_gate_fails_closed(broken):
    with pytest.raises(ValueError):
        validate_branch_certificate_output(broken)


@pytest.mark.parametrize(
    ("validator", "text", "marker"),
    (
        (
            validate_q0_continuum_output,
            Q0_CONTINUUM_OUTPUT,
            "continuum_q0_coercivity=false",
        ),
        (
            validate_wavevector_identifiability_output,
            WAVEVECTOR_OUTPUT,
            "finite_q_stability_identified=false",
        ),
    ),
)
def test_new_stability_gates_fail_closed(validator, text, marker):
    with pytest.raises(ValueError, match="pass gate"):
        validator(text.replace(marker + "\n", ""))


@pytest.mark.parametrize(
    ("parser", "text", "message"),
    [
        (
            parse_bifurcation_output,
            BIFURCATION_OUTPUT.replace("check=passed", "check=failed"),
            "pass gate",
        ),
        (
            parse_fractionation_output,
            FRACTIONATION_OUTPUT.replace(" 0.2 4 ", " 0 4 ", 1),
            "tail enrichment",
        ),
        (
            parse_rigid_output,
            RIGID_OUTPUT.replace(" 0.30 1e-5 ", " 0 1e-5 ", 1),
            "tail gap",
        ),
    ],
)
def test_parse_authoritative_outputs_fails_closed(parser, text, message):
    with pytest.raises(ValueError, match=message):
        parser(text)


@pytest.mark.parametrize(
    ("broken", "message"),
    (
        (
            FRACTIONATION_OUTPUT.replace("parent_branch_closed=true\n", ""),
            "pass gate",
        ),
        (
            FRACTIONATION_OUTPUT.replace("10 20 2 1.9 2.4", "10 20 2 2.1 2.4"),
            "lever contract",
        ),
        (
            FRACTIONATION_OUTPUT.replace(" 0 1e-6 1e-5 isotropic", " 1e-4 1e-6 1e-5 isotropic", 1),
            "lever contract",
        ),
        (
            FRACTIONATION_OUTPUT.replace(" 1e-6 1e-5 isotropic", " 3e-5 1e-5 isotropic", 1),
            "lever contract",
        ),
    ),
)
def test_parent_branch_parser_fails_closed(broken, message):
    with pytest.raises(ValueError, match=message):
        parse_parent_branch_output(broken)


@pytest.mark.parametrize(
    ("parser", "text", "marker"),
    [
        (
            parse_fractionation_output,
            FRACTIONATION_OUTPUT,
            "exponent_improvement=true",
        ),
        (
            parse_fractionation_output,
            FRACTIONATION_OUTPUT,
            "relative_tail_approach=true",
        ),
        (
            parse_fractionation_output,
            FRACTIONATION_OUTPUT,
            "prefactors_converged=false",
        ),
        (
            parse_rigid_output,
            RIGID_OUTPUT,
            "prescribed_angular_schedule_grows=true",
        ),
        (
            parse_rigid_output,
            RIGID_OUTPUT,
            "prefactors_converged=false",
        ),
    ],
)
def test_parse_authoritative_outputs_require_every_gate(parser, text, marker):
    with pytest.raises(ValueError, match="pass gate"):
        parser(text.replace(marker + "\n", ""))


@pytest.mark.parametrize(
    ("parser", "text"),
    [
        (
            parse_fractionation_output,
            FRACTIONATION_OUTPUT.replace("isotropic_to_nematic", "garbage"),
        ),
        (
            parse_rigid_output,
            RIGID_OUTPUT.replace("isotropic_to_nematic", "garbage"),
        ),
    ],
)
def test_parse_authoritative_outputs_reject_nonphysical_crossing(parser, text):
    with pytest.raises(ValueError, match="transition direction"):
        parser(text)


@pytest.mark.parametrize(
    "module",
    (
        "scripts.check_chapter5_wlc_bifurcation",
        "scripts.check_chapter5_wlc_infinite_fractionation",
        "scripts.check_chapter5_wlc_infinite_rigid_limit",
        "scripts.check_chapter5_wlc_infinite_common_tangent",
        "scripts.check_chapter5_wlc_infinite_parent",
        "scripts.check_chapter5_wlc_branch_certificates",
        "scripts.check_chapter5_wlc_q0_fredholm",
        "scripts.check_chapter5_wlc_wavevector_identifiability",
    ),
)
def test_authoritative_checker_dependencies_import_from_tracked_package(module):
    importlib.import_module(module)


def test_rendered_paper_artifacts_are_deterministic(tmp_path):
    spinodal = parse_bifurcation_output(BIFURCATION_OUTPUT)
    fractionation = parse_fractionation_output(FRACTIONATION_OUTPUT)
    parent_branch = parse_parent_branch_output(FRACTIONATION_OUTPUT)
    rigid = parse_rigid_output(RIGID_OUTPUT)
    first = tmp_path / "first"
    second = tmp_path / "second"

    render_paper_artifacts(spinodal, fractionation, parent_branch, rigid, first)
    render_paper_artifacts(spinodal, fractionation, parent_branch, rigid, second)

    expected = (
        Path("data/spinodal.csv"),
        Path("data/fractionation.csv"),
        Path("data/parent-branch.csv"),
        Path("data/rigid-scaling.csv"),
        Path("figures/figure1-spinodal.svg"),
        Path("figures/figure2-fractionation.svg"),
        Path("figures/figure3-rigid-scaling.svg"),
    )
    for relative in expected:
        left = (first / relative).read_bytes()
        right = (second / relative).read_bytes()
        assert left == right
        assert not re.search(
            rb"(^|,)(?:nan|[+-]?inf)(?:,|$)",
            left.lower(),
            re.MULTILINE,
        )
        if relative.suffix == ".svg":
            assert left.startswith(b'<svg xmlns="http://www.w3.org/2000/svg"')
            assert b"Computed endpoints" in left
    assert b"rigid limit" in (
        first / "figures/figure1-spinodal.svg"
    ).read_bytes()
    assert "rigid_limit_density" in (
        first / "data/spinodal.csv"
    ).read_text(encoding="ascii").splitlines()[0]


def test_minimal_manuscript_contract_and_local_links():
    root = Path(__file__).resolve().parents[1]
    paper = root / "paper/chapter5-minimal"
    manuscript = (paper / "manuscript.md").read_text(encoding="utf-8")
    ledger = (paper / "claim-ledger.md").read_text(encoding="utf-8")
    readme = (paper / "README.md").read_text(encoding="utf-8")
    normalized_manuscript = " ".join(manuscript.split())

    central_sentence = (
        "Along the validated binodal where `Delta t>0`, nematic ordering in an "
        "equilibrium-polymerizing semiflexible chain fluid produces calculable "
        "long-chain enrichment; whenever a finite-persistence endpoint has a positive "
        "tail gap, flexibility cuts off rigid-chain orientational amplification, while "
        "the controlled rigid-limit balance recovers singular growth."
    )
    assert central_sentence in manuscript
    assert manuscript.count("## Proposition ") == 6
    assert "## Proposition A: Flexibility-Renormalized Ordering Threshold" in manuscript
    assert "## Proposition D: Finite-Amplitude Common-Tangent Reduction" in manuscript
    assert (
        "## Proposition E: Pointwise Nondegeneracy and Global-Certificate No-Go"
        in manuscript
    )
    assert (
        "## Proposition F: Angular-Continuum Gate and Spatial-Kernel No-Go"
        in manuscript
    )
    assert "## Proposition B: Exact-in-Length Fractionation Law" in manuscript
    assert "## Proposition C: Pointwise Regularization and Singular Rigid Limit" in manuscript
    assert "beta=1, J=0, d=1, U=0" in manuscript
    assert "The spinodal is not the binodal" in manuscript
    assert "partial_w Fbar_N" in manuscript
    assert "Chapter 6" in manuscript
    assert "conditional scalar Schur budget" in manuscript
    assert "| S3 |" in ledger
    assert "| S4 |" in ledger
    assert "L60-to-L200 operator transport" in ledger
    assert "preselected source-localized test box" in normalized_manuscript
    assert "componentwise correction localization remains open" in (
        normalized_manuscript
    )
    assert "symmetric radius-`0.0045` ball remains open" in normalized_manuscript

    forbidden = (
        "uniform nonlinear binodal theorem",
        "uniqueness for every persistence length",
        "converged rigid-limit prefactors",
        "continuum full-sphere theorem",
        "specific chromonic material prediction",
        "solvent/salt/counterion/crowding physics",
    )
    normalized_manuscript = re.sub(r"\s+", " ", manuscript)
    normalized_ledger = re.sub(r"\s+", " ", ledger)
    for phrase in forbidden:
        assert phrase in normalized_manuscript
        assert phrase in normalized_ledger

    links = re.findall(r"\[[^]]+\]\(([^)]+)\)", manuscript + "\n" + readme)
    local_links = [link.split("#", 1)[0] for link in links if "://" not in link]
    assert local_links
    for link in local_links:
        assert (paper / link).resolve().is_file(), link
