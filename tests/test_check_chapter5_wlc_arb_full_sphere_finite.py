import numpy as np

from types import SimpleNamespace

from scripts import check_chapter5_wlc_arb_full_sphere_finite as checker


def _source(*, source_transferred: bool = False):
    block = SimpleNamespace(
        signed_order=0,
        field_indices=(0, 1),
        direction_count=3,
        maximum_interval_radius=1e-12,
        generator_cross_order_defect=1e-15,
        first_insertion_selection_defect=2e-15,
    )
    curvature = SimpleNamespace(
        signed_order=0,
        rotation_reduced_curvature_lower_bound=0.4,
        minimum_pivot_lower_bound=0.1,
        trace_rayleigh_remainder_upper=float("nan"),
        closed=True,
    )
    atlas = SimpleNamespace(
        maximum_degree=12,
        signed_order_count=1,
        total_direction_count=3,
        trial_lower_ratio=0.4,
        maximum_interval_radius=1e-12,
        maximum_selection_defect=2e-15,
        response_blocks=(block,),
        curvature_certificates=(curvature,),
        finite_center_rotation_reduced_atlas_certified=True,
        exact_stationary_source_transferred=source_transferred,
        exact_continuum_gaunt_transferred=False,
        continuum_high_tail_enclosed=False,
        continuum_coercivity=False,
        closed=True,
    )
    provenance = checker.evaluate_chapter5_wlc_arb_finite_provenance(
        source_cache_signature="a" * 64,
        source_maximum_degree=400,
        requested_maximum_degree=12,
        represented_maximum_degree=12,
        polar_quadrature_order=32,
        azimuthal_quadrature_order=96,
        precision_bits=128,
        signed_orders=tuple(range(-12, 13)),
    )
    atlas.signed_orders = provenance.signed_orders
    return checker.Chapter5WLCArbFiniteSource(
        atlas=atlas,
        provenance=provenance,
        mode_degrees=np.arange(13, dtype=int),
        source_cache_signature="a" * 64,
        source_maximum_degree=400,
        activity_closed=True,
        activity_residual=1e-12,
        projected_field_residual=1e-7,
        molecular_density=2.36,
        spectral_gap_lower=0.36,
    )


def test_checker_reports_finite_atlas_without_promoting_continuum(
    capsys,
):
    assert checker.main([], source_evaluator=_source) == 0

    output = capsys.readouterr().out
    assert "finite_center_rotation_reduced_atlas_certified=true" in output
    assert "exact_stationary_source_transferred=false" in output
    assert "exact_continuum_gaunt_transferred=false" in output
    assert "continuum_high_tail_enclosed=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed: finite full-sphere Arb atlas certified" in output


def test_checker_fails_closed_if_claim_boundary_is_promoted(capsys):
    def promoted():
        return _source(source_transferred=True)

    assert checker.main([], source_evaluator=promoted) == 1

    output = capsys.readouterr().out
    assert "first_failed_gate=claim_boundary" in output
