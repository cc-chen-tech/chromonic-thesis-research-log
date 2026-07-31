from dataclasses import replace

from scripts import check_chapter5_wlc_continuum_persistence_ift as checker


def test_smoke_checker_preserves_qualitative_claim_boundary(capsys):
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "nonzero_persistence_neighborhood_exists=false" in output
    assert "quantitative_half_width_certified=false" in output


def test_full_checker_rejects_a_quantitative_promotion_without_a_tube(capsys):
    row = replace(
        checker._smoke_row(),
        authoritative_root_evaluated=True,
        stationary_source_locally_analytic=True,
        reduced_common_tangent_locally_analytic=True,
        nonzero_persistence_neighborhood_exists=True,
        quantitative_half_width_certified=True,
        status="chapter5_wlc_continuum_persistence_ift_neighborhood_exists",
    )

    assert checker.main(["--mode", "full"], evaluator=lambda: row) == 1
    assert "first_failed_gate=qualitative_implicit_function_theorem" in (
        capsys.readouterr().out
    )
