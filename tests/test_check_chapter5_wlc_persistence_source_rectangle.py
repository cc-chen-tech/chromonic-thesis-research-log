from dataclasses import replace

from scripts import check_chapter5_wlc_persistence_source_rectangle as checker


def _row(**overrides):
    row = checker.Chapter5WLCPersistenceSourceRectangleRow(
        baseline_persistence_length=10.0,
        log_persistence_half_width=1e-5,
        persistence_length_lower=9.999900000499994,
        persistence_length_upper=10.000100000500004,
        target_density_radius=5e-6,
        low_response_upper=0.5761143375689813,
        high_response_upper=0.04012192957551959,
        low_residual_upper=1e-6,
        high_residual_upper=1e-4,
        source_locally_unique=True,
        source_rectangle_transferred=True,
        thermodynamic_transfer_enclosed=False,
        continuum_branch_tube_certified=False,
        authoritative_evidence_evaluated=True,
        status="chapter5_wlc_persistence_source_rectangle_transferred",
    )
    return replace(row, **overrides)


def test_full_checker_accepts_only_the_nonzero_source_rectangle(capsys):
    assert checker.main(["--mode", "full"], evaluator=lambda: _row()) == 0

    output = capsys.readouterr().out
    assert "source_rectangle_transferred=true" in output
    assert "thermodynamic_transfer_enclosed=false" in output
    assert "continuum_branch_tube_certified=false" in output
    assert "check=passed" in output


def test_full_checker_rejects_an_open_source_rectangle(capsys):
    assert checker.main(
        ["--mode", "full"],
        evaluator=lambda: _row(source_rectangle_transferred=False),
    ) == 1

    assert "check=failed:source_rectangle" in capsys.readouterr().out


def test_full_checker_rejects_a_promoted_thermodynamic_claim(capsys):
    assert checker.main(
        ["--mode", "full"],
        evaluator=lambda: _row(thermodynamic_transfer_enclosed=True),
    ) == 1

    assert "check=failed:claim_boundary" in capsys.readouterr().out


def test_full_checker_rejects_a_different_persistence_width(capsys):
    assert checker.main(
        ["--mode", "full"],
        evaluator=lambda: _row(log_persistence_half_width=2e-5),
    ) == 1

    assert "check=failed:configuration" in capsys.readouterr().out
