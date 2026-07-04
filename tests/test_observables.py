from pathlib import Path

import pytest


def test_load_aggregate_length_observables_csv(tmp_path: Path):
    from chromonic.observables import load_aggregate_length_observables_csv

    csv_path = tmp_path / "length_targets.csv"
    csv_path.write_text(
        "\n".join(
            [
                "label,system,method,phase,average_length,uncertainty,source,notes",
                "short,DSCG,SAXS,nematic,3.0,0.2,scenario,short aggregate target",
                "long,DSCG,NMR,nematic,3.9,,scenario,long aggregate target",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = load_aggregate_length_observables_csv(csv_path)

    assert [row.label for row in rows] == ["short", "long"]
    assert rows[0].average_length == 3.0
    assert rows[0].uncertainty == 0.2
    assert rows[1].uncertainty is None
    assert rows[1].notes == "long aggregate target"


def test_load_aggregate_length_observables_csv_requires_positive_lengths(tmp_path: Path):
    from chromonic.observables import load_aggregate_length_observables_csv

    csv_path = tmp_path / "length_targets.csv"
    csv_path.write_text(
        "\n".join(
            [
                "label,system,method,phase,average_length,uncertainty,source,notes",
                "bad,DSCG,SAXS,nematic,0.0,0.1,scenario,invalid",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="average_length"):
        load_aggregate_length_observables_csv(csv_path)


def test_aggregate_length_observable_target_tolerance_prefers_uncertainty():
    from chromonic.observables import AggregateLengthObservable

    with_uncertainty = AggregateLengthObservable(
        label="measured",
        system="DSCG",
        method="SAXS",
        phase="nematic",
        average_length=3.5,
        uncertainty=0.25,
        source="paper",
        notes="",
    )
    without_uncertainty = AggregateLengthObservable(
        label="scenario",
        system="DSCG",
        method="scenario",
        phase="nematic",
        average_length=3.5,
        uncertainty=None,
        source="scenario",
        notes="",
    )

    assert with_uncertainty.target_tolerance(default=0.5) == 0.25
    assert without_uncertainty.target_tolerance(default=0.5) == 0.5


def test_load_length_observable_source_candidates_csv(tmp_path: Path):
    from chromonic.observables import load_length_observable_source_candidates_csv

    csv_path = tmp_path / "candidate_sources.csv"
    csv_path.write_text(
        "\n".join(
            [
                "label,system,method,observable_kind,extraction_status,source_url,notes",
                "dscg_d2o,DSCG,SAXS,correlation_length,not_direct_average_length,https://arxiv.org/abs/2409.05097,X-ray candidate",
                "cg_model,chromonic,CG,aggregate_distribution,extractable_from_simulation,https://example.test,simulation candidate",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = load_length_observable_source_candidates_csv(csv_path)

    assert [row.label for row in rows] == ["dscg_d2o", "cg_model"]
    assert rows[0].is_direct_average_length is False
    assert rows[1].observable_kind == "aggregate_distribution"


def test_length_observable_source_candidate_rejects_empty_status():
    from chromonic.observables import LengthObservableSourceCandidate

    with pytest.raises(ValueError, match="extraction_status"):
        LengthObservableSourceCandidate(
            label="bad",
            system="DSCG",
            method="SAXS",
            observable_kind="correlation_length",
            extraction_status="",
            source_url="https://example.test",
            notes="",
        )
