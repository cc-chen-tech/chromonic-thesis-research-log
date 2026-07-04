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


def test_load_length_observable_extraction_tasks_csv(tmp_path: Path):
    from chromonic.observables import load_length_observable_extraction_tasks_csv

    csv_path = tmp_path / "extraction_tasks.csv"
    csv_path.write_text(
        "\n".join(
            [
                "task_id,source_label,task_type,status,target_observable,expected_artifact,next_action,notes",
                "task-1,dscg_d2o_2024,figure_digitization,pending,average_length,derived csv,Digitize SAXS figure,requires figure coordinates",
                "task-2,soft_matter_2020_cg,simulation_generation,ready,aggregate_distribution,trajectory summary,Run CG simulation,requires model setup",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tasks = load_length_observable_extraction_tasks_csv(csv_path)

    assert [task.task_id for task in tasks] == ["task-1", "task-2"]
    assert tasks[0].is_numeric_target_ready is False
    assert tasks[1].status == "ready"
    assert tasks[1].target_observable == "aggregate_distribution"


def test_length_observable_extraction_task_validates_status():
    from chromonic.observables import LengthObservableExtractionTask

    with pytest.raises(ValueError, match="status"):
        LengthObservableExtractionTask(
            task_id="bad",
            source_label="dscg_d2o_2024",
            task_type="figure_digitization",
            status="",
            target_observable="average_length",
            expected_artifact="derived csv",
            next_action="Digitize figure",
            notes="",
        )
