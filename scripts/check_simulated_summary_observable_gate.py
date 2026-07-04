"""Check whether a simulated distribution can become a scalar observable."""

from pathlib import Path

from chromonic.observables import (
    load_length_observable_extraction_tasks_csv,
    load_simulated_aggregate_length_distribution_csv,
    simulated_summary_to_aggregate_length_observable,
    summarize_simulated_aggregate_length_distribution,
)


DEFAULT_DISTRIBUTION = Path("data/observables/simulated_aggregate_length_distribution_schema.csv")
DEFAULT_TASKS = Path("data/observables/length_extraction_tasks.csv")
SOFT_MATTER_TASK_ID = "generate-soft-matter-cg-distribution"


def main() -> None:
    records = load_simulated_aggregate_length_distribution_csv(DEFAULT_DISTRIBUTION)
    tasks = load_length_observable_extraction_tasks_csv(DEFAULT_TASKS)
    task_by_id = {task.task_id: task for task in tasks}
    task = task_by_id[SOFT_MATTER_TASK_ID]

    print("simulated_summary_observable_gate")
    print(f"distribution_file={DEFAULT_DISTRIBUTION}")
    print(f"task_file={DEFAULT_TASKS}")
    print(f"task_id={task.task_id}")
    print(f"task_status={task.status}")
    print(f"record_count={len(records)}")

    if not records:
        print("conversion_status=no_records")
        return

    summary = summarize_simulated_aggregate_length_distribution(records)
    observable = simulated_summary_to_aggregate_length_observable(
        summary,
        task,
        phase="simulation_unspecified",
        uncertainty=None,
        notes="converted by gate script",
    )
    print("conversion_status=converted")
    print(f"label={observable.label}")
    print(f"average_length={observable.average_length:.12g}")
    print(f"source={observable.source}")


if __name__ == "__main__":
    main()
