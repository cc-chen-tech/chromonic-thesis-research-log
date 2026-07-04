"""List pending tasks needed to create numeric aggregate-length observables."""

from pathlib import Path

from chromonic.observables import load_length_observable_extraction_tasks_csv


DEFAULT_TASKS = Path("data/observables/length_extraction_tasks.csv")


def main() -> None:
    tasks = load_length_observable_extraction_tasks_csv(DEFAULT_TASKS)
    print("length_observable_extraction_tasks")
    print(f"task_file={DEFAULT_TASKS}")
    print()
    print(
        "task_id\tsource_label\ttask_type\tstatus\ttarget_observable\t"
        "is_numeric_target_ready\texpected_artifact\tnext_action"
    )
    for task in tasks:
        print(
            f"{task.task_id}\t"
            f"{task.source_label}\t"
            f"{task.task_type}\t"
            f"{task.status}\t"
            f"{task.target_observable}\t"
            f"{task.is_numeric_target_ready}\t"
            f"{task.expected_artifact}\t"
            f"{task.next_action}"
        )


if __name__ == "__main__":
    main()
