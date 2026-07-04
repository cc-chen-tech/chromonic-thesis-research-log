"""Audit candidate sources and extraction tasks for length observables."""

from pathlib import Path

from chromonic.observables import (
    audit_length_observable_pipeline,
    load_length_observable_extraction_tasks_csv,
    load_length_observable_source_candidates_csv,
)


DEFAULT_CANDIDATES = Path("data/observables/literature_length_source_candidates.csv")
DEFAULT_TASKS = Path("data/observables/length_extraction_tasks.csv")


def _format_tuple(values: tuple[str, ...]) -> str:
    if not values:
        return ""
    return ",".join(values)


def main() -> None:
    sources = load_length_observable_source_candidates_csv(DEFAULT_CANDIDATES)
    tasks = load_length_observable_extraction_tasks_csv(DEFAULT_TASKS)
    audit = audit_length_observable_pipeline(sources, tasks)

    print("length_observable_pipeline_audit")
    print(f"candidate_file={DEFAULT_CANDIDATES}")
    print(f"task_file={DEFAULT_TASKS}")
    print()
    print(f"source_count={audit.source_count}")
    print(f"task_count={audit.task_count}")
    print(f"numeric_ready_task_count={audit.numeric_ready_task_count}")
    print(f"pending_task_count={audit.pending_task_count}")
    print(f"sources_without_tasks={_format_tuple(audit.sources_without_tasks)}")
    print(f"tasks_without_sources={_format_tuple(audit.tasks_without_sources)}")
    print(f"has_orphans={audit.has_orphans}")


if __name__ == "__main__":
    main()
