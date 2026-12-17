"""Freezes a board file from the current results.

Runs the redundancy clustering of ``scripts.benchmark_clustering`` once and
writes the resulting assignment, together with the dataset list of every
board, to ``<output-dir>/<version>.yaml``. The script refuses to write
anything unless every listed model has every score that the boards need, and
never overwrites an existing board file.

Usage:
    python -m scripts.build_boards v1
    python -m scripts.build_boards paper --output-dir /tmp/boards
    python -m scripts.build_boards paper --debug
"""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
import yaml

from steb.presets import get_benchmark_config
from steb.scoring import TASK_METRICS, BoardEntry, collect_scores, find_missing_entries
from steb.scoring.board import BOARDS_DIR

from .benchmark_clustering.__main__ import parse_models_file
from .benchmark_clustering.auto_cluster import (
    build_summary,
    compute_correlation_matrix,
    compute_linkage,
)
from .benchmark_clustering.config import (
    DEFINITIONAL_COLUMNS,
    NON_ENGLISH_DATASETS,
    SEMANTIC_DATASETS,
    ClusterEntry,
)
from .benchmark_clustering.discovery import _resolve_metric_for_entry
from .benchmark_clustering.manual_cluster import load_manual_clusters

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLUSTERS_FILE = _REPO_ROOT / "scripts" / "dataset_clusters.yaml"
_MODELS_FILE = _REPO_ROOT / "scripts" / "models_all.txt"
_RESULTS_DIRS = [_REPO_ROOT / "results", _REPO_ROOT / "submitted_results"]

THRESHOLD = 0.5
DEBUG_MAX_MODELS = 5

# Datasets that are never scored, although the benchmark preset runs them.
UNSCORED_DATASETS = {"the_pile", "jigsaw_toxicity_pred"}

AUTHBENCH_ENGLISH = "authbench_attribution_en"
AUTHBENCH_NON_ENGLISH = {
    f"authbench_attribution_{language}"
    for language in ("ar", "de", "es", "fr", "hi", "ja", "ko", "ru", "zh")
}


@dataclass(frozen=True)
class Version:
    """What a board version scores.

    Attributes:
        excluded: Datasets left out, in addition to the semantic ones.
        n_operational: Expected number of datasets on the operational board.
        n_multilingual: Expected number of datasets on the multilingual board.
    """
    excluded: Set[str]
    n_operational: int
    n_multilingual: int


VERSIONS: Dict[str, Version] = {
    "paper": Version(
        excluded=UNSCORED_DATASETS | {"eWAVE", AUTHBENCH_ENGLISH} | AUTHBENCH_NON_ENGLISH,
        n_operational=96,
        n_multilingual=17,
    ),
    "v1": Version(
        excluded=UNSCORED_DATASETS,
        n_operational=98,
        n_multilingual=26,
    ),
}

# Application boards: (id, title, ranked).
APPLICATION_BOARDS: List[Tuple[str, str, bool]] = [
    ("ai_text_detection", "AI-text detection", True),
    ("ai_text_detection_adversarial", "AI-text detection, adversarial", False),
    ("authorship_verification", "Authorship verification", True),
    ("authorship_verification_easy", "Authorship verification, easy", True),
    ("authorship_verification_medium", "Authorship verification, medium", True),
    ("authorship_verification_hard", "Authorship verification, hard", True),
    ("authorship_retrieval", "Authorship retrieval", True),
]

# Board id -> cluster in dataset_clusters.yaml, where the names differ.
APPLICATION_CLUSTERS = {
    "ai_text_detection": "machine_text_detection",
    "ai_text_detection_adversarial": "machine_text_detection_adversarial",
}

# Application datasets that dataset_clusters.yaml does not list.
EXTRA_APPLICATION_ENTRIES = {
    "authorship_retrieval": [ClusterEntry(name=AUTHBENCH_ENGLISH)],
}


def parse_args() -> argparse.Namespace:
    """
    Parses command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", choices=sorted(VERSIONS), help="Board version to build.")
    parser.add_argument(
        "--results-dirs",
        type=Path,
        nargs="+",
        default=_RESULTS_DIRS,
        help="Results roots. The first one wins when several hold the same run.",
    )
    parser.add_argument(
        "--models-file",
        type=Path,
        default=_MODELS_FILE,
        help="Models that the clustering is frozen from, one per line.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BOARDS_DIR,
        help="Folder to write <version>.yaml to (default: %(default)s).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"Cluster with {DEBUG_MAX_MODELS} models only, print the boards and write nothing.",
    )
    return parser.parse_args()


def build_boards(
    version: str,
    records: List[Dict[str, Any]],
    models: Sequence[str],
) -> List[Dict[str, Any]]:
    """
    Builds every board of a version.

    Args:
        version: A key of ``VERSIONS``.
        records: Score records of at least the given models.
        models: The models that the clustering is frozen from.

    Returns:
        The boards, ready to be written as YAML.

    Raises:
        ValueError: If the datasets do not match the version, or any model
            lacks a score that the boards need.
    """
    tasks_by_dataset = _get_tasks_by_dataset(VERSIONS[version].excluded)
    non_english = NON_ENGLISH_DATASETS | AUTHBENCH_NON_ENGLISH
    english = [
        BoardEntry(dataset=dataset, task=task, metric=TASK_METRICS[task])
        for dataset, tasks in tasks_by_dataset.items() if dataset not in non_english
        for task in tasks
    ]
    multilingual = [
        BoardEntry(dataset=dataset, task=task, metric=TASK_METRICS[task])
        for dataset, tasks in tasks_by_dataset.items() if dataset in non_english
        for task in tasks
    ]
    _check_dataset_counts(version, english, multilingual)

    clusters = load_manual_clusters(str(_CLUSTERS_FILE))
    definitional = _build_definitional_entries(clusters, tasks_by_dataset)
    applications = {
        board_id: _expand_cluster(
            clusters[APPLICATION_CLUSTERS.get(board_id, board_id)]
            + EXTRA_APPLICATION_ENTRIES.get(board_id, []),
            tasks_by_dataset,
        )
        for board_id, _, _ in APPLICATION_BOARDS
    }

    required = [*english, *multilingual, *definitional, *sum(applications.values(), [])]
    _check_complete(records, required, models)

    return [
        _make_board("operational", "Operational", None, True, "operational",
                    _assign_clusters(english, records, models)),
        _make_board("definitional", "Definitional", "linguistic", True, "definitional", definitional),
        _make_board("multilingual", "Multilingual", None, True, "multilingual", multilingual),
        *(
            _make_board(board_id, title, "applications", ranked, "mean", applications[board_id])
            for board_id, title, ranked in APPLICATION_BOARDS
        ),
    ]


def write_boards(
    version: str,
    boards: List[Dict[str, Any]],
    models: Sequence[str],
    path: Path,
) -> None:
    """
    Writes a board file.

    Args:
        version: The board version.
        boards: The boards from ``build_boards``.
        models: The models that the clustering was frozen from.
        path: The file to write.
    """
    header = (
        "# Frozen by scripts/build_boards.py. Do not edit or regenerate this file:\n"
        "# new results can yield other clusters, which would change every published score.\n"
    )
    content = {
        "version": version,
        "frozen_from": {"threshold": THRESHOLD, "models": list(models)},
        "boards": boards,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        header + _to_yaml(content),
        encoding="utf-8",
    )


def _to_yaml(
    content: Any,
) -> str:
    """
    Formats content as YAML, with one board entry per line.

    Args:
        content: The content to format.

    Returns:
        The YAML document.
    """
    return yaml.safe_dump(content, sort_keys=False, default_flow_style=None, width=1000)


def _get_tasks_by_dataset(
    excluded: Set[str],
) -> Dict[str, List[str]]:
    """
    Returns the scored datasets of the benchmark preset and their tasks.

    Args:
        excluded: Datasets to leave out, in addition to the semantic ones.

    Returns:
        A dict mapping dataset name to its tasks, sorted by dataset.
    """
    tasks_by_dataset: Dict[str, List[str]] = {}
    for task_config in get_benchmark_config()["config"]["tasks"]:
        for dataset in task_config["datasets"]:
            if dataset not in SEMANTIC_DATASETS | excluded:
                tasks_by_dataset.setdefault(dataset, []).append(task_config["task"])
    return dict(sorted(tasks_by_dataset.items()))


def _expand_cluster(
    cluster: Sequence[ClusterEntry],
    tasks_by_dataset: Dict[str, List[str]],
    **fields: str,
) -> List[BoardEntry]:
    """
    Expands manual cluster entries into one board entry per dataset and task.

    Args:
        cluster: Entries of a cluster in ``dataset_clusters.yaml``.
        tasks_by_dataset: The scored datasets. Others are skipped.
        fields: Extra ``BoardEntry`` fields to set on every entry.

    Returns:
        The board entries.
    """
    return [
        BoardEntry(
            dataset=entry.name,
            task=task,
            metric=_resolve_metric_for_entry(task, entry),
            **fields,
        )
        for entry in cluster
        for task in tasks_by_dataset.get(entry.name, [])
        if task == "order_alignment" or not entry.oa_only
    ]


def _build_definitional_entries(
    clusters: Dict[str, List[ClusterEntry]],
    tasks_by_dataset: Dict[str, List[str]],
) -> List[BoardEntry]:
    """
    Builds the definitional board from ``DEFINITIONAL_COLUMNS``.

    Args:
        clusters: The manual clusters.
        tasks_by_dataset: The scored datasets.

    Returns:
        The board entries, with their column and axis.
    """
    cluster_by_column = {
        column: payload for column, kind, payload in DEFINITIONAL_COLUMNS if kind == "cluster"
    }
    # "Object of Study" averages several columns; the other axes are columns.
    axis_by_column = {
        member: column
        for column, kind, payload in DEFINITIONAL_COLUMNS if kind == "subaxes"
        for member in payload if member in cluster_by_column and column != "Definitional score"
    }
    return [
        entry
        for column, cluster in cluster_by_column.items()
        for entry in _expand_cluster(
            clusters[cluster],
            tasks_by_dataset,
            column=column,
            axis=axis_by_column.get(column, column),
        )
    ]


def _assign_clusters(
    entries: List[BoardEntry],
    records: List[Dict[str, Any]],
    models: Sequence[str],
) -> List[BoardEntry]:
    """
    Clusters the datasets of each task by redundancy.

    Args:
        entries: The operational entries, sorted by dataset.
        records: Complete score records of the given models.
        models: The models whose scores are correlated.

    Returns:
        The entries with their cluster, ordered by task and cluster.
    """
    values = {
        (record["task"], record["dataset"], record["model"]): record["metrics"]
        for record in records
    }
    assigned = []
    for task, metric in TASK_METRICS.items():
        datasets = [entry.dataset for entry in entries if entry.task == task]
        scores = pd.DataFrame(
            {d: [values[task, d, model][metric] for model in models] for d in datasets},
            index=models,
        )
        correlations = compute_correlation_matrix(scores)
        summary = build_summary(
            compute_linkage(correlations),
            correlations,
            n_models=len(models),
            threshold=THRESHOLD,
        )
        print(f"{task}: {len(datasets)} datasets in {summary['n_clusters']} clusters")
        assigned += [
            BoardEntry(dataset=dataset, task=task, metric=metric, cluster=cluster)
            for cluster, members in sorted(
                summary["clusters"].items(),
                key=lambda item: int(item[0].removeprefix("cluster_")),
            )
            for dataset in members
        ]
    return assigned


def _check_dataset_counts(
    version: str,
    english: Sequence[BoardEntry],
    multilingual: Sequence[BoardEntry],
) -> None:
    """
    Checks that newly registered datasets did not slip into a version.

    Args:
        version: A key of ``VERSIONS``.
        english: The operational entries.
        multilingual: The multilingual entries.

    Raises:
        ValueError: If the number of datasets is not the expected one.
    """
    expected = (VERSIONS[version].n_operational, VERSIONS[version].n_multilingual)
    found = (len({e.dataset for e in english}), len({e.dataset for e in multilingual}))
    if found != expected:
        raise ValueError(
            f"Version '{version}' must have {expected} (operational, multilingual) "
            f"datasets, but the benchmark preset yields {found}."
        )


def _check_complete(
    records: List[Dict[str, Any]],
    entries: Sequence[BoardEntry],
    models: Sequence[str],
) -> None:
    """
    Checks that every model has every score.

    Args:
        records: The score records.
        entries: The entries that are required.
        models: The models to check.

    Raises:
        ValueError: If any score is missing, listing the missing runs.
    """
    missing = find_missing_entries(records, entries, models)
    models_by_run: Dict[Tuple[str, str], Set[str]] = {}
    for model, lacking in missing.items():
        for entry in lacking:
            models_by_run.setdefault((entry.dataset, entry.task), set()).add(model)
    if not models_by_run:
        return

    lines = [
        f"  {dataset} / {task}: "
        + ("all models" if len(lacking) == len(models) else ", ".join(sorted(lacking)))
        for (dataset, task), lacking in sorted(models_by_run.items())
    ]
    raise ValueError("Cannot freeze the boards, scores are missing:\n" + "\n".join(lines))


def _make_board(
    board_id: str,
    title: str,
    track: Optional[str],
    ranked: bool,
    aggregation: str,
    entries: Sequence[BoardEntry],
) -> Dict[str, Any]:
    """
    Builds one board in the layout of the board file.

    Args:
        board_id: The board identifier.
        title: The display title.
        track: The shared task track, if any.
        ranked: Whether models are ranked on this board.
        aggregation: A key of ``steb.scoring.board.AGGREGATIONS``.
        entries: The board entries.

    Returns:
        The board as a plain dict, without unset entry fields.
    """
    return {
        "id": board_id,
        "title": title,
        "track": track,
        "ranked": ranked,
        "aggregation": aggregation,
        "entries": [{k: v for k, v in vars(e).items() if v is not None} for e in entries],
    }


def main() -> None:
    """Entry point for the board generator."""
    args = parse_args()
    path = args.output_dir / f"{args.version}.yaml"
    if path.exists() and not args.debug:
        sys.exit(f"{path} is already frozen. Pass another --output-dir to compare against it.")

    models = sorted(parse_models_file(str(args.models_file)))
    if args.debug:
        models = models[:DEBUG_MAX_MODELS]
        print(f"Debug: clustering with {models}")

    records = collect_scores(args.results_dirs, models=models, progress_bar=True)
    print(f"Collected {len(records)} scores of {len(models)} models.")

    try:
        boards = build_boards(args.version, records, models)
    except ValueError as error:
        sys.exit(str(error))

    for board in boards:
        print(f"{board['id']}: {len({e['dataset'] for e in board['entries']})} datasets")

    if args.debug:
        print(_to_yaml(boards))
        return

    write_boards(args.version, boards, models, path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
