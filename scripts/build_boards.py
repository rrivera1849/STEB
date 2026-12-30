"""Freezes a board file from the current results.

Runs the redundancy clustering of ``scripts.benchmark_clustering`` once and
writes the resulting assignment, together with the dataset list of every
board, to ``<output-dir>/<version>.yaml``. The script refuses to write
anything unless every listed model has every score that the boards need, and
never overwrites an existing board file.

A version in ``DERIVED_VERSIONS`` is not clustered again. It copies the boards of
an earlier version and only replaces the metric of some tasks, so it reads no
results.

Usage:
    python -m scripts.build_boards v1
    python -m scripts.build_boards v1.1
    python -m scripts.build_boards paper --output-dir /tmp/boards
    python -m scripts.build_boards paper --debug
"""
import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
import yaml

from steb.presets import get_benchmark_config
from steb.scoring import TASK_METRICS, BoardEntry, collect_scores, find_missing_entries
from steb.scoring.board import BOARDS_DIR, get_board_path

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
_RESULTS_DIRS = [_REPO_ROOT / "results"]

THRESHOLD = 0.5
DEBUG_MAX_MODELS = 5

# Datasets that are never scored, although the benchmark preset runs them.
UNSCORED_DATASETS = {"the_pile", "jigsaw_toxicity_pred"}

AUTHBENCH_ENGLISH = "authbench_attribution_en"
AUTHBENCH_NON_ENGLISH = {d for d in NON_ENGLISH_DATASETS if d.startswith("authbench_")}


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

# Derived version -> (version it copies, task -> metric that it scores instead).
DERIVED_VERSIONS: Dict[str, Tuple[str, Dict[str, str]]] = {
    "v1.1": ("v1", {"clustering": "v_measure_mean"}),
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
    parser.add_argument("version", choices=sorted([*VERSIONS, *DERIVED_VERSIONS]), help="Board version to build.")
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
            lacks a score that the boards need or got it with another episode
            configuration than the other models.
    """
    scored_runs = _get_scored_runs(VERSIONS[version].excluded, records, models)
    entries = _expand_cluster([ClusterEntry(name=d) for d in scored_runs], scored_runs)
    english = [e for e in entries if e.dataset not in NON_ENGLISH_DATASETS]
    multilingual = [e for e in entries if e.dataset in NON_ENGLISH_DATASETS]
    _check_dataset_counts(version, english, multilingual)

    clusters = load_manual_clusters(str(_CLUSTERS_FILE))
    definitional = _build_definitional_entries(clusters, scored_runs)
    applications = {
        board_id: _expand_cluster(
            clusters[APPLICATION_CLUSTERS.get(board_id, board_id)]
            + EXTRA_APPLICATION_ENTRIES.get(board_id, []),
            scored_runs,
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


def derive_boards(
    version: str,
) -> Dict[str, Any]:
    """
    Builds a version that copies the boards of an earlier one.

    Args:
        version: A key of ``DERIVED_VERSIONS``.

    Returns:
        The content of the board file: that of the earlier version, with only
        the version and the replaced metrics changed.
    """
    base, metrics = DERIVED_VERSIONS[version]
    content = yaml.safe_load(get_board_path(base).read_text(encoding="utf-8"))
    boards = [
        {**board, "entries": [{**e, "metric": metrics.get(e["task"], e["metric"])} for e in board["entries"]]}
        for board in content["boards"]
    ]
    return {**content, "version": version, "derived_from": base, "boards": boards}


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
    write_board_file({
        "version": version,
        "frozen_from": {"threshold": THRESHOLD, "models": list(models)},
        "boards": boards,
    }, path)


def write_board_file(
    content: Dict[str, Any],
    path: Path,
) -> None:
    """
    Writes the content of a board file under the header of frozen files.

    Args:
        content: The version, where it comes from, and the boards.
        path: The file to write.
    """
    header = (
        "# Frozen by scripts/build_boards.py. Do not edit or regenerate this file:\n"
        "# new results can yield other clusters, which would change every published score.\n"
    )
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


def _get_scored_runs(
    excluded: Set[str],
    records: List[Dict[str, Any]],
    models: Sequence[str],
) -> Dict[str, Dict[str, str]]:
    """
    Returns the scored runs of the benchmark preset.

    Args:
        excluded: Datasets to leave out, in addition to the semantic ones.
        records: The score records.
        models: The models that must agree on every episode configuration.

    Returns:
        A dict mapping dataset name to a dict mapping task to the episode
        configuration in the records, sorted by dataset. It is empty for runs
        that no model has, which ``_check_complete`` then rejects.

    Raises:
        ValueError: If the models used different episode configurations.
    """
    models_by_config: Dict[Tuple[str, str], Dict[str, List[str]]] = {}
    for record in records:
        if record["model"] in models:
            configs = models_by_config.setdefault((record["dataset"], record["task"]), {})
            configs.setdefault(record["episode_config"], []).append(record["model"])

    scored_runs: Dict[str, Dict[str, str]] = {}
    conflicts = []
    for task_config in get_benchmark_config()["config"]["tasks"]:
        task = task_config["task"]
        for dataset in task_config["datasets"]:
            if dataset in SEMANTIC_DATASETS | excluded:
                continue
            configs = models_by_config.get((dataset, task), {})
            if len(configs) > 1:
                conflicts.append(f"  {dataset} / {task}: {configs}")
            scored_runs.setdefault(dataset, {})[task] = next(iter(configs), "")

    if conflicts:
        raise ValueError(
            "Cannot freeze the boards, models disagree on the episode configuration:\n"
            + "\n".join(conflicts)
        )
    return dict(sorted(scored_runs.items()))


def _expand_cluster(
    cluster: Sequence[ClusterEntry],
    scored_runs: Dict[str, Dict[str, str]],
    **fields: str,
) -> List[BoardEntry]:
    """
    Expands manual cluster entries into one board entry per dataset and task.

    Args:
        cluster: Entries of a cluster in ``dataset_clusters.yaml``.
        scored_runs: Runs from ``_get_scored_runs``. Other datasets are skipped.
        fields: Extra ``BoardEntry`` fields to set on every entry.

    Returns:
        The board entries.
    """
    return [
        BoardEntry(
            dataset=entry.name,
            task=task,
            metric=_resolve_metric_for_entry(task, entry),
            episode_config=episode_config,
            **fields,
        )
        for entry in cluster
        for task, episode_config in scored_runs.get(entry.name, {}).items()
        if task == "order_alignment" or not entry.oa_only
    ]


def _build_definitional_entries(
    clusters: Dict[str, List[ClusterEntry]],
    scored_runs: Dict[str, Dict[str, str]],
) -> List[BoardEntry]:
    """
    Builds the definitional board from ``DEFINITIONAL_COLUMNS``.

    Args:
        clusters: The manual clusters.
        scored_runs: Runs from ``_get_scored_runs``.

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
            scored_runs,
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
    entry_by_run = {(entry.task, entry.dataset): entry for entry in entries}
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
            replace(entry_by_run[task, dataset], cluster=cluster)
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

    if args.version in DERIVED_VERSIONS:
        content = derive_boards(args.version)
        if args.debug:
            print(_to_yaml(content))
            return
        write_board_file(content, path)
        print(f"Wrote {path}")
        return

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
