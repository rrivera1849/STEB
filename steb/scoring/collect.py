"""Collects raw scores from a results tree into the tidy ``scores.jsonl`` format.

Each record is a dict with the keys ``model``, ``dataset``, ``task``,
``episode_config`` and ``metrics``. Metric values are the raw, unrounded
values between 0 and 1. A missing run has no record.
"""
import json
import math
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from tqdm import tqdm

from ..presets import get_benchmark_config

# Maps task name -> primary metric
TASK_METRICS: Dict[str, str] = {
    "clustering": "v_measure",
    "all_to_all_pair_classification": "auc",
    "pre_defined_pair_classification": "auc",
    "order_alignment": "distractor_acc_mean",
    "retrieval": "mrr",
    "probing": "average",
}

# Metrics kept in addition to the primary one, because some boards score them.
EXTRA_TASK_METRICS: Dict[str, List[str]] = {
    "order_alignment": ["acc_mean"],
}

RECORD_FIELDS = ("model", "dataset", "task", "episode_config", "metrics")


def collect_scores(
    results_dirs: Sequence[Union[str, Path]],
    models: Optional[Collection[str]] = None,
    progress_bar: bool = False,
) -> List[Dict[str, Any]]:
    """
    Collects the canonical runs of a results tree into tidy score records.

    Only the datasets, tasks and episode configurations of the ``benchmark``
    preset are read. Runs without a usable primary metric are skipped, so
    that they count as missing.

    Args:
        results_dirs: Roots laid out as
            ``<dataset>/<model>/<episode_config>/<task>/metrics.json``. When
            several roots hold the same run, the first root wins.
        models: If provided, only collect these model folder names.
        progress_bar: Whether to show a progress bar.

    Returns:
        A list of records sorted by model, dataset and task.
    """
    runs = [
        (Path(results_dir), dataset, task_config)
        for results_dir in results_dirs
        for task_config in get_benchmark_config()["config"]["tasks"]
        for dataset in task_config["datasets"]
    ]

    records: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for results_dir, dataset, task_config in tqdm(runs, disable=not progress_bar):
        dataset_dir = results_dir / dataset
        if not dataset_dir.is_dir():
            continue

        for model_dir in sorted(dataset_dir.iterdir()):
            if models is not None and model_dir.name not in models:
                continue

            key = (model_dir.name, dataset, task_config["task"])
            if key in records:
                continue

            record = _read_run(model_dir, dataset, task_config)
            if record is not None:
                records[key] = record

    return [records[key] for key in sorted(records)]


def write_scores(
    records: Iterable[Dict[str, Any]],
    path: Union[str, Path],
) -> None:
    """
    Writes score records as a ``scores.jsonl`` file, one JSON object per line.

    Args:
        records: The score records, as returned by ``collect_scores``.
        path: The file to write.
    """
    ordered = sorted(records, key=lambda r: (r["model"], r["dataset"], r["task"]))
    with open(path, "w", encoding="utf-8") as f:
        for record in ordered:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def read_scores(
    path: Union[str, Path],
) -> List[Dict[str, Any]]:
    """
    Reads and validates a ``scores.jsonl`` file.

    Args:
        path: The file to read.

    Returns:
        The score records, in file order.

    Raises:
        ValueError: If a line lacks a field, holds a metric that is not a
            number between 0 and 1, or repeats an earlier run.
    """
    records = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            missing_fields = [field for field in RECORD_FIELDS if field not in record]
            if missing_fields:
                raise ValueError(f"{path}:{line_number}: missing fields {missing_fields}.")

            invalid = [k for k, v in record["metrics"].items() if not _is_valid_score(v)]
            if invalid:
                raise ValueError(f"{path}:{line_number}: metrics {invalid} are not between 0 and 1.")

            key = (record["model"], record["dataset"], record["task"])
            if key in seen:
                raise ValueError(f"{path}:{line_number}: repeated run {key}.")

            seen.add(key)
            records.append(record)
    return records


def get_canonical_episode_configs() -> Dict[str, str]:
    """
    Returns the scored episode configuration of each benchmark preset task.

    See ``_get_canonical_episode_config`` for the format, and use
    ``matches_episode_config`` to compare the values against folder names.

    Returns:
        A dict mapping task name to its episode configuration.
    """
    return {
        task_config["task"]: _get_canonical_episode_config(task_config)
        for task_config in get_benchmark_config()["config"]["tasks"]
    }


def matches_episode_config(
    folder_name: str,
    canonical: str,
) -> bool:
    """
    Checks whether a results folder name matches a canonical configuration.

    Args:
        folder_name: The folder name on disk (e.g. ``"1_47"``).
        canonical: A value from ``get_canonical_episode_configs``.

    Returns:
        True if the folder holds the canonical configuration.
    """
    if "_" in canonical:
        return folder_name == canonical
    return folder_name.startswith(f"{canonical}_")


def _get_canonical_episode_config(
    task_config: Dict[str, Any],
) -> str:
    """
    Returns the scored episode configuration of one benchmark preset task.

    Args:
        task_config: A task item of the benchmark preset.

    Returns:
        The full folder name (e.g. ``"1_2"``), or only the episode size
        (e.g. ``"1"``) when ``n_episodes_per_class`` is ``"auto"``, because
        the resolved number of episodes then varies per dataset.
    """
    episode_size = task_config["episode_sizes"][0]
    n_episodes = task_config["n_episodes_per_class"]
    return str(episode_size) if n_episodes == "auto" else f"{episode_size}_{n_episodes}"


def _read_run(
    model_dir: Path,
    dataset: str,
    task_config: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Reads the canonical run of one model on one dataset and task.

    Args:
        model_dir: The model's folder inside the dataset's results folder.
        dataset: The dataset name.
        task_config: A task item of the benchmark preset.

    Returns:
        The score record, or None if there is no usable run.

    Raises:
        ValueError: If several folders match the canonical configuration, as
            picking one of them would be arbitrary.
    """
    task = task_config["task"]
    canonical = _get_canonical_episode_config(task_config)
    metrics_files = [
        path for path in sorted(model_dir.glob(f"*/{task}/metrics.json"))
        if matches_episode_config(path.parents[1].name, canonical)
    ]
    if not metrics_files:
        return None
    if len(metrics_files) > 1:
        folders = [path.parents[1].name for path in metrics_files]
        raise ValueError(
            f"{model_dir}: several episode configurations match the scored one "
            f"for task '{task}': {folders}. Keep only one."
        )

    metrics = json.loads(metrics_files[0].read_text(encoding="utf-8"))
    if not _is_valid_score(metrics.get(TASK_METRICS[task])):
        return None

    kept = [TASK_METRICS[task], *EXTRA_TASK_METRICS.get(task, [])]
    return {
        "model": model_dir.name,
        "dataset": dataset,
        "task": task,
        "episode_config": metrics_files[0].parents[1].name,
        "metrics": {name: metrics[name] for name in kept if _is_valid_score(metrics.get(name))},
    }


def _is_valid_score(
    value: Any,
) -> bool:
    """
    Checks that a metric value is a finite number between 0 and 1.

    Args:
        value: The value to check.

    Returns:
        True if the value can be scored.
    """
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and math.isfinite(value) and 0 <= value <= 1
