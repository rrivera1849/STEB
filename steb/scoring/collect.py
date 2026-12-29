"""Collects raw scores from a results tree into the tidy ``scores.jsonl`` format.

Each record is a dict with the keys ``model``, ``dataset``, ``task``,
``episode_config`` and ``metrics``. Metric values are the raw, unrounded
values between 0 and 1, and ``v_measure_per_seed`` is a list of them, one per
k-means seed. A missing run has no record. A record also has the
optional key ``data``, the fingerprint of the data the run evaluated (see
``steb.fingerprint``), when the run wrote a ``data.json``.
"""
import json
import statistics
import warnings
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from tqdm import tqdm

from ..fingerprint import DATA_FILE, FINGERPRINT_FIELDS, is_fingerprint
from ..metrics import N_CLUSTERING_SEEDS
from ..presets import get_benchmark_config
from .board import Board

# Maps task name -> primary metric
TASK_METRICS: Dict[str, str] = {
    "clustering": "v_measure",
    "all_to_all_pair_classification": "auc",
    "pre_defined_pair_classification": "auc",
    "order_alignment": "distractor_acc_mean",
    "retrieval": "mrr",
    "probing": "average",
}

# Metrics kept in addition to the primary one, if the run has them, because some
# boards score them. Clustering also keeps ``SEED_METRICS``.
EXTRA_TASK_METRICS: Dict[str, List[str]] = {
    "order_alignment": ["acc_mean"],
}

# What a clustering run has over all k-means seeds. The mean only counts together
# with the scores it is the mean of.
PER_SEED_METRIC = "v_measure_per_seed"
SEED_METRICS = ("v_measure_mean", "v_measure_std", PER_SEED_METRIC)
SEED_TOLERANCE = 1e-9

RECORD_FIELDS = ("model", "dataset", "task", "episode_config", "metrics")


def collect_scores(
    results_dirs: Sequence[Union[str, Path]],
    models: Optional[Collection[str]] = None,
    progress_bar: bool = False,
    boards: Optional[Dict[str, Board]] = None,
) -> List[Dict[str, Any]]:
    """
    Collects the scored runs of a results tree into tidy score records.

    Only the datasets and tasks of the ``benchmark`` preset are read, and each
    yields at most one record per model. With ``boards``, that is the run with
    the episode configuration the boards expect or, failing that, the first
    other run, which scoring then reports as a mismatch. Runs that are on no
    board are matched against the preset instead.

    A run that cannot be used is skipped with a warning, so that it counts as
    missing for its own model and never affects the others.

    Args:
        results_dirs: Roots laid out as
            ``<dataset>/<model>/<episode_config>/<task>/metrics.json``. When
            several roots hold the same run, the first root wins.
        models: If provided, only collect these model folder names.
        progress_bar: Whether to show a progress bar.
        boards: The boards that the records will be scored on.

    Returns:
        A list of records sorted by model, dataset and task.
    """
    expected_configs = {
        (entry.dataset, entry.task): entry.episode_config
        for board in (boards or {}).values()
        for entry in board.entries
    }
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

            expected = expected_configs.get((dataset, task_config["task"]))
            record = _read_run(model_dir, dataset, task_config, expected)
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
            number between 0 and 1, holds seed scores that do not agree, holds a ``data`` field that is not a
            fingerprint, or repeats an earlier run.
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

            error = find_metrics_error(record["metrics"])
            if error:
                raise ValueError(f"{path}:{line_number}: {error}.")
            if "data" in record and not is_fingerprint(record["data"]):
                raise ValueError(f"{path}:{line_number}: 'data' is not a data fingerprint.")

            key = (record["model"], record["dataset"], record["task"])
            if key in seen:
                raise ValueError(f"{path}:{line_number}: repeated run {key}.")

            seen.add(key)
            records.append(record)
    return records


def find_metrics_error(
    metrics: Dict[str, Any],
) -> Optional[str]:
    """
    Finds what is wrong with the metrics of a score record.

    Every metric must be a number between 0 and 1. The scores per k-means seed
    must be one such number for each seed, and agree with ``v_measure`` (the
    first seed), the mean and the standard deviation.

    Args:
        metrics: The metrics of the record.

    Returns:
        The problem, or None if there is none.
    """
    invalid = [name for name, value in metrics.items() if name != PER_SEED_METRIC and not _is_valid_score(value)]
    if invalid:
        return f"{', '.join(repr(name) for name in invalid)} is not a number between 0 and 1"
    if PER_SEED_METRIC not in metrics:
        alone = [name for name in SEED_METRICS if name in metrics]
        return f"{', '.join(repr(name) for name in alone)} needs '{PER_SEED_METRIC}'" if alone else None

    scores = metrics[PER_SEED_METRIC]
    if not isinstance(scores, list) or len(scores) != N_CLUSTERING_SEEDS or not all(map(_is_valid_score, scores)):
        return f"'{PER_SEED_METRIC}' is not a list of {N_CLUSTERING_SEEDS} numbers between 0 and 1"
    expected = {
        TASK_METRICS["clustering"]: scores[0],
        "v_measure_mean": statistics.fmean(scores),
        "v_measure_std": statistics.pstdev(scores),
    }
    differing = [
        name for name, value in expected.items()
        if name not in metrics or abs(metrics[name] - value) > SEED_TOLERANCE
    ]
    if differing:
        return f"{', '.join(repr(name) for name in differing)} does not agree with '{PER_SEED_METRIC}'"
    return None


def find_single_seed_runs(
    records: Iterable[Dict[str, Any]],
    boards: Dict[str, Board],
) -> Dict[str, List[str]]:
    """
    Finds the clustering runs that lack the scores per seed that the boards need.

    Usually they were made before STEB 1.1.0. They count as missing.

    Args:
        records: The score records.
        boards: The boards that the records are scored on.

    Returns:
        A dict mapping each model with such runs to their datasets, sorted.
        It is empty if the boards do not score the mean over the seeds.
    """
    configs = {
        entry.dataset: entry.episode_config
        for board in boards.values() for entry in board.entries if entry.metric == "v_measure_mean"
    }
    found: Dict[str, List[str]] = {}
    for record in records:
        if (
            record["task"] == "clustering"
            and configs.get(record["dataset"]) == record["episode_config"]
            and PER_SEED_METRIC not in record["metrics"]
        ):
            found.setdefault(record["model"], []).append(record["dataset"])
    return {model: sorted(datasets) for model, datasets in found.items()}


def describe_single_seed_runs(
    datasets: Sequence[str],
) -> str:
    """
    Explains why clustering runs without scores per seed do not count, and how to redo them.

    Args:
        datasets: The datasets of a model, from ``find_single_seed_runs``.

    Returns:
        The message.
    """
    return (
        f"{len(datasets)} clustering run(s) have no valid '{PER_SEED_METRIC}', the scores of the {N_CLUSTERING_SEEDS} "
        "k-means seeds, so they do not count. Runs made before STEB 1.1.0 do not have it. Run them again with the "
        "command below, adding the --output-folder, --revision and loading options that you used before:\n"
        f"steb <model> --preset shared-task --force-rerun --dataset {' '.join(datasets)}"
    )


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
    expected: Optional[str],
) -> Optional[Dict[str, Any]]:
    """
    Reads the run of one model on one dataset and task.

    Args:
        model_dir: The model's folder inside the dataset's results folder.
        dataset: The dataset name.
        task_config: A task item of the benchmark preset.
        expected: The episode configuration that the boards expect, if known.

    Returns:
        The score record, or None if there is no usable run.
    """
    task = task_config["task"]
    folder = _choose_episode_folder(model_dir, task_config, expected)
    if folder is None:
        return None

    metrics_file = folder / task / "metrics.json"
    try:
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        warnings.warn(f"Skipped {metrics_file}: {error}")
        return None

    primary_metric = TASK_METRICS[task]
    if not isinstance(metrics, dict) or not _is_valid_score(metrics.get(primary_metric)):
        warnings.warn(f"Skipped {metrics_file}: '{primary_metric}' is not a number between 0 and 1.")
        return None

    kept = [primary_metric, *EXTRA_TASK_METRICS.get(task, [])]
    selected = {name: metrics[name] for name in kept if _is_valid_score(metrics.get(name))}
    if task == "clustering":
        selected.update(_read_seed_metrics(metrics, metrics_file))
    record = {
        "model": model_dir.name,
        "dataset": dataset,
        "task": task,
        "episode_config": folder.name,
        "metrics": selected,
    }
    data = _read_data_fingerprint(folder / task / DATA_FILE)
    if data is not None:
        record["data"] = data
    return record


def _read_seed_metrics(
    metrics: Dict[str, Any],
    metrics_file: Path,
) -> Dict[str, Any]:
    """
    Reads what a clustering run has over all k-means seeds.

    Args:
        metrics: The metrics of the run.
        metrics_file: The file they come from, for warnings.

    Returns:
        The ``SEED_METRICS``, or nothing if the run lacks the scores per seed
        or they are not valid (with a warning).
    """
    if PER_SEED_METRIC not in metrics:
        return {}
    primary_metric = TASK_METRICS["clustering"]
    error = find_metrics_error({name: metrics.get(name) for name in (primary_metric, *SEED_METRICS)})
    if error:
        warnings.warn(f"Ignored the scores per seed of {metrics_file}: {error}.")
        return {}
    return {name: metrics[name] for name in SEED_METRICS}


def _read_data_fingerprint(
    data_file: Path,
) -> Optional[Dict[str, Any]]:
    """
    Reads the fingerprint that a run wrote next to its metrics.

    Args:
        data_file: The run's ``data.json``.

    Returns:
        The fingerprint, or None if the run has none or it cannot be read
        (with a warning), so that the run counts as unverified.
    """
    if not data_file.exists():
        return None
    try:
        data = json.loads(data_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        warnings.warn(f"Ignored {data_file}: {error}")
        return None
    if not is_fingerprint(data):
        warnings.warn(f"Ignored {data_file}: it is not a data fingerprint.")
        return None
    return {field: data[field] for field in FINGERPRINT_FIELDS}


def _choose_episode_folder(
    model_dir: Path,
    task_config: Dict[str, Any],
    expected: Optional[str],
) -> Optional[Path]:
    """
    Chooses the episode folder to read for one model, dataset and task.

    Args:
        model_dir: The model's folder inside the dataset's results folder.
        task_config: A task item of the benchmark preset.
        expected: The episode configuration that the boards expect, if known.

    Returns:
        The folder, or None if there is none or the choice would be a guess.
    """
    task = task_config["task"]
    folders = {path.parents[1].name: path.parents[1] for path in model_dir.glob(f"*/{task}/metrics.json")}
    if expected is not None:
        return folders.get(expected) or next((folders[name] for name in sorted(folders)), None)

    canonical = _get_canonical_episode_config(task_config)
    matching = [name for name in sorted(folders) if matches_episode_config(name, canonical)]
    if len(matching) > 1:
        warnings.warn(f"Skipped {model_dir}: several '{task}' runs could be the scored one: {matching}.")
        return None
    return folders[matching[0]] if matching else None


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
    return is_number and 0 <= value <= 1
