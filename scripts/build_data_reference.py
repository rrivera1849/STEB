"""Builds the data reference of a board version, without loading any model.

For every (dataset, task, episode_config) that the boards of a version score,
loads the data exactly as ``evaluate`` does (same loader, same episode
settings, same seed) and records its fingerprint (see ``steb.fingerprint``).
The result is written to ``steb/scoring/boards/<version>_data.json``, which
``steb score`` and ``steb submit`` compare each run's ``data.json`` with.

The processed-data cache is never read (as with ``--force-reload``), so a
stale cache cannot leak into the reference. The freshly processed data is
written to it, so set ``STEB_PROCESSED_DATA_DIR`` to keep it apart.
The output holds no timestamp: two builds from the same data are identical.

The runs of ``ORDER_DEPENDENT_RUNS`` evaluate data that depend on the order
in which the file system lists a directory, so no fingerprint holds on every
platform. They are listed under ``unverifiable`` instead of ``entries``, so
that their runs are scored as unverified rather than rejected.

Usage:
    python -m scripts.build_data_reference v1
    python -m scripts.build_data_reference v1 --workers 4 --output /tmp/v1_data.json
    python -m scripts.build_data_reference v1 --dataset eWAVE sms_spam --output /tmp/some.json
    python -m scripts.build_data_reference v1 --debug
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from steb.core import _iter_task_configs, make_dataset_loader
from steb.fingerprint import FINGERPRINT_SCHEME, describe_fingerprint, fingerprint_dataset
from steb.presets import get_shared_task_config
from steb.scoring.board import get_data_reference_path
from steb.versions import get_data_version

DEBUG_MAX_DATASETS = 3

_HATE_SPEECH_ORDER = (
    "steb/steb_datasets/hate_speech/loader.py keeps the first 200 of the 239 texts of each class, "
    "in os.listdir order, which differs between file systems"
)

# Found by rebuilding the reference with every directory listing sorted, then reversed.
ORDER_DEPENDENT_RUNS: Dict[Tuple[str, str, str], str] = {
    ("hate_speech", "all_to_all_pair_classification", "1_200"): _HATE_SPEECH_ORDER,
    ("hate_speech", "clustering", "1_200"): _HATE_SPEECH_ORDER,
}

# (dataset, task, episode_config)
Run = Tuple[str, str, str]


def main() -> int:
    """
    Builds the reference and writes it.

    Returns:
        The exit code: 0, or 1 if any run could not be fingerprinted.
    """
    args = parse_args()
    all_runs = list_runs(args.version, args.dataset)
    unverifiable = {run: reason for run, reason in ORDER_DEPENDENT_RUNS.items() if run in all_runs}
    runs = [run for run in all_runs if run not in unverifiable]
    for (dataset, task, episode_config), reason in sorted(unverifiable.items()):
        print(f"Not fingerprinted, because its data depend on the platform: {dataset} {task} {episode_config}", flush=True)
    if args.debug:
        kept = sorted({dataset for dataset, _, _ in runs})[:DEBUG_MAX_DATASETS]
        runs = [run for run in runs if run[0] in kept]
        print(f"[debug] {len(runs)} runs of {kept}", flush=True)
    print(f"Fingerprinting {len(runs)} runs of board version '{args.version}' with {args.workers} worker(s).", flush=True)

    start = time.time()
    fingerprints, failures = fingerprint_runs(runs, args.workers, args.seed, args.debug)
    elapsed = time.time() - start
    print(f"Fingerprinted {len(fingerprints)} of {len(runs)} runs in {elapsed:.0f} s.", flush=True)

    for (dataset, task, episode_config), error in sorted(failures.items()):
        print(f"FAILED {dataset} {task} {episode_config}: {error}", file=sys.stderr, flush=True)

    output = args.output or (None if args.debug else get_data_reference_path(args.version))
    if output is not None:
        write_reference(args.version, fingerprints, unverifiable, Path(output))
        print(f"Wrote {output}", flush=True)
    return 1 if failures else 0


def parse_args() -> argparse.Namespace:
    """
    Parses the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="The board version, e.g. v1.")
    parser.add_argument("--output", default=None, help="The file to write (default steb/scoring/boards/<version>_data.json).")
    parser.add_argument("--dataset", nargs="+", default=None, help="Only these datasets.")
    parser.add_argument("--workers", type=int, default=1, help="Processes that load datasets in parallel (default 1).")
    parser.add_argument("--seed", type=int, default=42, help="The seed of the runs, part of the cache key (default 42).")
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"Only the first {DEBUG_MAX_DATASETS} datasets, with details per run. Writes nothing unless --output is given.",
    )
    args = parser.parse_args()
    data_version = get_data_version(args.version)
    if data_version != args.version and not args.output and not args.debug:
        parser.error(f"{args.version} uses the data reference of {data_version}, which is frozen. Give --output to write another file.")
    return args


def list_runs(
    version: str,
    datasets: Optional[Sequence[str]] = None,
) -> List[Run]:
    """
    Lists the runs that the boards of a version score, as the shared-task preset runs them.

    Args:
        version: The board version.
        datasets: If given, only these datasets.

    Returns:
        The runs, sorted.
    """
    runs = [
        (dataset, item["task"], f"{item['episode_sizes'][0]}_{item['n_episodes_per_class']}")
        for item in get_shared_task_config(version)["config"]["tasks"]
        for dataset in item["datasets"]
        if datasets is None or dataset in datasets
    ]
    return sorted(runs)


def fingerprint_runs(
    runs: Sequence[Run],
    workers: int,
    seed: int,
    debug: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[Run, str]]:
    """
    Fingerprints runs, the runs of one dataset in one process.

    Keeping a dataset's runs together means that no two processes write the
    same cache file.

    Args:
        runs: The runs.
        workers: The number of processes. 1 runs everything in this process.
        seed: The seed of the runs.
        debug: Whether to print details per run.

    Returns:
        The reference entries, and the error of every run that failed.
    """
    by_dataset: Dict[str, List[Run]] = defaultdict(list)
    for run in runs:
        by_dataset[run[0]].append(run)

    results: List[Tuple[Run, Optional[Dict[str, Any]], Optional[str]]] = []
    progress = tqdm(total=len(runs), desc="runs", file=sys.stdout)
    if workers <= 1:
        for dataset_runs in by_dataset.values():
            results.extend(handle_results(fingerprint_dataset_runs(dataset_runs, seed, debug), progress))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fingerprint_dataset_runs, dataset_runs, seed, debug) for dataset_runs in by_dataset.values()]
            for future in as_completed(futures):
                results.extend(handle_results(future.result(), progress))
    progress.close()

    entries = [entry for _, entry, _ in results if entry is not None]
    failures = {run: error for run, _, error in results if error is not None}
    return entries, failures


def handle_results(
    results: List[Tuple[Run, Optional[Dict[str, Any]], Optional[str]]],
    progress: tqdm,
) -> List[Tuple[Run, Optional[Dict[str, Any]], Optional[str]]]:
    """
    Prints the results of one dataset and advances the progress bar.

    Args:
        results: From ``fingerprint_dataset_runs``.
        progress: The progress bar.

    Returns:
        The results, unchanged.
    """
    for (dataset, task, episode_config), entry, error in results:
        status = describe_fingerprint(entry) if entry is not None else f"FAILED: {error}"
        progress.write(f"  {dataset} {task} {episode_config}: {status}")
        progress.update(1)
    return results


def fingerprint_dataset_runs(
    runs: Sequence[Run],
    seed: int,
    debug: bool = False,
) -> List[Tuple[Run, Optional[Dict[str, Any]], Optional[str]]]:
    """
    Fingerprints runs one after the other, catching the failure of each.

    Args:
        runs: The runs, usually of one dataset.
        seed: The seed of the runs.
        debug: Whether to print details per run.

    Returns:
        Per run, the reference entry or None, and None or the error.
    """
    results = []
    for run in runs:
        try:
            results.append((run, fingerprint_run(*run, seed=seed, debug=debug), None))
        except Exception as error:
            results.append((run, None, f"{type(error).__name__}: {error}"))
    return results


def fingerprint_run(
    dataset: str,
    task: str,
    episode_config: str,
    seed: int = 42,
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Loads the data of one run as ``evaluate`` does, and fingerprints it.

    Args:
        dataset: The dataset name.
        task: The task name.
        episode_config: The episode configuration, e.g. ``"1_200"``.
        seed: The seed of the run.
        debug: Whether to print the classes and a sample text.

    Returns:
        The reference entry: the run's keys and its fingerprint.

    Raises:
        ValueError: If the dataset has no such task, or the loaded data
            would be written to another episode configuration.
    """
    episode_size, n_episodes = (int(value) for value in episode_config.rsplit("_", 1))
    configs = list(_iter_task_configs([dataset], task, [episode_size], n_episodes))
    if len(configs) != 1 or configs[0][1] is None:
        raise ValueError(f"{dataset} has no task {task}: {configs}")

    _, task_name, task_config, resolved_size, resolved_n = configs[0]
    loader = make_dataset_loader(dataset, task_name, task_config, resolved_size, resolved_n, force_reload=True, seed=seed)
    data = loader.load()
    written_to = f"{resolved_size}_{loader.n_episodes_per_class}"
    if written_to != episode_config:
        raise ValueError(f"{dataset} {task} would be written to {written_to}, not {episode_config}.")

    fingerprint = fingerprint_dataset(data)
    if debug:
        sizes = sorted((len(entries), str(label)) for label, entries in data.items())
        first_label = next(iter(data))
        print(f"[debug] {dataset} {task} {episode_config}: {fingerprint}", flush=True)
        print(f"[debug]   smallest classes: {sizes[:5]}", flush=True)
        print(f"[debug]   first text of '{first_label}': {str(data[first_label][0])[:120]!r}", flush=True)
    return {"dataset": dataset, "task": task, "episode_config": episode_config, **fingerprint}


def write_reference(
    version: str,
    entries: Sequence[Dict[str, Any]],
    unverifiable: Dict[Run, str],
    path: Path,
) -> None:
    """
    Writes a data reference file, sorted and without timestamps.

    Args:
        version: The board version.
        entries: The reference entries.
        unverifiable: The runs left out on purpose, with the reason.
        path: The file to write.
    """
    document = {
        "version": version,
        "scheme": FINGERPRINT_SCHEME,
        "built_by": "scripts/build_data_reference.py",
        "entries": sorted(entries, key=lambda e: (e["dataset"], e["task"], e["episode_config"])),
        "unverifiable": [
            {"dataset": dataset, "task": task, "episode_config": episode_config, "reason": reason}
            for (dataset, task, episode_config), reason in sorted(unverifiable.items())
        ],
    }
    path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
