"""Validate STEB community submissions.

Checks the contents of ``SUBMISSIONS.yaml``, ``submitted_results/``, and
``scripts/models_all.txt`` for the kinds of mistakes a first-time
contributor is most likely to make. Designed to run both locally
(before opening a PR) and in CI on every PR that touches those paths.

It also checks each submitted model's results for completeness against the
shared-task boards (``steb/scoring/boards/v1.yaml``), and checks that each run
evaluated the reference data: its ``data.json`` must match the fingerprint in
``steb/scoring/boards/v1_data.json``. Both files are read with PyYAML and the
standard library alone, so the script needs nothing but PyYAML.

Exit code 0 = clean. Non-zero = at least one failure.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

REQUIRED_KEYS: Tuple[str, ...] = ("short_name", "hf_id", "run_command", "contributor")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SUBMISSIONS_YAML = _REPO_ROOT / "SUBMISSIONS.yaml"
_SUBMITTED_RESULTS_DIR = _REPO_ROOT / "submitted_results"
_MODELS_FILE = _REPO_ROOT / "scripts" / "models_all.txt"
_LEADERBOARD_MD = _REPO_ROOT / "docs" / "leaderboard.md"
_BOARDS_FILE = _REPO_ROOT / "steb" / "scoring" / "boards" / "v1.yaml"
_DATA_REFERENCE_FILE = _REPO_ROOT / "steb" / "scoring" / "boards" / "v1_data.json"

# Copies of steb.fingerprint.DATA_FILE and FINGERPRINT_FIELDS, so that STEB need
# not be installed. tests/test_validate_submission.py keeps them in sync.
_DATA_FILE = "data.json"
_FINGERPRINT_FIELDS: Tuple[str, ...] = (
    "scheme",
    "n_classes",
    "n_texts",
    "min_texts_per_class",
    "max_texts_per_class",
    "sha256",
)

# Maps board id -> (missing runs, runs at another episode configuration)
Completeness = Dict[str, Tuple[List[str], List[str]]]


def load_submissions() -> List[Dict[str, Any]]:
    """Parse SUBMISSIONS.yaml and return its list of entries.

    Returns:
        A list of dicts, one per submission entry. An empty list if the
        file is empty or has no entries.

    Raises:
        FileNotFoundError: If SUBMISSIONS.yaml is missing.
        ValueError: If the top-level YAML is not a list.
    """
    if not _SUBMISSIONS_YAML.exists():
        raise FileNotFoundError(f"Missing {_SUBMISSIONS_YAML}")
    with open(_SUBMISSIONS_YAML) as f:
        data = yaml.safe_load(f) or []
    if not isinstance(data, list):
        raise ValueError(
            f"{_SUBMISSIONS_YAML.name} must contain a top-level YAML list, "
            f"got {type(data).__name__}."
        )
    return data


def collect_short_names_in_results() -> Set[str]:
    """Return the set of model short-names present under submitted_results/.

    A model is considered present if at least one
    ``submitted_results/<dataset>/<short_name>/`` directory exists. The
    function does not validate the inner episode-config / task / metrics
    structure here; that's covered by ``check_results_json_valid``.

    Returns:
        Set of short_name strings observed on disk.
    """
    short_names: Set[str] = set()
    if not _SUBMITTED_RESULTS_DIR.exists():
        return short_names
    for dataset_dir in _SUBMITTED_RESULTS_DIR.iterdir():
        if not dataset_dir.is_dir():
            continue
        for model_dir in dataset_dir.iterdir():
            if model_dir.is_dir():
                short_names.add(model_dir.name)
    return short_names


def collect_models_in_models_file() -> Set[str]:
    """Return the set of model identifiers listed in scripts/models_all.txt.

    Each non-blank, non-comment line is split on '/' and both the full
    line and the short_name (the part after the last '/') are added to
    the set so callers can match either form.

    Returns:
        Set of identifier strings.
    """
    out: Set[str] = set()
    if not _MODELS_FILE.exists():
        return out
    with open(_MODELS_FILE) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            out.add(line)
            out.add(line.split("/")[-1])
    return out


def collect_models_in_leaderboard(path: Path = _LEADERBOARD_MD) -> Set[str]:
    """Return the set of model names already published in docs/leaderboard.md.

    Once a submission is merged into the canonical results tarball, its
    subtree is cleared from ``submitted_results/``. Entries that already
    appear in the leaderboard therefore need no on-disk results.

    Args:
        path: Path to the leaderboard Markdown file.

    Returns:
        Set of model names read from the first column of every table row.
    """
    names: Set[str] = set()
    if not path.exists():
        return names
    with open(path) as f:
        for line in f:
            if not line.startswith("| "):
                continue
            first = line.split("|")[1].strip()
            if first and first != "Model" and not set(first) <= {"-", ":"}:
                names.add(first.strip("*"))
    return names


def check_entry_schema(
    entry: Any,
    idx: int,
    errors: List[str],
) -> bool:
    """Verify a single SUBMISSIONS.yaml entry has the required keys.

    Args:
        entry: The entry to validate. Expected to be a dict.
        idx: Zero-indexed position in the SUBMISSIONS.yaml list, used in
            error messages.
        errors: Mutable list that errors are appended to.

    Returns:
        True if the entry is structurally valid, False otherwise.
    """
    if not isinstance(entry, dict):
        errors.append(f"Entry #{idx}: must be a mapping, got {type(entry).__name__}.")
        return False
    ok = True
    for key in REQUIRED_KEYS:
        if key not in entry:
            errors.append(f"Entry #{idx}: missing required key '{key}'.")
            ok = False
            continue
        if not isinstance(entry[key], str) or not entry[key].strip():
            errors.append(
                f"Entry #{idx} ('{entry.get('short_name', '?')}'): "
                f"key '{key}' must be a non-empty string."
            )
            ok = False
    return ok


def check_results_json_valid(errors: List[str]) -> None:
    """Walk submitted_results/ and verify every metrics.json parses as JSON.

    Args:
        errors: Mutable list that errors are appended to.
    """
    if not _SUBMITTED_RESULTS_DIR.exists():
        return
    for metrics_file in _SUBMITTED_RESULTS_DIR.rglob("metrics.json"):
        try:
            with open(metrics_file) as f:
                json.load(f)
        except json.JSONDecodeError as e:
            errors.append(
                f"Malformed JSON in {metrics_file.relative_to(_REPO_ROOT)}: {e}"
            )


def load_board_entries(path: Path = _BOARDS_FILE) -> Dict[str, List[Dict[str, Any]]]:
    """Read the entries of every board in a board file, without importing STEB.

    Args:
        path: The board file.

    Returns:
        A dict mapping board id to its entries, each a dict with at least
        ``dataset``, ``task``, ``metric`` and ``episode_config``.
    """
    with open(path, encoding="utf-8") as f:
        boards = yaml.safe_load(f)["boards"]
    return {board["id"]: board["entries"] for board in boards}


def check_results_complete(
    short_name: str,
    boards: Dict[str, List[Dict[str, Any]]],
    results_dir: Path = _SUBMITTED_RESULTS_DIR,
) -> Completeness:
    """Find the board entries that a submitted model has no valid result for.

    A result counts if ``<dataset>/<short_name>/<episode_config>/<task>/metrics.json``
    holds the entry's metric as a number between 0 and 1. A run of the same
    dataset and task at another episode configuration does not count, and is
    reported separately, as ``steb score`` does.

    Args:
        short_name: The model folder name.
        boards: From ``load_board_entries``.
        results_dir: The results folder.

    Returns:
        For every board, the missing and the mismatched runs, as
        ``<dataset> <task> <episode_config>`` strings.
    """
    completeness: Completeness = {}
    for board_id, entries in boards.items():
        missing, mismatched = [], []
        for entry in entries:
            model_dir = results_dir / entry["dataset"] / short_name
            run = f"{entry['dataset']} {entry['task']} {entry['episode_config']}"
            if _has_valid_metric(model_dir / entry["episode_config"] / entry["task"] / "metrics.json", entry["metric"]):
                continue
            others = sorted(p.parents[1].name for p in model_dir.glob(f"*/{entry['task']}/metrics.json"))
            if others and entry["episode_config"] not in others:
                mismatched.append(f"{run} (found {', '.join(others)})")
            else:
                missing.append(run)
        completeness[board_id] = (missing, mismatched)
    return completeness


def load_data_reference(path: Path = _DATA_REFERENCE_FILE) -> Dict[str, Dict[str, Any]]:
    """Read the data reference of the boards, without importing STEB.

    Args:
        path: The data reference file.

    Returns:
        A dict mapping ``<dataset> <task> <episode_config>`` to the fingerprint
        that the run must have. Empty if the file does not exist.
    """
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)["entries"]
    return {f"{e['dataset']} {e['task']} {e['episode_config']}": e for e in entries}


def check_results_data(
    short_name: str,
    boards: Dict[str, List[Dict[str, Any]]],
    reference: Dict[str, Dict[str, Any]],
    results_dir: Path = _SUBMITTED_RESULTS_DIR,
) -> Tuple[List[str], List[str]]:
    """Check that a submitted model's runs evaluated the reference data.

    Only the runs that count are checked: those at the entry's episode
    configuration, with a valid metric. A run is checked once, even if it is
    on several boards. As in ``steb score``, a run whose fingerprint differs
    from the reference does not count, and a run without ``data.json`` (or
    without a reference fingerprint) is unverified.

    Args:
        short_name: The model folder name.
        boards: From ``load_board_entries``.
        reference: From ``load_data_reference``.
        results_dir: The results folder.

    Returns:
        The runs whose data differ, with the expected and found sizes, and the
        unverified runs, as ``<dataset> <task> <episode_config>`` strings.
    """
    data_mismatched, unverified = [], []
    entries = {
        f"{e['dataset']} {e['task']} {e['episode_config']}": e
        for board_entries in boards.values() for e in board_entries
    }
    for run, entry in sorted(entries.items()):
        folder = results_dir / entry["dataset"] / short_name / entry["episode_config"] / entry["task"]
        if not _has_valid_metric(folder / "metrics.json", entry["metric"]):
            continue
        expected, found = reference.get(run), _read_fingerprint(folder / _DATA_FILE)
        if expected is None or found is None or expected["scheme"] != found["scheme"]:
            unverified.append(run)
        elif expected["sha256"] != found["sha256"]:
            data_mismatched.append(
                f"{run} (expected {expected['n_classes']} classes and {expected['n_texts']} texts, "
                f"found {found['n_classes']} classes and {found['n_texts']} texts)"
            )
    return data_mismatched, unverified


def _read_fingerprint(data_file: Path) -> Optional[Dict[str, Any]]:
    """Read the data fingerprint that a run wrote next to its metrics.

    Args:
        data_file: The run's ``data.json``.

    Returns:
        The fingerprint, or None if the file is absent, unreadable or not a
        fingerprint.
    """
    try:
        data = json.loads(data_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or any(field not in data for field in _FINGERPRINT_FIELDS):
        return None
    return data


def describe_data_checks(
    short_name: str,
    data_mismatched: List[str],
    unverified: List[str],
) -> Tuple[List[str], List[str]]:
    """Describe the runs whose data differ from the reference, and the unverified runs.

    Args:
        short_name: The model folder name.
        data_mismatched: From ``check_results_data``.
        unverified: From ``check_results_data``.

    Returns:
        The errors (one per run whose data differ) and the warnings (one for
        all unverified runs).
    """
    errors = [
        f"Entry '{short_name}': {run} evaluated other data than the reference, so it does not count. "
        f"Download the dataset again and rerun it with --force-reload --force-rerun."
        for run in data_mismatched
    ]
    warnings = []
    if unverified:
        warnings.append(
            f"Entry '{short_name}': the data of {len(unverified)} run(s) could not be checked, usually "
            f"because they have no {_DATA_FILE} (run before STEB recorded it): "
            f"{'; '.join(unverified[:5])}" + (f"; and {len(unverified) - 5} more" if len(unverified) > 5 else "")
        )
    return errors, warnings


def _has_valid_metric(metrics_file: Path, metric: str) -> bool:
    """Check that a metrics file holds a metric as a finite number between 0 and 1.

    Args:
        metrics_file: The ``metrics.json`` file.
        metric: The metric name.

    Returns:
        True if the metric can be scored.
    """
    try:
        value = json.loads(metrics_file.read_text(encoding="utf-8")).get(metric)
    except (OSError, ValueError, AttributeError):
        return False
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and math.isfinite(value) and 0 <= value <= 1


def describe_completeness(short_name: str, completeness: Completeness) -> List[str]:
    """Describe which boards a submitted model is complete on.

    Args:
        short_name: The model folder name.
        completeness: From ``check_results_complete``.

    Returns:
        One message per incomplete board and a summary, or nothing if
        every board is complete.
    """
    incomplete = {board_id: runs for board_id, runs in completeness.items() if runs[0] or runs[1]}
    if not incomplete:
        return []
    messages = []
    for board_id, (missing, mismatched) in incomplete.items():
        shown = (missing + mismatched)[:5]
        more = len(missing) + len(mismatched) - len(shown)
        messages.append(
            f"Entry '{short_name}': incomplete on board '{board_id}' ({len(missing)} missing, "
            f"{len(mismatched)} at another episode configuration): {'; '.join(shown)}"
            + (f"; and {more} more" if more else "")
        )
    messages.append(
        f"Entry '{short_name}': complete on {len(completeness) - len(incomplete)} of {len(completeness)} "
        f"boards. Run `steb score submitted_results --model {short_name}` for the details, and "
        f"`steb <model> --preset shared-task` to fill them in."
    )
    return messages


def validate(strict: bool = False) -> int:
    """Run all submission checks and print a summary.

    Args:
        strict: Whether a model that is incomplete on a shared-task board
            fails the validation. Otherwise it only gets warnings.

    Returns:
        0 if every check passed, 1 otherwise.
    """
    errors: List[str] = []
    warnings: List[str] = []

    try:
        entries = load_submissions()
    except (FileNotFoundError, ValueError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1

    short_names_on_disk = collect_short_names_in_results()
    models_in_file = collect_models_in_models_file()
    models_in_leaderboard = collect_models_in_leaderboard()
    boards = load_board_entries()
    data_reference = load_data_reference()

    declared_short_names: Set[str] = set()
    for idx, entry in enumerate(entries):
        if not check_entry_schema(entry, idx, errors):
            continue

        short_name = entry["short_name"]
        declared_short_names.add(short_name)

        if (
            short_name not in short_names_on_disk
            and short_name not in models_in_leaderboard
        ):
            errors.append(
                f"Entry '{short_name}': no matching directory under "
                f"submitted_results/<dataset>/{short_name}/. Did you forget "
                f"to copy your results subtree?"
            )

        if (
            entry["hf_id"] not in models_in_file
            and short_name not in models_in_file
        ):
            errors.append(
                f"Entry '{short_name}': neither '{entry['hf_id']}' nor "
                f"'{short_name}' is listed in scripts/models_all.txt. Add "
                f"the model so it's picked up by the default --models-file."
            )

        if short_name in short_names_on_disk:
            # TODO: the organizers have not settled which boards a shared-task
            # submission must complete, so incompleteness only warns unless --strict.
            messages = describe_completeness(short_name, check_results_complete(short_name, boards))
            (errors if strict else warnings).extend(messages)

            # Runs on other data are errors even without --strict: they look complete, but do not count.
            data_errors, data_warnings = describe_data_checks(
                short_name,
                *check_results_data(short_name, boards, data_reference),
            )
            errors.extend(data_errors)
            warnings.extend(data_warnings)

    # Orphans on disk: submitted_results entries with no SUBMISSIONS.yaml row.
    for orphan in sorted(short_names_on_disk - declared_short_names):
        warnings.append(
            f"submitted_results/ contains '{orphan}' but no entry in "
            f"SUBMISSIONS.yaml mentions it."
        )

    check_results_json_valid(errors)

    print(f"Submission validation — {len(entries)} entries declared, "
          f"{len(short_names_on_disk)} short_names on disk.")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  - {w}")
    if errors:
        print("\nErrors:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        print(f"\nFAIL — {len(errors)} error(s).", file=sys.stderr)
        return 1

    print("\nOK — all checks passed.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate STEB community submissions.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when a submitted model is incomplete on a shared-task board, instead of warning.",
    )
    sys.exit(validate(strict=parser.parse_args().strict))
