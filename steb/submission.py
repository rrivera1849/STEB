"""
Model submissions: one JSON file per model.

A submission file holds who submits which model (at an exact commit), and the
score records of its runs in the ``scores.jsonl`` format, each with the
fingerprint of the data it evaluated. That is all that scoring needs, so the
organizers can check a submission and add it to the leaderboard from the file
alone. A submission enters the shared task if it has tracks; otherwise its tracks
are None and it is only added to the leaderboard. ``steb submit`` builds the file
and opens a pull request with it on ``steb-benchmark/steb-results``, under
``submissions/<version>/<user>/<name>.json``.
"""
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from huggingface_hub import CommitOperationAdd, HfApi

from .fingerprint import is_fingerprint
from .scoring import (
    BoardResult,
    describe_single_seed_runs,
    find_single_seed_runs,
    get_board_path,
    get_data_reference_path,
    load_boards,
    load_data_reference,
    score_models,
)
from .scoring.collect import RECORD_FIELDS, find_metrics_error
from .versions import CURRENT_VERSION

SUBMISSION_FORMAT = 1
SUBMISSIONS_REPO_ID = "steb-benchmark/steb-results"
SUBMISSIONS_FOLDER = "submissions"
TRACKS = ("general", "applications", "linguistic")

# Every text field of a submission file and the pattern it must match in full.
# Names end up in file paths and on the leaderboard page, so they are restricted.
NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
FIELD_PATTERNS: Dict[str, str] = {
    "name": NAME_PATTERN,
    "hf_id": rf"{NAME_PATTERN}/{NAME_PATTERN}",
    "revision": r"[0-9a-f]{40}",
    "team": r"(?=.*\S)[^\r\n]{1,100}",
    "run_command": r"(?=.*\S)[^\r\n]{1,1000}",
    "submitted_by": NAME_PATTERN,
    "version": r"[A-Za-z0-9]+(\.[A-Za-z0-9]+)*",
}


@dataclass
class SubmissionCheck:
    """
    The outcome of checking a submission.

    Attributes:
        errors: Why the submission cannot be accepted. Empty if it can.
        warnings: What the submitter should know, but does not block it.
        results: Board id to the model's result, empty if the file is malformed.
    """

    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    results: Dict[str, BoardResult] = field(default_factory=dict)


def build_submission(
    records: Sequence[Dict[str, Any]],
    details: Dict[str, str],
    tracks: Optional[Sequence[str]],
) -> Dict[str, Any]:
    """
    Builds the content of a submission file.

    Args:
        records: The model's score records, from ``collect_scores``.
        details: A value for every field of ``FIELD_PATTERNS``.
        tracks: The shared-task tracks it enters, or None if it does not enter the shared task.

    Returns:
        The submission. Its records carry the submission's name as model name.
    """
    return {
        "format": SUBMISSION_FORMAT,
        **{name: details[name] for name in FIELD_PATTERNS},
        "tracks": list(tracks) if tracks else None,
        "steb_version": get_steb_version(),
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "records": [{**record, "model": details["name"]} for record in records],
    }


def check_submission(
    submission: Any,
) -> SubmissionCheck:
    """
    Checks a submission as the organizers do, from its content alone.

    A run on data other than the reference is an error, because it looks
    complete but does not count. A missing run is also an error: a submission
    must have every run of the shared-task preset.

    Args:
        submission: The content of a submission file.

    Returns:
        The errors, the warnings and the board results.
    """
    check = SubmissionCheck(errors=find_format_errors(submission))
    if check.errors:
        return check

    try:
        boards = load_boards(get_board_path(submission["version"]))
        reference = load_data_reference(get_data_reference_path(submission["version"])) or {}
    except ValueError as error:
        check.errors.append(str(error))
        return check
    check.results = score_models(submission["records"], boards, data_reference=reference)[submission["name"]]

    differing = sorted({f"{m.entry.dataset} {m.entry.task}" for r in check.results.values() for m in r.data_mismatched})
    if differing:
        check.errors.append(
            f"{len(differing)} run(s) evaluated other data than the reference: {shorten(differing)}. "
            "Run `steb score` for how to fix them."
        )
    single_seed = find_single_seed_runs(submission["records"], boards).get(submission["name"], [])
    if single_seed:
        check.errors.append(describe_single_seed_runs(single_seed))
    missing = sorted({
        f"{e.dataset} {e.task}" for r in check.results.values() for e in (*r.missing, *(m.entry for m in r.mismatched))
        if (e.task, e.dataset) not in {("clustering", dataset) for dataset in single_seed}
    })
    if missing:
        check.errors.append(
            f"{len(missing)} run(s) of the shared-task preset are missing: {shorten(missing)}. "
            "Run `--preset shared-task` again to add them, or `steb score` for the full list."
        )
    if submission["tracks"] and submission["version"] != CURRENT_VERSION:
        check.warnings.append(
            f"It enters the shared task with the {submission['version']} boards, but the shared task uses {CURRENT_VERSION}."
        )
    unverified = sorted({f"{e.dataset} {e.task}" for r in check.results.values() for e in r.unverified})
    if unverified:
        check.warnings.append(f"The data of {len(unverified)} run(s) cannot be checked: {shorten(unverified)}.")
    return check


def find_format_errors(
    submission: Any,
) -> List[str]:
    """
    Finds what is malformed in a submission.

    Args:
        submission: The content of a submission file.

    Returns:
        The errors, empty if it is well formed.
    """
    if not isinstance(submission, dict) or submission.get("format") != SUBMISSION_FORMAT:
        return [f"Not a submission file of format {SUBMISSION_FORMAT}."]
    errors = [
        f"'{name}' is missing or not valid: {submission.get(name)!r}."
        for name, pattern in FIELD_PATTERNS.items()
        if not isinstance(submission.get(name), str) or not re.fullmatch(pattern, submission[name])
    ]
    if "tracks" not in submission or not is_valid_tracks(submission["tracks"]):
        errors.append(f"'tracks' is missing or not valid: {submission.get('tracks')!r}.")
    records = submission.get("records")
    if not isinstance(records, list) or not records:
        return errors + ["It has no results."]

    seen = set()
    for i, record in enumerate(records):
        if not is_valid_record(record, submission.get("name")):
            errors.append(f"Result #{i} is malformed{describe_metrics_error(record)}.")
            continue
        key = (record["dataset"], record["task"])
        if key in seen:
            errors.append(f"Result #{i} repeats {' '.join(key)}.")
        seen.add(key)
    return errors


def is_valid_tracks(
    tracks: Any,
) -> bool:
    """
    Checks the tracks of a submission.

    Args:
        tracks: The tracks.

    Returns:
        True if they are None (not in the shared task), or one or more different tracks.
    """
    if tracks is None:
        return True
    return isinstance(tracks, list) and bool(tracks) and all(tracks.count(t) == 1 and t in TRACKS for t in tracks)


def is_valid_record(
    record: Any,
    name: Any,
) -> bool:
    """
    Checks the shape of one score record.

    Args:
        record: The record.
        name: The model name it must have.

    Returns:
        True if it can be scored.
    """
    return (
        isinstance(record, dict)
        and all(key in record for key in RECORD_FIELDS)
        and record["model"] == name
        and all(isinstance(record[key], str) for key in ("dataset", "task", "episode_config"))
        and isinstance(record["metrics"], dict)
        and find_metrics_error(record["metrics"]) is None
        and ("data" not in record or is_fingerprint(record["data"]))
    )


def describe_metrics_error(
    record: Any,
) -> str:
    """
    Describes what is wrong with the metrics of a malformed record.

    Args:
        record: The record.

    Returns:
        E.g. ``": 'mrr' is not a number between 0 and 1"``, or an empty string
        if something other than the metrics is wrong.
    """
    if not isinstance(record, dict) or not isinstance(record.get("metrics"), dict):
        return ""
    error = find_metrics_error(record["metrics"])
    return f": {error}" if error else ""


def load_submissions(
    folder: Union[str, Path],
    version: str,
) -> List[Dict[str, Any]]:
    """
    Reads and checks every submission of a board version.

    Args:
        folder: The ``submissions`` folder of ``steb-benchmark/steb-results``.
        version: The board version.

    Returns:
        The submissions, sorted by path.

    Raises:
        ValueError: If a submission has errors, is for another version, is
            not at the path of its submitter, or has the name of an earlier one.
    """
    submissions: List[Dict[str, Any]] = []
    for path in sorted((Path(folder) / version).glob("*/*.json")):
        submission = read_submission(path)
        errors = check_submission(submission).errors
        if errors:
            raise ValueError(f"{path}: {' '.join(errors)}")
        if submission["version"] != version:
            raise ValueError(f"{path}: it is for {submission['version']}, not {version}.")
        if not path.as_posix().endswith(get_path_in_repo(submission)):
            raise ValueError(f"{path}: it belongs at {get_path_in_repo(submission)}.")
        if submission["name"] in {other["name"] for other in submissions}:
            raise ValueError(f"{path}: another submission is also named {submission['name']}.")
        submissions.append(submission)
    return submissions


def read_submission(
    path: Union[str, Path],
) -> Any:
    """
    Reads a submission file.

    Args:
        path: The file.

    Returns:
        Its content, not checked.

    Raises:
        ValueError: If it is not JSON.
    """
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path} is not a JSON file: {error}") from error


def write_submission(
    submission: Dict[str, Any],
    path: Union[str, Path],
) -> None:
    """
    Writes a submission file.

    Args:
        submission: The submission.
        path: The file to write.
    """
    text = json.dumps(submission, indent=1, ensure_ascii=False, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")


def open_pull_request(
    submission: Dict[str, Any],
    path: Union[str, Path],
    api: HfApi,
) -> str:
    """
    Opens a pull request that adds a submission file to the results repository.

    Args:
        submission: The submission.
        path: The file, as written by ``write_submission``.
        api: The Hugging Face client.

    Returns:
        The URL of the pull request.
    """
    commit = api.create_commit(
        repo_id=SUBMISSIONS_REPO_ID,
        repo_type="dataset",
        operations=[CommitOperationAdd(path_in_repo=get_path_in_repo(submission), path_or_fileobj=str(path))],
        commit_message=f"Submit {submission['name']} ({submission['team']})",
        commit_description=f"Model: {submission['hf_id']} at {submission['revision']}\n\n{describe_tracks(submission['tracks'])}",
        create_pr=True,
    )
    return commit.pr_url


def describe_tracks(
    tracks: Optional[Sequence[str]],
) -> str:
    """
    Describes what a submission enters.

    Args:
        tracks: The tracks of the submission.

    Returns:
        E.g. ``Shared task tracks: general, linguistic``.
    """
    return f"Shared task tracks: {', '.join(tracks)}" if tracks else "Leaderboard only, not in the shared task"


def get_path_in_repo(
    submission: Dict[str, Any],
) -> str:
    """
    Returns where a submission is stored in the results repository.

    Args:
        submission: The submission.

    Returns:
        The path. Submitting the same name again replaces the file.
    """
    return f"{SUBMISSIONS_FOLDER}/{submission['version']}/{submission['submitted_by']}/{submission['name']}.json"


def resolve_model(
    hf_id: str,
    revision: str,
    api: HfApi,
) -> Tuple[str, Optional[str]]:
    """
    Resolves a model's revision to the commit it points to now, and who can read the model.

    Args:
        hf_id: The model's Hub id.
        revision: A branch, tag or commit.
        api: The Hugging Face client.

    Returns:
        The full commit hash, and ``"private"`` or ``"gated"`` if not everyone
        can download the model, else None.
    """
    info = api.model_info(hf_id, revision=revision)
    if info.private:
        return info.sha, "private"
    return info.sha, "gated" if info.gated else None


def get_steb_version() -> str:
    """
    Returns the version of the installed STEB package.

    Returns:
        The version, or ``unknown`` when STEB runs from a folder that is not installed.
    """
    try:
        return package_version("steb")
    except PackageNotFoundError:
        return "unknown"


def shorten(
    names: Sequence[str],
    shown: int = 5,
) -> str:
    """
    Joins names, keeping only the first few.

    Args:
        names: The names.
        shown: How many to keep.

    Returns:
        E.g. ``a, b, c, d, e and 3 more``.
    """
    more = len(names) - shown
    return ", ".join(names[:shown]) + (f" and {more} more" if more > 0 else "")
