"""
Decides whether models score the same in two environments, from the records of ``run.py``.

A run matches if its score differs from the first reference run by at most
``TOLERANCE``. A model matches if it loads in both environments and all runs
match. The reference is run twice, to measure its noise. The noise never widens
the tolerance: a model whose own noise is above it is not shown to match.
Anything missing or invalid counts as not matched.

Both environments are allowed if every model that loads in the reference
matches. A model that cannot load in the reference has nothing to match, so it
only has to complete all runs in the candidate, and is listed apart.

Usage:
    python scripts/compare_environments/report.py --root DIR --reference T4_run1 --repeat T4_run2 \
        --candidates T5_checkpoint T5_float32
"""
import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from run import RUNS, get_record_path, get_runs

# 0.5 points on the 0 to 100 scale. Set before any result.
TOLERANCE = 0.005
# Absorbs the rounding of a subtraction, e.g. 0.505 - 0.5, and nothing measurable.
FLOAT_ERROR = 1e-12
SCORE_METRICS = {
    "clustering": "v_measure_mean",
    "all_to_all_pair_classification": "auc",
    "pre_defined_pair_classification": "auc",
    "order_alignment": "distractor_acc_mean",
    "retrieval": "mrr",
    "probing": "average",
}

MATCH = "match"
DIFFERENT = "different"
NOISY = "noise above tolerance"
INCOMPLETE = "incomplete"
FAILED_RUN = "a run fails"
COMPLETES = "loads only in the candidate, completes all runs"
NO_CANDIDATE_LOAD = "does not load in the candidate"
NO_LOAD = "loads in neither"


def judge_model(
    reference: Optional[Dict[str, Any]],
    repeat: Optional[Dict[str, Any]],
    candidate: Optional[Dict[str, Any]],
    datasets: Sequence[str] = tuple(dataset for dataset, _ in RUNS),
) -> Dict[str, Any]:
    """
    Applies the rule to one model.

    Args:
        reference: The record of the first reference run, or None if missing.
        repeat: The record of the second reference run, or None if missing.
        candidate: The record of the other environment, or None if missing.
        datasets: The datasets that must all match.

    Returns:
        "status" (``MATCH`` or why not), "runs" with one ``judge_run`` result
        per dataset, and "worst" and "noise", the largest differences measured.
    """
    if any(record is None or record["load"] is None for record in (reference, repeat, candidate)):
        return {"status": INCOMPLETE, "runs": {}, "worst": None, "noise": None}
    in_reference = reference["load"]["ok"]
    in_candidate = candidate["load"]["ok"]
    if repeat["load"]["ok"] != in_reference:
        # One of the two is not a property of the environment, so nothing is shown.
        return {"status": INCOMPLETE, "runs": {}, "worst": None, "noise": None}
    if not in_candidate:
        return {"status": NO_CANDIDATE_LOAD if in_reference else NO_LOAD, "runs": {}, "worst": None, "noise": None}
    if not in_reference:
        return {"status": judge_completion(candidate, datasets), "runs": {}, "worst": None, "noise": None}

    runs = {
        dataset: judge_run(*(record["runs"].get(dataset) for record in (reference, repeat, candidate)))
        for dataset in datasets
    }
    statuses = [run["status"] for run in runs.values()]
    order = (INCOMPLETE, FAILED_RUN, NOISY, DIFFERENT)
    return {
        "status": next((status for status in order if status in statuses), MATCH),
        "runs": runs,
        "worst": max((abs(run["difference"]) for run in runs.values() if run["difference"] is not None), default=None),
        "noise": max((abs(run["noise"]) for run in runs.values() if run["noise"] is not None), default=None),
    }


def judge_completion(
    candidate: Dict[str, Any],
    datasets: Sequence[str],
) -> str:
    """
    Checks a model that loads only in the candidate environment.

    Args:
        candidate: The record of the candidate environment.
        datasets: The datasets that must all have a score.

    Returns:
        ``COMPLETES``, or what is wrong.
    """
    runs = [candidate["runs"].get(dataset) for dataset in datasets]
    if any(run is None for run in runs):
        return INCOMPLETE
    if any(run["error"] or not _is_score(run["score"]) for run in runs):
        return FAILED_RUN
    return COMPLETES


def allows_both(
    judged: Dict[str, Dict[str, Any]],
) -> bool:
    """
    Decides whether both environments may be allowed.

    Args:
        judged: The result of ``judge_model`` per model.

    Returns:
        True if at least one model matches, and the others match or complete.
    """
    statuses = [result["status"] for result in judged.values()]
    return MATCH in statuses and all(status in (MATCH, COMPLETES) for status in statuses)


def judge_run(
    reference: Optional[Dict[str, Any]],
    repeat: Optional[Dict[str, Any]],
    candidate: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Applies the rule to one run.

    Args:
        reference: The run in the first reference record, or None if missing.
        repeat: The run in the second reference record, or None if missing.
        candidate: The run in the other environment, or None if missing.

    Returns:
        "status", "score" (the reference), "difference" (candidate minus
        reference) and "noise" (repeat minus reference). The numbers are None
        if they cannot be computed.
    """
    runs = (reference, repeat, candidate)
    unknown = {"score": None, "difference": None, "noise": None}
    if any(run is None for run in runs):
        return {"status": INCOMPLETE, **unknown}
    if any(run["error"] or not _is_score(run["score"]) for run in runs):
        return {"status": FAILED_RUN, **unknown}
    numbers = {
        "score": reference["score"],
        "difference": candidate["score"] - reference["score"],
        "noise": repeat["score"] - reference["score"],
    }
    same_setup = all(run[key] == reference[key] for run in runs for key in ("batch_size", "data"))
    if not same_setup:
        return {"status": INCOMPLETE, **numbers}
    if abs(numbers["noise"]) > TOLERANCE + FLOAT_ERROR:
        return {"status": NOISY, **numbers}
    matches = abs(numbers["difference"]) <= TOLERANCE + FLOAT_ERROR
    return {"status": MATCH if matches else DIFFERENT, **numbers}


def _is_score(
    value: Any,
) -> bool:
    """Tells whether a value is a finite number between 0 and 1."""
    return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1


def read_record(
    root: Path,
    arm: str,
    model: str,
    debug: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Reads what one process measured.

    Args:
        root: The root folder of ``run.py``.
        arm: The environment name.
        model: The folder name of the model.
        debug: Whether to read the debug run.

    Returns:
        The record, or None if there is none.
    """
    path = get_record_path(root, arm, model, debug)
    return json.loads(path.read_text()) if path.exists() else None


def format_report(
    root: Path,
    reference: str,
    repeat: str,
    candidate: str,
    debug: bool = False,
) -> str:
    """
    Writes the comparison of one environment with the reference.

    Args:
        root: The root folder of ``run.py``.
        reference: The arm of the first reference run.
        repeat: The arm of the second reference run.
        candidate: The arm to judge.
        debug: Whether to read the debug run, which has fewer datasets.

    Returns:
        A Markdown text.
    """
    models = list(json.loads((root / "models.json").read_text()))
    datasets = [dataset for dataset, _ in get_runs(root, debug)]
    records = {model: [read_record(root, arm, model, debug) for arm in (reference, repeat, candidate)] for model in models}
    if debug:
        datasets = [name for name in datasets if any(r and name in r["runs"] for rows in records.values() for r in rows)]
    judged = {model: judge_model(*records[model], datasets) for model in models}
    matched = sum(result["status"] == MATCH for result in judged.values())
    apart = [
        model for model, (first, second, _) in records.items()
        if all(record and record["load"] and not record["load"]["ok"] for record in (first, second))
    ]
    lines = [
        f"## {candidate} against {reference}",
        "",
        f"{matched} of {len(models) - len(apart)} models that must match do (tolerance {TOLERANCE}). "
        f"Allow both versions: {'yes' if allows_both(judged) else 'no'}.",
        "",
        f"Not loadable in {reference}, so they only have to complete: {', '.join(apart) or 'none'}.",
        "",
        f"| Model | Result | Largest difference | Largest noise | Precision | Loader | Check {reference} | Check {candidate} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, result in judged.items():
        first, _, other = records[model]
        lines.append(
            f"| {model} | {result['status']} | {_number(result['worst'])} | {_number(result['noise'])} "
            f"| {_pair(first, other, 'dtype')} | {_pair(first, other, 'model_type')} | {_check(first)} | {_check(other)} |"
        )
    lines += ["", "### Runs that do not match", "", "| Model | Dataset | Result | Reference | Difference | Noise |", "|---|---|---|---|---|---|"]
    for model, result in judged.items():
        for dataset, run in result["runs"].items():
            if run["status"] != MATCH:
                lines.append(f"| {model} | {dataset} | {run['status']} | {_number(run['score'])} "
                             f"| {_number(run['difference'])} | {_number(run['noise'])} |")
    lines += ["", "### Errors", ""]
    for model in models:
        for arm, record in zip((reference, repeat, candidate), records[model]):
            for where, error in _find_errors(record):
                lines.append(f"- {model}, {arm}, {where}: {' '.join(error.split())[:300]}")
    return "\n".join(lines) + "\n"


def _find_errors(
    record: Optional[Dict[str, Any]],
) -> List[tuple]:
    """Lists (where, message) for the load and runs that failed."""
    if record is None or record["load"] is None:
        return [("record", "missing or not finished")]
    if not record["load"]["ok"]:
        return [("load", record["load"]["error"])]
    return [(dataset, run["error"]) for dataset, run in record["runs"].items() if run["error"]]


def _number(
    value: Optional[float],
) -> str:
    """Formats a difference for a table."""
    return "" if value is None else f"{value:.5f}"


def _pair(
    first: Optional[Dict[str, Any]],
    second: Optional[Dict[str, Any]],
    key: str,
) -> str:
    """Formats a loading property in both environments, once if it is the same."""
    values = [str(((record or {}).get("load") or {}).get("info", {}).get(key)).replace("torch.", "") for record in (first, second)]
    return values[0] if values[0] == values[1] else " / ".join(values)


def _check(
    record: Optional[Dict[str, Any]],
) -> str:
    """Formats the result of ``steb check``."""
    if not record or not record.get("load") or not record["load"]["ok"]:
        return "not loaded"
    failed = [check["name"] for check in record.get("check", []) if not check["passed"]]
    return "FAIL " + ", ".join(failed) if failed else "pass" if record.get("check") else "missing"


def main() -> None:
    """Writes one report per candidate to the root folder, and prints them."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--repeat", required=True)
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    for candidate in args.candidates:
        report = format_report(args.root, args.reference, args.repeat, candidate, args.debug)
        (args.root / f"report_{candidate}{'_debug' if args.debug else ''}.md").write_text(report)
        print(report)


if __name__ == "__main__":
    main()
