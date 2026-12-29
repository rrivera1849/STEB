"""``steb score``: scores a model's own results on every board of a version.

Only the model's own results and the board file shipped with STEB are read,
so no other model and no results archive is needed.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from termcolor import colored

from steb.fingerprint import describe_fingerprint
from steb.scoring import (
    Board,
    BoardResult,
    collect_scores,
    describe_single_seed_runs,
    find_single_seed_runs,
    get_board_path,
    get_data_reference_path,
    load_boards,
    load_data_reference,
    score_models,
    write_scores,
)
from steb.scoring.board import AGGREGATIONS
from steb.scoring.score import REPORTED_LEVELS
from steb.utils import RESULTS_DIR
from steb.versions import CURRENT_VERSION

DEFAULT_VERSION = CURRENT_VERSION
DEFAULT_OUTPUT = "scores.jsonl"

# Unverified runs listed by name in the text report.
UNVERIFIED_SHOWN = 5


def run_score_command(
    args: argparse.Namespace,
) -> int:
    """
    Collects the results, writes ``scores.jsonl`` and prints every board.

    Args:
        args: Parsed arguments, see ``create_score_parser``.

    Returns:
        The exit code: 0, or 1 if no results were found for a model.
    """
    try:
        boards = load_boards(get_board_path(args.version))
        # An empty reference still checks every run, and reports them all as unverified.
        data_reference = load_data_reference(get_data_reference_path(args.version)) or {}
    except ValueError as error:
        print(colored(f"Error: {error}", "red"), file=sys.stderr)
        return 1

    models = [get_model_folder_name(model) for model in args.model] if args.model else None
    records = collect_scores(args.results_dirs, models=models, progress_bar=args.progress_bar, boards=boards)
    write_scores(records, args.output)
    results = score_models(records, boards, data_reference=data_reference)

    single_seed_runs = find_single_seed_runs(records, boards)
    found = sorted(results)
    lacking = sorted(set(models or []) - set(found))
    report = build_report(results, boards, args.version, has_data_reference=bool(data_reference))

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(colored(f"Wrote {len(records)} score records to {args.output}", "cyan"))
        for model in found:
            print_model_report(
                model, report["models"][model], boards, report["data_reference"], single_seed_runs.get(model, []),
            )

    for model, datasets in single_seed_runs.items():
        print(colored(f"WARNING: {model}: {describe_single_seed_runs(datasets)}", "yellow"), file=sys.stderr)
    for warning in find_token_cap_runs(args.results_dirs, models or found):
        print(colored(warning, "yellow"), file=sys.stderr)
    if lacking or not found:
        where = ", ".join(str(d) for d in args.results_dirs)
        print(colored(f"No results found for {lacking or 'any model'} in {where}.", "red"), file=sys.stderr)
        return 1
    return 0


def create_score_parser() -> argparse.ArgumentParser:
    """
    Creates the parser of ``steb score``.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="steb score",
        description="Score your own results on every board of a STEB board version.",
    )
    parser.add_argument("cmd", help=argparse.SUPPRESS)
    parser.add_argument(
        "results_dirs",
        nargs="*",
        default=[RESULTS_DIR],
        help=f"Results folders, laid out as <dataset>/<model>/<episode_config>/<task>/metrics.json. "
        f"When several hold the same run, the first wins. Default: {RESULTS_DIR}.",
    )
    parser.add_argument("--version", default=DEFAULT_VERSION, help=f"Board version (default {DEFAULT_VERSION}).")
    parser.add_argument(
        "--model",
        nargs="+",
        default=None,
        help="Model folder names (or Hub ids) to score. Default: every model in the results folders.",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"The tidy scores file to write (default {DEFAULT_OUTPUT}).")
    parser.add_argument("--json", default=False, action="store_true", help="Print the report as JSON.")
    parser.add_argument("--progress-bar", default=False, action="store_true", help="Show a progress bar.")
    return parser


def get_model_folder_name(
    model_name_or_path: str,
) -> str:
    """
    Returns the results folder name of a model, as ``evaluate`` names it.

    Args:
        model_name_or_path: A Hub id, local path or folder name.

    Returns:
        The last path component, e.g. ``LUAR-MUD`` for ``rrivera1849/LUAR-MUD``.
    """
    return os.path.basename(model_name_or_path.rstrip("/\\")) or model_name_or_path


def build_report(
    results: Dict[str, Dict[str, BoardResult]],
    boards: Dict[str, Board],
    version: str,
    has_data_reference: bool = False,
) -> Dict[str, Any]:
    """
    Turns board results into a JSON-serializable report.

    Args:
        results: From ``score_models``.
        boards: The boards that were scored.
        version: The board version.
        has_data_reference: Whether STEB ships a data reference for the version.

    Returns:
        A dict with the version, whether there is a data reference, and per
        model and board the score, whether it is complete, its components, its
        missing and mismatched entries, the entries whose data differ from the
        reference (with the expected and found fingerprints), and the entries
        whose data could not be checked.
    """
    return {
        "version": version,
        "data_reference": has_data_reference,
        "models": {
            model: {
                board_id: {
                    "title": boards[board_id].title,
                    "ranked": boards[board_id].ranked,
                    "complete": is_complete(result),
                    "score": result.score,
                    "n_entries": len(boards[board_id].entries),
                    "components": result.components,
                    "missing": [
                        {"dataset": e.dataset, "task": e.task, "episode_config": e.episode_config}
                        for e in result.missing
                    ],
                    "mismatched": [
                        {"dataset": m.entry.dataset, "task": m.entry.task, "expected": m.expected, "found": m.found}
                        for m in result.mismatched
                    ],
                    "data_mismatched": [
                        {
                            "dataset": m.entry.dataset,
                            "task": m.entry.task,
                            "episode_config": m.entry.episode_config,
                            "expected": m.expected,
                            "found": m.found,
                        }
                        for m in result.data_mismatched
                    ],
                    "unverified": [
                        {"dataset": e.dataset, "task": e.task, "episode_config": e.episode_config}
                        for e in result.unverified
                    ],
                }
                for board_id, result in board_results.items()
            }
            for model, board_results in results.items()
        },
    }


def is_complete(
    result: BoardResult,
) -> bool:
    """
    Checks whether a model has every entry of a board.

    Args:
        result: The model's result on the board.

    Returns:
        True if nothing is missing, mismatched or evaluated on other data.
        Unverified entries count.
    """
    return not result.missing and not result.mismatched and not result.data_mismatched


def print_model_report(
    model: str,
    model_report: Dict[str, Dict[str, Any]],
    boards: Dict[str, Board],
    has_data_reference: bool = True,
    single_seed_datasets: Sequence[str] = (),
) -> None:
    """
    Prints a model's scores, their breakdown, and what is missing.

    Args:
        model: The model folder name.
        model_report: The model's part of ``build_report``.
        boards: The boards that were scored.
        has_data_reference: Whether STEB ships a data reference for the version.
        single_seed_datasets: Datasets whose clustering run lacks the scores per
            seed. They are reported in a warning, not as missing runs.
    """
    print()
    print(colored(f"=== {model} ===", "cyan", attrs=["bold"]))
    print(f"{'Board':<34} {'Score':>7}  Entries")
    for board_id, board_report in model_report.items():
        not_counted = ("missing", "mismatched", "data_mismatched")
        n_present = board_report["n_entries"] - sum(len(board_report[key]) for key in not_counted)
        ranked = "" if board_report["ranked"] else "  (not ranked)"
        print(f"{board_id:<34} {format_score(board_report['score']):>7}  {n_present}/{board_report['n_entries']}{ranked}")

    complete = [board_id for board_id, r in model_report.items() if r["complete"]]
    incomplete = [board_id for board_id, r in model_report.items() if not r["complete"]]
    print()
    print(colored(f"Complete on {len(complete)} of {len(model_report)} boards: {', '.join(complete) or 'none'}", "green"))
    if incomplete:
        print(colored(f"Incomplete on: {', '.join(incomplete)}", "yellow"))

    for board_id, board_report in model_report.items():
        # A breakdown without a single complete component says nothing.
        if all(value is None for value in board_report["components"].values()):
            continue
        lines = describe_components(boards[board_id], board_report["components"])
        if lines:
            print()
            print(colored(f"{board_id} breakdown:", "cyan"))
            print("\n".join(lines))

    print_missing(model_report, single_seed_datasets)
    print_data_checks(model_report, has_data_reference)


def describe_components(
    board: Board,
    components: Dict[str, Optional[float]],
) -> List[str]:
    """
    Lists the task, axis and column means of a board, nested as the board aggregates them.

    Args:
        board: The board.
        components: The board result's components.

    Returns:
        One line per component, empty for boards without components.
    """
    fields = [level[0] for level in AGGREGATIONS[board.aggregation] if level in REPORTED_LEVELS]
    if not fields:
        return []

    outer, inner = fields[0], (fields[1] if len(fields) > 1 else None)
    lines = []
    for name in unique(getattr(entry, outer) for entry in board.entries):
        lines.append(f"  {outer} {name:<38} {format_score(components.get(name)):>7}")
        if inner is None:
            continue
        for sub in unique(getattr(e, inner) for e in board.entries if getattr(e, outer) == name):
            lines.append(f"    {inner} {sub:<35} {format_score(components.get(sub)):>7}")
    return lines


def print_missing(
    model_report: Dict[str, Dict[str, Any]],
    single_seed_datasets: Sequence[str] = (),
) -> None:
    """
    Prints the runs a model lacks, once each, grouped by task and episode configuration.

    Args:
        model_report: The model's part of ``build_report``.
        single_seed_datasets: Datasets whose clustering run is left out.
    """
    missing: Dict[Tuple[str, str], List[str]] = {}
    mismatched: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for board_report in model_report.values():
        for entry in board_report["missing"]:
            if entry["task"] == "clustering" and entry["dataset"] in single_seed_datasets:
                continue
            datasets = missing.setdefault((entry["task"], entry["episode_config"]), [])
            if entry["dataset"] not in datasets:
                datasets.append(entry["dataset"])
        for entry in board_report["mismatched"]:
            mismatched[entry["dataset"], entry["task"]] = (entry["expected"], entry["found"])

    if missing:
        n_missing = sum(len(datasets) for datasets in missing.values())
        print()
        print(colored(f"Missing runs ({n_missing}):", "yellow"))
        for (task, episode_config), datasets in sorted(missing.items()):
            print(f"  {task} at {episode_config}: {', '.join(sorted(datasets))}")
    if mismatched:
        print()
        print(colored(f"Runs with another episode configuration, which do not count ({len(mismatched)}):", "yellow"))
        for (dataset, task), (expected, found) in sorted(mismatched.items()):
            print(f"  {dataset} {task}: expected {expected}, found {found}")
    if missing or mismatched:
        print("Run them with: steb <model> --preset shared-task")


def print_data_checks(
    model_report: Dict[str, Dict[str, Any]],
    has_data_reference: bool,
) -> None:
    """
    Prints the runs whose data differ from the reference, and the runs that could not be checked, once each.

    Args:
        model_report: The model's part of ``build_report``.
        has_data_reference: Whether STEB ships a data reference for the version.
    """
    data_mismatched: Dict[Tuple[str, str, str], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    unverified: Set[Tuple[str, str, str]] = set()
    for board_report in model_report.values():
        for entry in board_report["data_mismatched"]:
            data_mismatched[entry["dataset"], entry["task"], entry["episode_config"]] = (entry["expected"], entry["found"])
        for entry in board_report["unverified"]:
            unverified.add((entry["dataset"], entry["task"], entry["episode_config"]))

    if data_mismatched:
        print()
        print(colored(f"Runs whose data differ from the reference, which do not count ({len(data_mismatched)}):", "red"))
        for (dataset, task, episode_config), (expected, found) in sorted(data_mismatched.items()):
            print(f"  {dataset} {task} at {episode_config}: expected {describe_fingerprint(expected)}, "
                  f"found {describe_fingerprint(found)}")
        print("Download these datasets again, then run them with: "
              "steb <model> --preset shared-task --dataset <names> --force-reload --force-rerun")

    if not unverified:
        return
    print()
    if not has_data_reference:
        print(colored(f"Unverified runs ({len(unverified)}): this board version ships no data reference, "
                      f"so the data of no run is checked.", "yellow"))
        return
    shown = [" ".join(key[:2]) for key in sorted(unverified)][:UNVERIFIED_SHOWN]
    more = len(unverified) - len(shown)
    print(colored(f"Unverified runs ({len(unverified)}), scored, but their data could not be checked:", "yellow"))
    print(f"  {', '.join(shown)}" + (f", and {more} more (see --json)" if more else ""))
    print("Usually they have no data.json, because they were run before STEB recorded the evaluated data. "
          "Run them again with --force-rerun to check them.")


def find_token_cap_runs(
    results_dirs: Sequence[str],
    models: Sequence[str],
) -> List[str]:
    """
    Finds runs made with ``--truncate`` or ``--max-tokens``, which are not scored.

    Such runs are written one folder deeper (``<task>/tokens_<N>/metrics.json``),
    so they would otherwise only show up as missing.

    Args:
        results_dirs: The results folders.
        models: The model folder names.

    Returns:
        One warning per model that has such runs.
    """
    warnings = []
    for model in models:
        n_runs = sum(
            1 for results_dir in results_dirs
            for _ in Path(results_dir).glob(f"*/{model}/*/*/tokens_*/metrics.json")
        )
        if n_runs:
            warnings.append(
                f"WARNING: {model} has {n_runs} run(s) made with --truncate or --max-tokens "
                f"(in tokens_* folders). They are not scored."
            )
    return warnings


def format_score(
    value: Optional[float],
) -> str:
    """
    Formats a score for display.

    Args:
        value: A score times 100, or None.

    Returns:
        The score with two decimals, or ``null``.
    """
    return "null" if value is None else f"{value:.2f}"


def unique(
    values: Any,
) -> List[Any]:
    """
    Removes repeated values, keeping the first occurrence of each.

    Args:
        values: An iterable of hashable values.

    Returns:
        The values in order of first occurrence.
    """
    return list(dict.fromkeys(values))
