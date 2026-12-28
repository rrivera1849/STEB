"""Builds the data file of the static leaderboard page from a tidy scores file.

Scores every model of a ``scores.jsonl`` file on every board of one board
version with ``steb.scoring``, and writes one JSON file for the page in
``leaderboard/``. The same payload is also written as a small JavaScript
file, so that the page works when opened straight from disk, where browsers
refuse to ``fetch`` local files.

The payload holds, for each board, every model's score, rank, task, axis and
column means, and its missing and mismatched entries, plus every model's
value on every board entry. All numbers are unrounded and times 100.

Usage:
    python scripts/build_leaderboard_data.py --scores scores_v1.jsonl --version v1
    python scripts/build_leaderboard_data.py --scores scores_paper.jsonl --version paper
    python scripts/build_leaderboard_data.py --scores scores_v1.jsonl --version v1 --submissions submissions
    python scripts/build_leaderboard_data.py --scores scores_v1.jsonl --version v1 --debug
"""
import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from steb.scoring import Board, BoardEntry, BoardResult, get_board_path, load_boards, read_scores, score_models
from steb.submission import load_submissions

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_FILE = REPO_ROOT / "scripts" / "models_all.txt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "leaderboard" / "data"

# The page reads the JavaScript copy of the payload from this global.
JS_GLOBAL = "STEB_LEADERBOARD_DATA"

DEBUG_MODELS = 3

SHARED_TASK_CATEGORY = "Shared task submission"
COMMUNITY_CATEGORY = "Community submission"

# Maps aggregation -> entry fields that name the columns shown next to the score.
COLUMN_FIELDS: Dict[str, Tuple[str, ...]] = {
    "operational": ("task",),
    "definitional": ("column", "axis"),
    "multilingual": ("task",),
    "mean": (),
}

# (dataset, task, metric, episode_config) identifies one value of a model.
EntryKey = Tuple[str, str, str, str]


def parse_args() -> argparse.Namespace:
    """
    Parses command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", type=Path, required=True, help="Tidy scores.jsonl file.")
    parser.add_argument("--version", required=True, help="Board version shipped with STEB, e.g. v1 or paper.")
    parser.add_argument(
        "--submissions",
        type=Path,
        default=None,
        help="Folder of merged submissions to add, laid out as <version>/<user>/<name>.json.",
    )
    parser.add_argument(
        "--models-file",
        type=Path,
        default=DEFAULT_MODELS_FILE,
        help="Model list whose '# ...' headers name the model categories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON file to write (default: leaderboard/data/<version>.json). A .js copy is written next to it.",
    )
    parser.add_argument(
        "--frozen-date",
        default=None,
        help="Date the boards were frozen (default: date of the board file's last commit).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"Only keep the first {DEBUG_MODELS} models and print what is built.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point of the leaderboard data builder."""
    args = parse_args()
    board_path = get_board_path(args.version)
    output = args.output or DEFAULT_OUTPUT_DIR / f"{args.version}.json"

    records = read_scores(args.scores)
    if args.debug:
        kept = sorted({record["model"] for record in records})[:DEBUG_MODELS]
        records = [record for record in records if record["model"] in kept]
        print(f"[debug] {len(records)} records of {kept}")

    model_info = read_model_info(args.models_file)
    if args.submissions:
        records, model_info = add_submissions(records, model_info, load_submissions(args.submissions, args.version))

    payload = build_payload(
        records,
        load_boards(board_path),
        version=args.version,
        model_info=model_info,
        frozen_date=args.frozen_date or get_frozen_date(board_path),
        scores_file=args.scores.name,
        progress_bar=True,
    )
    if args.debug:
        print_debug_summary(payload)

    write_payload(payload, output)
    print(f"Wrote {output} and {output.with_suffix('.js')} ({len(payload['models'])} models, {len(payload['boards'])} boards).")


def add_submissions(
    records: Sequence[Dict[str, Any]],
    model_info: Dict[str, Dict[str, Optional[str]]],
    submissions: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Optional[str]]]]:
    """
    Adds submissions to the baselines.

    Args:
        records: The score records of the baselines.
        model_info: From ``read_model_info``.
        submissions: From ``steb.submission.load_submissions``.

    Returns:
        The records and the model info, with the submissions added. Each links
        to the commit that was submitted.

    Raises:
        ValueError: If a submission has the name of a baseline.
    """
    taken = {record["model"] for record in records}
    clashes = sorted(s["name"] for s in submissions if s["name"] in taken)
    if clashes:
        raise ValueError(f"Submissions named like a model that is already on the leaderboard: {clashes}.")
    all_records = [*records, *(record for s in submissions for record in s["records"])]
    submitted_info = {
        s["name"]: {
            "url": f"https://huggingface.co/{s['hf_id']}/tree/{s['revision']}",
            "category": SHARED_TASK_CATEGORY if s["tracks"] else COMMUNITY_CATEGORY,
            "team": s["team"],
            "tracks": s["tracks"],
        }
        for s in submissions
    }
    return all_records, {**model_info, **submitted_info}


def build_payload(
    records: Sequence[Dict[str, Any]],
    boards: Dict[str, Board],
    version: str,
    model_info: Dict[str, Dict[str, Optional[str]]],
    frozen_date: Optional[str],
    scores_file: Optional[str] = None,
    progress_bar: bool = False,
) -> Dict[str, Any]:
    """
    Builds the leaderboard payload of one board version.

    Scores, components, missing and mismatched entries come from
    ``score_models`` unchanged. Only ranks and the per-entry values are
    added here.

    Args:
        records: Score records from ``read_scores``.
        boards: Board definitions from ``load_boards``.
        version: The board version, e.g. ``"v1"``.
        model_info: Maps short model name to its ``url`` and ``category``,
            from ``read_model_info``, and for submissions also its ``team`` and
            shared-task ``tracks``. Whatever is absent from it is None.
        frozen_date: The date the boards were frozen, if known.
        scores_file: The name of the scores file, recorded for reference.
        progress_bar: Whether to show a progress bar.

    Returns:
        A JSON-serializable dict with ``version``, ``frozen_date``,
        ``generated_at``, ``scores_file``, ``models``, ``entries``,
        ``values`` and ``boards``.
    """
    results = score_models(records, boards)
    models = sorted(results)
    entries = list(dict.fromkeys(_entry_key(e) for board in boards.values() for e in board.entries))
    entry_index = {key: i for i, key in enumerate(entries)}

    return {
        "version": version,
        "frozen_date": frozen_date,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scores_file": scores_file,
        "models": {
            model: {
                "url": model_info.get(model, {}).get("url"),
                "category": model_info.get(model, {}).get("category"),
                "team": model_info.get(model, {}).get("team"),
                "tracks": model_info.get(model, {}).get("tracks"),
            }
            for model in models
        },
        "entries": [dict(zip(("dataset", "task", "metric", "episode_config"), key)) for key in entries],
        "values": _get_entry_values(records, entries, models),
        "boards": [
            _build_board(board, {model: results[model][board.id] for model in models}, entry_index)
            for board in tqdm(boards.values(), desc="boards", disable=not progress_bar)
        ],
    }


def rank_scores(
    scores: Dict[str, Optional[float]],
) -> Dict[str, Optional[int]]:
    """
    Ranks models by score, highest first, with competition ranking.

    Tied scores share a rank and the next rank skips accordingly
    (1, 2, 2, 4). Ties are only exact ties of the unrounded score. A model
    without a score gets no rank.

    Args:
        scores: Maps model name to its score, or None.

    Returns:
        A dict mapping model name to its rank, or None.
    """
    ordered = sorted((score for score in scores.values() if score is not None), reverse=True)
    first_position = {}
    for position, score in enumerate(ordered, start=1):
        first_position.setdefault(score, position)
    return {model: None if score is None else first_position[score] for model, score in scores.items()}


def read_model_info(
    models_file: Path,
) -> Dict[str, Dict[str, Optional[str]]]:
    """
    Reads each model's Hugging Face URL and category from a model list.

    The category is the text of the last ``# ...`` header above the model.
    Only entries that look like a Hub repo id (``owner/name``) get a URL.

    Args:
        models_file: A model list such as ``scripts/models_all.txt``.

    Returns:
        A dict mapping short model name to its ``url`` and ``category``.
    """
    info: Dict[str, Dict[str, Optional[str]]] = {}
    category = None
    for line in Path(models_file).read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if entry.startswith("#"):
            category = entry.lstrip("#").strip() or None
            continue
        if not entry:
            continue

        short_name = os.path.basename(entry.rstrip("/"))
        url = f"https://huggingface.co/{entry}" if "/" in entry else None
        info[short_name] = {"url": url, "category": category}
    return info


def get_frozen_date(
    board_path: Path,
) -> Optional[str]:
    """
    Returns the date of the last commit that changed a board file.

    Args:
        board_path: The board file.

    Returns:
        The date as ``YYYY-MM-DD``, or None outside a git checkout.
    """
    try:
        output = subprocess.run(
            ["git", "log", "-1", "--format=%cs", "--", board_path.name],
            cwd=board_path.parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return output or None


def write_payload(
    payload: Dict[str, Any],
    output: Path,
) -> None:
    """
    Writes the payload as JSON, and as a JavaScript file next to it.

    The JavaScript file registers the payload under its version in the
    ``STEB_LEADERBOARD_DATA`` global.

    Args:
        payload: The payload from ``build_payload``.
        output: The JSON file to write.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    output.write_text(text, encoding="utf-8")
    output.with_suffix(".js").write_text(
        f"window.{JS_GLOBAL} = window.{JS_GLOBAL} || {{}};\n"
        f"window.{JS_GLOBAL}[{json.dumps(payload['version'])}] = {text};\n",
        encoding="utf-8",
    )


def print_debug_summary(
    payload: Dict[str, Any],
) -> None:
    """
    Prints what the payload holds, board by board.

    Args:
        payload: The payload from ``build_payload``.
    """
    print(f"[debug] version={payload['version']} frozen_date={payload['frozen_date']} entries={len(payload['entries'])}")
    for model, info in payload["models"].items():
        print(f"[debug] model {model}: {info}")
    for board in payload["boards"]:
        print(f"[debug] board {board['id']} ({board['n_datasets']} datasets, ranked={board['ranked']})")
        for column in board["columns"]:
            print(f"[debug]   column {column['name']}: {len(column['entries'])} entries, metrics {column['metrics']}")
        for result in board["results"]:
            print(
                f"[debug]   rank={result['rank']} {result['model']}: score={result['score']} "
                f"missing={len(result['missing'])} mismatched={len(result['mismatched'])}"
            )


def _build_board(
    board: Board,
    results: Dict[str, BoardResult],
    entry_index: Dict[EntryKey, int],
) -> Dict[str, Any]:
    """
    Builds the payload of one board.

    Args:
        board: The board definition.
        results: Maps model name to its result on this board.
        entry_index: Maps an entry key to its position in the payload's entries.

    Returns:
        The board's id, title, track, ranked flag, aggregation, dataset
        count, metrics, entries, columns and per-model results, best first.
    """
    ranks = rank_scores({model: result.score for model, result in results.items()})
    if not board.ranked:
        ranks = {model: None for model in ranks}

    def get_order(
        model: str,
    ) -> Tuple[bool, float, str]:
        """
        Returns a sort key that puts the best score first and null scores last.

        Args:
            model: The model name.

        Returns:
            Whether the score is null, the negated score, and the model name.
        """
        score = results[model].score
        return (score is None, -(score or 0.0), model)

    return {
        "id": board.id,
        "title": board.title,
        "track": board.track,
        "ranked": board.ranked,
        "aggregation": board.aggregation,
        "n_datasets": len({entry.dataset for entry in board.entries}),
        "metrics": sorted({entry.metric for entry in board.entries}),
        "entries": [_board_entry(entry, entry_index) for entry in board.entries],
        "columns": _get_columns(board),
        "results": [
            {
                "model": model,
                "score": results[model].score,
                "rank": ranks[model],
                "components": results[model].components,
                "missing": [entry_index[_entry_key(e)] for e in results[model].missing],
                "mismatched": [
                    {"entry": entry_index[_entry_key(m.entry)], "expected": m.expected, "found": m.found}
                    for m in results[model].mismatched
                ],
            }
            for model in sorted(results, key=get_order)
        ],
    }


def _get_columns(
    board: Board,
) -> List[Dict[str, Any]]:
    """
    Lists the columns shown next to a board's score, in board order.

    Each column is a component of ``BoardResult.components``. A definitional
    axis follows its columns, and is left out when it holds a single column
    of the same name.

    Args:
        board: The board definition.

    Returns:
        A list of dicts with the column ``name``, its ``level`` (the entry
        field it groups by), the positions of its ``entries`` in the board's
        entries, and its ``metrics``.
    """
    columns: Dict[str, Dict[str, Any]] = {}
    fields = COLUMN_FIELDS[board.aggregation]
    for position, entry in enumerate(board.entries):
        for field in fields:
            name = getattr(entry, field)
            column = columns.setdefault(name, {"name": name, "level": field, "entries": [], "metrics": set()})
            if column["level"] == field:
                column["entries"].append(position)
                column["metrics"].add(entry.metric)

    if board.aggregation == "definitional":
        columns = _order_axes_after_columns(board, columns)
    return [{**column, "metrics": sorted(column["metrics"])} for column in columns.values()]


def _order_axes_after_columns(
    board: Board,
    columns: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Reorders definitional columns so that each axis follows its own columns.

    Args:
        board: The definitional board.
        columns: Maps column name to column, in first-seen order.

    Returns:
        The same columns, reordered.
    """
    ordered: Dict[str, Dict[str, Any]] = {}
    axes = list(dict.fromkeys(entry.axis for entry in board.entries))
    for axis in axes:
        for name in dict.fromkeys(entry.column for entry in board.entries if entry.axis == axis):
            ordered[name] = columns[name]
        ordered.setdefault(axis, columns[axis])
    return ordered


def _board_entry(
    entry: BoardEntry,
    entry_index: Dict[EntryKey, int],
) -> Dict[str, Any]:
    """
    Describes one board entry for the page.

    Args:
        entry: The board entry.
        entry_index: Maps an entry key to its position in the payload's entries.

    Returns:
        A dict with the entry's position in the payload's entries, and its
        cluster, column and axis where set.
    """
    groups = {field: getattr(entry, field) for field in ("cluster", "column", "axis") if getattr(entry, field)}
    return {"entry": entry_index[_entry_key(entry)], **groups}


def _get_entry_values(
    records: Sequence[Dict[str, Any]],
    entries: Sequence[EntryKey],
    models: Sequence[str],
) -> Dict[str, List[Optional[float]]]:
    """
    Looks up every model's value on every entry, times 100.

    A run with another episode configuration than the entry's has no value,
    as in scoring.

    Args:
        records: Score records from ``read_scores``.
        entries: The entry keys, in payload order.
        models: The model names.

    Returns:
        A dict mapping model name to its values, aligned with ``entries``.
    """
    runs = {(r["model"], r["dataset"], r["task"]): r for r in records}

    def get_value(
        model: str,
        key: EntryKey,
    ) -> Optional[float]:
        """
        Looks up one model's value on one entry.

        Args:
            model: The model name.
            key: The entry key.

        Returns:
            The value times 100, or None.
        """
        dataset, task, metric, episode_config = key
        run = runs.get((model, dataset, task))
        if run is None or run["episode_config"] != episode_config or metric not in run["metrics"]:
            return None
        return 100 * run["metrics"][metric]

    return {model: [get_value(model, key) for key in entries] for model in models}


def _entry_key(
    entry: BoardEntry,
) -> EntryKey:
    """
    Returns the key that identifies a board entry's value.

    Args:
        entry: The board entry.

    Returns:
        The entry's dataset, task, metric and episode configuration.
    """
    return (entry.dataset, entry.task, entry.metric, entry.episode_config)


if __name__ == "__main__":
    main()
