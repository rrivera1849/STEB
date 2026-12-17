"""Scores models against boards.

A model's result depends only on the board and on that model's own records,
so adding or removing another model never changes it.
"""
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .board import AGGREGATIONS, Board, BoardEntry

# Grouping levels whose means are reported next to the board score.
REPORTED_LEVELS = {("task",), ("axis",), ("column",)}

# Maps (dataset, task) -> score record for a single model
ModelRuns = Dict[Tuple[str, str], Dict[str, Any]]


@dataclass(frozen=True)
class EpisodeMismatch:
    """A run that does not count because of its episode configuration.

    Attributes:
        entry: The board entry.
        expected: The episode configuration that the board requires.
        found: The episode configuration of the model's run.
    """
    entry: BoardEntry
    expected: str
    found: str


@dataclass(frozen=True)
class BoardResult:
    """A model's result on one board.

    Attributes:
        score: The unrounded board score times 100, or None if the model
            has no valid score for any entry of the board.
        components: Unrounded task, axis and column means times 100. A
            component is None if any of its own entries has no valid score.
        missing: The board entries that the model has no score for.
        mismatched: The board entries that the model ran with another episode
            configuration. They are not repeated in ``missing``.
    """
    score: Optional[float]
    components: Dict[str, Optional[float]]
    missing: Tuple[BoardEntry, ...]
    mismatched: Tuple[EpisodeMismatch, ...]


def score_models(
    records: Iterable[Dict[str, Any]],
    boards: Dict[str, Board],
) -> Dict[str, Dict[str, BoardResult]]:
    """
    Scores every model found in the records on every board.

    Args:
        records: Score records from ``collect_scores`` or ``read_scores``.
        boards: Board definitions from ``load_boards``.

    Returns:
        A dict mapping model name to a dict mapping board id to its result.
    """
    return {
        model: {board_id: _score_board(runs, board) for board_id, board in boards.items()}
        for model, runs in _index_by_model(records).items()
    }


def find_missing_entries(
    records: Iterable[Dict[str, Any]],
    entries: Sequence[BoardEntry],
    models: Iterable[str],
) -> Dict[str, List[BoardEntry]]:
    """
    Finds the entries that each model has no valid score for.

    This includes runs with another episode configuration than the entry's.

    Args:
        records: Score records from ``collect_scores`` or ``read_scores``.
        entries: The entries that are required.
        models: The models to check. They may be absent from the records.

    Returns:
        A dict mapping each incomplete model to its missing entries.
    """
    runs_by_model = _index_by_model(records)
    missing = {
        model: [e for e in entries if _get_value(runs_by_model.get(model, {}), e) is None]
        for model in sorted(models)
    }
    return {model: lacking for model, lacking in missing.items() if lacking}


def _index_by_model(
    records: Iterable[Dict[str, Any]],
) -> Dict[str, ModelRuns]:
    """
    Indexes score records by model, then by dataset and task.

    Args:
        records: The score records.

    Returns:
        A dict mapping model name to its runs.
    """
    indexed: Dict[str, ModelRuns] = {}
    for record in records:
        indexed.setdefault(record["model"], {})[record["dataset"], record["task"]] = record
    return indexed


def _score_board(
    runs: ModelRuns,
    board: Board,
) -> BoardResult:
    """
    Scores one model on one board.

    Args:
        runs: The model's runs.
        board: The board definition.

    Returns:
        The model's result on the board.
    """
    components: Dict[str, Optional[float]] = {}
    score = _nested_mean(runs, board.entries, AGGREGATIONS[board.aggregation], components)
    return BoardResult(
        score=score,
        components=components,
        missing=tuple(
            e for e in board.entries
            if _get_value(runs, e) is None and _get_mismatch(runs, e) is None
        ),
        mismatched=tuple(
            mismatch for e in board.entries
            if (mismatch := _get_mismatch(runs, e)) is not None
        ),
    )


def _nested_mean(
    runs: ModelRuns,
    entries: Sequence[BoardEntry],
    levels: Sequence[Tuple[str, ...]],
    components: Dict[str, Optional[float]],
) -> Optional[float]:
    """
    Averages entries within their innermost group, then each level upwards.

    Args:
        runs: The model's runs.
        entries: The entries to average.
        levels: The grouping levels, outermost first.
        components: Filled in place with the mean of each reported group.

    Returns:
        The mean times 100, or None if any entry has no valid score.
    """
    if not levels:
        values = [_get_value(runs, entry) for entry in entries]
        return None if None in values else 100 * _mean(values)

    level, *inner_levels = levels
    groups: Dict[str, List[BoardEntry]] = {}
    for entry in entries:
        name = " ".join(getattr(entry, field) for field in level)
        groups.setdefault(name, []).append(entry)

    group_means = []
    for name, group in groups.items():
        group_mean = _nested_mean(runs, group, inner_levels, components)
        group_means.append(group_mean)
        if level in REPORTED_LEVELS:
            components[name] = group_mean

    return None if None in group_means else _mean(group_means)


def _get_mismatch(
    runs: ModelRuns,
    entry: BoardEntry,
) -> Optional[EpisodeMismatch]:
    """
    Checks whether a model ran an entry with another episode configuration.

    Args:
        runs: The model's runs.
        entry: The entry to look up.

    Returns:
        The mismatch, or None if the run is absent or has the right one.
    """
    run = runs.get((entry.dataset, entry.task))
    if run is None or run["episode_config"] == entry.episode_config:
        return None
    return EpisodeMismatch(
        entry=entry,
        expected=entry.episode_config,
        found=run["episode_config"],
    )


def _get_value(
    runs: ModelRuns,
    entry: BoardEntry,
) -> Optional[float]:
    """
    Returns a model's raw value for an entry.

    Args:
        runs: The model's runs.
        entry: The entry to look up.

    Returns:
        The value, or None if it is absent or comes from another episode
        configuration.
    """
    run = runs.get((entry.dataset, entry.task))
    if run is None or run["episode_config"] != entry.episode_config:
        return None
    return run["metrics"].get(entry.metric)


def _mean(
    values: Sequence[float],
) -> float:
    """
    Returns the arithmetic mean of a non-empty sequence.

    Args:
        values: The values to average.

    Returns:
        The mean.
    """
    return sum(values) / len(values)
