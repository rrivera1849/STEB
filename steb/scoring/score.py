"""Scores models against boards.

A model's result depends only on the board and on that model's own records,
so adding or removing another model never changes it.
"""
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .board import AGGREGATIONS, Board, BoardEntry

# Grouping levels whose means are reported next to the board score.
REPORTED_LEVELS = {("task",), ("axis",), ("column",)}

# Maps (dataset, task, metric) -> raw value for a single model
ModelScores = Dict[Tuple[str, str, str], float]


@dataclass(frozen=True)
class BoardResult:
    """A model's result on one board.

    Attributes:
        score: The unrounded board score times 100, or None if the model
            lacks any entry of the board.
        components: Unrounded task, axis and column means times 100. A
            component is None if the model lacks any of its own entries.
        missing: The board entries that the model lacks.
    """
    score: Optional[float]
    components: Dict[str, Optional[float]]
    missing: Tuple[BoardEntry, ...]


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
        model: {board_id: _score_board(scores, board) for board_id, board in boards.items()}
        for model, scores in _index_by_model(records).items()
    }


def find_missing_entries(
    records: Iterable[Dict[str, Any]],
    entries: Sequence[BoardEntry],
    models: Iterable[str],
) -> Dict[str, List[BoardEntry]]:
    """
    Finds the entries that each model has no score for.

    Args:
        records: Score records from ``collect_scores`` or ``read_scores``.
        entries: The entries that are required.
        models: The models to check. They may be absent from the records.

    Returns:
        A dict mapping each incomplete model to its missing entries.
    """
    scores_by_model = _index_by_model(records)
    missing = {
        model: _get_missing(scores_by_model.get(model, {}), entries)
        for model in sorted(models)
    }
    return {model: lacking for model, lacking in missing.items() if lacking}


def _index_by_model(
    records: Iterable[Dict[str, Any]],
) -> Dict[str, ModelScores]:
    """
    Indexes raw metric values by model, then by dataset, task and metric.

    Args:
        records: The score records.

    Returns:
        A dict mapping model name to its scores.
    """
    indexed: Dict[str, ModelScores] = {}
    for record in records:
        scores = indexed.setdefault(record["model"], {})
        for metric, value in record["metrics"].items():
            scores[record["dataset"], record["task"], metric] = value
    return indexed


def _score_board(
    scores: ModelScores,
    board: Board,
) -> BoardResult:
    """
    Scores one model on one board.

    Args:
        scores: The model's scores.
        board: The board definition.

    Returns:
        The model's result on the board.
    """
    components: Dict[str, Optional[float]] = {}
    score = _nested_mean(scores, board.entries, AGGREGATIONS[board.aggregation], components)
    return BoardResult(
        score=score,
        components=components,
        missing=tuple(_get_missing(scores, board.entries)),
    )


def _nested_mean(
    scores: ModelScores,
    entries: Sequence[BoardEntry],
    levels: Sequence[Tuple[str, ...]],
    components: Dict[str, Optional[float]],
) -> Optional[float]:
    """
    Averages entries within their innermost group, then each level upwards.

    Args:
        scores: The model's scores.
        entries: The entries to average.
        levels: The grouping levels, outermost first.
        components: Filled in place with the mean of each reported group.

    Returns:
        The mean times 100, or None if any entry is missing.
    """
    if not levels:
        if _get_missing(scores, entries):
            return None
        return 100 * _mean([scores[e.dataset, e.task, e.metric] for e in entries])

    level, *inner_levels = levels
    groups: Dict[str, List[BoardEntry]] = {}
    for entry in entries:
        name = " ".join(getattr(entry, field) for field in level)
        groups.setdefault(name, []).append(entry)

    group_means = []
    for name, group in groups.items():
        group_mean = _nested_mean(scores, group, inner_levels, components)
        group_means.append(group_mean)
        if level in REPORTED_LEVELS:
            components[name] = group_mean

    return None if None in group_means else _mean(group_means)


def _get_missing(
    scores: ModelScores,
    entries: Iterable[BoardEntry],
) -> List[BoardEntry]:
    """
    Returns the entries without a score.

    Args:
        scores: One model's scores.
        entries: The entries to look up.

    Returns:
        The missing entries, in order.
    """
    return [e for e in entries if (e.dataset, e.task, e.metric) not in scores]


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
