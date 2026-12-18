"""Scores models against boards.

A model's result depends only on the board and on that model's own records,
so adding or removing another model never changes it.
"""
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..fingerprint import DATA_MISMATCH, VERIFIED, compare_fingerprints
from .board import AGGREGATIONS, Board, BoardEntry, DataReference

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
class DataMismatch:
    """A run that does not count because it evaluated other data than the reference.

    Attributes:
        entry: The board entry.
        expected: The fingerprint of the reference data.
        found: The fingerprint of the run's data.
    """
    entry: BoardEntry
    expected: Dict[str, Any]
    found: Dict[str, Any]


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
        data_mismatched: The board entries whose run evaluated other data than
            the data reference. They do not count, and are not repeated in
            ``missing``. Empty when scoring without a data reference.
        unverified: The board entries that count, but whose data could not be
            checked: the run has no ``data.json``, or the reference has no
            fingerprint for it. Empty when scoring without a data reference.
    """
    score: Optional[float]
    components: Dict[str, Optional[float]]
    missing: Tuple[BoardEntry, ...]
    mismatched: Tuple[EpisodeMismatch, ...]
    data_mismatched: Tuple[DataMismatch, ...] = ()
    unverified: Tuple[BoardEntry, ...] = ()


def score_models(
    records: Iterable[Dict[str, Any]],
    boards: Dict[str, Board],
    data_reference: Optional[DataReference] = None,
) -> Dict[str, Dict[str, BoardResult]]:
    """
    Scores every model found in the records on every board.

    Args:
        records: Score records from ``collect_scores`` or ``read_scores``.
        boards: Board definitions from ``load_boards``.
        data_reference: From ``load_data_reference``. With it, a run whose data
            fingerprint differs from the reference does not count, and runs
            that cannot be checked are listed as unverified. Without it, the
            data is not checked.

    Returns:
        A dict mapping model name to a dict mapping board id to its result.
    """
    return {
        model: {board_id: _score_board(runs, board, data_reference) for board_id, board in boards.items()}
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
    data_reference: Optional[DataReference] = None,
) -> BoardResult:
    """
    Scores one model on one board.

    Args:
        runs: The model's runs.
        board: The board definition.
        data_reference: The data reference, or None to not check the data.

    Returns:
        The model's result on the board.
    """
    data_mismatched = tuple(
        mismatch for e in board.entries
        if (mismatch := _get_data_mismatch(runs, e, data_reference)) is not None
    )
    rejected = {(m.entry.dataset, m.entry.task) for m in data_mismatched}
    counted = {key: run for key, run in runs.items() if key not in rejected}

    components: Dict[str, Optional[float]] = {}
    score = _nested_mean(counted, board.entries, AGGREGATIONS[board.aggregation], components)
    return BoardResult(
        score=score,
        components=components,
        missing=tuple(
            e for e in board.entries
            if _get_value(counted, e) is None
            and _get_mismatch(runs, e) is None
            and (e.dataset, e.task) not in rejected
        ),
        mismatched=tuple(
            mismatch for e in board.entries
            if (mismatch := _get_mismatch(runs, e)) is not None
        ),
        data_mismatched=data_mismatched,
        unverified=() if data_reference is None else tuple(
            e for e in board.entries
            if _get_value(counted, e) is not None
            and _check_data(runs[e.dataset, e.task], e, data_reference) != VERIFIED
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


def _get_data_mismatch(
    runs: ModelRuns,
    entry: BoardEntry,
    data_reference: Optional[DataReference],
) -> Optional[DataMismatch]:
    """
    Checks whether a model's run of an entry evaluated other data than the reference.

    Args:
        runs: The model's runs.
        entry: The entry to look up.
        data_reference: The data reference, or None to not check the data.

    Returns:
        The mismatch, or None if the run is absent, has another episode
        configuration, or its data agree with the reference or cannot be checked.
    """
    run = runs.get((entry.dataset, entry.task))
    if data_reference is None or run is None or run["episode_config"] != entry.episode_config:
        return None
    if _check_data(run, entry, data_reference) != DATA_MISMATCH:
        return None
    return DataMismatch(
        entry=entry,
        expected=data_reference[entry.dataset, entry.task, entry.episode_config],
        found=run["data"],
    )


def _check_data(
    run: Dict[str, Any],
    entry: BoardEntry,
    data_reference: DataReference,
) -> str:
    """
    Compares the data fingerprint of a run with the reference of its entry.

    Args:
        run: The model's run of the entry, at the entry's episode configuration.
        entry: The entry.
        data_reference: The data reference.

    Returns:
        A result of ``steb.fingerprint.compare_fingerprints``.
    """
    expected = data_reference.get((entry.dataset, entry.task, entry.episode_config))
    return compare_fingerprints(expected, run.get("data"))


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
