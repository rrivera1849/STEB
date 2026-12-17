"""Loads the frozen board definitions shipped in ``steb/scoring/boards``."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import yaml

BOARDS_DIR = Path(__file__).parent / "boards"

# Nesting of each aggregation, outermost level first. Entries that agree on
# every level are averaged, then each level is averaged up to the board score.
AGGREGATIONS: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "operational": (("task",), ("cluster",)),
    "definitional": (("axis",), ("column",), ("task", "metric")),
    "multilingual": (("task",),),
    "mean": (),
}


@dataclass(frozen=True)
class BoardEntry:
    """One score that a board requires.

    Attributes:
        dataset: The dataset name.
        task: The task name.
        metric: The metric to score.
        episode_config: The episode configuration that counts, e.g. ``"1_200"``.
        cluster: The redundancy cluster within the task (operational board).
        column: The attribute column (definitional board).
        axis: The axis that the column belongs to (definitional board).
    """
    dataset: str
    task: str
    metric: str
    episode_config: str
    cluster: Optional[str] = None
    column: Optional[str] = None
    axis: Optional[str] = None


@dataclass(frozen=True)
class Board:
    """A board definition.

    Attributes:
        id: The board identifier.
        title: The display title.
        track: The shared task track, if any.
        ranked: Whether models are ranked on this board.
        aggregation: A key of ``AGGREGATIONS``.
        entries: Every score the board requires.
    """
    id: str
    title: str
    track: Optional[str]
    ranked: bool
    aggregation: str
    entries: Tuple[BoardEntry, ...]


def get_board_path(
    version: str,
) -> Path:
    """
    Returns the path of a board file shipped with STEB.

    Args:
        version: The board version, e.g. ``"paper"``.

    Returns:
        The path of the YAML file.

    Raises:
        ValueError: If STEB does not ship that version.
    """
    path = BOARDS_DIR / f"{version}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in BOARDS_DIR.glob("*.yaml"))
        raise ValueError(f"Unknown board version '{version}'. Available versions: {available}.")
    return path


def load_boards(
    path: Union[str, Path],
) -> Dict[str, Board]:
    """
    Loads a board file.

    Args:
        path: The board file, e.g. from ``get_board_path``.

    Returns:
        A dict mapping board id to board, in file order.

    Raises:
        ValueError: If two boards share an id, or a board is malformed.
    """
    with open(path, encoding="utf-8") as f:
        boards = [_parse_board(raw) for raw in yaml.safe_load(f)["boards"]]

    by_id = {board.id: board for board in boards}
    if len(by_id) != len(boards):
        raise ValueError(f"{path}: board ids are not unique.")
    return by_id


def _parse_board(
    raw: Dict[str, Any],
) -> Board:
    """
    Parses and validates one board of a board file.

    Args:
        raw: The board as read from YAML.

    Returns:
        The parsed board.

    Raises:
        ValueError: If the aggregation is unknown, or the entries are empty,
            repeated, lack a field that the aggregation groups by, or have
            an episode configuration that is not a string.
    """
    if raw["aggregation"] not in AGGREGATIONS:
        raise ValueError(f"Board '{raw['id']}': unknown aggregation '{raw['aggregation']}'.")
    if not raw["entries"]:
        raise ValueError(f"Board '{raw['id']}' has no entries.")

    entries = tuple(BoardEntry(**entry) for entry in raw["entries"])
    repeated = [entry for entry, count in Counter(entries).items() if count > 1]
    if repeated:
        raise ValueError(f"Board '{raw['id']}': repeated entries {repeated}.")

    required = {field for level in AGGREGATIONS[raw["aggregation"]] for field in level}
    for entry in entries:
        # YAML reads an unquoted 1_200 as the number 1200.
        if not isinstance(entry.episode_config, str):
            raise ValueError(f"Board '{raw['id']}': quote the episode_config of {entry}.")
        if any(getattr(entry, field) is None for field in required):
            raise ValueError(f"Board '{raw['id']}': {entry} must set {sorted(required)}.")

    return Board(**{**raw, "entries": entries})
