"""Loads the frozen board definitions shipped in ``steb/scoring/boards``."""
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import yaml

from ..fingerprint import FINGERPRINT_FIELDS, is_fingerprint
from ..versions import get_data_version

BOARDS_DIR = Path(__file__).parent / "boards"

# Maps (dataset, task, episode_config) -> the fingerprint of the data a run must evaluate
DataReference = Dict[Tuple[str, str, str], Dict[str, Any]]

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
    # Compared by name, because some disks would also find "V1.1".
    available = sorted(p.stem for p in BOARDS_DIR.glob("*.yaml"))
    if version not in available:
        raise ValueError(f"Unknown board version '{version}'. Available versions: {available}.")
    return BOARDS_DIR / f"{version}.yaml"


def get_data_reference_path(
    version: str,
) -> Path:
    """
    Returns the path of the data reference of a board version.

    The file is built by ``scripts/build_data_reference.py``. It may not exist,
    e.g. for the ``paper`` version. Versions that score the same data share one.

    Args:
        version: The board version, e.g. ``"v1"``.

    Returns:
        The path of the JSON file.
    """
    return BOARDS_DIR / f"{get_data_version(version)}_data.json"


def load_data_reference(
    path: Union[str, Path],
) -> Optional[DataReference]:
    """
    Loads a data reference file.

    Args:
        path: The file, e.g. from ``get_data_reference_path``.

    Returns:
        The fingerprint of every run in it (the fields of
        ``FINGERPRINT_FIELDS``), or None if the file does not exist.

    Raises:
        ValueError: If an entry is not a fingerprint, or is repeated.
    """
    path = Path(path)
    if not path.exists():
        return None

    reference: DataReference = {}
    for entry in json.loads(path.read_text(encoding="utf-8"))["entries"]:
        key = (entry["dataset"], entry["task"], entry["episode_config"])
        if not is_fingerprint(entry) or key in reference:
            raise ValueError(f"{path}: invalid or repeated entry {key}.")
        reference[key] = {field: entry[field] for field in FINGERPRINT_FIELDS}
    return reference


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
