"""Scores models against frozen board definitions.

Typical use::

    boards = load_boards(get_board_path("v1.1"))
    records = collect_scores(["results"], boards=boards)
    reference = load_data_reference(get_data_reference_path("v1.1"))
    results = score_models(records, boards, data_reference=reference)
    results["LUAR-MUD"]["operational"].score
"""
from .board import (
    Board,
    BoardEntry,
    DataReference,
    get_board_path,
    get_data_reference_path,
    load_boards,
    load_data_reference,
)
from .collect import (
    TASK_METRICS,
    collect_scores,
    describe_single_seed_runs,
    find_single_seed_runs,
    read_scores,
    write_scores,
)
from .score import BoardResult, DataMismatch, EpisodeMismatch, find_missing_entries, score_models
