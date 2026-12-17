"""Scores models against frozen board definitions.

Typical use::

    records = collect_scores(["results"])
    boards = load_boards(get_board_path("paper"))
    results = score_models(records, boards)
    results["LUAR-MUD"]["operational"].score
"""
from .board import Board, BoardEntry, get_board_path, load_boards
from .collect import TASK_METRICS, collect_scores, read_scores, write_scores
from .score import BoardResult, find_missing_entries, score_models
