"""Tests for scripts/validate_submission.py."""
import json
from pathlib import Path

from scripts.validate_submission import (
    check_results_complete,
    collect_models_in_leaderboard,
    collect_models_in_models_file,
    describe_completeness,
    load_board_entries,
)


def test_collect_models_in_leaderboard_parses_table_rows(tmp_path: Path) -> None:
    md = tmp_path / "leaderboard.md"
    md.write_text(
        "# Leaderboard\n\n"
        "| Model | a | b |\n"
        "|---|---|---|\n"
        "| LUSR | **1.0** | 2.0 |\n"
        "| star | 3.0 | 4.0 |\n"
    )
    assert collect_models_in_leaderboard(md) == {"LUSR", "star"}


def test_collect_models_in_leaderboard_missing_file(tmp_path: Path) -> None:
    assert collect_models_in_leaderboard(tmp_path / "nope.md") == set()


def test_published_models_are_in_real_leaderboard() -> None:
    names = collect_models_in_leaderboard()
    assert "LUSR" in names
    assert "Model" not in names


def test_models_file_contains_short_and_full_ids() -> None:
    ids = collect_models_in_models_file()
    assert "rrivera1849/LUSR" in ids
    assert "LUSR" in ids


def _write_metrics(root: Path, dataset: str, model: str, episode_config: str, task: str, metrics: dict) -> None:
    """Write one run in the results layout."""
    folder = root / dataset / model / episode_config / task
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(metrics))


def test_real_board_file_is_readable_without_steb() -> None:
    boards = load_board_entries()
    assert "operational" in boards and "authorship_retrieval" in boards
    assert all(isinstance(entry["episode_config"], str) for entries in boards.values() for entry in entries)


def test_completeness_against_boards(tmp_path: Path) -> None:
    boards = {
        "small": [
            {"dataset": "a", "task": "retrieval", "metric": "mrr", "episode_config": "-1_1"},
            {"dataset": "b", "task": "clustering", "metric": "v_measure", "episode_config": "1_200"},
            {"dataset": "c", "task": "clustering", "metric": "v_measure", "episode_config": "1_200"},
            {"dataset": "d", "task": "clustering", "metric": "v_measure", "episode_config": "1_200"},
        ],
        "done": [{"dataset": "a", "task": "retrieval", "metric": "mrr", "episode_config": "-1_1"}],
    }
    _write_metrics(tmp_path, "a", "m", "-1_1", "retrieval", {"mrr": 0.5})
    _write_metrics(tmp_path, "b", "m", "2_200", "clustering", {"v_measure": 0.5})
    _write_metrics(tmp_path, "c", "m", "1_200", "clustering", {"v_measure": float("nan")})

    completeness = check_results_complete("m", boards, tmp_path)

    assert completeness["done"] == ([], [])
    assert completeness["small"] == (
        ["c clustering 1_200", "d clustering 1_200"],
        ["b clustering 1_200 (found 2_200)"],
    )
    messages = describe_completeness("m", completeness)
    assert "incomplete on board 'small' (2 missing, 1 at another episode configuration)" in messages[0]
    assert "complete on 1 of 2 boards" in messages[-1]
    assert describe_completeness("m", {"done": ([], [])}) == []
