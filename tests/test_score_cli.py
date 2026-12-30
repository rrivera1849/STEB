"""Tests for ``steb score``."""
import json
import sys
from pathlib import Path

import pytest

import steb.cli.run as cli
from steb.cli.score import describe_components
from steb.scoring import (
    collect_scores,
    get_board_path,
    get_data_reference_path,
    load_boards,
    load_data_reference,
    read_scores,
    score_models,
)

BOARDS = load_boards(get_board_path("v1.1"))
RETRIEVAL_ENTRIES = BOARDS["authorship_retrieval"].entries


def _write_run(
    root: Path,
    model: str,
    dataset: str,
    task: str,
    episode_config: str,
    metrics: dict,
) -> None:
    """
    Writes one run in the results layout.

    Args:
        root: The results folder.
        model: The model folder name.
        dataset: The dataset name.
        task: The task name.
        episode_config: The episode configuration folder name.
        metrics: The content of ``metrics.json``.
    """
    folder = root / dataset / model / episode_config / task
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(metrics))


@pytest.fixture
def results_dir(tmp_path) -> Path:
    """Results of one model: the whole authorship_retrieval board, and one run at another configuration."""
    root = tmp_path / "results"
    for i, entry in enumerate(RETRIEVAL_ENTRIES):
        _write_run(root, "my-model", entry.dataset, entry.task, entry.episode_config, {"mrr": 0.1 * (i + 1)})
    _write_run(root, "my-model", "sms_spam", "clustering", "2_200", {"v_measure": 0.5})
    return root


def _main(
    monkeypatch,
    *arguments: str,
) -> int:
    """
    Runs ``steb score`` with arguments.

    Args:
        monkeypatch: The pytest fixture.
        arguments: The command line arguments after ``steb score``.

    Returns:
        The exit code.
    """
    monkeypatch.setattr(sys, "argv", ["steb", "score", *arguments])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    return exit_info.value.code


def test_json_report_matches_score_models(monkeypatch, results_dir, tmp_path, capsys):
    output = tmp_path / "scores.jsonl"
    assert _main(monkeypatch, str(results_dir), "--model", "org/my-model", "--output", str(output), "--json") == 0

    report = json.loads(capsys.readouterr().out)
    expected = score_models(collect_scores([results_dir], boards=BOARDS), BOARDS)["my-model"]
    boards = report["models"]["my-model"]
    assert report["version"] == "v1.1"
    assert set(boards) == set(BOARDS)
    for board_id, result in expected.items():
        assert boards[board_id]["score"] == result.score
        assert boards[board_id]["components"] == result.components
        assert len(boards[board_id]["missing"]) == len(result.missing)

    retrieval = boards["authorship_retrieval"]
    assert retrieval["complete"] and retrieval["score"] == pytest.approx(30.0)
    assert boards["operational"]["score"] is None and not boards["operational"]["complete"]
    assert {"dataset": "sms_spam", "task": "clustering", "expected": "1_200", "found": "2_200"} in boards["operational"]["mismatched"]
    assert len(read_scores(output)) == len(RETRIEVAL_ENTRIES) + 1


def test_text_report(monkeypatch, results_dir, tmp_path, capsys):
    assert _main(monkeypatch, str(results_dir), "--output", str(tmp_path / "scores.jsonl")) == 0

    output = capsys.readouterr().out
    assert "Complete on 1 of 10 boards: authorship_retrieval" in output
    assert "authorship_retrieval                 30.00  5/5" in output
    assert "operational                           null" in output
    assert "Missing runs (" in output
    assert "sms_spam clustering: expected 1_200, found 2_200" in output
    # The board's retrieval runs complete the operational retrieval task, and no definitional column.
    assert "operational breakdown:" in output
    assert "definitional breakdown:" not in output


def test_breakdown_nests_columns_under_axes():
    board = BOARDS["definitional"]
    axis = board.entries[0].axis
    column = board.entries[0].column
    lines = describe_components(board, {axis: 50.0, column: 40.0})

    axis_line = next(i for i, line in enumerate(lines) if line.startswith(f"  axis {axis} "))
    assert lines[axis_line].endswith("50.00")
    assert any(line.startswith(f"    column {column} ") and line.endswith("40.00") for line in lines[axis_line:])
    assert any(line.endswith("null") for line in lines)


def test_token_capped_runs_are_reported(monkeypatch, results_dir, tmp_path, capsys):
    entry = RETRIEVAL_ENTRIES[0]
    folder = results_dir / entry.dataset / "capped" / entry.episode_config / entry.task / "tokens_128"
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps({"mrr": 0.5}))

    assert _main(monkeypatch, str(results_dir), "--model", "capped", "--output", str(tmp_path / "s.jsonl")) == 1
    assert "--truncate or --max-tokens" in capsys.readouterr().err


@pytest.mark.parametrize("arguments", [["--model", "nobody"], ["--version", "v0"]])
def test_errors(monkeypatch, results_dir, tmp_path, arguments):
    assert _main(monkeypatch, str(results_dir), "--output", str(tmp_path / "s.jsonl"), *arguments) == 1


def _write_data(
    root: Path,
    model: str,
    entry,
    fingerprint: dict,
) -> None:
    """
    Writes the data.json of one run.

    Args:
        root: The results folder.
        model: The model folder name.
        entry: The board entry of the run.
        fingerprint: The content of ``data.json``.
    """
    folder = root / entry.dataset / model / entry.episode_config / entry.task
    (folder / "data.json").write_text(json.dumps(fingerprint))


def test_old_results_are_scored_but_unverified(monkeypatch, results_dir, tmp_path, capsys):
    assert _main(monkeypatch, str(results_dir), "--output", str(tmp_path / "s.jsonl")) == 0

    output = capsys.readouterr().out
    assert "authorship_retrieval                 30.00  5/5" in output
    assert f"Unverified runs ({len(RETRIEVAL_ENTRIES)}), scored, but their data could not be checked:" in output
    assert "differ from the reference" not in output


def test_run_on_other_data_is_reported_and_does_not_count(monkeypatch, results_dir, tmp_path, capsys):
    reference = load_data_reference(get_data_reference_path("v1.1"))
    for entry in RETRIEVAL_ENTRIES:
        _write_data(results_dir, "my-model", entry, reference[entry.dataset, entry.task, entry.episode_config])
    wrong = RETRIEVAL_ENTRIES[0]
    expected = reference[wrong.dataset, wrong.task, wrong.episode_config]
    found = {**expected, "n_texts": expected["n_texts"] - 10, "sha256": "0" * 64}
    _write_data(results_dir, "my-model", wrong, found)

    assert _main(monkeypatch, str(results_dir), "--output", str(tmp_path / "s.jsonl"), "--json") == 0
    retrieval = json.loads(capsys.readouterr().out)["models"]["my-model"]["authorship_retrieval"]
    assert retrieval["score"] is None and not retrieval["complete"]
    assert retrieval["missing"] == [] and retrieval["unverified"] == []
    assert retrieval["data_mismatched"] == [{
        "dataset": wrong.dataset, "task": wrong.task, "episode_config": wrong.episode_config,
        "expected": expected, "found": found,
    }]

    assert _main(monkeypatch, str(results_dir), "--output", str(tmp_path / "s.jsonl")) == 0
    output = capsys.readouterr().out
    assert "authorship_retrieval                  null  4/5" in output
    assert "Runs whose data differ from the reference, which do not count (1):" in output
    assert f"{wrong.dataset} {wrong.task} at {wrong.episode_config}: expected {expected['n_classes']} classes" in output
    assert "Unverified runs" not in output


def test_version_without_data_reference(monkeypatch, results_dir, tmp_path, capsys):
    assert _main(monkeypatch, str(results_dir), "--version", "paper", "--output", str(tmp_path / "s.jsonl")) == 0

    assert "this board version ships no data reference" in capsys.readouterr().out
