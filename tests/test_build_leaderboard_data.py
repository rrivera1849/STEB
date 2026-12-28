import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

import pytest

from steb.scoring import Board, BoardEntry, get_board_path, load_boards, score_models, write_scores

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import build_leaderboard
import build_leaderboard_data
from build_leaderboard_data import build_payload, rank_scores, read_model_info, write_payload

LEADERBOARD_DIR = Path(__file__).resolve().parents[1] / "leaderboard"

ENTRIES = (
    BoardEntry("d1", "clustering", "v_measure", "1_200", cluster="c1"),
    BoardEntry("d2", "clustering", "v_measure", "1_200", cluster="c1"),
    BoardEntry("d3", "clustering", "v_measure", "1_25", cluster="c2"),
    BoardEntry("d1", "retrieval", "mrr", "1_2", cluster="c1"),
)
BOARDS = {
    "main": Board("main", "Main", None, True, "operational", ENTRIES),
    "adversarial": Board("adversarial", "Adversarial", "applications", False, "mean", ENTRIES[:2]),
}


def make_records(
    model: str,
    values: Sequence[float],
    skip: Collection[int] = (),
    episode_configs: Optional[Dict[int, str]] = None,
) -> List[Dict[str, Any]]:
    """
    Builds one model's records, one per entry of ENTRIES.

    Args:
        model: The model name.
        values: The metric values, aligned with ENTRIES.
        skip: Positions of entries to leave without a record.
        episode_configs: Maps a position to another episode configuration.

    Returns:
        The score records.
    """
    episode_configs = episode_configs or {}
    return [
        {
            "model": model,
            "dataset": entry.dataset,
            "task": entry.task,
            "episode_config": episode_configs.get(i, entry.episode_config),
            "metrics": {entry.metric: value},
        }
        for i, (entry, value) in enumerate(zip(ENTRIES, values))
        if i not in skip
    ]


@pytest.fixture
def records() -> List[Dict[str, Any]]:
    """Two tied models, a lower one, an incomplete one and a mismatched one."""
    return [
        *make_records("tied-a", [0.5, 0.7, 0.2, 0.9]),
        *make_records("tied-b", [0.5, 0.7, 0.2, 0.9]),
        *make_records("lower", [0.1, 0.2, 0.3, 0.4]),
        *make_records("incomplete", [0.9, 0.9, 0.9, 0.9], skip={2}),
        *make_records("mismatched", [0.9, 0.9, 0.9, 0.9], episode_configs={3: "1_200"}),
    ]


def get_payload(
    records: List[Dict[str, Any]],
    boards: Dict[str, Board] = BOARDS,
) -> Dict[str, Any]:
    """
    Builds a payload without model information.

    Args:
        records: The score records.
        boards: The boards to score on.

    Returns:
        The payload.
    """
    return build_payload(records, boards, version="test", model_info={}, frozen_date="2026-12-18")


def get_results(
    payload: Dict[str, Any],
    board_id: str,
) -> Dict[str, Dict[str, Any]]:
    """
    Indexes one board's results by model.

    Args:
        payload: The payload.
        board_id: The board.

    Returns:
        A dict mapping model name to its result.
    """
    board = next(b for b in payload["boards"] if b["id"] == board_id)
    return {result["model"]: result for result in board["results"]}


def test_payload_matches_score_models_exactly(records):
    payload = get_payload(records)
    expected = score_models(records, BOARDS)

    assert sorted(payload["models"]) == sorted(expected)
    for board_id in BOARDS:
        results = get_results(payload, board_id)
        for model, by_board in expected.items():
            assert results[model]["score"] == by_board[board_id].score
            assert results[model]["components"] == by_board[board_id].components


def test_payload_matches_score_models_on_shipped_boards():
    records, boards = make_shipped_records("v1", ["m1", "m2", "m3"])
    payload = get_payload(records, boards)
    expected = score_models(records, boards)

    for board_id in boards:
        results = get_results(payload, board_id)
        for model in expected:
            assert results[model]["score"] is not None
            assert results[model]["score"] == expected[model][board_id].score
            assert results[model]["components"] == expected[model][board_id].components


def test_values_are_raw_metrics_times_100(records):
    payload = get_payload(records)
    entries = [tuple(e.values()) for e in payload["entries"]]

    for i, entry in enumerate(ENTRIES):
        position = entries.index((entry.dataset, entry.task, entry.metric, entry.episode_config))
        assert payload["values"]["lower"][position] == 100 * [0.1, 0.2, 0.3, 0.4][i]


def test_rank_scores_uses_competition_ranking():
    ranks = rank_scores({"a": 2.0, "b": 3.0, "c": 3.0, "d": None, "e": 1.0})

    assert ranks == {"b": 1, "c": 1, "a": 3, "e": 4, "d": None}


def test_board_results_are_ordered_and_ties_share_a_rank(records):
    board = next(b for b in get_payload(records)["boards"] if b["id"] == "main")
    order = [(r["model"], r["rank"]) for r in board["results"]]

    assert order[:2] == [("tied-a", 1), ("tied-b", 1)]
    assert order[2] == ("lower", 3)
    assert {model for model, rank in order[3:]} == {"incomplete", "mismatched"}
    assert all(rank is None for _, rank in order[3:])


def test_unranked_board_has_no_ranks(records):
    results = get_results(get_payload(records), "adversarial")

    assert all(result["rank"] is None for result in results.values())
    assert results["tied-a"]["score"] is not None


def test_shipped_adversarial_board_is_unranked():
    for version in ("paper", "v1"):
        boards = load_boards(get_board_path(version))
        assert boards["ai_text_detection_adversarial"].ranked is False


def test_incomplete_model_gets_null_with_missing_entries_listed(records):
    payload = get_payload(records)
    result = get_results(payload, "main")["incomplete"]
    missing = [payload["entries"][i] for i in result["missing"]]

    assert result["score"] is None
    assert result["rank"] is None
    assert missing == [{"dataset": "d3", "task": "clustering", "metric": "v_measure", "episode_config": "1_25"}]
    assert result["components"]["clustering"] is None
    assert result["components"]["retrieval"] == pytest.approx(90.0)
    assert result["mismatched"] == []


def test_mismatched_episode_config_is_listed_and_has_no_value(records):
    payload = get_payload(records)
    result = get_results(payload, "main")["mismatched"]
    mismatch = result["mismatched"][0]

    assert result["score"] is None
    assert result["missing"] == []
    assert payload["entries"][mismatch["entry"]]["task"] == "retrieval"
    assert (mismatch["expected"], mismatch["found"]) == ("1_2", "1_200")
    assert payload["values"]["mismatched"][mismatch["entry"]] is None


def test_read_model_info_reads_categories_and_urls(tmp_path):
    models_file = tmp_path / "models.txt"
    models_file.write_text("# Style-Specific Models\nrrivera1849/LUAR-MUD\nlisa_checkpoint\n\n# Pre-defined Features\nsurface_pos.yaml\n")

    assert read_model_info(models_file) == {
        "LUAR-MUD": {"url": "https://huggingface.co/rrivera1849/LUAR-MUD", "category": "Style-Specific Models"},
        "lisa_checkpoint": {"url": None, "category": "Style-Specific Models"},
        "surface_pos.yaml": {"url": None, "category": "Pre-defined Features"},
    }


def test_write_payload_writes_json_and_script(records, tmp_path):
    payload = get_payload(records)
    write_payload(payload, tmp_path / "test.json")

    script = (tmp_path / "test.js").read_text()
    prefix = f'window.{build_leaderboard_data.JS_GLOBAL}["test"] = '
    registered = next(line for line in script.splitlines() if line.startswith(prefix))

    assert json.loads((tmp_path / "test.json").read_text()) == payload
    assert json.loads(registered[len(prefix):].rstrip(";")) == payload


def test_page_reads_the_builder_output():
    app = (LEADERBOARD_DIR / "app.js").read_text()
    main_boards = set(re.findall(r'board: "(\w+)"', app))
    labels = app.split("const APPLICATION_LABELS = {")[1].split("};")[0]
    application_boards = set(re.findall(r"^\s+(\w+):", labels, re.M))

    assert f'const DATA_GLOBAL = "{build_leaderboard_data.JS_GLOBAL}"' in app
    for version in ("paper", "v1"):
        boards = load_boards(get_board_path(version))
        assert main_boards == {"operational", "definitional", "multilingual"}
        assert main_boards <= set(boards)
        assert application_boards == {b.id for b in boards.values() if b.track == "applications"}
        ranked_applications = {b.id for b in boards.values() if b.track == "applications" and b.ranked}
        assert set(re.findall(r'"(\w+)"', app.split("boards: [")[1].split("]")[0])) <= ranked_applications


def make_shipped_records(
    version: str,
    models: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Board]]:
    """
    Builds records with random values for every entry of a shipped board version.

    Args:
        version: The board version.
        models: The model names.

    Returns:
        The records and the boards.
    """
    rng = random.Random(0)
    boards = load_boards(get_board_path(version))
    entries = {(e.dataset, e.task): e for board in boards.values() for e in board.entries}
    records = [
        {
            "model": model,
            "dataset": dataset,
            "task": task,
            "episode_config": entry.episode_config,
            "metrics": {metric: rng.random() for metric in ("v_measure", "auc", "mrr", "distractor_acc_mean", "acc_mean", "average")},
        }
        for model in models
        for (dataset, task), entry in entries.items()
    ]
    return records, boards


def test_markdown_tables_come_from_the_payload(tmp_path):
    records, boards = make_shipped_records("paper", ["m1", "m2"])
    write_scores(records, tmp_path / "scores.jsonl")
    expected = score_models(records, boards)

    build_leaderboard.build_from_scores(tmp_path / "scores.jsonl", "paper", tmp_path / "leaderboard.md")
    tables = build_leaderboard.payload_to_tables(get_payload(records, boards))
    page = (tmp_path / "leaderboard.md").read_text()

    for model in ("m1", "m2"):
        assert tables["operational"].loc[model, "STEB_score (avg)"] == expected[model]["operational"].score
        assert tables["definitional"].loc[model, "Definitional score"] == expected[model]["definitional"].score
        assert tables["multilingual"].loc[model, "Multilingual score"] == expected[model]["multilingual"].score
        assert tables["applications"].loc[model, "AI-text detection"] == expected[model]["ai_text_detection"].score
    assert "AI-text detection, adversarial (not ranked)" in tables["applications"].columns
    for section in ("## STEB (Operational)", "## STEB (Definitional)", "## Multilingual", "## Applications"):
        assert section in page
