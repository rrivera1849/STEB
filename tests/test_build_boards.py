"""Tests for the board generator and the board files it produced."""
import dataclasses
import random

import pytest

from scripts.build_boards import AUTHBENCH_NON_ENGLISH, build_boards, main, write_boards
from steb.presets import get_benchmark_config
from steb.scoring import TASK_METRICS, get_board_path, load_boards, score_models

MODELS = [f"model_{i}" for i in range(6)]
BOARD_IDS = [
    "operational",
    "definitional",
    "multilingual",
    "ai_text_detection",
    "ai_text_detection_adversarial",
    "authorship_verification",
    "authorship_verification_easy",
    "authorship_verification_medium",
    "authorship_verification_hard",
    "authorship_retrieval",
]


@pytest.fixture(scope="module")
def records():
    """Random scores of every model on every run of the benchmark preset."""
    rng = random.Random(0)
    return [
        {
            "model": model,
            "dataset": dataset,
            "task": task_config["task"],
            "episode_config": "1_1",
            "metrics": {TASK_METRICS[task_config["task"]]: rng.random(), "acc_mean": rng.random()},
        }
        for model in MODELS
        for task_config in get_benchmark_config()["config"]["tasks"]
        for dataset in task_config["datasets"]
    ]


def build(version, records, tmp_path):
    """Builds a board file and loads it back."""
    path = tmp_path / f"{version}.yaml"
    write_boards(version, build_boards(version, records, MODELS), MODELS, path)
    return load_boards(path)


def get_datasets(board):
    """Returns the set of datasets on a board."""
    return {entry.dataset for entry in board.entries}


def get_entries(board):
    """Returns the entries of a board without what depends on the results."""
    return {dataclasses.replace(entry, cluster=None, episode_config="") for entry in board.entries}


def test_paper_boards_have_the_published_datasets():
    boards = load_boards(get_board_path("paper"))

    assert list(boards) == BOARD_IDS
    assert len(get_datasets(boards["operational"])) == 96
    assert len(get_datasets(boards["multilingual"])) == 17
    assert [board_id for board_id, board in boards.items() if not board.ranked] == [
        "ai_text_detection_adversarial",
    ]
    assert {entry.task for entry in boards["operational"].entries} == set(TASK_METRICS)


def test_paper_clusters_are_the_published_ones():
    entries = load_boards(get_board_path("paper"))["operational"].entries

    n_clusters = {
        task: len({entry.cluster for entry in entries if entry.task == task}) for task in TASK_METRICS
    }

    assert n_clusters == {
        "clustering": 13,
        "all_to_all_pair_classification": 4,
        "pre_defined_pair_classification": 6,
        "order_alignment": 2,
        "retrieval": 1,
        "probing": 1,
    }


def test_generator_never_overwrites_a_frozen_file(monkeypatch):
    path = get_board_path("paper")
    before = path.read_bytes()
    monkeypatch.setattr("sys.argv", ["build_boards", "paper"])

    with pytest.raises(SystemExit, match="already frozen"):
        main()

    assert path.read_bytes() == before


def test_generator_matches_the_shipped_paper_boards(records, tmp_path):
    shipped = load_boards(get_board_path("paper"))
    generated = build("paper", records, tmp_path)

    for board_id in BOARD_IDS:
        assert get_entries(generated[board_id]) == get_entries(shipped[board_id])


def test_v1_adds_only_ewave_and_authbench(records, tmp_path):
    paper = load_boards(get_board_path("paper"))
    v1 = build("v1", records, tmp_path)

    added = {
        board_id: get_entries(v1[board_id]) - get_entries(paper[board_id]) for board_id in BOARD_IDS
    }
    added_runs = {
        board_id: {(e.dataset, e.task, e.column) for e in entries}
        for board_id, entries in added.items() if entries
    }

    assert added_runs == {
        "operational": {
            ("eWAVE", "clustering", None),
            ("eWAVE", "all_to_all_pair_classification", None),
            ("authbench_attribution_en", "retrieval", None),
        },
        "definitional": {
            ("eWAVE", "clustering", "Dialect"),
            ("eWAVE", "all_to_all_pair_classification", "Dialect"),
        },
        "multilingual": {(dataset, "retrieval", None) for dataset in AUTHBENCH_NON_ENGLISH},
        "authorship_retrieval": {("authbench_attribution_en", "retrieval", None)},
    }
    assert all(get_entries(paper[b]) <= get_entries(v1[b]) for b in BOARD_IDS)


def test_generated_boards_score_every_complete_model(records, tmp_path):
    results = score_models(records, build("v1", records, tmp_path))

    assert all(r.score is not None for boards in results.values() for r in boards.values())


def test_generator_refuses_missing_scores(records):
    incomplete = [
        r for r in records if not (r["model"] == MODELS[0] and r["dataset"] == "eWAVE")
    ]

    build_boards("paper", incomplete, MODELS)
    with pytest.raises(ValueError, match=f"eWAVE / clustering: {MODELS[0]}"):
        build_boards("v1", incomplete, MODELS)


def test_generator_refuses_disagreeing_episode_configs(records):
    changed = [
        {**r, "episode_config": "1_7"} if (r["model"], r["dataset"]) == (MODELS[0], "core") else r
        for r in records
    ]

    with pytest.raises(ValueError, match=f"core / clustering: .*'1_7': .*{MODELS[0]}"):
        build_boards("paper", changed, MODELS)
