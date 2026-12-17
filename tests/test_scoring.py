"""Tests for collecting scores and scoring models against boards."""
import json

import pytest
import yaml

from steb.scoring import (
    collect_scores,
    get_board_path,
    load_boards,
    read_scores,
    score_models,
    write_scores,
)

OPERATIONAL = {
    "id": "operational",
    "title": "Operational",
    "track": None,
    "ranked": True,
    "aggregation": "operational",
    "entries": [
        {"dataset": "a", "task": "clustering", "metric": "v_measure", "cluster": "cluster_1"},
        {"dataset": "b", "task": "clustering", "metric": "v_measure", "cluster": "cluster_1"},
        {"dataset": "c", "task": "clustering", "metric": "v_measure", "cluster": "cluster_2"},
        {"dataset": "d", "task": "retrieval", "metric": "mrr", "cluster": "cluster_1"},
    ],
}
DETECTION = {
    "id": "detection",
    "title": "Detection",
    "track": "applications",
    "ranked": True,
    "aggregation": "mean",
    "entries": [
        {"dataset": "a", "task": "clustering", "metric": "v_measure"},
        {"dataset": "b", "task": "clustering", "metric": "v_measure"},
        {"dataset": "c", "task": "clustering", "metric": "v_measure"},
    ],
}


def make_records(model, scores):
    """Builds score records from a {(dataset, task): metrics} dict."""
    return [
        {"model": model, "dataset": dataset, "task": task, "episode_config": "1_1", "metrics": metrics}
        for (dataset, task), metrics in scores.items()
    ]


def make_full_model(model, offset=0.0):
    """Builds the records of a model that covers OPERATIONAL and DETECTION."""
    return make_records(model, {
        ("a", "clustering"): {"v_measure": 0.2 + offset},
        ("b", "clustering"): {"v_measure": 0.4 + offset},
        ("c", "clustering"): {"v_measure": 0.9 + offset},
        ("d", "retrieval"): {"mrr": 0.5 + offset},
    })


def make_detection_model(model):
    """Builds the records of a model that only ran the clustering datasets."""
    return [r for r in make_full_model(model) if r["task"] == "clustering"]


def load_test_boards(tmp_path, *boards):
    """Writes boards to a file and loads them back."""
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump({"version": "test", "boards": list(boards)}))
    return load_boards(path)


def write_run(root, dataset, model, episode_config, task, metrics):
    """Writes the metrics.json of one run into a results tree."""
    folder = root / dataset / model / episode_config / task
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(metrics))


def test_operational_averages_clusters_then_tasks(tmp_path):
    boards = load_test_boards(tmp_path, OPERATIONAL, DETECTION)

    result = score_models(make_full_model("m"), boards)["m"]

    # clustering: mean(mean(0.2, 0.4), 0.9) = 0.6, retrieval: 0.5
    assert result["operational"].components == pytest.approx({"clustering": 60, "retrieval": 50})
    assert result["operational"].score == pytest.approx(55)
    assert result["detection"].score == pytest.approx(50)
    assert result["operational"].missing == ()


def test_definitional_averages_task_metrics_then_columns_then_axes(tmp_path):
    board = {
        **OPERATIONAL,
        "id": "definitional",
        "aggregation": "definitional",
        "entries": [
            {"dataset": "a", "task": "clustering", "metric": "v_measure", "column": "Genre", "axis": "Object"},
            {"dataset": "b", "task": "clustering", "metric": "v_measure", "column": "Genre", "axis": "Object"},
            {"dataset": "a", "task": "order_alignment", "metric": "acc_mean", "column": "Genre", "axis": "Object"},
            {"dataset": "c", "task": "clustering", "metric": "v_measure", "column": "Time", "axis": "Object"},
            {"dataset": "a", "task": "order_alignment", "metric": "distractor_acc_mean",
             "column": "Content", "axis": "Content"},
        ],
    }
    records = make_records("m", {
        ("a", "clustering"): {"v_measure": 0.1},
        ("b", "clustering"): {"v_measure": 0.3},
        ("a", "order_alignment"): {"acc_mean": 0.8, "distractor_acc_mean": 0.3},
        ("c", "clustering"): {"v_measure": 0.7},
    })

    result = score_models(records, load_test_boards(tmp_path, board))["m"]["definitional"]

    # Genre: mean(mean(0.1, 0.3), 0.8) = 0.5, Object: mean(0.5, 0.7) = 0.6
    assert result.components == pytest.approx({"Genre": 50, "Time": 70, "Object": 60, "Content": 30})
    assert result.score == pytest.approx(45)


def test_other_models_never_change_a_score(tmp_path):
    boards = load_test_boards(tmp_path, OPERATIONAL, DETECTION)
    model = make_full_model("m")
    others = make_full_model("n", offset=0.05) + make_detection_model("partial")

    alone = score_models(model, boards)["m"]
    together = score_models(others + model, boards)["m"]

    assert alone == together


def test_partial_model_is_null_on_incomplete_boards_only(tmp_path):
    boards = load_test_boards(tmp_path, OPERATIONAL, DETECTION)

    result = score_models(make_detection_model("partial"), boards)["partial"]

    assert result["detection"].score == pytest.approx(50)
    assert result["operational"].score is None
    assert result["operational"].components == {"clustering": pytest.approx(60), "retrieval": None}
    assert [(e.dataset, e.task, e.metric) for e in result["operational"].missing] == [
        ("d", "retrieval", "mrr"),
    ]


def test_missing_metric_counts_as_missing(tmp_path):
    boards = load_test_boards(tmp_path, OPERATIONAL)
    records = make_detection_model("m") + make_records("m", {("d", "retrieval"): {}})

    result = score_models(records, boards)["m"]["operational"]

    assert result.score is None
    assert [e.dataset for e in result.missing] == ["d"]


@pytest.mark.parametrize("changes", [
    {"aggregation": "median"},
    {"entries": []},
    {"entries": OPERATIONAL["entries"] + OPERATIONAL["entries"][:1]},
    {"entries": DETECTION["entries"]},
])
def test_load_boards_rejects_malformed_boards(tmp_path, changes):
    with pytest.raises(ValueError):
        load_test_boards(tmp_path, {**OPERATIONAL, **changes})


def test_load_boards_rejects_repeated_ids(tmp_path):
    with pytest.raises(ValueError, match="not unique"):
        load_test_boards(tmp_path, OPERATIONAL, OPERATIONAL)


def test_unknown_board_version_lists_available_ones():
    with pytest.raises(ValueError, match="paper"):
        get_board_path("nope")


def test_collect_scores_keeps_canonical_runs_only(tmp_path):
    write_run(tmp_path, "pastel_age", "m", "1_200", "clustering", {"v_measure": 0.1, "_per_label": {}})
    write_run(tmp_path, "pastel_age", "m", "2_100", "clustering", {"v_measure": 0.9})
    write_run(tmp_path, "amazon", "m", "-1_1", "retrieval", {"mrr": 0.5, "recall@8": 0.7})
    write_run(tmp_path, "amazon", "m", "1_1", "retrieval", {"mrr": 0.9})
    write_run(tmp_path, "ASSET", "m", "1_100", "order_alignment",
              {"acc_mean": 0.6, "distractor_acc_mean": 0.2})
    write_run(tmp_path, "not_a_dataset", "m", "1_1", "clustering", {"v_measure": 0.5})

    assert collect_scores([tmp_path]) == [
        {"model": "m", "dataset": "ASSET", "task": "order_alignment", "episode_config": "1_100",
         "metrics": {"distractor_acc_mean": 0.2, "acc_mean": 0.6}},
        {"model": "m", "dataset": "amazon", "task": "retrieval", "episode_config": "-1_1",
         "metrics": {"mrr": 0.5}},
        {"model": "m", "dataset": "pastel_age", "task": "clustering", "episode_config": "1_200",
         "metrics": {"v_measure": 0.1}},
    ]


def test_collect_scores_skips_unusable_runs(tmp_path):
    write_run(tmp_path, "amazon", "no_metric", "-1_1", "retrieval", {"recall@8": 0.7})
    write_run(tmp_path, "amazon", "nan", "-1_1", "retrieval", {"mrr": float("nan")})

    assert collect_scores([tmp_path]) == []


def test_collect_scores_first_root_wins_and_filters_models(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    write_run(first, "amazon", "m", "-1_1", "retrieval", {"mrr": 0.5})
    write_run(second, "amazon", "m", "-1_1", "retrieval", {"mrr": 0.9})
    write_run(second, "amazon", "n", "-1_1", "retrieval", {"mrr": 0.3})
    write_run(second, "amazon", "ignored", "-1_1", "retrieval", {"mrr": 0.3})

    records = collect_scores([first, second], models={"m", "n"})

    assert [(r["model"], r["metrics"]["mrr"]) for r in records] == [("m", 0.5), ("n", 0.3)]


def test_collect_scores_rejects_ambiguous_episode_configs(tmp_path):
    write_run(tmp_path, "pastel_age", "m", "1_200", "clustering", {"v_measure": 0.1})
    write_run(tmp_path, "pastel_age", "m", "1_50", "clustering", {"v_measure": 0.9})

    with pytest.raises(ValueError, match="1_200.*1_50"):
        collect_scores([tmp_path])


def test_scores_file_round_trip_is_sorted_and_unrounded(tmp_path):
    path = tmp_path / "scores.jsonl"
    records = make_full_model("b", offset=1 / 30) + make_full_model("a")

    write_scores(records, path)

    assert read_scores(path) == sorted(records, key=lambda r: (r["model"], r["dataset"], r["task"]))


@pytest.mark.parametrize("change", [
    {"metrics": {"v_measure": 50.0}},
    {"metrics": {"v_measure": None}},
    {"metrics": {"v_measure": float("nan")}},
])
def test_read_scores_rejects_invalid_values(tmp_path, change):
    path = tmp_path / "scores.jsonl"
    path.write_text(json.dumps({**make_full_model("m")[0], **change}))

    with pytest.raises(ValueError, match="between 0 and 1"):
        read_scores(path)


def test_read_scores_rejects_repeated_runs_and_missing_fields(tmp_path):
    path = tmp_path / "scores.jsonl"
    record = make_full_model("m")[0]

    path.write_text(f"{json.dumps(record)}\n{json.dumps(record)}\n")
    with pytest.raises(ValueError, match="repeated run"):
        read_scores(path)

    del record["task"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="missing fields"):
        read_scores(path)
