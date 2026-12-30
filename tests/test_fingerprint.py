"""Tests for the data fingerprint that runs write to data.json."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_data_reference import ORDER_DEPENDENT_RUNS, fingerprint_run, list_runs, parse_args
from steb.core import evaluate, get_model
from steb.dataset_loader import DatasetLoader
from steb.fingerprint import (
    DATA_FILE,
    DATA_MISMATCH,
    FINGERPRINT_FIELDS,
    UNVERIFIED,
    VERIFIED,
    compare_fingerprints,
    describe_fingerprint,
    fingerprint_dataset,
    is_fingerprint,
)
from steb.scoring import get_board_path, get_data_reference_path, load_boards, load_data_reference

REPO_ROOT = Path(__file__).resolve().parent.parent

DATASET = {
    "formal": [["Dear Sir,"], ["Yours faithfully."], ["I remain, etc."]],
    "casual": [["hey"], ["lol ok"], ["see ya"]],
}


def test_fingerprint_does_not_depend_on_order():
    reordered = {
        "casual": [["see ya"], ["hey"], ["lol ok"]],
        "formal": [["I remain, etc."], ["Dear Sir,"], ["Yours faithfully."]],
    }

    assert fingerprint_dataset(reordered) == fingerprint_dataset(DATASET)


def test_fingerprint_counts_classes_and_entries():
    fingerprint = fingerprint_dataset({**DATASET, "odd": [["x", "y"]]})

    assert set(fingerprint) == set(FINGERPRINT_FIELDS)
    assert (fingerprint["n_classes"], fingerprint["n_texts"]) == (3, 7)
    assert (fingerprint["min_texts_per_class"], fingerprint["max_texts_per_class"]) == (1, 3)
    assert describe_fingerprint(fingerprint) == "3 classes, 7 texts (1-3 per class)"
    assert describe_fingerprint(fingerprint_dataset(DATASET)) == "2 classes, 6 texts (3 per class)"


@pytest.mark.parametrize("changed", [
    {**DATASET, "casual": [["hey"], ["lol ok"]]},
    {**DATASET, "casual": [["hey"], ["lol ok"], ["see ya!"]]},
    {"formal": DATASET["formal"] + [["hey"]], "casual": [["lol ok"], ["see ya"]]},
    {**DATASET, "casual": [["hey"], ["lol ok"], ["see ya"], ["hey"]]},
    {"formal": DATASET["formal"]},
])
def test_fingerprint_changes_with_the_content(changed):
    assert fingerprint_dataset(changed)["sha256"] != fingerprint_dataset(DATASET)["sha256"]


def test_order_within_an_entry_counts():
    """The positions of an ordered sequence or a pair are part of the data."""
    assert fingerprint_dataset({"a": [["x", "y"]]}) != fingerprint_dataset({"a": [["y", "x"]]})


def test_cached_labels_give_the_same_fingerprint():
    """A fresh load can have int labels, which the processed-data cache turns into strings."""
    fresh = {0: [["ham text"]], 1: [["spam text"]]}
    cached = json.loads(json.dumps(fresh))

    assert list(cached) == ["0", "1"]
    assert fingerprint_dataset(fresh) == fingerprint_dataset(cached)


def test_fingerprint_handles_any_text():
    data = {"a": [["café \U0001F600 \ud800 \n\t\"quoted\""]]}

    assert fingerprint_dataset(data)["sha256"] == fingerprint_dataset(json.loads(json.dumps(data)))["sha256"]


def test_fingerprint_does_not_depend_on_hash_randomization():
    """Labels are inserted in set order, which changes with PYTHONHASHSEED."""
    code = (
        "import json\n"
        "from steb.fingerprint import fingerprint_dataset\n"
        "labels = {f'label_{i}' for i in range(50)}\n"
        "texts = {f'text {i}' for i in range(20)}\n"
        "data = {label: [[text, label] for text in texts] for label in labels}\n"
        "print(json.dumps([list(data)[:3], fingerprint_dataset(data)]))\n"
    )
    outputs = []
    for seed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(REPO_ROOT)}
        result = subprocess.run([sys.executable, "-c", code], env=env, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        outputs.append(json.loads(result.stdout.strip().splitlines()[-1]))

    assert len({json.dumps(order) for order, _ in outputs}) > 1, "the insertion order should differ"
    assert len({json.dumps(fingerprint) for _, fingerprint in outputs}) == 1


@pytest.mark.parametrize("expected, found, result", [
    ({"scheme": 1, "sha256": "a"}, {"scheme": 1, "sha256": "a"}, VERIFIED),
    ({"scheme": 1, "sha256": "a"}, {"scheme": 1, "sha256": "b"}, DATA_MISMATCH),
    ({"scheme": 1, "sha256": "a"}, {"scheme": 2, "sha256": "b"}, UNVERIFIED),
    ({"scheme": 1, "sha256": "a"}, None, UNVERIFIED),
    (None, {"scheme": 1, "sha256": "a"}, UNVERIFIED),
])
def test_compare_fingerprints(expected, found, result):
    assert compare_fingerprints(expected, found) == result


def test_fresh_and_cached_loads_agree():
    loader = DatasetLoader("dummy_clustering", episode_size=1, n_episodes_per_class=50, force_reload=True)
    fresh = fingerprint_dataset(loader.load())
    cached = fingerprint_dataset(DatasetLoader("dummy_clustering", episode_size=1, n_episodes_per_class=50).load())

    assert fresh == cached
    assert (fresh["n_classes"], fresh["n_texts"]) == (2, 100)


def test_evaluate_writes_the_reference_fingerprint(tmp_path):
    """A run's data.json equals what the reference builder computes, and metrics.json is unchanged in format."""
    evaluate(
        get_model("random"),
        ["dummy_clustering"],
        episode_sizes=[1],
        task_name="clustering",
        n_episodes_per_class=50,
        force_reload=True,
        output_folder=str(tmp_path),
    )

    run_dir = tmp_path / "dummy_clustering" / "random" / "1_50" / "clustering"
    written = json.loads((run_dir / DATA_FILE).read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())

    assert is_fingerprint(written)
    assert fingerprint_run("dummy_clustering", "clustering", "1_50") == {
        "dataset": "dummy_clustering", "task": "clustering", "episode_config": "1_50", **written,
    }
    assert DATA_FILE not in metrics and "sha256" not in json.dumps(metrics)


def test_shipped_reference_covers_every_v1_run():
    """Every scored run has a fingerprint, except the platform-dependent ones, which are listed with a reason."""
    path = get_data_reference_path("v1")
    reference = load_data_reference(path)
    unverifiable = {
        (e["dataset"], e["task"], e["episode_config"]): e["reason"]
        for e in json.loads(path.read_text())["unverifiable"]
    }
    board_runs = {
        (entry.dataset, entry.task, entry.episode_config)
        for board in load_boards(get_board_path("v1")).values()
        for entry in board.entries
    }

    assert reference is not None
    assert board_runs == set(list_runs("v1")) and len(board_runs) == 149
    assert unverifiable == ORDER_DEPENDENT_RUNS
    assert set(reference) == board_runs - set(unverifiable)
    assert all(is_fingerprint(fingerprint) and fingerprint["scheme"] == 1 for fingerprint in reference.values())


def test_shipped_reference_is_written_canonically():
    """The builder writes sorted keys, sorted entries and no timestamp, so rebuilding gives the same bytes."""
    path = get_data_reference_path("v1")
    document = json.loads(path.read_text())
    keys = [(e["dataset"], e["task"], e["episode_config"]) for e in document["entries"]]

    assert path.read_text() == json.dumps(document, indent=1, sort_keys=True) + "\n"
    assert keys == sorted(keys)


def test_reference_file_is_not_a_board_version():
    with pytest.raises(ValueError, match="Available versions: \\['paper', 'v1', 'v1.1'\\]"):
        get_board_path("v1_data")


def test_missing_reference_is_none(tmp_path):
    assert load_data_reference(get_data_reference_path("paper")) is None
    assert load_data_reference(tmp_path / "nope.json") is None


def test_the_reference_of_a_derived_version_is_not_written_by_default(monkeypatch, capsys):
    """v1.1 shares the frozen reference of v1, so rebuilding it needs an explicit output file."""
    monkeypatch.setattr("sys.argv", ["build_data_reference", "v1.1"])
    with pytest.raises(SystemExit):
        parse_args()
    assert "uses the data reference of v1, which is frozen" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", ["build_data_reference", "v1.1", "--output", "other.json"])
    assert parse_args().output == "other.json"
