"""Tests for the clustering scores over several k-means seeds, and for board version v1.1, which scores them."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import v_measure_score

import scripts.build_boards as build_boards
import steb
import steb.cli.run as cli
import steb.metrics as metrics_module
from steb.cli.download import create_download_parser
from steb.cli.score import DEFAULT_VERSION
from steb.downloads.manifest import load_hf_revisions, load_manifest
from steb.metrics import N_CLUSTERING_SEEDS, calculate_clustering_metrics
from steb.presets import SHARED_TASK_BOARD_VERSION, get_shared_task_config
from steb.scoring import (
    collect_scores,
    get_board_path,
    get_data_reference_path,
    load_boards,
    read_scores,
    score_models,
    write_scores,
)
from steb.scoring.collect import find_metrics_error
from steb.submission import build_submission, check_submission
from steb.versions import CURRENT_VERSION
from tests.test_submission import DETAILS, TRACKS, make_records, make_seed_metrics, write_results

# Scores on v1 and paper are published, so these files must never change.
FROZEN_FILES = {
    "scoring/boards/v1.yaml": "1082e01b53c335cff30ea3778cc208bbb555607bf1db6afd9436d41b07f8631c",
    "downloads/manifests/v1.yaml": "df7c6965d7f6977baa146e4308e666c760c94c345f2912cbd8a63cba73fef556",
    "scoring/boards/paper.yaml": "9f4251be262bef93179f8d0001a10516e4f7139a7fc0f773deb39b477fa8d2f7",
    "scoring/boards/v1_data.json": "2c2f4c0f580ee263b31a3f278f866ade654186f026ee7bbefe4ad4925a164bf5",
}


@pytest.fixture
def blobs():
    """Overlapping classes, so that the score depends on the seed."""
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(4), 60)
    centers = rng.normal(size=(4, 16))
    return (centers[labels] + rng.normal(scale=1.5, size=(240, 16))).astype(np.float32), labels.tolist()


def fit_as_v1(embeddings, labels, seed=42):
    """The clustering score as v1 defines it, written out so that a change in ``steb`` shows."""
    kmeans = MiniBatchKMeans(n_clusters=len(set(labels)), random_state=seed, batch_size=32, n_init="auto")
    return v_measure_score(labels, kmeans.fit(embeddings).labels_)


@pytest.mark.parametrize("distance_mode, transform", [("euclidean", np.asarray), ("l1_diff", np.abs)])
def test_v_measure_is_still_the_v1_score(blobs, distance_mode, transform):
    embeddings, labels = blobs
    scores = calculate_clustering_metrics(embeddings, labels, distance_mode=distance_mode)
    assert scores["v_measure"] == fit_as_v1(transform(embeddings), labels)


def test_mean_and_std_are_over_consecutive_seeds_and_deterministic(blobs):
    embeddings, labels = blobs
    before = embeddings.copy()
    scores = calculate_clustering_metrics(embeddings, labels)
    expected = [fit_as_v1(embeddings, labels, seed) for seed in range(42, 42 + N_CLUSTERING_SEEDS)]

    assert scores["v_measure_mean"] == pytest.approx(np.mean(expected), abs=1e-12)
    assert scores["v_measure_std"] == pytest.approx(np.std(expected), abs=1e-12)
    assert scores["v_measure_std"] > 0
    assert scores["v_measure_per_seed"] == expected and scores["v_measure"] == expected[0]
    assert find_metrics_error(json.loads(json.dumps(scores))) is None
    assert calculate_clustering_metrics(embeddings, labels) == scores
    assert np.array_equal(embeddings, before)


def test_each_seed_is_fitted_once(blobs, monkeypatch):
    seeds = []

    class CountingKMeans(MiniBatchKMeans):
        def fit(self, *args, **kwargs):
            seeds.append(self.random_state)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(metrics_module, "MiniBatchKMeans", CountingKMeans)
    calculate_clustering_metrics(*blobs)
    # The docs name these seeds, and means over other seeds are not comparable.
    assert seeds == list(range(42, 92))


def test_separable_and_single_class_data_stay_between_0_and_1():
    separable = np.repeat(np.eye(3) * 100, 20, axis=0)
    for labels in (np.repeat(np.arange(3), 20).tolist(), [0] * 60):
        scores = calculate_clustering_metrics(separable, labels)
        assert find_metrics_error(scores) is None


def test_scores_per_seed_reach_the_scores_file_and_the_submission(tmp_path):
    boards = load_boards(get_board_path("v1.1"))
    write_results(tmp_path / "results", make_records())
    write_scores(collect_scores([tmp_path / "results"], boards=boards), tmp_path / "scores.jsonl")
    read = read_scores(tmp_path / "scores.jsonl")

    clustering = [record["metrics"] for record in read if record["task"] == "clustering"]
    assert len(clustering) == 53 and all(metrics == make_seed_metrics() for metrics in clustering)
    submission = json.loads(json.dumps(build_submission(read, DETAILS, TRACKS)))
    assert [r["metrics"] for r in submission["records"] if r["task"] == "clustering"] == clustering
    assert check_submission(submission).errors == []

    # v1.1 scores the mean (0.5), v1 the first seed (0.4).
    new, old = (score_models(read, load_boards(get_board_path(v)))["my-model"] for v in ("v1.1", "v1"))
    assert new["operational"].components["clustering"] == pytest.approx(50)
    assert old["operational"].components["clustering"] == pytest.approx(40)


def make_single_seed_records(extra=()):
    """Records of clustering runs made before the scores per seed were stored."""
    records = make_records()
    for record in records:
        if record["task"] == "clustering":
            record["metrics"] = {k: v for k, v in make_seed_metrics().items() if k in ("v_measure", *extra)}
    return records


@pytest.mark.parametrize("extra", [(), ("v_measure_mean", "v_measure_std")])
def test_runs_without_scores_per_seed_are_rejected_on_v1_1_only(tmp_path, monkeypatch, capsys, extra):
    records = make_single_seed_records(extra)
    errors = check_submission(build_submission(records, DETAILS, TRACKS)).errors
    assert len(errors) == 1 and "53 clustering run(s) lack 'v_measure_per_seed'" in errors[0]
    assert "--force-rerun" in errors[0]
    assert check_submission(build_submission(records, {**DETAILS, "version": "v1"}, TRACKS)).errors == []

    write_results(tmp_path / "results", records)
    for version, warned in (("v1.1", True), ("v1", False)):
        monkeypatch.setattr("sys.argv", ["steb", "score", str(tmp_path / "results"), "--version", version,
                                         "--output", str(tmp_path / "scores.jsonl"), "--json"])
        with pytest.raises(SystemExit):
            cli.main()
        captured = capsys.readouterr()
        operational = json.loads(captured.out)["models"]["my-model"]["operational"]
        assert (operational["score"] is None) == warned
        assert ("53 clustering run(s) lack" in captured.err) == warned


@pytest.mark.parametrize("change, message", [
    ({"v_measure_per_seed": [0.5] * 49}, "not a list of 50"),
    ({"v_measure_per_seed": [0.4, 0.6] * 24 + [0.4, 1.6]}, "not a list of 50"),
    ({"v_measure_per_seed": [0.4, 0.6] * 24 + [0.4, None]}, "not a list of 50"),
    ({"v_measure_per_seed": 0.5}, "not a list of 50"),
    ({"v_measure_mean": 0.51}, "'v_measure_mean' does not agree"),
    ({"v_measure_std": 0.11}, "'v_measure_std' does not agree"),
    ({"v_measure": 0.6}, "'v_measure' does not agree"),
    ({"v_measure_mean": None}, "'v_measure_mean' is not a number"),
])
def test_inconsistent_scores_per_seed_are_refused_everywhere(tmp_path, change, message):
    records = make_records()
    record = next(r for r in records if r["task"] == "clustering")
    record["metrics"].update(change)
    assert message in find_metrics_error(record["metrics"])

    [error] = check_submission(build_submission(records, DETAILS, TRACKS)).errors
    assert "is malformed" in error and message in error
    write_scores(records, tmp_path / "scores.jsonl")
    with pytest.raises(ValueError, match="scores.jsonl:"):
        read_scores(tmp_path / "scores.jsonl")
    write_results(tmp_path / "results", [record])
    with pytest.warns(UserWarning, match="Ignored the scores per seed"):
        [collected] = collect_scores([tmp_path / "results"])
    assert set(collected["metrics"]) == {"v_measure"}


def test_v1_1_is_v1_with_the_mean_as_clustering_score():
    old, new = (yaml.safe_load(get_board_path(version).read_text()) for version in ("v1", "v1.1"))
    assert (new.pop("version"), new.pop("derived_from"), old.pop("version")) == ("v1.1", "v1", "v1")
    changed = 0
    for board in new["boards"]:
        for entry in board["entries"]:
            if entry["task"] == "clustering":
                assert entry["metric"] == "v_measure_mean"
                entry["metric"] = "v_measure"
                changed += 1
    assert changed > 53 and new == old
    assert build_boards.derive_boards("v1.1") == yaml.safe_load(get_board_path("v1.1").read_text())


def test_v1_and_paper_files_are_frozen():
    root = Path(steb.__file__).parent
    assert {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in FROZEN_FILES} == FROZEN_FILES


def test_v1_1_is_the_default_and_shares_the_data_of_v1():
    assert CURRENT_VERSION == SHARED_TASK_BOARD_VERSION == DEFAULT_VERSION == "v1.1"
    assert create_download_parser().parse_args(["download"]).version == "v1.1"
    assert get_shared_task_config() == get_shared_task_config("v1")
    assert get_data_reference_path("v1.1") == get_data_reference_path("v1")
    assert load_manifest() == load_manifest("v1") and load_hf_revisions() == load_hf_revisions("v1")
