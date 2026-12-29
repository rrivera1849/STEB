"""Tests for the clustering scores over several k-means seeds."""
import json

import numpy as np
import pytest
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import v_measure_score

import steb.metrics as metrics_module
from steb.metrics import N_CLUSTERING_SEEDS, calculate_clustering_metrics
from steb.scoring import collect_scores, get_board_path, load_boards, read_scores, score_models, write_scores
from steb.submission import build_submission, check_submission
from tests.test_submission import DETAILS, TRACKS, make_records, write_results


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
        assert all(0 <= value <= 1 for value in scores.values())


@pytest.mark.parametrize("with_seed_scores", [True, False])
def test_results_with_and_without_the_new_scores_can_be_scored_and_submitted(tmp_path, with_seed_scores):
    boards = load_boards(get_board_path("v1"))
    records = make_records()
    extra = {"v_measure_mean": 0.7, "v_measure_std": 0.1} if with_seed_scores else {}
    for record in records:
        if record["task"] == "clustering":
            record["metrics"].update(extra)
    write_results(tmp_path / "results", records)

    write_scores(collect_scores([tmp_path / "results"], boards=boards), tmp_path / "scores.jsonl")
    read = read_scores(tmp_path / "scores.jsonl")
    clustering = [record["metrics"] for record in read if record["task"] == "clustering"]
    assert len(clustering) == 53 and all(m == {"v_measure": 0.5, **extra} for m in clustering)
    # The v1 boards still score ``v_measure`` alone.
    assert all(result.score == pytest.approx(50) for result in score_models(read, boards)["my-model"].values())

    submission = json.loads(json.dumps(build_submission(read, DETAILS, TRACKS)))
    check = check_submission(submission)
    assert check.errors == [] and all(result.score == pytest.approx(50) for result in check.results.values())
