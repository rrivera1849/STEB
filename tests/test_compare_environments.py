"""Tests for the comparison of scores between environments: the rule, and what must never count as a match."""
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "compare_environments"))

import report
import run
from steb.presets import get_shared_task_config
from steb.scoring import TASK_METRICS

DATASETS = [dataset for dataset, _ in run.RUNS]
BAD = DATASETS[4]


@pytest.fixture
def records():
    """Three records of a model that scores the same everywhere: reference, repeat and candidate."""
    runs = {
        name: {"score": 0.5, "error": None, "batch_size": 32, "data": {"sha256": name}} for name in DATASETS
    }
    record = {"load": {"ok": True, "info": {"dtype": "torch.float32"}}, "runs": runs}
    return [deepcopy(record) for _ in range(3)]


def test_same_scores_match(records):
    result = report.judge_model(*records)
    assert result["status"] == report.MATCH
    assert len(result["runs"]) == 9


@pytest.mark.parametrize("sign", [1, -1])
def test_tolerance_is_half_a_point(records, sign):
    records[2]["runs"][BAD]["score"] = 0.5 + sign * 0.005
    assert report.judge_model(*records)["status"] == report.MATCH
    records[2]["runs"][BAD]["score"] = 0.5 + sign * 0.00501
    result = report.judge_model(*records)
    assert result["status"] == report.DIFFERENT
    assert [name for name, one in result["runs"].items() if one["status"] != report.MATCH] == [BAD]


def test_noise_never_widens_the_tolerance(records):
    """A difference above the tolerance does not match, also if the noise is nearly as large."""
    records[1]["runs"][BAD]["score"] = 0.5049
    records[2]["runs"][BAD]["score"] = 0.5051
    assert report.judge_model(*records)["status"] == report.DIFFERENT


def test_noise_above_tolerance_is_not_a_match(records):
    """Even if the candidate equals the reference."""
    records[1]["runs"][BAD]["score"] = 0.51
    result = report.judge_model(*records)
    assert result["status"] == report.NOISY
    assert result["noise"] == pytest.approx(0.01)


@pytest.mark.parametrize("failed, status", [
    ([2], report.NO_CANDIDATE_LOAD),
    ([1], report.INCOMPLETE),
    ([0], report.INCOMPLETE),
    ([0, 1, 2], report.NO_LOAD),
])
def test_failed_load_is_not_a_match(records, failed, status):
    for index in failed:
        records[index] = {"load": {"ok": False, "error": "KeyError"}, "runs": {}}
    assert report.judge_model(*records)["status"] == status


@pytest.mark.parametrize("index", [0, 1, 2])
def test_missing_results_are_not_a_match(records, index):
    without_run = deepcopy(records)
    del without_run[index]["runs"][BAD]
    assert report.judge_model(*without_run)["status"] == report.INCOMPLETE

    unfinished = deepcopy(records)
    unfinished[index]["load"] = None
    assert report.judge_model(*unfinished)["status"] == report.INCOMPLETE

    records[index] = None
    assert report.judge_model(*records)["status"] == report.INCOMPLETE


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("change", [
    {"score": float("nan")}, {"score": None}, {"score": 1.5}, {"error": "IndexError"},
])
def test_invalid_scores_are_not_a_match(records, index, change):
    records[index]["runs"][BAD].update(change)
    assert report.judge_model(*records)["status"] == report.FAILED_RUN


@pytest.mark.parametrize("change", [{"batch_size": 8}, {"data": {"sha256": "other"}}])
def test_different_setups_are_not_a_match(records, change):
    records[2]["runs"][BAD].update(change)
    assert report.judge_model(*records)["status"] == report.INCOMPLETE


def _write(root: Path, arm: str, model: str, record: dict) -> None:
    """Stores a record where ``run.py`` does."""
    path = run.get_record_path(root, arm, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def test_models_that_load_only_in_the_candidate(records):
    """They have nothing to match, but every run must have a score."""
    records[0] = records[1] = {"load": {"ok": False, "error": "KeyError"}, "runs": {}}
    assert report.judge_model(*records)["status"] == report.COMPLETES

    failed = deepcopy(records[2])
    failed["runs"][BAD]["error"] = "IndexError"
    assert report.judge_model(*records[:2], failed)["status"] == report.FAILED_RUN
    del failed["runs"][BAD]
    assert report.judge_model(*records[:2], failed)["status"] == report.INCOMPLETE


@pytest.mark.parametrize("statuses, allowed", [
    ([report.MATCH, report.MATCH], True),
    ([report.MATCH, report.COMPLETES], True),
    ([report.COMPLETES], False),
    ([], False),
    *[([report.MATCH, status], False) for status in (
        report.DIFFERENT, report.NOISY, report.INCOMPLETE, report.FAILED_RUN, report.NO_CANDIDATE_LOAD, report.NO_LOAD,
    )],
])
def test_both_versions_are_allowed_only_if_no_model_fails(statuses, allowed):
    assert report.allows_both({str(i): {"status": status} for i, status in enumerate(statuses)}) == allowed


def test_report_needs_every_model(records, tmp_path):
    (tmp_path / "models.json").write_text(json.dumps({"good": {}, "new": {}}))
    fails = {"load": {"ok": False, "error": "KeyError: 'qwen3_5'"}, "runs": {}}
    for arm, record in zip("abc", records):
        _write(tmp_path, arm, "good", record)
        _write(tmp_path, arm, "new", record if arm == "c" else fails)

    text = report.format_report(tmp_path, "a", "b", "c")
    assert "1 of 1 models that must match do" in text
    assert "Allow both versions: yes" in text
    assert "they only have to complete: new." in text
    assert "new, a, load: KeyError: 'qwen3_5'" in text

    _write(tmp_path, "c", "good", fails)
    text = report.format_report(tmp_path, "a", "b", "c")
    assert "0 of 1 models that must match do" in text
    assert "Allow both versions: no" in text


def test_runs_cover_all_tasks_and_are_on_the_board():
    """The scores compared are the primary board metrics, at the board's episode configuration."""
    assert {task for _, task in run.RUNS} == set(TASK_METRICS)
    assert {**report.SCORE_METRICS, "clustering": None} == {**TASK_METRICS, "clustering": None}
    board = {(name, item["task"]) for item in get_shared_task_config()["config"]["tasks"] for name in item["datasets"]}
    assert set(run.RUNS) <= board


def test_lower_batch_size_repeats_every_arm(records, tmp_path):
    """If one environment runs out of memory, the others run again at the smaller size."""
    record = {**records[0], "check": []}
    _write(tmp_path, "a", "model", record)
    assert run.is_complete(tmp_path, "a", "model")

    assert run.lower_batch_size(tmp_path, "model", BAD, failed=32) == 8
    assert not run.is_complete(tmp_path, "a", "model")

    record["runs"][BAD]["batch_size"] = 8
    _write(tmp_path, "a", "model", record)
    assert run.is_complete(tmp_path, "a", "model")
    assert run.lower_batch_size(tmp_path, "model", BAD, failed=1) is None


def test_lock_is_exclusive(tmp_path, monkeypatch):
    path = tmp_path / "locks" / "job"
    monkeypatch.setattr(run.socket, "gethostname", lambda: "here")
    assert run.lock(path)
    path.write_text("elsewhere 1")
    assert not run.lock(path)
    # Left behind by a process of this host that no longer runs.
    path.write_text("here 999999999")
    assert run.lock(path)


def test_exception_is_a_failed_run(records):
    """A broken GPU can raise outside ``evaluate``. The run then failed, and is not missing."""
    def crash():
        raise RuntimeError("CUDA error: device-side assert triggered")

    result = run.run_safely(crash, "clustering", 32)
    assert run.DEAD_GPU in result["error"] and not result["out_of_memory"]
    records[2]["runs"][BAD] = result
    assert report.judge_model(*records)["status"] == report.FAILED_RUN


def test_dead_gpu_ends_the_model_with_every_run_failed(tmp_path, monkeypatch):
    """The process stops at the first dead GPU, and the record is complete."""
    calls = []

    def crash(args, model, dataset, task, size):
        calls.append(dataset)
        raise RuntimeError("device-side assert triggered")

    def load(record, spec):
        record["load"] = {"ok": True, "info": {}}
        return object()

    (tmp_path / "models.json").write_text(json.dumps({"model": {}}))
    monkeypatch.setattr(run, "_get_versions", dict)
    monkeypatch.setattr(run, "_load", load)
    monkeypatch.setattr(run, "_run_diagnostics", lambda record, *_: record.update(check=[]))
    monkeypatch.setattr(run, "_run_dataset", crash)
    run.handle_one(run.parse_args(["one", "--root", str(tmp_path), "--arm", "a", "--model", "model"]))

    assert calls == DATASETS[:1]
    assert run.is_complete(tmp_path, "a", "model")
    assert all(one["error"] for one in report.read_record(tmp_path, "a", "model")["runs"].values())


@pytest.mark.parametrize("error, temporary", [
    (OSError("We couldn't connect to 'https://huggingface.co' to load the files"), True),
    (ConnectionError("no network"), True),
    (RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"), True),
    (type("ConnectError", (Exception,), {"__module__": "httpx"})("refused"), True),
    (ValueError("does not recognize this architecture"), False),
    (OSError("no file named model.safetensors"), False),
])
def test_only_temporary_load_errors_are_tried_again(error, temporary):
    assert run.is_temporary(error) == temporary


def test_a_root_can_have_its_own_runs(tmp_path):
    assert run.get_runs(tmp_path) == list(run.RUNS)
    assert run.get_runs(tmp_path, debug=True) == list(run.DEBUG_RUNS)
    (tmp_path / "runs.json").write_text(json.dumps([["authbench_attribution_hi", "retrieval"], ["sst2", "clustering"]]))
    assert run.get_runs(tmp_path) == [("authbench_attribution_hi", "retrieval"), ("sst2", "clustering")]
    assert run.get_runs(tmp_path, debug=True) == [("authbench_attribution_hi", "retrieval")]
