"""Tests for ``steb submit`` and the submission files (no network)."""
import json
import sys
from types import SimpleNamespace

import pytest
import requests
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalTokenNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

import scripts.build_leaderboard_data as leaderboard
import steb.cli.run as cli
import steb.cli.submit as submit_cli
from steb.models import loading
from steb.scoring import get_board_path, get_data_reference_path, load_boards
from steb.submission import (
    SUBMISSIONS_REPO_ID,
    build_submission,
    check_submission,
    get_path_in_repo,
    load_submissions,
    write_submission,
)
from steb.versions import CURRENT_VERSION

BOARDS = load_boards(get_board_path(CURRENT_VERSION))
REFERENCE = {(e["dataset"], e["task"], e["episode_config"]): e for e in
             json.loads(get_data_reference_path(CURRENT_VERSION).read_text())["entries"]}
COMMIT = "a" * 40
TRACKS = ["general", "linguistic"]
DETAILS = {
    "name": "my-model",
    "hf_id": "org/my-model",
    "revision": COMMIT,
    "team": "Team A",
    "run_command": "steb org/my-model --preset shared-task",
    "submitted_by": "someone",
    "version": CURRENT_VERSION,
}
FINGERPRINT_KEYS = ("scheme", "n_classes", "n_texts", "min_texts_per_class", "max_texts_per_class", "sha256")


def make_seed_metrics() -> dict:
    """Clustering metrics that differ between the k-means seeds, with a mean of 0.5."""
    return {
        "v_measure": 0.4, "v_measure_mean": 0.5, "v_measure_std": 0.1, "v_measure_per_seed": [0.4, 0.6] * 25,
    }


def make_records(
    board_ids=tuple(BOARDS),
) -> list:
    """Records with the reference data that complete the given boards."""
    records = {}
    for board_id in board_ids:
        for entry in BOARDS[board_id].entries:
            record = records.setdefault((entry.dataset, entry.task), {
                "model": "my-model", "dataset": entry.dataset, "task": entry.task,
                "episode_config": entry.episode_config, "metrics": {},
            })
            record["metrics"][entry.metric] = 0.5
            if entry.task == "clustering":
                record["metrics"].update(make_seed_metrics())
            reference = REFERENCE.get((entry.dataset, entry.task, entry.episode_config))
            if reference:
                record["data"] = {key: reference[key] for key in FINGERPRINT_KEYS}
    return list(records.values())


def write_results(
    root,
    records,
) -> None:
    """Writes records back as a results folder."""
    for r in records:
        folder = root / r["dataset"] / r["model"] / r["episode_config"] / r["task"]
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps(r["metrics"]))
        if "data" in r:
            (folder / "data.json").write_text(json.dumps(r["data"]))


def test_complete_submission_passes_and_scores_every_board():
    check = check_submission(build_submission(make_records(), {**DETAILS, "name": "renamed"}, TRACKS))
    assert check.errors == []
    assert all(result.score == pytest.approx(50) for result in check.results.values())
    assert len(check.warnings) == 1 and "hate_speech" in check.warnings[0]


def test_a_submission_must_have_every_run_of_the_preset():
    one_board = check_submission(build_submission(make_records(["authorship_retrieval"]), DETAILS, TRACKS))
    assert len(one_board.errors) == 1 and "144 run(s) of the shared-task preset are missing" in one_board.errors[0]
    one_run_missing = check_submission(build_submission(make_records()[1:], DETAILS, TRACKS))
    assert len(one_run_missing.errors) == 1 and one_run_missing.errors[0].startswith("1 run(s)")


def test_other_data_is_an_error():
    records = make_records()
    record = next(r for r in records if "data" in r)
    record["data"]["sha256"] = "0" * 64
    errors = check_submission(build_submission(records, DETAILS, TRACKS)).errors
    assert len(errors) == 1 and f"{record['dataset']} {record['task']}" in errors[0]


@pytest.mark.parametrize("field, value", [
    ("name", "../evil"), ("name", "<b>x</b>"), ("name", ""), ("name", "a\n"), ("hf_id", "no-owner"), ("hf_id", "a/b/c"),
    ("revision", "main"), ("tracks", ["other"]), ("tracks", "general"), ("tracks", []), ("tracks", ["general", "general"]), ("tracks", [["general"]]), ("team", "  "), ("team", "a\nb"), ("submitted_by", "a/b"), ("team", None),
    ("version", ".."), ("version", "v1."), ("version", "v1/../v1"), ("version", "v1..1"), ("version", ".v1"),
])
def test_invalid_details_are_errors(field, value):
    submission = {**build_submission(make_records(["authorship_retrieval"]), DETAILS, TRACKS), field: value}
    if field == "name":
        for record in submission["records"]:
            record["model"] = value
    errors = check_submission(submission).errors
    assert errors and f"'{field}'" in errors[0]


@pytest.mark.parametrize("change", [
    {"metrics": {"mrr": 2.0}}, {"metrics": {"mrr": float("nan")}}, {"metrics": []}, {"model": "LUAR-MUD"},
    {"data": {}}, {"dataset": ["x"]},
])
def test_malformed_results_are_errors(change):
    submission = build_submission(make_records(["authorship_retrieval"]), DETAILS, TRACKS)
    submission["records"][0].update(change)
    [error] = check_submission(submission).errors
    assert error.startswith("Result #0 is malformed")


def test_other_malformed_files_are_errors():
    submission = build_submission(make_records(["authorship_retrieval"]), DETAILS, TRACKS)
    no_tracks = {key: value for key, value in submission.items() if key != "tracks"}
    assert "'tracks'" in check_submission(no_tracks).errors[0]
    assert check_submission([]).errors and check_submission({}).errors
    assert check_submission({**submission, "records": []}).errors
    assert "repeats" in check_submission({**submission, "records": submission["records"] * 2}).errors[0]
    assert check_submission({**submission, "version": "v99"}).errors


def save(
    root,
    submission,
) -> None:
    """Stores a submission where the results repository has it."""
    path = root / get_path_in_repo(submission)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(submission, path)


def test_merged_submissions_reach_the_leaderboard(tmp_path):
    submission = build_submission(make_records(), DETAILS, TRACKS)
    save(tmp_path, submission)
    baseline = [{**record, "model": "baseline"} for record in make_records()]
    submissions = load_submissions(tmp_path / "submissions", CURRENT_VERSION)
    records, info = leaderboard.add_submissions(baseline, {}, submissions)
    payload = leaderboard.build_payload(records, BOARDS, CURRENT_VERSION, info, None)
    assert set(payload["models"]) == {"baseline", "my-model"}
    assert payload["models"]["my-model"]["url"] == f"https://huggingface.co/org/my-model/tree/{COMMIT}"
    assert info["my-model"]["category"] == leaderboard.SHARED_TASK_CATEGORY
    _, info = leaderboard.add_submissions(baseline, {}, [{**submission, "tracks": None}])
    assert info["my-model"]["category"] == leaderboard.COMMUNITY_CATEGORY
    assert (payload["models"]["my-model"]["team"], payload["models"]["my-model"]["tracks"]) == ("Team A", TRACKS)
    assert payload["models"]["baseline"]["tracks"] is None
    with pytest.raises(ValueError, match="already on the leaderboard"):
        leaderboard.add_submissions([{**baseline[0], "model": "my-model"}], {}, submissions)


def test_merged_submissions_must_have_unique_names_and_their_own_path(tmp_path):
    submission = build_submission(make_records(), DETAILS, TRACKS)
    save(tmp_path / "a", submission)
    save(tmp_path / "a", {**submission, "submitted_by": "other"})
    with pytest.raises(ValueError, match="also named"):
        load_submissions(tmp_path / "a" / "submissions", CURRENT_VERSION)

    path = tmp_path / "b" / "submissions" / CURRENT_VERSION / "impostor" / "my-model.json"
    path.parent.mkdir(parents=True)
    write_submission(submission, path)
    with pytest.raises(ValueError, match="belongs at"):
        load_submissions(tmp_path / "b" / "submissions", CURRENT_VERSION)


class FakeApi:
    """Stands in for ``HfApi`` and records what would be sent."""

    commits: list = []
    private = False
    gated = False
    token_role = "write"

    def whoami(self):
        return {"name": "someone", "auth": {"accessToken": {"role": self.token_role}}}

    def model_info(self, hf_id, revision):
        assert hf_id.endswith("/my-model") and revision == "main"
        return SimpleNamespace(sha=COMMIT, private=self.private, gated=self.gated)

    def create_commit(self, **kwargs):
        self.commits.append(kwargs)
        return SimpleNamespace(pr_url="https://huggingface.co/pr/1")


@pytest.fixture
def run_submit(monkeypatch, tmp_path):
    """Runs ``steb submit`` on a complete results folder, with a fake Hugging Face."""
    write_results(tmp_path / "results", make_records())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(submit_cli, "HfApi", FakeApi)
    monkeypatch.setattr(FakeApi, "commits", [])

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["steb", "submit", *arguments])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        return exit_info.value.code

    return run


ARGUMENTS = ("results", "--model", "org/my-model", "--team", "Team A", "--track", *TRACKS)


def test_submit_opens_a_pull_request_with_one_file(run_submit, tmp_path, capsys):
    assert run_submit(*ARGUMENTS, "--yes") == 0
    [commit] = FakeApi.commits
    assert commit["repo_id"] == SUBMISSIONS_REPO_ID and commit["repo_type"] == "dataset" and commit["create_pr"]
    [operation] = commit["operations"]
    assert operation.path_in_repo == "submissions/v1.1/someone/my-model.json"
    assert "https://huggingface.co/pr/1" in capsys.readouterr().out
    assert run_submit("--check", str(tmp_path / "my-model.submission.json")) == 0


def test_dry_run_name_and_declined_confirmation_send_nothing(run_submit, tmp_path, monkeypatch):
    assert run_submit(*ARGUMENTS, "--dry-run", "--name", "mock") == 0
    assert json.loads((tmp_path / "mock.submission.json").read_text())["records"][0]["model"] == "mock"
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert run_submit(*ARGUMENTS) == 1
    assert FakeApi.commits == []


def test_default_revision_is_the_commit_that_was_loaded(run_submit, monkeypatch, capsys):
    """Some models load from an earlier commit than main with older transformers versions."""
    requested = []

    def model_info(self, hf_id, revision):
        requested.append(revision)
        return SimpleNamespace(sha=COMMIT, private=False, gated=False)

    monkeypatch.setattr(FakeApi, "model_info", model_info)
    monkeypatch.setattr(loading, "COMMITS_BEFORE_NEW_TYPE", {"org/my-model": ("new_type", "b" * 40)})
    assert run_submit(*ARGUMENTS, "--dry-run") == 0
    assert run_submit(*ARGUMENTS, "--dry-run", "--revision", COMMIT) == 0
    assert requested == ["b" * 40, COMMIT]


def test_refused_connection_has_a_clean_message(run_submit, monkeypatch, capsys):
    """Each huggingface_hub generation raises the errors of another HTTP client."""
    from huggingface_hub import HfApi

    offline = HfApi(endpoint="http://127.0.0.1:9")
    monkeypatch.setattr(submit_cli.HfApi, "whoami", lambda self: offline.model_info("org/my-model"))
    assert run_submit(*ARGUMENTS, "--yes") == 1
    assert "Hugging Face request failed, try again" in capsys.readouterr().err


def test_missing_details_are_asked_for_on_a_terminal_only(run_submit, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert run_submit("results", "--model", "org/my-model") == 1
    assert "Give --team" in capsys.readouterr().err
    assert run_submit("results", "--model", "org/my-model", "--team", "Team A") == 1
    assert "Give --track or --no-shared-task" in capsys.readouterr().err
    answers = iter(["Team A", "maybe", "y", "wrong", "general, linguistic", "y"])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert run_submit("results", "--model", "org/my-model") == 0
    assert len(FakeApi.commits) == 1
    assert "Shared task tracks: general, linguistic" in FakeApi.commits[0]["commit_description"]


def test_submission_outside_the_shared_task_has_no_track(run_submit, tmp_path, monkeypatch):
    answers = iter(["Team A", "n", "y"])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert run_submit("results", "--model", "org/my-model") == 0
    assert "not in the shared task" in FakeApi.commits[0]["commit_description"]
    path = tmp_path / "my-model.submission.json"
    assert json.loads(path.read_text())["tracks"] is None
    assert run_submit("--check", str(path)) == 0
    assert run_submit(*ARGUMENTS[:5], "--no-shared-task", "--yes") == 0
    assert run_submit(*ARGUMENTS, "--no-shared-task", "--yes") == 2


@pytest.mark.parametrize("model, field, value, expected", [
    ("org/my-model", "private", True, "is private, so give the organizers access"),
    ("Someone/my-model", "private", True, "nobody else can read it"),
    ("org/my-model", "gated", "manual", "is gated"),
    ("someone/my-model", "gated", "auto", "is gated"),
])
def test_models_that_not_everyone_can_read_can_be_submitted(run_submit, monkeypatch, capsys, model, field, value, expected):
    monkeypatch.setattr(FakeApi, field, value)
    assert run_submit("results", "--model", model, *ARGUMENTS[3:], "--yes") == 0
    assert expected in capsys.readouterr().out
    assert len(FakeApi.commits) == 1


def test_a_shared_task_submission_for_older_boards_gets_a_warning():
    submission = build_submission(make_records(), {**DETAILS, "version": "v1"}, TRACKS)
    check = check_submission(submission)
    assert check.errors == [] and any(f"the shared task uses {CURRENT_VERSION}" in w for w in check.warnings)
    assert not any("shared task" in w for w in check_submission({**submission, "tracks": None}).warnings)


def test_a_read_only_token_is_reported_on_a_dry_run(run_submit, monkeypatch, capsys):
    assert run_submit(*ARGUMENTS, "--dry-run") == 0
    assert "read-only" not in capsys.readouterr().out
    monkeypatch.setattr(FakeApi, "token_role", "read")
    assert run_submit(*ARGUMENTS, "--dry-run") == 0
    output = capsys.readouterr().out
    assert "read-only" in output and "HF_TOKEN" in output
    assert not submit_cli.is_read_only({"name": "someone"})


@pytest.mark.parametrize("error_type, status, expected", [
    (HfHubHTTPError, 401, "HF_TOKEN"),
    (HfHubHTTPError, 403, "type Write"),
    (HfHubHTTPError, 403, "HF_TOKEN"),
    (HfHubHTTPError, 500, "try again"),
    (RepositoryNotFoundError, 401, "does not find the model"),
    (RepositoryNotFoundError, 404, "does not find the model"),
    (RevisionNotFoundError, 404, "no such revision"),
])
def test_hugging_face_errors_say_what_to_do(error_type, status, expected):
    response = requests.Response()
    response.status_code = status
    message = submit_cli.describe_error(error_type("details from the server", response=response))
    assert expected in message and "details from the server" in message


def test_a_missing_token_asks_to_log_in():
    assert submit_cli.describe_error(LocalTokenNotFoundError("no token")) == "Log in to Hugging Face first: hf auth login"


def test_bad_results_are_not_submitted(run_submit, tmp_path):
    for data_file in list((tmp_path / "results").glob("*/*/*/*/data.json"))[:1]:
        data_file.write_text(json.dumps({**json.loads(data_file.read_text()), "sha256": "0" * 64}))
    assert run_submit(*ARGUMENTS, "--yes") == 1
    assert run_submit("nowhere", *ARGUMENTS[1:], "--yes") == 1
    assert FakeApi.commits == []
