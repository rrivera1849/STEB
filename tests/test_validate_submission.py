"""Tests for scripts/validate_submission.py."""
import json
from pathlib import Path

from scripts.validate_submission import (
    _DATA_FILE,
    _FINGERPRINT_FIELDS,
    check_results_complete,
    check_results_data,
    collect_models_in_leaderboard,
    collect_models_in_models_file,
    describe_completeness,
    describe_data_checks,
    load_board_entries,
    load_data_reference,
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


def _fingerprint(sha256: str, n_classes: int = 2, n_texts: int = 4) -> dict:
    """Build a data fingerprint."""
    return {"scheme": 1, "n_classes": n_classes, "n_texts": n_texts,
            "min_texts_per_class": 2, "max_texts_per_class": 2, "sha256": sha256}


def test_data_check_flags_runs_on_other_data(tmp_path: Path) -> None:
    entry = {"task": "clustering", "metric": "v_measure", "episode_config": "1_200"}
    boards = {
        "one": [{**entry, "dataset": d} for d in ("good", "bad", "old", "unknown", "absent")],
        "two": [{**entry, "dataset": "bad"}],
    }
    reference = {f"{d} clustering 1_200": _fingerprint(d) for d in ("good", "bad", "old", "absent")}
    for dataset, data in [("good", _fingerprint("good")), ("bad", _fingerprint("x", 1, 2)), ("old", None),
                          ("unknown", _fingerprint("unknown"))]:
        _write_metrics(tmp_path, dataset, "m", "1_200", "clustering", {"v_measure": 0.5})
        if data is not None:
            (tmp_path / dataset / "m" / "1_200" / "clustering" / _DATA_FILE).write_text(json.dumps(data))

    data_mismatched, unverified = check_results_data("m", boards, reference, tmp_path)

    assert data_mismatched == ["bad clustering 1_200 (expected 2 classes and 4 texts, found 1 classes and 2 texts)"]
    assert unverified == ["old clustering 1_200", "unknown clustering 1_200"]
    errors, warnings = describe_data_checks("m", data_mismatched, unverified)
    assert len(errors) == 1 and "evaluated other data than the reference" in errors[0]
    assert len(warnings) == 1 and "2 run(s) could not be checked" in warnings[0]
    assert describe_data_checks("m", [], []) == ([], [])


def test_real_data_reference_is_readable_without_steb() -> None:
    reference = load_data_reference()
    boards = load_board_entries()
    runs = {f"{e['dataset']} {e['task']} {e['episode_config']}" for entries in boards.values() for e in entries}
    assert set(reference) < runs and len(runs - set(reference)) == 2
    assert all(set(_FINGERPRINT_FIELDS) <= set(fingerprint) for fingerprint in reference.values())


def test_validator_copies_match_steb() -> None:
    from steb.fingerprint import DATA_FILE, FINGERPRINT_FIELDS

    assert (_DATA_FILE, _FINGERPRINT_FIELDS) == (DATA_FILE, FINGERPRINT_FIELDS)


def test_validator_needs_only_pyyaml() -> None:
    """The data and board checks run with STEB and its dependencies unimportable."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "for name in ('steb', 'numpy', 'pandas', 'tqdm', 'termcolor', 'torch', 'transformers'):\n"
        "    sys.modules[name] = None\n"
        "from scripts import validate_submission as v\n"
        "boards = v.load_board_entries()\n"
        "reference = v.load_data_reference()\n"
        "print(len(reference), v.check_results_data('nobody', boards, reference))\n"
    )
    repo_root = Path(__file__).resolve().parent.parent
    result = subprocess.run([sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "147 ([], [])"
