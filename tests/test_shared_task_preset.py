"""Checks that the shared-task preset runs exactly what the shared-task boards score."""
import sys

import pytest

import steb.cli.run as cli
from steb.core import _iter_task_configs
from steb.presets import (
    SHARED_TASK_BOARD_VERSION,
    filter_preset_datasets,
    get_benchmark_config,
    resolve_preset,
)
from steb.scoring import get_board_path, load_boards


def get_board_runs(
    version: str = SHARED_TASK_BOARD_VERSION,
) -> set:
    """
    Lists the (dataset, task, episode_config) runs that the boards of a version score.

    Args:
        version: The board version.

    Returns:
        The set of runs.
    """
    return {
        (entry.dataset, entry.task, entry.episode_config)
        for board in load_boards(get_board_path(version)).values()
        for entry in board.entries
    }


def get_preset_runs(
    preset_config: dict,
) -> list:
    """
    Lists the runs of a preset as ``evaluate`` resolves them, dataset configs included.

    Args:
        preset_config: A resolved preset.

    Returns:
        The (dataset, task, episode_config) runs, repeats kept.
    """
    return [
        (dataset, task, f"{episode_size}_{n_episodes}")
        for item in preset_config["config"]["tasks"]
        for dataset, task, _, episode_size, n_episodes in _iter_task_configs(
            item["datasets"], item["task"], item["episode_sizes"], item["n_episodes_per_class"],
        )
    ]


def test_preset_runs_equal_the_board_entries():
    runs = get_preset_runs(resolve_preset("shared-task"))

    assert len(runs) == len(set(runs)) == 149
    assert set(runs) == get_board_runs()


def test_preset_pins_every_episode_configuration():
    """'auto' would make the results folder depend on the data that was downloaded."""
    for item in resolve_preset("shared-task")["config"]["tasks"]:
        assert isinstance(item["n_episodes_per_class"], int)
        assert len(item["episode_sizes"]) == 1


def test_preset_is_part_of_the_benchmark():
    benchmark = {
        (dataset, item["task"])
        for item in get_benchmark_config()["config"]["tasks"]
        for dataset in item["datasets"]
    }
    shared = {(dataset, task) for dataset, task, _ in get_board_runs()}

    assert shared <= benchmark
    assert {"the_pile", "jigsaw_toxicity_pred"}.isdisjoint(dataset for dataset, _ in shared)


def test_filter_keeps_settings():
    preset = resolve_preset("shared-task")
    filtered = filter_preset_datasets(preset, ["eWAVE", "sms_spam"])

    assert set(get_preset_runs(filtered)) == {run for run in get_board_runs() if run[0] in ("eWAVE", "sms_spam")}
    with pytest.raises(ValueError, match="not in the preset"):
        filter_preset_datasets(preset, ["the_pile"])


class TestCommandLine:
    """The preset runs through ``steb <model> --preset shared-task``."""

    @pytest.fixture
    def evaluate_calls(self, monkeypatch) -> list:
        """Records the runs that the CLI asks for, without loading a model."""
        calls = []
        monkeypatch.setattr(cli, "get_model", lambda name, **kwargs: None)
        monkeypatch.setattr(cli, "evaluate", lambda model, datasets, **kwargs: calls.append((datasets, kwargs)))
        return calls

    @staticmethod
    def _runs(calls: list) -> set:
        """
        Turns recorded ``evaluate`` calls into runs.

        Args:
            calls: From the ``evaluate_calls`` fixture.

        Returns:
            The (dataset, task, episode_config) runs.
        """
        return {
            (dataset, kwargs["task_name"], f"{kwargs['episode_sizes'][0]}_{kwargs['n_episodes_per_class']}")
            for datasets, kwargs in calls
            for dataset in datasets
        }

    def test_full_run(self, monkeypatch, tmp_path, evaluate_calls):
        monkeypatch.setattr(sys, "argv", ["steb", "my/model", "--preset", "shared-task", "--output-folder", str(tmp_path)])
        cli.main()

        assert self._runs(evaluate_calls) == get_board_runs()

    def test_debug_runs_one_dataset_per_task(self, monkeypatch, tmp_path, evaluate_calls, capsys):
        monkeypatch.setattr(sys, "argv", ["steb", "my/model", "--preset", "shared-task", "--debug", "--output-folder", str(tmp_path)])
        cli.main()

        runs = self._runs(evaluate_calls)
        assert runs <= get_board_runs()
        assert sorted(task for _, task, _ in runs) == sorted({task for _, task, _ in get_board_runs()})
        output = capsys.readouterr().out
        assert "planned:" in output
        assert f"0 of {len(runs)} planned runs have results" in output
        assert "--batch-size 8" in output
        assert not {dataset for dataset, _, _ in runs} & cli.DEBUG_SKIPPED_DATASETS

    def test_dataset_option(self, monkeypatch, tmp_path, evaluate_calls):
        monkeypatch.setattr(
            sys, "argv",
            ["steb", "my/model", "--preset", "shared-task", "--dataset", "eWAVE", "--output-folder", str(tmp_path)],
        )
        cli.main()

        assert self._runs(evaluate_calls) == {run for run in get_board_runs() if run[0] == "eWAVE"}
