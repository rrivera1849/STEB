"""Checks that the shared-task preset runs exactly what the v1 boards score."""
import pytest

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

