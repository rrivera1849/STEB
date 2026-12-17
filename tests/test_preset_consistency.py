"""Checks that running a dataset on its own scores the same configuration as the benchmark preset."""
import json
from pathlib import Path
from typing import List, Tuple

from steb.presets import get_benchmark_config

DATASETS_DIR = Path(__file__).resolve().parents[1] / "steb" / "steb_datasets"
EPISODE_KEYS = ("episode_sizes", "n_episodes_per_class")


def find_preset_conflicts() -> List[Tuple[str, str, str]]:
    """
    Finds dataset configs whose task settings override those of the benchmark preset.

    A dataset config that sets ``n_episodes_per_class`` or ``episode_sizes`` for
    a task of the preset makes ``steb <task> <model> --dataset <name>`` produce
    another episode configuration than the one the boards score.

    Returns:
        (dataset, task, key) for every overriding setting.
    """
    preset_pairs = {
        (dataset, task_config["task"])
        for task_config in get_benchmark_config()["config"]["tasks"]
        for dataset in task_config["datasets"]
    }
    conflicts = []
    for config_path in sorted(DATASETS_DIR.glob("*/config.json")):
        # The folder name is the dataset name; not every config repeats it.
        dataset = config_path.parent.name
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for task, settings in (config.get("tasks") or {}).items():
            if (dataset, task) not in preset_pairs or not isinstance(settings, dict):
                continue
            conflicts.extend((dataset, task, key) for key in EPISODE_KEYS if key in settings)
    return conflicts


def test_dataset_configs_do_not_override_the_preset():
    """Benchmark datasets must take their episode settings from the preset."""
    assert find_preset_conflicts() == []
