from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

from .core import get_supported_datasets, get_supported_tasks
from .versions import CURRENT_VERSION

# The board version that the shared-task preset runs.
SHARED_TASK_BOARD_VERSION = CURRENT_VERSION


def get_benchmark_config() -> Dict[str, Any]:
    """
    Returns the standard benchmark configuration.

    Runs all tasks on all non-dummy datasets with a single episode size
    per task (except clustering and pair classification which use [1, 2, 5]).
    """
    tasks = get_supported_tasks()

    args_dict = {
        "clustering": {
            "episode_sizes": [1, 2, 3],
            "n_episodes_per_class": "auto",
        },
        "all_to_all_pair_classification": {
            "episode_sizes": [1, 2, 3],
            "n_episodes_per_class": "auto",
        },
        "order_alignment": {
            "episode_sizes": [1],
            "n_episodes_per_class": "auto",
        },
        "pre_defined_pair_classification": {
            "episode_sizes": [1],
            "n_episodes_per_class": 2,
        },
        "retrieval": {
            "episode_sizes": [-1],
            "n_episodes_per_class": 1,
        },
        "probing": {
            "episode_sizes": [1],
            "n_episodes_per_class": 1,
        },
    }

    to_return = []
    for task in tasks:
        if task not in args_dict:
            continue

        supported_datasets = [
            d for d in get_supported_datasets(task)
            if "dummy" not in d and "fisher" not in d
        ]

        if supported_datasets:
            to_return.append({
                "task": task,
                "datasets": supported_datasets,
                **args_dict[task],
            })

    return {"config": {"tasks": to_return}}


def get_shared_task_config(
    version: str = SHARED_TASK_BOARD_VERSION,
) -> Dict[str, Any]:
    """
    Returns the runs that the boards of a version score, and nothing else.

    The runs are read from the board file, so the preset cannot drift from
    it. Each (dataset, task) runs once, at the episode configuration of its
    board entries. That configuration is pinned, including the ones that the
    benchmark preset resolves with ``n_episodes_per_class="auto"``, so the
    results folder is always named as the board expects.

    Args:
        version: The board version, e.g. ``"v1"``.

    Returns:
        A dict containing a "config" key with a "tasks" list. Each item holds
        the datasets of one task that share an episode configuration.

    Raises:
        ValueError: If two boards ask for one (dataset, task) at different
            episode configurations.
    """
    # Imported here, because steb.scoring imports this module.
    from .scoring import get_board_path, load_boards

    configs: Dict[Tuple[str, str], str] = {}
    for board in load_boards(get_board_path(version)).values():
        for entry in board.entries:
            key = (entry.dataset, entry.task)
            if configs.setdefault(key, entry.episode_config) != entry.episode_config:
                raise ValueError(
                    f"Boards of '{version}' ask for {key} at both {configs[key]} and {entry.episode_config}."
                )

    groups: Dict[Tuple[str, int, int], List[str]] = defaultdict(list)
    for (dataset, task), episode_config in sorted(configs.items()):
        episode_size, n_episodes = episode_config.rsplit("_", 1)
        groups[task, int(episode_size), int(n_episodes)].append(dataset)

    task_order = {task: i for i, task in enumerate(get_supported_tasks())}
    ordered = sorted(groups.items(), key=lambda item: (task_order.get(item[0][0], len(task_order)), item[0]))
    return {"config": {"tasks": [
        {
            "task": task,
            "datasets": datasets,
            "episode_sizes": [episode_size],
            "n_episodes_per_class": n_episodes,
        }
        for (task, episode_size, n_episodes), datasets in ordered
    ]}}


def filter_preset_datasets(
    preset_config: Dict[str, Any],
    datasets: Sequence[str],
) -> Dict[str, Any]:
    """
    Keeps only some datasets of a preset, with their settings unchanged.

    Args:
        preset_config: A resolved preset, see ``resolve_preset``.
        datasets: The datasets to keep.

    Returns:
        The preset without the other datasets, and without the task items
        left empty.

    Raises:
        ValueError: If a dataset is not in the preset.
    """
    in_preset = {dataset for item in preset_config["config"]["tasks"] for dataset in item["datasets"]}
    unknown = sorted(set(datasets) - in_preset)
    if unknown:
        raise ValueError(f"Datasets not in the preset: {unknown}.")

    items = [
        {**item, "datasets": [dataset for dataset in item["datasets"] if dataset in datasets]}
        for item in preset_config["config"]["tasks"]
    ]
    return {**preset_config, "config": {"tasks": [item for item in items if item["datasets"]]}}


PRESETS = {
    "benchmark": {
        "description": "Standard STEB benchmark: all tasks, all datasets, canonical episode sizes.",
        "func": get_benchmark_config,
    },
    "shared-task": {
        "description": "The runs that the shared-task boards score, at the episode configurations they score.",
        "func": get_shared_task_config,
    },
    "sanity": {
        "description": "Quick sanity check using dummy datasets.",
        "config": {
            "tasks": [
                {
                    "task": "order_alignment", 
                    "datasets": ["dummy_order_alignment"],
                    "episode_sizes": [1],
                    "n_episodes_per_class": 2
                },
                {
                    "task": "retrieval", 
                    "datasets": ["dummy_retrieval"],
                    "episode_sizes": [50],
                    "n_episodes_per_class": 1
                }
            ]
        }
    },
    "fast": {
        "description": "Evaluates on a single dataset per task.",
        "config": {
            "tasks": [
                {
                    "task": "order_alignment",
                    "datasets": ["corpus-of-diverse-styles"],
                    "episode_sizes": [1],
                    "n_episodes_per_class": "auto",
                },
                {
                    "task": "retrieval",
                    "datasets": ["amazon"], # TODO: Replace with a real dataset once we've fixed the speed issue.
                    "episode_sizes": [-1],
                    "n_episodes_per_class": 1
                },
                {
                    "task": "clustering",
                    "datasets": ["sms_spam"],
                    "episode_sizes": [1],
                    "n_episodes_per_class": "auto",
                },
                {
                    "task": "all_to_all_pair_classification",
                    "datasets": ["corpus-of-diverse-styles"],
                    "episode_sizes": [1],
                    "n_episodes_per_class": "auto",
                },
                {
                    "task": "pre_defined_pair_classification", 
                    "datasets": ["pan15_authorship_verification_english_test"],
                    "episode_sizes": [1],
                    "n_episodes_per_class": 2,
                }
            ]
        }
    },
}



def resolve_preset(preset_name: str) -> Dict[str, Any]:
    """
    Resolves a preset name to a configuration dictionary.

    Args:
        preset_name: The name of the preset to resolve.

    Returns:
        A dict containing a "config" key with "tasks" list.
    """
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}. Available presets: {list(PRESETS.keys())}")

    preset = PRESETS[preset_name]

    if "func" in preset:
        return preset["func"]()

    return preset
