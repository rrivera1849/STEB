import argparse
import json
import os
import sys

from termcolor import colored

from steb import evaluate, preview, get_all_datasets, get_model, get_supported_datasets
from steb.cli.check import create_check_parser, run_check_command
from steb.cli.download import create_download_parser, run_download_command
from steb.cli.score import create_score_parser, get_model_folder_name, run_score_command
from steb.cli.submit import create_submit_parser, run_submit_command
from steb.core import MODEL_TYPES
from steb.models.loading import RemoteCodeError
from steb.presets import PRESETS, filter_preset_datasets, resolve_preset
from steb.utils import RESULTS_DIR
from steb.validation import validate_all_configs

DEFAULT_PRESET = "benchmark"
UTILITY_SUBCOMMANDS = {"validate", "new-dataset", "preview", "check", "score", "download", "submit"}
TASK_SUBCOMMANDS = {
    "all",
    "clustering",
    "all_to_all_pair_classification",
    "pre_defined_pair_classification",
    "order_alignment",
    "retrieval",
    "probing",
}
KNOWN_SUBCOMMANDS = UTILITY_SUBCOMMANDS | TASK_SUBCOMMANDS
# Not picked by --debug: their retrieval runs need more than a 40 GB GPU at the default batch size.
DEBUG_SKIPPED_DATASETS = {"amazon", "fanfiction"}


def add_common_arguments(parser):
    """Adds common arguments to the parser."""
    parser.add_argument("model_name_or_path", nargs="?", help="Model name (HF ID), or local path to the model.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for embedding.")
    parser.add_argument("--output-folder", default=RESULTS_DIR, help="Folder to save the results to.")
    parser.add_argument("--force-reload", default=False, action="store_true", help="Whether to force reload the datasets.")
    parser.add_argument("--force-rerun", default=False, action="store_true", help="Re-run evaluations even if metrics file already exists.")
    parser.add_argument("--force-rerun-oa", default=False, action="store_true", help="Re-run the order_alignment task only.")
    parser.add_argument("--progress-bar", default=False, action="store_true", help="Show a progress bar.")
    parser.add_argument("--seed", type=int, default=42, help="The random seed to use.")
    parser.add_argument("--truncate", default=False, action="store_true", help="Truncate each text to the token cap instead of chunking and mean-pooling.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Per-text token cap. Capped at the model's native max. Default: model max.")
    parser.add_argument(
        "--model-type",
        choices=MODEL_TYPES,
        default="auto",
        help="How to load the model. 'auto' detects it, 'hf' is an encoder with mean pooling, 'causal' a causal LM "
        "with last-token pooling, and 'sentence_transformer' uses the repository's own pooling and normalization.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether code from the model repository may run. With --no-trust-remote-code, models that need it are refused, "
        "except the reviewed models in steb/models/approved_remote_code.json, which run at their approved commit.",
    )
    parser.add_argument("--revision", default=None, help="Hub revision (branch, tag or commit) of the model. Default: the main branch.")


def load_model(args: argparse.Namespace):
    """
    Loads the model described by the common arguments.

    Args:
        args: Parsed arguments, see ``add_common_arguments``.

    Returns:
        An instance of a STEBModel.
    """
    try:
        return get_model(
            args.model_name_or_path,
            truncate=args.truncate,
            max_tokens=args.max_tokens,
            model_type=args.model_type,
            trust_remote_code=args.trust_remote_code,
            revision=args.revision,
        )
    except RemoteCodeError as e:
        sys.exit(colored(f"Error: {e}", "red"))


def add_iteration_arguments(parser):
    """Adds iteration arguments (episode sizes, n per class) to the parser."""
    parser.add_argument("-e", "--episode-sizes", type=int, nargs="+", help="Number of atomic units to form writing sample.")
    parser.add_argument(
        "--n-episodes-per-class",
        default=None,
        help="Number of examples per class. Use 'auto' to adaptively preserve all classes (default when omitted: per-task default).",
    )


def run_validate():
    """Validates all dataset config.json files."""
    print(colored("Validating all dataset configs...", "cyan"))
    num_valid, num_invalid = validate_all_configs()
    print()
    print(f"Results: {num_valid} valid, {num_invalid} invalid")
    if num_invalid > 0:
        sys.exit(1)


def run_new_dataset(args):
    """Scaffolds a new dataset directory with a template config.json."""
    package_dir = os.path.dirname(os.path.abspath(__file__))
    steb_dir = os.path.dirname(package_dir)
    datasets_dir = os.path.join(steb_dir, "steb_datasets")
    dataset_dir = os.path.join(datasets_dir, args.name)

    if os.path.exists(dataset_dir):
        print(colored(f"Dataset directory already exists: {dataset_dir}", "red"))
        sys.exit(1)

    os.makedirs(dataset_dir)

    if args.type == "huggingface":
        config = {
            "dataset_name": args.name,
            "type": "huggingface",
            "record_handler": {
                "text_getter": "text",
                "label_getter": "label",
            },
            "loader_kwargs": {
                "path": args.name,
                "split": "train",
            },
            "tasks": {},
        }
    else:
        config = {
            "dataset_name": args.name,
            "type": "custom",
            "data_dir": args.name,
            "loader_function": f"load_{args.name.replace('-', '_')}_dataset",
            "record_handler": {
                "text_getter": "text",
                "label_getter": "label",
            },
            "tasks": {},
        }
        # Write a stub loader.py
        loader_path = os.path.join(dataset_dir, "loader.py")
        func_name = f"load_{args.name.replace('-', '_')}_dataset"
        with open(loader_path, "w") as f:
            f.write(f'from typing import Any, Dict, List\n\n\n')
            f.write(f'def {func_name}(data_dir: str) -> List[Dict[str, Any]]:\n')
            f.write(f'    """\n')
            f.write(f'    Loads the {args.name} dataset.\n\n')
            f.write(f'    Args:\n')
            f.write(f'        data_dir: Path to the raw data directory.\n\n')
            f.write(f'    Returns:\n')
            f.write(f'        A list of records with \'text\' and \'label\' fields.\n')
            f.write(f'    """\n')
            f.write(f'    raise NotImplementedError("TODO: implement loader")\n')

    config_path = os.path.join(dataset_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    print(colored(f"Created dataset scaffold at: {dataset_dir}", "green"))
    print(f"  - config.json")
    if args.type == "custom":
        print(f"  - loader.py (stub)")
    print()
    print("Next steps:")
    print("  1. Fill in the 'tasks' field in config.json")
    if args.type == "huggingface":
        print("  2. Update 'path' and 'split' in loader_kwargs")
        print("  3. Update 'text_getter' and 'label_getter' in record_handler")
    else:
        print("  2. Implement the loader function in loader.py")
        print("  3. Add the raw data to raw_datasets/" + args.name)
    print("  4. Run 'steb validate' to check your config")


def parse_new_dataset_args() -> argparse.Namespace:
    """
    Creates and parses arguments for the 'new-dataset' subcommand.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Scaffold a new STEB dataset.")
    parser.add_argument("cmd", help=argparse.SUPPRESS)
    parser.add_argument("name", help="Name for the new dataset.")
    parser.add_argument(
        "--type",
        choices=["huggingface", "custom"],
        default="huggingface",
        help="Dataset type.",
    )
    return parser.parse_args()


def run_preview():
    """
    Previews dataset statistics for a benchmark run without loading a model.

    Reports class counts, resolved n_episodes_per_class, and dropped classes
    for each dataset/task/episode_size combination.
    """
    parser = argparse.ArgumentParser(description="Preview dataset statistics for a STEB run.")
    parser.add_argument("cmd", help=argparse.SUPPRESS)
    parser.add_argument("--preset", type=str, default=None, help=f"Preset to preview. Available: {list(PRESETS.keys())}")
    parser.add_argument("--task", type=str, default=None, help="Task to preview.")
    parser.add_argument("--dataset", type=str, default=None, help="Specific dataset to preview.")
    parser.add_argument("-e", "--episode-sizes", type=int, nargs="+", default=None, help="Episode sizes to preview.")
    parser.add_argument("--n-episodes-per-class", default=None, help="Override n_episodes_per_class (integer or 'auto').")
    parser.add_argument("-o", "--output", type=str, default="preview.txt", help="Output file for the report (default: preview.txt).")
    args = parser.parse_args()

    n_episodes = args.n_episodes_per_class
    if n_episodes is not None and n_episodes != "auto":
        n_episodes = int(n_episodes)

    if args.preset:
        preset_config = resolve_preset(args.preset)
        task_configs = preset_config["config"]["tasks"]
        print(colored(f"Previewing preset: {args.preset}", "cyan"))

        all_results = []
        for item in task_configs:
            task_name = item["task"]
            datasets = item["datasets"]
            ep_sizes = args.episode_sizes or item["episode_sizes"]
            n_ep = n_episodes or item["n_episodes_per_class"]

            print(colored(f"\nTask: {task_name}", "cyan"))
            results = preview(
                datasets=datasets,
                task_name=task_name,
                episode_sizes=ep_sizes,
                n_episodes_per_class=n_ep,
                show_summary=False,
            )
            all_results.extend(results)

        # Print combined summary
        total_dropped = sum(r["dropped_classes"] for r in all_results)
        total_kept = sum(r["kept_classes"] for r in all_results)
        total_total = sum(r["total_classes"] for r in all_results)
        summary_lines = [
            "",
            "=" * 60,
            "Preview Summary",
            "=" * 60,
            f"  Combinations: {len(all_results)}",
            f"  Classes kept: {total_kept}/{total_total}",
            f"  Classes dropped: {total_dropped}",
            "=" * 60,
        ]
        for line in summary_lines:
            print(colored(line, "cyan"))

        # Write combined report
        if args.output:
            lines = []
            for r in all_results:
                dropped_count = r["dropped_classes"]
                status_str = "OK" if dropped_count == 0 else f"{dropped_count} dropped"
                lines.append(
                    f"  {r['dataset']} | {r['task']} | "
                    f"ep_size={r['episode_size']} | "
                    f"n_episodes={r['n_episodes_per_class']} | "
                    f"classes={r['kept_classes']}/{r['total_classes']} | "
                    f"min_count={r['min_class_count']} | "
                    f"{status_str}"
                )
            lines.extend(summary_lines)
            with open(args.output, "w") as f:
                f.write("\n".join(lines) + "\n")
            print(colored(f"\n  Report saved to: {args.output}", "cyan"))
    else:
        if args.dataset:
            datasets = [args.dataset]
        elif args.task:
            datasets = get_supported_datasets(args.task)
        else:
            datasets = [d for d in get_all_datasets() if "dummy" not in d]

        preview(
            datasets=datasets,
            task_name=args.task,
            episode_sizes=args.episode_sizes,
            n_episodes_per_class=n_episodes,
            output_file=args.output,
        )


def create_preset_parser() -> argparse.ArgumentParser:
    """
    Creates the argument parser for the '--preset' mode.

    Returns:
        An ArgumentParser configured for preset evaluation.
    """
    parser = argparse.ArgumentParser(description="Run STEB with a preset configuration.")
    parser.add_argument(
        "--preset",
        type=str,
        required=True,
        help=f"Preset name. Available: {list(PRESETS.keys())}",
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=None,
        help="Only run these datasets of the preset, with the preset's settings.",
    )
    parser.add_argument(
        "--debug",
        default=False,
        action="store_true",
        help="Only run the first dataset of each task (or those given with --dataset), "
        "print every planned run, and show progress bars.",
    )
    return parser


def select_preset_runs(
    preset_config: dict,
    datasets: list = None,
    debug: bool = False,
) -> dict:
    """
    Restricts a preset to some datasets, keeping their settings.

    Args:
        preset_config: A resolved preset.
        datasets: The datasets to keep, or None for all of them.
        debug: If True and no datasets are given, keep the first dataset of each task,
            passing over ``DEBUG_SKIPPED_DATASETS`` where the task has others.

    Returns:
        The restricted preset.
    """
    if not datasets and debug:
        first_by_task = {}
        for item in preset_config["config"]["tasks"]:
            light = [name for name in item["datasets"] if name not in DEBUG_SKIPPED_DATASETS]
            first_by_task.setdefault(item["task"], (light or item["datasets"])[0])
        datasets = list(first_by_task.values())
    return filter_preset_datasets(preset_config, datasets) if datasets else preset_config


def list_preset_runs(
    preset_config: dict,
) -> list:
    """
    Lists the (dataset, task, episode_config) runs of a preset.

    Args:
        preset_config: A resolved preset.

    Returns:
        The runs. The episode configuration is ``<episode_size>_<n>``, or
        ``<episode_size>_auto`` when the number of episodes is resolved per dataset.
    """
    return [
        (dataset, item["task"], f"{episode_size}_{item['n_episodes_per_class']}")
        for item in preset_config["config"]["tasks"]
        for episode_size in item["episode_sizes"]
        for dataset in item["datasets"]
    ]


def report_written_runs(
    runs: list,
    output_folder: str,
    model_folder: str,
) -> None:
    """
    Prints which planned runs have a metrics file at their expected episode configuration.

    Args:
        runs: From ``list_preset_runs``.
        output_folder: The results folder.
        model_folder: The model's folder name.
    """
    pinned = [run for run in runs if not run[2].endswith("_auto")]
    if not pinned:
        return
    absent = [
        run for run in pinned
        if not os.path.exists(os.path.join(output_folder, run[0], model_folder, run[2], run[1], "metrics.json"))
    ]
    color = "green" if not absent else "yellow"
    print(colored(f"{len(pinned) - len(absent)} of {len(pinned)} planned runs have results at their episode configuration.", color))
    for dataset, task, episode_config in absent:
        print(colored(f"  no results: {dataset} {task} {episode_config}", "yellow"))
    if absent:
        print(colored(
            "Run the same command again to retry them, finished runs are skipped. "
            "If they ran out of GPU memory, add e.g. --batch-size 8.",
            "yellow",
        ))
    print(colored(f"Score them with: steb score {output_folder} --model {model_folder}", "cyan"))


def main():
    """
    The main function for the STEB CLI.
    Parses command-line arguments and runs the evaluation.
    """
    # Handle utility commands before evaluation parsing
    if len(sys.argv) >= 2 and sys.argv[1] == "validate":
        run_validate()
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "new-dataset":
        args = parse_new_dataset_args()
        run_new_dataset(args)
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "preview":
        run_preview()
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "check":
        sys.exit(run_check_command(create_check_parser(add_common_arguments).parse_args()))

    if len(sys.argv) >= 2 and sys.argv[1] == "score":
        sys.exit(run_score_command(create_score_parser().parse_args()))

    if len(sys.argv) >= 2 and sys.argv[1] == "download":
        sys.exit(run_download_command(create_download_parser().parse_args()))

    if len(sys.argv) >= 2 and sys.argv[1] == "submit":
        sys.exit(run_submit_command(create_submit_parser().parse_args()))

    # If the first positional is not a known subcommand (and not a flag),
    # treat it as a model name and default to the benchmark preset. This
    # makes `steb <MODEL_NAME>` equivalent to `steb <MODEL_NAME> --preset benchmark`.
    if (
        len(sys.argv) >= 2
        and sys.argv[1] not in KNOWN_SUBCOMMANDS
        and not sys.argv[1].startswith("-")
        and "--preset" not in sys.argv
    ):
        sys.argv.insert(1, "--preset")
        sys.argv.insert(2, DEFAULT_PRESET)

    if "--preset" in sys.argv:
        parser = create_preset_parser()
        args = parser.parse_args()

        if not args.model_name_or_path:
            parser.error("the following arguments are required: model_name_or_path")

        try:
            preset_config = select_preset_runs(resolve_preset(args.preset), args.dataset, args.debug)
        except ValueError as e:
            parser.error(str(e))

        model = load_model(args)

        task_configs = preset_config["config"]["tasks"]
        runs = list_preset_runs(preset_config)
        print(colored(f"Running preset: {args.preset}", "cyan"))
        print(colored("Found #{:02d} tasks in preset, {} runs".format(len(task_configs), len(runs)), "cyan"))
        if args.debug:
            for dataset, task, episode_config in runs:
                print(colored(f"\tplanned: {dataset} {task} {episode_config}", "blue"))
        for item in task_configs:
            task_name = item["task"]
            datasets = item["datasets"]
            current_episode_sizes = item["episode_sizes"]
            current_n_episodes = item["n_episodes_per_class"]
            print(colored(f"Running task: {task_name}", "green"))
            print(colored(f"\tDatasets: {datasets}", "green"))
            
            evaluate(
                model,
                datasets,
                episode_sizes=current_episode_sizes,
                task_name=task_name,
                n_episodes_per_class=current_n_episodes,
                batch_size=args.batch_size,
                output_folder=args.output_folder,
                force_reload=args.force_reload,
                force_rerun=args.force_rerun,
                force_rerun_oa=args.force_rerun_oa,
                progress_bar=args.progress_bar or args.debug,
                seed=args.seed,
                run_name=args.preset,
            )
        if not args.truncate and args.max_tokens is None:
            report_written_runs(runs, args.output_folder, get_model_folder_name(args.model_name_or_path))
        return

    # Standard mode parser
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="task", required=True)

    # Base parser for common arguments (no episode args)
    base_parser = argparse.ArgumentParser(add_help=False)
    add_common_arguments(base_parser)

    # Base parser that also includes episode arguments
    episode_parser = argparse.ArgumentParser(add_help=False)
    add_common_arguments(episode_parser)
    add_iteration_arguments(episode_parser)

    # 'all' task parser (no episode args — uses per-task defaults)
    all_parser = subparsers.add_parser("all", help="Run all tasks.", parents=[base_parser])
    all_parser.add_argument("--dataset", default=None, help="Dataset to evaluate on. If not specified, runs on all supported datasets.")

    # 'clustering' task parser
    clustering_parser = subparsers.add_parser("clustering", help="Run clustering task.", parents=[episode_parser])
    clustering_parser.add_argument("--dataset", choices=get_supported_datasets("clustering"), default=None, help="Dataset to evaluate on. If not specified, runs on all supported datasets.")
    clustering_parser.add_argument("--list-datasets", action="store_true", help="List all available datasets for this task.")

    # 'all_to_all_pair_classification' task parser
    all_to_all_pair_classification_parser = subparsers.add_parser("all_to_all_pair_classification", help="Run all-to-all pair classification task.", parents=[episode_parser])
    all_to_all_pair_classification_parser.add_argument("--dataset", choices=get_supported_datasets("all_to_all_pair_classification"), default=None, help="Dataset to evaluate on. If not specified, runs on all supported datasets.")
    all_to_all_pair_classification_parser.add_argument("--list-datasets", action="store_true", help="List all available datasets for this task.")

    # 'pre_defined_pair_classification' task parser
    pre_defined_pair_classification_parser = subparsers.add_parser("pre_defined_pair_classification", help="Run pre-defined pair classification task.", parents=[base_parser])
    pre_defined_pair_classification_parser.add_argument("--dataset", choices=get_supported_datasets("pre_defined_pair_classification"), default=None, help="Dataset to evaluate on. If not specified, runs on all supported datasets.")
    pre_defined_pair_classification_parser.add_argument("--list-datasets", action="store_true", help="List all available datasets for this task.")

    # 'order_alignment' task parser
    order_alignment_parser = subparsers.add_parser("order_alignment", help="Run order alignment task.", parents=[episode_parser])
    order_alignment_parser.add_argument("--dataset", choices=get_supported_datasets("order_alignment"), default=None, help="Dataset to evaluate on. If not specified, runs on all supported datasets.")
    order_alignment_parser.add_argument("--list-datasets", action="store_true", help="List all available datasets for this task.")

    # 'retrieval' task parser
    retrieval_parser = subparsers.add_parser("retrieval", help="Run retrieval task.", parents=[base_parser])
    retrieval_parser.add_argument("--dataset", choices=get_supported_datasets("retrieval"), default=None, help="Dataset to evaluate on. If not specified, runs on all supported datasets.")
    retrieval_parser.add_argument("--list-datasets", action="store_true", help="List all available datasets for this task.")

    # 'probing' task parser
    probing_parser = subparsers.add_parser("probing", help="Run probing task.", parents=[base_parser])
    probing_parser.add_argument("--dataset", choices=get_supported_datasets("probing"), default=None, help="Dataset to evaluate on. If not specified, runs on all supported datasets.")
    probing_parser.add_argument("--list-datasets", action="store_true", help="List all available datasets for this task.")

    # Handle --list-datasets before full parsing to avoid required arg errors
    if "--list-datasets" in sys.argv:
        task = sys.argv[1]
        datasets = get_supported_datasets(task)
        print(f"Available datasets for {task}:")
        for dataset in datasets:
            print(f"- {dataset}")
        return

    args = parser.parse_args()

    if not args.model_name_or_path:
        parser.error("the following arguments are required: model_name_or_path")

    model = load_model(args)

    if args.task == "all":
        datasets = get_all_datasets() if not args.dataset else [args.dataset]
        task_name = None
    else:
        datasets = get_supported_datasets(args.task) if not args.dataset else [args.dataset]
        task_name = args.task

    # Only pass episode args if the task supports them and they were provided.
    # Otherwise, evaluate() will use per-task defaults from TASK_DEFAULTS.
    episode_sizes = getattr(args, "episode_sizes", None) or None
    raw_n_episodes = getattr(args, "n_episodes_per_class", None)
    if raw_n_episodes is None:
        n_episodes_per_class = None
    elif raw_n_episodes == "auto":
        n_episodes_per_class = "auto"
    else:
        n_episodes_per_class = int(raw_n_episodes)

    evaluate(
        model,
        datasets,
        episode_sizes=episode_sizes,
        task_name=task_name,
        n_episodes_per_class=n_episodes_per_class,
        batch_size=args.batch_size,
        output_folder=args.output_folder,
        force_reload=args.force_reload,
        force_rerun=args.force_rerun,
        force_rerun_oa=args.force_rerun_oa,
        progress_bar=args.progress_bar,
        seed=args.seed,
        run_name=args.task,
    )

if __name__ == "__main__":
    main()
