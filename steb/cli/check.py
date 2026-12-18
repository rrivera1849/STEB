"""``steb check <model>``: checks that a model loads and embeds as the shared task needs.

The model is loaded with the same options as the run commands, but with
remote code off by default, since the shared task evaluates that way.
"""
import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from termcolor import colored

from steb.core import _iter_task_configs, evaluate, get_model
from steb.presets import get_shared_task_config
from steb.scoring import TASK_METRICS

# Short and long texts, all well under 512 tokens, so that batching them
# together pads the short ones without chunking the long ones.
CHECK_TEXTS = (
    "ok.",
    "I really can't believe how good that was!!!",
    "The committee reviewed the quarterly report and approved the budget without further changes.",
    "lol idk what u mean, it was fine i guess",
    "Hereby I declare, with all the solemnity this occasion demands, that the meeting is adjourned "
    "until the members have had the opportunity to consider, in full and at their leisure, every one "
    "of the many proposals that were put before them this evening, including the amendment concerning "
    "the maintenance of the eastern footbridge, which several of them described as long overdue.",
    "Der Ausschuss hat den Bericht geprüft.",
    "Once upon a time, in a village by the sea, there lived an old fisherman and his three daughters, "
    "each of whom had a talent the others envied: the eldest could mend any net, the second could read "
    "the weather in the clouds, and the youngest could sing the fish into the boat.",
    "ok.",
)

# Largest relative L2 difference allowed between two embeddings of one text.
# Correct models differ by about 1e-6 in float32 and up to about 1e-2 in
# bfloat16, while batch-dependence bugs differ by about 1.
DEFAULT_TOLERANCE = 1e-3
HALF_PRECISION_TOLERANCE = 5e-2
HALF_PRECISION_DTYPES = ("torch.float16", "torch.bfloat16")


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one check.

    Attributes:
        name: The check name.
        passed: Whether the check passed.
        detail: What was measured, or why it failed.
    """
    name: str
    passed: bool
    detail: str


def run_check_command(
    args: argparse.Namespace,
) -> int:
    """
    Loads the model, runs every check and prints a PASS or FAIL line per check.

    Args:
        args: Parsed arguments, see ``create_check_parser``.

    Returns:
        The exit code: 0 if every check passed, 1 otherwise.
    """
    if not args.model_name_or_path:
        print(colored("Error: give the model to check, e.g. steb check <org/model>", "red"))
        return 2

    started = time.perf_counter()
    print(colored(f"Checking {args.model_name_or_path} (remote code {'on' if args.trust_remote_code else 'off'})", "cyan"))

    try:
        model = get_model(
            args.model_name_or_path,
            truncate=args.truncate,
            max_tokens=args.max_tokens,
            model_type=args.model_type,
            trust_remote_code=args.trust_remote_code,
            revision=args.revision,
        )
    except Exception as error:
        results = [CheckResult("load", False, f"{type(error).__name__}: {error}")]
        print_results(results)
        return 1

    load_info = describe_loading(model)
    results = [CheckResult("load", True, f"loaded with {load_info.get('loader')}")]
    results.extend(run_checks(
        model,
        batch_size=args.batch_size,
        tolerance=args.tolerance or get_default_tolerance(load_info),
        debug=args.debug,
        load_info=load_info,
    ))
    if args.dataset:
        results.append(check_dataset(
            model,
            args.dataset,
            batch_size=args.batch_size,
            output_folder=args.output_folder,
            progress_bar=args.progress_bar or args.debug,
        ))

    print_results(results)
    print(f"Took {time.perf_counter() - started:.1f}s.")
    return 0 if all(result.passed for result in results) else 1


def create_check_parser(
    add_common_arguments: Callable[[argparse.ArgumentParser], None],
) -> argparse.ArgumentParser:
    """
    Creates the parser of ``steb check``.

    Args:
        add_common_arguments: Adds the model loading options of the run commands.

    Returns:
        The parser. Remote code is off unless ``--trust-remote-code`` is given.
    """
    parser = argparse.ArgumentParser(
        prog="steb check",
        description="Check that a model loads and embeds as the STEB shared task needs.",
    )
    parser.add_argument("cmd", help=argparse.SUPPRESS)
    add_common_arguments(parser)
    parser.add_argument(
        "--dataset",
        default=None,
        help="Also run every task of this dataset, at its shared-task episode configuration if it has one. "
        "Results go to a temporary folder unless --output-folder is given.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help=f"Largest relative difference allowed between two embeddings of one text "
        f"(default {DEFAULT_TOLERANCE}, or {HALF_PRECISION_TOLERANCE} for float16 and bfloat16 models).",
    )
    parser.add_argument("--debug", default=False, action="store_true", help="Print every embedding difference.")
    # The shared task evaluates with remote code off; approved models still run.
    parser.set_defaults(trust_remote_code=False, batch_size=len(CHECK_TEXTS), output_folder=None)
    return parser


def get_default_tolerance(
    load_info: Dict[str, Any],
) -> float:
    """
    Returns the tolerance for a model's precision.

    Args:
        load_info: The loading description, see ``describe_loading``.

    Returns:
        ``HALF_PRECISION_TOLERANCE`` for float16 and bfloat16 models, else ``DEFAULT_TOLERANCE``.
    """
    return HALF_PRECISION_TOLERANCE if load_info.get("dtype") in HALF_PRECISION_DTYPES else DEFAULT_TOLERANCE


def describe_loading(
    model: Any,
) -> Dict[str, Any]:
    """
    Prints how the model was loaded.

    Args:
        model: A loaded STEB model.

    Returns:
        The loading description from ``get_load_info``, or an empty dict.
    """
    info = model.get_load_info() if hasattr(model, "get_load_info") else {}
    print(colored("How the model was loaded:", "cyan"))
    for key in ("model_type", "loader", "pooling", "modules", "max_length", "truncate", "dtype",
                "trust_remote_code", "remote_code_approved", "requested_revision", "revision"):
        if key in info:
            print(f"  {key:<22} {info[key]}")
    if info.get("revision") is None and info.get("trust_remote_code") is not None:
        print(colored("  The commit could not be resolved, e.g. because the model is a local folder.", "yellow"))
    return info


def run_checks(
    model: Any,
    batch_size: int = len(CHECK_TEXTS),
    tolerance: float = DEFAULT_TOLERANCE,
    texts: Sequence[str] = CHECK_TEXTS,
    debug: bool = False,
    load_info: Optional[Dict[str, Any]] = None,
) -> List[CheckResult]:
    """
    Checks the embeddings of a loaded model.

    Args:
        model: A loaded STEB model.
        batch_size: The batch size of the batched embedding calls.
        tolerance: Largest relative L2 difference allowed between two
            embeddings of one text.
        texts: The texts to embed. Must hold at least two different texts.
        debug: Whether to print every difference.
        load_info: The loading description, printed with the dimension.

    Returns:
        One result per check. Later checks are skipped if the embeddings
        cannot be used at all.
    """
    try:
        batched = embed(model, texts, batch_size)
    except Exception as error:
        return [CheckResult("embed", False, f"{type(error).__name__}: {error}")]

    outputs = check_outputs(batched, len(texts))
    print(f"  {'embedding_dimension':<22} {batched.shape[-1] if batched.ndim == 2 else batched.shape}")
    if not outputs.passed:
        return [outputs]

    # Reversed and in batches of 3, each text gets other neighbours and another padded length.
    regrouped = embed(model, texts[::-1], batch_size=3)[::-1]
    comparisons = [
        ("deterministic", "the same call twice", embed(model, texts, batch_size), batched),
        ("batch_size", f"each text alone vs in a batch of {batch_size}", embed(model, texts, batch_size=1), batched),
        ("batch_content", "reversed, in batches of 3", regrouped, batched),
    ]
    results = [outputs]
    for name, description, first, second in comparisons:
        differences = relative_differences(first, second)
        if debug:
            print(f"  {name}: {np.array2string(differences, precision=2)}")
        worst = int(np.argmax(differences))
        passed = bool(differences[worst] <= tolerance)
        detail = f"{description}: largest relative difference {differences[worst]:.1e} (tolerance {tolerance:.0e})"
        if not passed:
            detail += f", on text {worst} {texts[worst][:40]!r}"
        results.append(CheckResult(name, passed, detail))
    return results


def embed(
    model: Any,
    texts: Sequence[str],
    batch_size: int,
) -> np.ndarray:
    """
    Embeds each text as its own episode.

    Args:
        model: A loaded STEB model.
        texts: The texts to embed.
        batch_size: The batch size.

    Returns:
        An array with one row per text.
    """
    return np.asarray(model.embed_multiple([[text] for text in texts], batch_size), dtype=np.float64)


def check_outputs(
    embeddings: np.ndarray,
    n_texts: int,
) -> CheckResult:
    """
    Checks that embeddings have one finite, non-constant row per text.

    Args:
        embeddings: The embeddings of ``n_texts`` texts, of which at least two differ.
        n_texts: The number of texts embedded.

    Returns:
        The result of the ``outputs`` check.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] != n_texts or embeddings.shape[1] == 0:
        return CheckResult("outputs", False, f"expected {n_texts} rows of embeddings, got shape {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        return CheckResult("outputs", False, f"{int((~np.isfinite(embeddings)).sum())} values are NaN or infinite")
    if not np.abs(embeddings).sum(axis=1).all():
        return CheckResult("outputs", False, "some embeddings are all zeros")
    if np.ptp(embeddings, axis=0).max() == 0:
        return CheckResult("outputs", False, "every text gets the same embedding")
    return CheckResult("outputs", True, f"{embeddings.shape[0]} x {embeddings.shape[1]}, finite and not constant")


def relative_differences(
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
    """
    Measures how much two embeddings of each text differ.

    Args:
        first: Embeddings, one row per text.
        second: Embeddings of the same texts, in the same order.

    Returns:
        The L2 distance of each pair of rows, divided by the norm of the
        row in ``second``.
    """
    norms = np.maximum(np.linalg.norm(second, axis=1), 1e-12)
    return np.linalg.norm(first - second, axis=1) / norms


def check_dataset(
    model: Any,
    dataset: str,
    batch_size: int,
    output_folder: Optional[str] = None,
    progress_bar: bool = False,
) -> CheckResult:
    """
    Runs every task of one dataset, as the shared-task preset would.

    Args:
        model: A loaded STEB model.
        dataset: The dataset name.
        batch_size: The batch size.
        output_folder: Where to write the results. A temporary folder if None.
        progress_bar: Whether to show a progress bar.

    Returns:
        The result of the ``dataset`` check.
    """
    runs = get_dataset_runs(dataset)
    with tempfile.TemporaryDirectory() as temporary:
        folder = output_folder or temporary
        failures = []
        for task, episode_size, n_episodes in runs:
            failures.extend(evaluate(
                model,
                [dataset],
                task_name=task,
                episode_sizes=[episode_size],
                n_episodes_per_class=n_episodes,
                batch_size=batch_size,
                output_folder=folder,
                progress_bar=progress_bar,
            )["failures"])
        if not runs or failures:
            reason = "; ".join(f"{task}: {error}" for _, _, task, error in failures) or "it has no task"
            return CheckResult("dataset", False, f"{dataset}: {reason}")
        scores = read_primary_metrics(Path(folder) / dataset)

    shown = ", ".join(f"{name} {value:.3f}" for name, value in scores.items())
    return CheckResult("dataset", True, f"{dataset}: {shown}")


def get_dataset_runs(
    dataset: str,
) -> List[tuple]:
    """
    Lists the runs of one dataset: its shared-task runs, or else its tasks at the default settings.

    Args:
        dataset: The dataset name.

    Returns:
        (task, episode_size, n_episodes_per_class) tuples.
    """
    shared = [
        (item["task"], item["episode_sizes"][0], item["n_episodes_per_class"])
        for item in get_shared_task_config()["config"]["tasks"]
        if dataset in item["datasets"]
    ]
    if shared:
        return shared
    return [
        (task, episode_size, n_episodes)
        for _, task, _, episode_size, n_episodes in _iter_task_configs([dataset])
        if task is not None
    ]


def read_primary_metrics(
    dataset_folder: Path,
) -> Dict[str, float]:
    """
    Reads the primary metric of every run of one dataset.

    Args:
        dataset_folder: ``<output_folder>/<dataset>``.

    Returns:
        A dict mapping ``<episode_config>/<task>`` to the primary metric.
    """
    scores = {}
    for path in sorted(dataset_folder.glob("*/*/*/metrics.json")):
        task = path.parent.name
        metric = TASK_METRICS.get(task)
        value = json.loads(path.read_text(encoding="utf-8")).get(metric)
        if isinstance(value, (int, float)):
            scores[f"{path.parents[1].name}/{task}"] = value
    return scores


def print_results(
    results: Sequence[CheckResult],
) -> None:
    """
    Prints one PASS or FAIL line per check, and a summary.

    Args:
        results: The check results.
    """
    print()
    for result in results:
        status = colored("PASS", "green") if result.passed else colored("FAIL", "red")
        print(f"{status}  {result.name:<14} {result.detail}")
    failed = [result.name for result in results if not result.passed]
    print()
    if failed:
        print(colored(f"FAIL: {len(failed)} of {len(results)} checks failed ({', '.join(failed)}).", "red"))
    else:
        print(colored(f"PASS: all {len(results)} checks passed.", "green"))
