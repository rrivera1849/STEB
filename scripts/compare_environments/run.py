"""
Runs the same models and datasets in several Python environments, to find out
whether a package version changes the scores.

``drive`` starts one process per model and environment ("arm"). Several drivers
can run at once, on one or more GPUs: they share the work through lock files. It
can be stopped and started again. ``report.py`` compares the results.

The root folder holds two files:
    arms.json    {arm: {"python": path, "repo": path, "env": {name: value}}}
    models.json  {folder name: {"name": model, "revision": commit or null,
                  "loader": registry name, "gpu_gb": memory to wait for, 0 for CPU models,
                  "env": optional, as in arms.json}}
    runs.json    optional, [[dataset, task]] to run instead of RUNS, for a separate question

Usage:
    python scripts/compare_environments/run.py drive --root DIR --gpu 0
    python scripts/compare_environments/run.py drive --root DIR --gpu 0 --debug
"""
import argparse
import gc
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# (dataset, task), chosen before any result.
RUNS: Tuple[Tuple[str, str], ...] = (
    ("pastel_age", "clustering"),
    ("fce_l1", "clustering"),
    ("pastel_ethnic", "all_to_all_pair_classification"),
    ("STEL_feature", "order_alignment"),
    ("pan13_authorship_verification_english_test", "pre_defined_pair_classification"),
    ("pan13_authorship_verification_greek_test", "pre_defined_pair_classification"),
    ("pan14_authorship_verification_corpus1_english_novels_test", "pre_defined_pair_classification"),
    ("pan18_cross_domain_authorship_attribution_english", "retrieval"),
    ("probing_stackexchange", "probing"),
)
DEBUG_RUNS = RUNS[:1] + RUNS[4:5]
BATCH_SIZES = (32, 8, 2, 1)
MAX_ATTEMPTS = 3
WAIT_SECONDS = 20
# Part of the error after which a process cannot use its GPU anymore, e.g. an index out of range.
DEAD_GPU = "device-side assert"

# Embedded and tokenized in every arm, to explain differences. Not scored.
SAMPLE_TEXTS = (
    "Hello world",
    "I really can't believe it's not 'butter'!!! do n't , ok .",
    "  leading and  double   spaces \t tab\nnew line\n\n",
    "Η γρήγορη καφετιά αλεπού πηδάει πάνω από το σκυλί.",
    "Съешь ещё этих мягких французских булок",
    "これは日本語のテキストです。中文文本测试",
    "هذا نص عربي مع أرقام ١٢٣",
    "emoji 😀👩‍👩‍👧‍👦🇺🇸 done",
    "[CLS] a [SEP] b [MASK] <s> c </s> <mask> <|endoftext|> <pad> d",
    " ".join(f"Sentence number {i} isn't very long, but it's here!" for i in range(200)),
)


def get_record_path(
    root: Path,
    arm: str,
    model: str,
    debug: bool = False,
) -> Path:
    """
    Returns where one process stores what it measured.

    Args:
        root: The root folder.
        arm: The environment name.
        model: The folder name of the model.
        debug: Whether it is a debug run.

    Returns:
        The path of the record.
    """
    return root / ("records_debug" if debug else "records") / arm / f"{model}.json"


def get_runs(
    root: Path,
    debug: bool = False,
) -> List[Tuple[str, str]]:
    """
    Returns the runs of every model and arm.

    Args:
        root: The root folder.
        debug: Whether it is a debug run.

    Returns:
        The (dataset, task) pairs.
    """
    path = root / "runs.json"
    if path.exists():
        runs = [(dataset, task) for dataset, task in json.loads(path.read_text())]
        return runs[:1] if debug else runs
    return list(DEBUG_RUNS if debug else RUNS)


def get_batch_size(
    root: Path,
    model: str,
    dataset: str,
    debug: bool = False,
) -> int:
    """
    Reads the batch size that every arm must use for a run.

    Args:
        root: The root folder.
        model: The folder name of the model.
        dataset: The dataset name.
        debug: Whether it is a debug run.

    Returns:
        The largest batch size that no arm ran out of memory with so far.
    """
    path = _batch_size_path(root, model, dataset, debug)
    return int(path.read_text()) if path.exists() else BATCH_SIZES[0]


def lower_batch_size(
    root: Path,
    model: str,
    dataset: str,
    failed: int,
    debug: bool = False,
) -> Optional[int]:
    """
    Lowers the shared batch size of a run after an arm ran out of memory.

    Args:
        root: The root folder.
        model: The folder name of the model.
        dataset: The dataset name.
        failed: The batch size that did not fit.
        debug: Whether it is a debug run.

    Returns:
        The new batch size, or None if there is no smaller one.
    """
    smaller = [size for size in BATCH_SIZES if size < failed]
    if not smaller:
        return None
    size = min(smaller[0], get_batch_size(root, model, dataset, debug))
    path = _batch_size_path(root, model, dataset, debug)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}")
    temporary.write_text(str(size))
    temporary.replace(path)
    return size


def _batch_size_path(
    root: Path,
    model: str,
    dataset: str,
    debug: bool,
) -> Path:
    """Returns the file with the shared batch size of a run."""
    return root / ("batch_sizes_debug" if debug else "batch_sizes") / f"{model}__{dataset}.txt"


def is_complete(
    root: Path,
    arm: str,
    model: str,
    debug: bool = False,
) -> bool:
    """
    Checks whether a model has nothing left to run in an arm.

    A run made at another batch size than the shared one must be repeated.

    Args:
        root: The root folder.
        arm: The environment name.
        model: The folder name of the model.
        debug: Whether it is a debug run.

    Returns:
        True if the model failed to load, or every run ended at the shared batch size.
    """
    path = get_record_path(root, arm, model, debug)
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if record["load"] is None:
        return False
    if not record["load"]["ok"]:
        return True
    return "check" in record and all(
        record["runs"].get(dataset, {}).get("batch_size") == get_batch_size(root, model, dataset, debug)
        for dataset, _ in get_runs(root, debug)
    )


def lock(
    path: Path,
) -> bool:
    """
    Takes a lock file, also from a process of this host that no longer runs.

    Args:
        path: The lock file.

    Returns:
        Whether the lock was taken.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        host, _, pid = path.read_text().partition(" ")
        if host == socket.gethostname() and pid and not Path(f"/proc/{pid}").exists():
            path.unlink(missing_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(descriptor, f"{socket.gethostname()} {os.getpid()}".encode())
    os.close(descriptor)
    return True


def get_free_gpu_gb(
    gpu: str,
) -> float:
    """
    Reads the free memory of a GPU.

    Args:
        gpu: The GPU index.

    Returns:
        The free memory in GB.
    """
    output = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(output) / 1024


def handle_drive(
    args: argparse.Namespace,
) -> None:
    """
    Runs every model in every arm, one process at a time.

    Args:
        args: The parsed arguments.
    """
    from tqdm import tqdm

    root = args.root
    arms = json.loads((root / "arms.json").read_text())
    models = json.loads((root / "models.json").read_text())
    # The arms of a model run one after the other, on the same GPU if there is one driver.
    jobs = [(model, arm) for model in args.models or models for arm in args.arms or arms]
    attempts = {job: 0 for job in jobs}
    logs = root / ("logs_debug" if args.debug else "logs")
    logs.mkdir(parents=True, exist_ok=True)

    with tqdm(total=len(jobs), desc=f"gpu {args.gpu or 'none'}", mininterval=5) as progress:
        while True:
            todo = [job for job in jobs if not is_complete(root, job[1], job[0], args.debug)]
            progress.n = len(jobs) - len(todo)
            progress.refresh()
            todo = [job for job in todo if attempts[job] < MAX_ATTEMPTS]
            if not todo:
                break
            started = False
            for model, arm in todo:
                needed = models[model]["gpu_gb"]
                if args.gpu and needed and get_free_gpu_gb(args.gpu) < needed:
                    continue
                path = root / "locks" / f"{'debug_' if args.debug else ''}{arm}__{model}"
                if is_complete(root, arm, model, args.debug) or not lock(path):
                    continue
                try:
                    attempts[model, arm] += 1
                    environment = {**arms[arm].get("env", {}), **models[model].get("env", {})}
                    _start_job(args, {**arms[arm], "env": environment}, arm, model,
                               logs / f"{arm}__{model}.log", bool(needed))
                finally:
                    path.unlink(missing_ok=True)
                started = True
                break
            if not started:
                time.sleep(WAIT_SECONDS)
    left = [f"{arm}/{model}" for model, arm in jobs if not is_complete(root, arm, model, args.debug)]
    print(f"@@@ DRIVER DONE. Not complete: {left or 'none'}", flush=True)


def _start_job(
    args: argparse.Namespace,
    arm_config: Dict[str, Any],
    arm: str,
    model: str,
    log_path: Path,
    use_gpu: bool,
) -> None:
    """Runs one model in one arm in its own process, and prints the end of its log."""
    environment = {
        **os.environ,
        **arm_config.get("env", {}),
        "PYTHONPATH": arm_config["repo"],
        "CUDA_VISIBLE_DEVICES": args.gpu if use_gpu else "",
        "PYTHONUNBUFFERED": "1",
    }
    command = [arm_config["python"], str(Path(__file__).resolve()), "one", "--root", str(args.root),
               "--arm", arm, "--model", model] + (["--debug"] if args.debug else [])
    started = time.time()
    with open(log_path, "a") as log:
        code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
    print(f"\n@@@ {arm} {model} exit={code} {time.time() - started:.0f}s", flush=True)
    for line in log_path.read_text(errors="replace").splitlines()[-40:]:
        if line.startswith("@@@"):
            print("   ", line, flush=True)


def handle_one(
    args: argparse.Namespace,
) -> None:
    """
    Measures one model in the current environment, and stores its record after every step.

    Args:
        args: The parsed arguments.
    """
    spec = json.loads((args.root / "models.json").read_text())[args.model]
    path = get_record_path(args.root, args.arm, args.model, args.debug)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(path.read_text()) if path.exists() else {"load": None, "runs": {}}
    record.update(arm=args.arm, model=args.model, spec=spec, versions=_get_versions(), host=socket.gethostname())

    def save() -> None:
        """Writes the record in one step, so that a reader never sees half of it."""
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=1))
        temporary.replace(path)

    model = _load(record, spec)
    save()
    if model is None:
        return
    _run_diagnostics(record, model, path)
    save()
    runs = get_runs(args.root, args.debug)
    for number, (dataset, task) in enumerate(runs, 1):
        while record["runs"].get(dataset, {}).get("batch_size") != get_batch_size(
            args.root, args.model, dataset, args.debug,
        ):
            size = get_batch_size(args.root, args.model, dataset, args.debug)
            result = run_safely(lambda: _run_dataset(args, model, dataset, task, size), task, size)
            if result["out_of_memory"] and lower_batch_size(args.root, args.model, dataset, size, args.debug):
                print(f"@@@ {dataset}: out of memory at batch size {size}", flush=True)
                continue
            record["runs"][dataset] = result
            save()
            print(f"@@@ [{number}/{len(runs)}] {args.arm} {args.model} {dataset} {result['seconds']}s "
                  f"batch={size} score={result['score']} {result['error'] or ''}", flush=True)
            if DEAD_GPU in (result["error"] or ""):
                # Every later call to the GPU fails in this process, whatever the dataset.
                for later, later_task in runs[number:]:
                    record["runs"][later] = {
                        **result,
                        "task": later_task,
                        "batch_size": get_batch_size(args.root, args.model, later, args.debug),
                        "error": f"not run, because {dataset} failed with: {result['error']}"[:2000],
                    }
                save()
                return


def run_safely(
    run_dataset: Callable[[], Dict[str, Any]],
    task: str,
    batch_size: int,
) -> Dict[str, Any]:
    """
    Turns any exception of a run into a failed run, so that it is not mistaken for a missing one.

    Args:
        run_dataset: Runs the dataset and returns its result.
        task: The task name.
        batch_size: The batch size.

    Returns:
        The result, or one with the error and no score.
    """
    try:
        return run_dataset()
    except Exception as error:
        traceback.print_exc()
        message = f"{type(error).__name__}: {error}"[:2000]
        return {
            "task": task, "score": None, "metrics": None, "data": None, "batch_size": batch_size, "seconds": None,
            "peak_gpu_gb": None, "error": message, "out_of_memory": _is_out_of_memory(message),
        }


def _get_versions() -> Dict[str, Optional[str]]:
    """Returns the versions of the packages that can change a score."""
    import importlib.metadata as metadata

    import torch

    names = ("transformers", "tokenizers", "huggingface-hub", "sentence-transformers", "peft", "torch",
             "numpy", "scikit-learn", "datasets", "safetensors", "regex")
    versions = {name: metadata.version(name) for name in names}
    versions["python"] = sys.version.split()[0]
    versions["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return versions


def _load(
    record: Dict[str, Any],
    spec: Dict[str, Any],
) -> Any:
    """Loads the model as ``steb`` does and records how. Returns None if that fails."""
    from steb.core import get_model

    started = time.time()
    try:
        model = get_model(spec["name"], **({"revision": spec["revision"]} if spec["revision"] else {}))
    except Exception as error:
        traceback.print_exc()
        # Not a property of the versions: leave the load open, so that it is tried again.
        record["load"] = None if is_temporary(error) else {"ok": False, "error": f"{type(error).__name__}: {error}"[:2000]}
        print(f"@@@ LOAD FAILED {type(error).__name__}: {str(error)[:300]}", flush=True)
        return None
    info = model.get_load_info()
    network = getattr(model, "model", None)
    record["load"] = {
        "ok": True,
        "seconds": round(time.time() - started, 1),
        "info": info,
        "attention": getattr(getattr(network, "config", None), "_attn_implementation", None),
    }
    if model.model_type != spec["loader"]:
        record["load"].update(ok=False, error=f"WrongLoader: {model.model_type} instead of {spec['loader']}")
        print(f"@@@ {record['load']['error']}", flush=True)
        return None
    print(f"@@@ LOADED {info}", flush=True)
    return model


def _run_diagnostics(
    record: Dict[str, Any],
    model: Any,
    path: Path,
) -> None:
    """Stores the checks of ``steb check``, and the token ids and embeddings of the sample texts."""
    import numpy as np

    from steb.cli.check import get_default_tolerance, run_checks

    try:
        results = run_checks(model, tolerance=get_default_tolerance(record["load"]["info"]))
        record["check"] = [vars(result) for result in results]
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is not None:
            record["token_ids"] = [tokenizer.encode(text) for text in SAMPLE_TEXTS]
        embeddings = np.asarray(model.embed_multiple([[text] for text in SAMPLE_TEXTS], 4), dtype=np.float64)
        np.save(path.with_suffix(".npy"), embeddings)
    except Exception as error:
        traceback.print_exc()
        record.setdefault("check", []).append(
            {"name": "diagnostics", "passed": False, "detail": f"{type(error).__name__}: {error}"[:1000]}
        )
    print("@@@ CHECK", {result["name"]: result["passed"] for result in record["check"]}, flush=True)


def _run_dataset(
    args: argparse.Namespace,
    model: Any,
    dataset: str,
    task: str,
    batch_size: int,
) -> Dict[str, Any]:
    """Runs one dataset at its board configuration and returns all its metrics."""
    import torch

    from report import SCORE_METRICS
    from steb.core import evaluate

    episode_size, n_episodes = _get_episode_config(dataset, task)
    output = args.root / ("results_debug" if args.debug else "results") / args.arm / f"batch_{batch_size}"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    outcome = evaluate(
        model,
        [dataset],
        task_name=task,
        episode_sizes=[episode_size],
        n_episodes_per_class=n_episodes,
        batch_size=batch_size,
        output_folder=str(output),
        force_rerun=True,
        progress_bar=True,
    )
    seconds = round(time.time() - started, 1)
    error = "; ".join(str(failure[-1]) for failure in outcome["failures"])[:2000] or None
    metrics, data = None, None
    if error is None:
        folder = output / dataset / os.path.basename(model.model_name_or_path) / f"{episode_size}_{n_episodes}" / task
        metrics = json.loads((folder / "metrics.json").read_text())
        data = json.loads((folder / "data.json").read_text())
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "task": task,
        "score": None if metrics is None else metrics.get(SCORE_METRICS[task]),
        "metrics": metrics,
        "data": data,
        "batch_size": batch_size,
        "seconds": seconds,
        "peak_gpu_gb": round(peak, 1),
        "error": error,
        "out_of_memory": error is not None and _is_out_of_memory(error),
    }


def _get_episode_config(
    dataset: str,
    task: str,
) -> Tuple[int, int]:
    """Returns the episode size and the episodes per class that the board uses."""
    from steb.presets import get_shared_task_config

    for item in get_shared_task_config()["config"]["tasks"]:
        if item["task"] == task and dataset in item["datasets"]:
            return item["episode_sizes"][0], item["n_episodes_per_class"]
    raise ValueError(f"The board does not score {dataset} on {task}.")


def is_temporary(
    error: Exception,
) -> bool:
    """
    Tells whether a model may load at another time, because the GPU was full or the Hub not reachable.

    Args:
        error: The error of the load.

    Returns:
        Whether to try again instead of storing that the model does not load.
    """
    message = str(error)
    return (
        isinstance(error, (ConnectionError, TimeoutError))
        # The HTTP clients of huggingface_hub have their own classes, and transformers wraps them.
        or type(error).__module__.split(".")[0] in ("httpx", "httpx2", "requests")
        or "couldn't connect to" in message
        or _is_out_of_memory(message)
    )


def _is_out_of_memory(
    error: str,
) -> bool:
    """Tells whether an error message is about GPU memory."""
    return "out of memory" in error.lower() or "OutOfMemory" in error


def parse_args(
    argv: Optional[List[str]] = None,
) -> argparse.Namespace:
    """
    Parses the command line.

    Args:
        argv: The arguments, by default those of the process.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    drive = commands.add_parser("drive", help="Run the models in every environment.")
    drive.add_argument("--gpu", default="", help="The GPU index. Leave out to run on the CPU.")
    drive.add_argument("--models", nargs="+", default=None, help="Folder names. All by default.")
    drive.add_argument("--arms", nargs="+", default=None, help="Environment names. All by default.")
    one = commands.add_parser("one", help="Run one model in the current environment.")
    one.add_argument("--arm", required=True)
    one.add_argument("--model", required=True)
    for command in (drive, one):
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--debug", action="store_true", help="Run two datasets, in separate folders.")
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    return args


if __name__ == "__main__":
    arguments = parse_args()
    (handle_drive if arguments.command == "drive" else handle_one)(arguments)
