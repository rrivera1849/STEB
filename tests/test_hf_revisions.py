"""
Checks that every Hugging Face dataset a v1 board reads is loaded at the
revision pinned in steb/downloads/manifests/v1.yaml. No network is used:
``load_dataset`` is replaced by a fake that records its arguments.
"""
import importlib
import inspect
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Set

import pytest
import yaml

from steb import dataset_loader
from steb.dataset_loader import DatasetLoader
from steb.downloads import authbench
from steb.downloads.manifest import hf_revision, load_hf_revisions, pinned_hf_revision
from steb.loaders import blog, endive, mage, synthstel
from steb.steb_datasets.x_genre import loader as x_genre

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = REPO_ROOT / "steb" / "steb_datasets"
BOARDS_FILE = REPO_ROOT / "steb" / "scoring" / "boards" / "v1.yaml"
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")

# Hugging Face ids read by each custom loader module that calls load_dataset.
LOADER_HF_IDS: Dict[str, List[str]] = {
    "steb.loaders.blog": [blog.HF_PATH],
    "steb.loaders.mage": [mage.HF_PATH],
    "steb.loaders.synthstel": [synthstel.HF_PATH],
    "steb.loaders.endive": [f"{endive.HF_OWNER}/{task}" for task in endive.NLU_TASKS],
    "steb.steb_datasets.x_genre.loader": [x_genre.HF_PATH],
}


def board_configs() -> Dict[str, Dict[str, Any]]:
    """
    Reads the config.json of every dataset scored by a v1 board.

    Returns:
        Dataset name to its parsed config.
    """
    boards = yaml.safe_load(BOARDS_FILE.read_text())["boards"]
    names = {entry["dataset"] for board in boards for entry in board["entries"]}
    return {name: json.loads((DATASETS_DIR / name / "config.json").read_text()) for name in sorted(names)}


def board_hf_ids() -> Set[str]:
    """
    Collects the Hugging Face ids read by the v1 board datasets.

    Returns:
        The ids of huggingface-type configs, of the custom loaders that call
        ``load_dataset``, and AuthBench (read when it is downloaded).
    """
    ids = {authbench.HF_DATASET_PATH}
    for name, config in board_configs().items():
        if config["type"] == "huggingface":
            ids.add(config["loader_kwargs"]["path"])
            continue
        module = config.get("loader_module", f"steb.steb_datasets.{name}.loader")
        ids.update(LOADER_HF_IDS.get(module, []))
    return ids


class FakeLoadDataset:
    """Records the calls to ``load_dataset`` and returns a canned value."""

    def __init__(
        self,
        result: Any,
    ):
        """
        Args:
            result: What every call returns.
        """
        self.result = result
        self.calls: List[Dict[str, Any]] = []

    def __call__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """
        Records one call.

        Args:
            args: Positional arguments of the call.
            kwargs: Keyword arguments of the call.

        Returns:
            The canned result.
        """
        path = kwargs["path"] if "path" in kwargs else args[0]
        self.calls.append({"path": path, "args": args, "kwargs": kwargs})
        return self.result


def assert_pinned_calls(
    fake: FakeLoadDataset,
) -> None:
    """
    Checks that every recorded call passed the pinned revision of its id.

    Args:
        fake: The fake after the loader ran.
    """
    assert fake.calls
    for call in fake.calls:
        assert call["kwargs"].get("revision") == hf_revision(call["path"]), call


def test_every_board_hf_dataset_is_pinned_to_a_commit():
    """Each id a v1 board reads is pinned to a full commit SHA."""
    revisions = load_hf_revisions("v1")
    ids = board_hf_ids()
    assert len(ids) >= 20
    for dataset_id in sorted(ids):
        assert SHA_PATTERN.match(revisions.get(dataset_id) or ""), dataset_id


def test_every_board_loader_that_reads_hf_is_known():
    """A custom loader of a v1 board dataset that calls load_dataset must be listed above."""
    for name, config in board_configs().items():
        if config["type"] != "custom":
            continue
        module = config.get("loader_module", f"steb.steb_datasets.{name}.loader")
        source = inspect.getsource(importlib.import_module(module))
        if "load_dataset(" in source:
            assert module in LOADER_HF_IDS, f"{name} reads Hugging Face through {module}"


def test_unpinned_ids_have_no_revision():
    """Datasets that no board scores are not pinned, and hf_revision refuses them."""
    assert pinned_hf_revision("ag_news") is None
    with pytest.raises(KeyError):
        hf_revision("ag_news")


@pytest.mark.parametrize("name", ["ASSET", "sms_spam", "enron_spam"])
def test_dataset_loader_passes_the_pinned_revision(monkeypatch, name):
    """huggingface-type board configs load at the manifest's revision."""
    fake = FakeLoadDataset([])
    monkeypatch.setattr(dataset_loader, "load_dataset", fake)
    DatasetLoader(name)._load_source_and_handler()
    assert_pinned_calls(fake)


def test_dataset_loader_leaves_unpinned_configs_unpinned(monkeypatch):
    """A huggingface-type config that no board scores loads without a revision."""
    fake = FakeLoadDataset([])
    monkeypatch.setattr(dataset_loader, "load_dataset", fake)
    DatasetLoader("ag_news")._load_source_and_handler()
    assert len(fake.calls) == 1
    assert "revision" not in fake.calls[0]["kwargs"]


@pytest.mark.parametrize(
    "module, call, result",
    [
        (blog, lambda: blog.load_blog("blog/age"), []),
        (mage, lambda: mage.load_mage("MAGE/eli5"), []),
        (synthstel, lambda: synthstel.load_synthstel("synthstel/feature"), []),
        (x_genre, lambda: x_genre.load_x_genre_dataset("x_genre"), {"train": []}),
        (endive, lambda: endive.load_endive("endive"), [{"Original": "a", "Dialect (Original)": "b"}]),
    ],
)
def test_loaders_pass_the_pinned_revision(monkeypatch, module, call, result):
    """Custom loaders that read Hugging Face load at the manifest's revision."""
    fake = FakeLoadDataset(result)
    monkeypatch.setattr(module, "load_dataset", fake)
    call()
    assert_pinned_calls(fake)


def test_endive_reads_every_nlu_task(monkeypatch):
    """EnDive reads each NLU task's repository, each at its own revision."""
    fake = FakeLoadDataset([{"Original": "a", "Dialect (Original)": "b"}])
    monkeypatch.setattr(endive, "load_dataset", fake)
    endive.load_endive("endive")
    assert {call["path"] for call in fake.calls} == set(LOADER_HF_IDS["steb.loaders.endive"])


def test_authbench_download_passes_the_pinned_revision(monkeypatch):
    """The AuthBench download reads its three configs at the pinned revision."""
    import datasets

    fake = FakeLoadDataset([])
    monkeypatch.setattr(datasets, "load_dataset", fake)
    authbench.fetch_authbench_test_split(logging.getLogger("test"))
    assert len(fake.calls) == 3
    assert_pinned_calls(fake)
