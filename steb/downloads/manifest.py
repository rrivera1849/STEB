"""
Reads the download manifest of a benchmark version.

A manifest (``steb/downloads/manifests/<version>.yaml``) has:

- ``hosted_revision``: the commit of ``steb-benchmark/steb-data`` that hosted
  files are read from.
- ``huggingface``: Hugging Face dataset ids mapped to the revision (commit
  SHA) that ``datasets.load_dataset`` must read, see ``hf_revision``.
- ``installs``: what ``steb download`` installs. Each install has a ``name``,
  its ``targets`` (paths under the raw datasets folder, each mapped to the
  ``tree_sha256`` of the installed data), its ``sources`` (fetched into an
  empty work folder first), an optional ``recipe`` with ``recipe_args`` that
  turns the sources into the targets.
- ``extras``: installs that no board scores, in the same format. Their pins
  are optional, and they are only installed when asked for.

A source is one of:

- ``url`` with ``file`` (name to save it as) and ``sha256``, and optionally
  ``insecure: true`` for a server whose TLS certificate does not verify
  (the checksum still protects the content).
- ``github`` (owner/repo) with ``commit``, ``folder`` to check it out into,
  and optionally ``path`` to check out only that path (plus top-level files).
- ``hosted`` (path in steb-data) with ``sha256``, saved under that path.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ..versions import CURRENT_VERSION, get_data_version

MANIFESTS_DIR = Path(__file__).resolve().parent / "manifests"
HOSTED_REPO_ID = "steb-benchmark/steb-data"
SOURCE_KINDS = ("url", "github", "hosted")


@dataclass(frozen=True)
class Source:
    """
    One thing to fetch for an install.

    Attributes:
        kind: "url", "github" or "hosted".
        location: The URL, the owner/repo, or the path in steb-data.
        sha256: Expected SHA-256 of the fetched file (url and hosted).
        commit: Commit to check out (github).
        file: Name to save a url source as, relative to the work folder.
        folder: Folder to check a github source out into.
        path: Only check out this path of a github source.
        insecure: Do not verify the TLS certificate of a url source.
    """

    kind: str
    location: str
    sha256: Optional[str] = None
    commit: Optional[str] = None
    file: Optional[str] = None
    folder: Optional[str] = None
    path: Optional[str] = None
    insecure: bool = False


@dataclass(frozen=True)
class Install:
    """
    One install: sources fetched together, then turned into targets.

    Attributes:
        name: Short name, used by ``steb download --only``.
        targets: Target paths under the raw datasets folder, mapped to their
            expected ``tree_sha256`` (None when not pinned).
        sources: What to fetch into the work folder.
        recipe: Name of the function in ``steb.downloads.recipes`` that turns
            the sources into the targets, or None if they already are.
        recipe_args: Keyword arguments for the recipe.
        extra: True for an install that no board scores.
    """

    name: str
    targets: Dict[str, Optional[str]]
    sources: List[Source]
    recipe: Optional[str] = None
    recipe_args: Dict[str, Any] = field(default_factory=dict)
    extra: bool = False


@dataclass(frozen=True)
class Manifest:
    """
    The download manifest of one version.

    Attributes:
        version: The version, e.g. "v1".
        hosted_revision: Commit of steb-data that hosted files are read from.
        huggingface: Hugging Face dataset id to revision.
        installs: Installs that the boards score, then the extras.
    """

    version: str
    hosted_revision: str
    huggingface: Dict[str, str]
    installs: List[Install]


def load_manifest(
    version: str = CURRENT_VERSION,
) -> Manifest:
    """
    Loads and checks the manifest of a version.

    Args:
        version: The version, e.g. "v1.1". Versions that score the same data
            share one manifest.

    Returns:
        The manifest.

    Raises:
        ValueError: If the version has no manifest, or the manifest is malformed.
    """
    path = _get_manifest_path(version)
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in MANIFESTS_DIR.glob("*.yaml")))
        raise ValueError(f"No download manifest for version {version!r}. Known versions: {known}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    return parse_manifest(raw)


def parse_manifest(
    raw: Dict[str, Any],
) -> Manifest:
    """
    Builds a manifest from its parsed YAML, checking it on the way.

    Installs that a board scores must pin everything: a tree hash per target,
    a checksum per url and hosted source, and a commit per github source.

    Args:
        raw: The parsed YAML.

    Returns:
        The manifest.

    Raises:
        ValueError: If the manifest is malformed or a scored install is not pinned.
    """
    installs = [parse_install(entry, extra=False) for entry in raw.get("installs") or []]
    installs += [parse_install(entry, extra=True) for entry in raw.get("extras") or []]
    names = [install.name for install in installs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Install names used more than once: {', '.join(duplicates)}")
    return Manifest(
        version=raw["version"],
        hosted_revision=raw["hosted_revision"],
        huggingface=dict(raw.get("huggingface") or {}),
        installs=installs,
    )


def parse_install(
    entry: Dict[str, Any],
    extra: bool,
) -> Install:
    """
    Builds one install from its YAML entry.

    Args:
        entry: The YAML entry.
        extra: Whether it is listed under ``extras``.

    Returns:
        The install.

    Raises:
        ValueError: If the entry is malformed, or not pinned and not an extra.
    """
    name = entry["name"]
    sources = [parse_source(source, name) for source in entry.get("sources") or []]
    targets = dict(entry["targets"])
    if not extra:
        missing = [target for target, digest in targets.items() if not digest]
        missing += [source.location for source in sources if not is_pinned(source)]
        if missing:
            raise ValueError(f"Install {name!r} is scored but not pinned: {', '.join(missing)}")
    return Install(
        name=name,
        targets=targets,
        sources=sources,
        recipe=entry.get("recipe"),
        recipe_args=dict(entry.get("recipe_args") or {}),
        extra=extra,
    )


def parse_source(
    entry: Dict[str, Any],
    install_name: str,
) -> Source:
    """
    Builds one source from its YAML entry.

    Args:
        entry: The YAML entry, with exactly one of the keys of ``SOURCE_KINDS``.
        install_name: Name of the install, for error messages.

    Returns:
        The source.

    Raises:
        ValueError: If the entry does not have exactly one kind.
    """
    kinds = [kind for kind in SOURCE_KINDS if kind in entry]
    if len(kinds) != 1:
        raise ValueError(f"A source of {install_name!r} needs exactly one of {SOURCE_KINDS}: {entry}")
    kind = kinds[0]
    return Source(
        kind=kind,
        location=entry[kind],
        sha256=entry.get("sha256"),
        commit=entry.get("commit"),
        file=entry.get("file"),
        folder=entry.get("folder"),
        path=entry.get("path"),
        insecure=bool(entry.get("insecure", False)),
    )


def is_pinned(
    source: Source,
) -> bool:
    """
    Tells whether a source names exactly what to fetch.

    Args:
        source: The source.

    Returns:
        True if a github source has a commit, or another source a checksum.
    """
    if source.kind == "github":
        return bool(source.commit)
    return bool(source.sha256)


def hf_revision(
    dataset_id: str,
    version: str = CURRENT_VERSION,
) -> str:
    """
    Returns the pinned revision of a Hugging Face dataset.

    Loaders pass it to ``datasets.load_dataset(..., revision=...)`` so that a
    version always reads the same data, whatever the dataset's owner pushes later.

    Args:
        dataset_id: The Hugging Face dataset id, e.g. "yaful/MAGE".
        version: The benchmark version.

    Returns:
        The commit SHA to load.

    Raises:
        KeyError: If the manifest does not pin the dataset.
    """
    revision = pinned_hf_revision(dataset_id, version)
    if not revision:
        raise KeyError(
            f"The {version} download manifest does not pin the Hugging Face dataset {dataset_id!r}. "
            f"Add it under 'huggingface' in {_get_manifest_path(version)}."
        )
    return revision


def pinned_hf_revision(
    dataset_id: str,
    version: str = CURRENT_VERSION,
) -> Optional[str]:
    """
    Returns the pinned revision of a Hugging Face dataset, or None if unpinned.

    For datasets that no board scores, which may load the latest revision.

    Args:
        dataset_id: The Hugging Face dataset id, e.g. "ag_news".
        version: The benchmark version.

    Returns:
        The commit SHA to load, or None if the manifest does not pin the dataset.
    """
    return load_hf_revisions(version).get(dataset_id) or None


@lru_cache(maxsize=None)
def load_hf_revisions(
    version: str = CURRENT_VERSION,
) -> Dict[str, Optional[str]]:
    """
    Reads only the ``huggingface`` section of a version's manifest.

    Loading data at run time does not need the install pins, so this skips
    the checks of ``load_manifest``.

    Args:
        version: The benchmark version.

    Returns:
        Hugging Face dataset id to revision (None when not pinned).

    Raises:
        ValueError: If the version has no manifest.
    """
    path = _get_manifest_path(version)
    if not path.exists():
        raise ValueError(f"No download manifest for version {version!r}.")
    with open(path) as f:
        raw = yaml.safe_load(f)
    return dict(raw.get("huggingface") or {})


def _get_manifest_path(
    version: str,
) -> Path:
    """
    Returns the path of the manifest with the data pins of a version.

    Args:
        version: The benchmark version.

    Returns:
        The path. The file may not exist.
    """
    return MANIFESTS_DIR / f"{get_data_version(version)}.yaml"
