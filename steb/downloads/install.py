"""
Installs the raw datasets of a version, as ``steb download`` does.

Each install runs in an empty work folder inside the output folder: its
sources are fetched, its recipe turns them into its targets, every target is
checked against its pinned tree hash, and only then are the targets moved
into place. A failed install leaves nothing behind, so running the command
again retries only what is missing. Targets that are already present are kept.
"""
import logging
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from tqdm import tqdm

from .manifest import Install, Manifest
from .recipes import run_recipe
from .sources import RETRY_DELAY, DownloadError, PermanentDownloadError, fetch_source
from .tree_hash import tree_sha256

logger = logging.getLogger("steb.download")

INSTALL_ATTEMPTS = 3
# Two small installs, one from a URL and one from GitHub, for --debug.
DEBUG_INSTALLS = ("twitter_aave_sae", "stel")


@dataclass
class DownloadReport:
    """
    What a download did.

    Attributes:
        installed: Targets that were downloaded.
        skipped: Targets that were already present.
        failed: Targets that could not be downloaded, with the reason.
    """

    installed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)


def download(
    manifest: Manifest,
    output_dir: Path,
    only: Optional[Sequence[str]] = None,
    extras: bool = False,
    debug: bool = False,
) -> DownloadReport:
    """
    Installs the selected installs of a manifest into the output folder.

    Args:
        manifest: The version's manifest.
        output_dir: The raw datasets folder.
        only: Install names or target paths to limit the download to.
        extras: Also install what no board scores.
        debug: Only install ``DEBUG_INSTALLS``.

    Returns:
        What was installed, skipped and failed.
    """
    installs = select_installs(manifest, only=only, extras=extras, debug=debug)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = DownloadReport()
    with tempfile.TemporaryDirectory(prefix=".download.", dir=output_dir) as work_root:
        for install in tqdm(installs, desc="Datasets", unit="dataset"):
            install_one(install, output_dir, Path(work_root), manifest.hosted_revision, report)
    return report


def select_installs(
    manifest: Manifest,
    only: Optional[Sequence[str]] = None,
    extras: bool = False,
    debug: bool = False,
) -> List[Install]:
    """
    Chooses which installs to run.

    Args:
        manifest: The version's manifest.
        only: Install names or target paths to limit the selection to.
        extras: Include what no board scores.
        debug: Only select ``DEBUG_INSTALLS``.

    Returns:
        The installs, in manifest order.

    Raises:
        ValueError: If a name in ``only`` matches no install.
    """
    if debug:
        only = list(DEBUG_INSTALLS)
    if only:
        wanted = set(only)
        selected = [install for install in manifest.installs if install.name in wanted or wanted & set(install.targets)]
        known = {install.name for install in selected} | {target for install in selected for target in install.targets}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"Unknown datasets: {', '.join(unknown)}. Install names are listed in {manifest.version}.yaml.")
        return selected
    return [install for install in manifest.installs if extras or not install.extra]


def install_one(
    install: Install,
    output_dir: Path,
    work_root: Path,
    hosted_revision: str,
    report: DownloadReport,
) -> None:
    """
    Runs one install, with retries, and records the outcome in the report.

    Args:
        install: The install.
        output_dir: The raw datasets folder.
        work_root: Folder for work folders, inside the output folder.
        hosted_revision: Commit of steb-data to read hosted files from.
        report: The report to add to.
    """
    wanted = [target for target in install.targets if not is_present(output_dir / target)]
    for target in install.targets:
        if target not in wanted:
            logger.info("Skipping %s (already exists)", target)
            report.skipped.append(target)
    if not wanted:
        return

    logger.info("Downloading %s (%s)", install.name, ", ".join(wanted))
    for attempt in range(1, INSTALL_ATTEMPTS + 1):
        work_dir = work_root / install.name
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir()
        try:
            prepare(install, work_dir, hosted_revision)
            check_targets(install, wanted, work_dir)
            move_into_place(wanted, work_dir, output_dir)
            report.installed += wanted
            return
        except PermanentDownloadError as error:
            logger.error("%s failed: %s", install.name, error)
            break
        except (DownloadError, OSError) as error:
            logger.error("Attempt %d/%d failed for %s: %s", attempt, INSTALL_ATTEMPTS, install.name, error)
            if attempt < INSTALL_ATTEMPTS:
                time.sleep(RETRY_DELAY)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    report.failed += wanted


def prepare(
    install: Install,
    work_dir: Path,
    hosted_revision: str,
) -> None:
    """
    Fetches an install's sources into its work folder and runs its recipe.

    Args:
        install: The install.
        work_dir: Its empty work folder.
        hosted_revision: Commit of steb-data to read hosted files from.

    Raises:
        DownloadError: If a source could not be fetched.
    """
    for source in install.sources:
        logger.debug("Fetching %s %s", source.kind, source.location)
        fetch_source(source, work_dir, hosted_revision)
    if install.recipe is not None:
        try:
            run_recipe(install.recipe, work_dir, install.recipe_args)
        except (KeyError, ValueError, FileNotFoundError) as error:
            # The sources are pinned, so a recipe that fails on them fails every time.
            raise PermanentDownloadError(f"recipe {install.recipe} failed: {error!r}") from error


def check_targets(
    install: Install,
    wanted: Sequence[str],
    work_dir: Path,
) -> None:
    """
    Checks that the install produced each wanted target with its pinned hash.

    Args:
        install: The install.
        wanted: Targets to check.
        work_dir: The install's work folder.

    Raises:
        PermanentDownloadError: If a target is missing or differs from the pinned data.
    """
    for target in wanted:
        path = work_dir / target
        if not is_present(path):
            raise PermanentDownloadError(f"the download did not produce {target}")
        expected = install.targets[target]
        if expected is None:
            continue
        actual = tree_sha256(path)
        logger.debug("%s: tree hash %s", target, actual)
        if actual != expected:
            raise PermanentDownloadError(
                f"{target} differs from the data of this version (tree hash {actual}, expected {expected}). "
                "Its source may have changed; please report it to the STEB maintainers."
            )


def move_into_place(
    wanted: Sequence[str],
    work_dir: Path,
    output_dir: Path,
) -> None:
    """
    Moves the targets from the work folder into the output folder.

    Args:
        wanted: Targets to move.
        work_dir: The install's work folder.
        output_dir: The raw datasets folder.
    """
    for target in wanted:
        destination = output_dir / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        # An empty folder left by an earlier failure would otherwise be in the way.
        if destination.is_dir() and not any(destination.iterdir()):
            destination.rmdir()
        elif destination.exists() and not is_present(destination):
            destination.unlink()
        (work_dir / target).rename(destination)


def verify(
    manifest: Manifest,
    output_dir: Path,
    only: Optional[Sequence[str]] = None,
    extras: bool = False,
) -> DownloadReport:
    """
    Checks installed targets against their pinned tree hashes, downloading nothing.

    Args:
        manifest: The version's manifest.
        output_dir: The raw datasets folder.
        only: Install names or target paths to limit the check to.
        extras: Also check what no board scores.

    Returns:
        A report: matching targets under ``installed``, missing ones under
        ``skipped``, and differing ones under ``failed``.
    """
    report = DownloadReport()
    installs = select_installs(manifest, only=only, extras=extras)
    targets = [(install, target) for install in installs for target in install.targets]
    for install, target in tqdm(targets, desc="Checking", unit="dataset"):
        path = output_dir / target
        if not is_present(path):
            logger.warning("Missing: %s", target)
            report.skipped.append(target)
            continue
        expected = install.targets[target]
        actual = tree_sha256(path)
        if expected is not None and actual != expected:
            logger.error("Differs: %s (tree hash %s, expected %s)", target, actual, expected)
            report.failed.append(target)
        else:
            logger.info("OK: %s", target)
            report.installed.append(target)
    return report


def is_present(
    path: Path,
) -> bool:
    """
    Tells whether a target is present: a non-empty file or folder.

    Args:
        path: The target's path.

    Returns:
        True if it is present.
    """
    if path.is_dir():
        return any(path.iterdir())
    return path.is_file() and path.stat().st_size > 0
