"""
Checks that a built STEB package contains everything it needs at runtime.

The CI installs STEB in editable mode, which reads files from the clone and
therefore cannot notice files missing from the wheel.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("setuptools")

REPO_ROOT = Path(__file__).resolve().parent.parent


def _list_files(steb_dir: Path) -> set[str]:
    """
    Lists the files of a steb package directory, ignoring caches.

    Args:
        steb_dir: Path to a ``steb`` package directory.

    Returns:
        The set of file paths relative to ``steb_dir``.
    """
    return {
        str(path.relative_to(steb_dir))
        for path in steb_dir.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
    }


@pytest.fixture(scope="module")
def source_copy(tmp_path_factory) -> Path:
    """Copies the package sources, so that building leaves no files in the repo."""
    source = tmp_path_factory.mktemp("source")
    for name in ("setup.py", "requirements.txt", "MANIFEST.in"):
        shutil.copy(REPO_ROOT / name, source / name)
    shutil.copytree(REPO_ROOT / "steb", source / "steb")

    # Guards the scoring boards' file type independently of which boards exist.
    boards_dir = source / "steb" / "scoring" / "boards"
    boards_dir.mkdir(parents=True, exist_ok=True)
    (boards_dir / "packaging_test.yaml").write_text("boards: []\n")
    return source


def test_build_contains_every_package_file(source_copy, tmp_path):
    """Every file under steb/ (code, configs, resources, boards) is packaged."""
    subprocess.run(
        [sys.executable, "setup.py", "--quiet", "build_py", "--build-lib", str(tmp_path)],
        cwd=source_copy,
        check=True,
    )

    built = _list_files(tmp_path / "steb")
    assert _list_files(source_copy / "steb") - built == set()
    assert "cli/run.py" in built
    assert "scoring/boards/packaging_test.yaml" in built


def test_source_distribution_contains_requirements(source_copy, tmp_path):
    """setup.py reads requirements.txt, so building from an sdist needs it."""
    subprocess.run(
        [sys.executable, "setup.py", "--quiet", "sdist", "--formats=gztar", "--dist-dir", str(tmp_path)],
        cwd=source_copy,
        check=True,
    )

    archive = next(tmp_path.glob("*.tar.gz"))
    shutil.unpack_archive(archive, tmp_path / "unpacked")
    root = next((tmp_path / "unpacked").iterdir())
    assert (root / "requirements.txt").is_file()
    assert _list_files(source_copy / "steb") - _list_files(root / "steb") == set()
