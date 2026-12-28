"""
Checks that a built STEB package contains everything it needs at runtime.

The CI installs STEB in editable mode, which reads files from the clone and
therefore cannot notice files missing from the wheel.
"""
import re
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
    for name in ("setup.py", "requirements.txt", "MANIFEST.in", "README.md"):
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


def test_requirements_are_accepted_by_pypi():
    """PyPI rejects packages whose requirements are given as a URL."""
    requirements = (REPO_ROOT / "requirements.txt").read_text().splitlines()
    assert [line for line in requirements if "://" in line.split("#")[0]] == []


def test_readme_links_are_absolute():
    """The README is also the PyPI page, where relative links are broken."""
    links = re.findall(r"\]\(([^)]+)\)", (REPO_ROOT / "README.md").read_text())
    assert [link for link in links if not link.startswith(("https://", "#"))] == []


def test_missing_spacy_pipeline_says_how_to_install_it(monkeypatch):
    """Without en_core_web_sm, the baselines that need it print the command that installs it."""
    from steb.models import spacy_pipeline

    def fail(name, disable):
        raise OSError("[E050] Can't find model")

    monkeypatch.setattr(spacy_pipeline.spacy, "load", fail)
    monkeypatch.setattr(spacy_pipeline.spacy.util, "is_package", lambda name: False)
    with pytest.raises(OSError, match="pip install https://.*en_core_web_sm-3.8.0"):
        spacy_pipeline.load_spacy_pipeline("en_core_web_sm", disable=["ner"])
