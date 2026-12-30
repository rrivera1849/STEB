"""Tests of ``steb download`` (steb/downloads). They use local files and no network."""
import gzip
import hashlib
import json
import random
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import pytest
import requests

from steb.cli import download as download_cli
from steb.downloads import install as install_module
from steb.downloads import recipes, sources
from steb.downloads.install import DownloadReport, download, install_one, select_installs, verify
from steb.downloads.manifest import Install, Manifest, Source, load_manifest, parse_manifest
from steb.downloads.sources import DownloadError, PermanentDownloadError
from steb.downloads.tree_hash import tree_sha256

HELLO_SHA256 = hashlib.sha256(b"hello").hexdigest()
REVISION = "4b30021211ed2de2707d8df3df9ead9ab556e623"


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch):
    """Retries happen at once in tests."""
    monkeypatch.setattr(sources, "RETRY_DELAY", 0)
    monkeypatch.setattr(install_module, "RETRY_DELAY", 0)


#### Tree hash


def test_tree_hash_ignores_creation_order_and_timestamps(tmp_path):
    for folder, order in (("a", ["x/1", "y", "x/2"]), ("b", ["y", "x/2", "x/1"])):
        for name in order:
            (tmp_path / folder / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / folder / name).write_text(name)
    (tmp_path / "b" / "empty").mkdir()
    assert tree_sha256(tmp_path / "a") == tree_sha256(tmp_path / "b")


def test_tree_hash_changes_with_content_and_paths(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f").write_text("hello")
    original = tree_sha256(tmp_path / "a")
    (tmp_path / "a" / "f").write_text("hellO")
    assert tree_sha256(tmp_path / "a") != original
    (tmp_path / "a" / "f").write_text("hello")
    (tmp_path / "a" / "f").rename(tmp_path / "a" / "g")
    assert tree_sha256(tmp_path / "a") != original


def test_tree_hash_ignores_ds_store_files(tmp_path):
    (tmp_path / "a" / "sub").mkdir(parents=True)
    (tmp_path / "a" / "sub" / "f").write_text("hello")
    original = tree_sha256(tmp_path / "a")
    (tmp_path / "a" / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
    (tmp_path / "a" / "sub" / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
    assert tree_sha256(tmp_path / "a") == original
    (tmp_path / "a" / "sub" / ".hidden").write_text("x")
    assert tree_sha256(tmp_path / "a") != original


def test_tree_hash_of_a_file_is_that_of_a_folder_holding_it(tmp_path):
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "data.jsonl").write_text("{}")
    (tmp_path / "data.jsonl").write_text("{}")
    expected = hashlib.sha256(f"data.jsonl\0{hashlib.sha256(b'{}').hexdigest()}\n".encode()).hexdigest()
    assert tree_sha256(tmp_path / "data.jsonl") == tree_sha256(tmp_path / "folder") == expected


#### Manifest


def manifest_dict(
    installs: List[Dict],
    extras: Optional[List[Dict]] = None,
) -> Dict:
    """
    Builds a raw manifest around installs.

    Args:
        installs: The raw installs.
        extras: The raw extras.

    Returns:
        The raw manifest.
    """
    return {"version": "test", "hosted_revision": REVISION, "installs": installs, "extras": extras or []}


def test_scored_install_must_be_pinned():
    unpinned_source = {"name": "a", "targets": {"a": "0" * 64}, "sources": [{"github": "o/r", "folder": "a"}]}
    with pytest.raises(ValueError, match="not pinned: o/r"):
        parse_manifest(manifest_dict([unpinned_source]))
    unpinned_target = {"name": "a", "targets": {"a": None}, "sources": []}
    with pytest.raises(ValueError, match="not pinned: a"):
        parse_manifest(manifest_dict([unpinned_target]))
    manifest = parse_manifest(manifest_dict([], extras=[unpinned_source, dict(unpinned_target, name="b")]))
    assert [install.extra for install in manifest.installs] == [True, True]


def test_source_needs_exactly_one_kind():
    entry = {"name": "a", "targets": {"a": None}, "sources": [{"url": "u", "github": "o/r"}]}
    with pytest.raises(ValueError, match="exactly one"):
        parse_manifest(manifest_dict([], extras=[entry]))


def test_unknown_version_names_the_known_ones():
    with pytest.raises(ValueError, match="Known versions: .*v1"):
        load_manifest("v0")


def test_v1_manifest_pins_everything_and_names_known_recipes():
    manifest = load_manifest("v1")
    scored = [install for install in manifest.installs if not install.extra]
    assert len(scored) > 40
    for install in manifest.installs:
        assert install.recipe is None or install.recipe in recipes.RECIPES, install.name
    for install in scored:
        for source in install.sources:
            if source.kind == "github":
                assert len(source.commit) == 40, install.name
            else:
                assert len(source.sha256) == 64, install.name
            assert "COMMIT" not in source.location, install.name
        assert all(len(digest) == 64 for digest in install.targets.values()), install.name


def test_v1_manifest_covers_every_raw_data_folder_of_the_board():
    """Every v1 board dataset that reads raw_datasets reads it from a target of the manifest."""
    from steb.scoring.board import get_board_path, load_boards

    root = Path(__file__).resolve().parent.parent / "steb" / "steb_datasets"
    targets = [target for install in load_manifest("v1").installs for target in install.targets]
    loaders_reading_huggingface = {"steb.loaders.blog", "steb.loaders.mage", "steb.loaders.synthstel", "steb.loaders.endive"}
    datasets = {entry.dataset for board in load_boards(get_board_path("v1")).values() for entry in board.entries}
    uncovered = []
    for dataset in sorted(datasets):
        config = json.loads((root / dataset / "config.json").read_text())
        if config["type"] != "custom" or config.get("loader_module") in loaders_reading_huggingface or dataset == "x_genre":
            continue
        data_dir = config["data_dir"].rstrip("/")
        if not any(data_dir == target or data_dir.startswith(target + "/") for target in targets):
            uncovered.append(f"{dataset}: {data_dir}")
    assert uncovered == []


#### URL sources


class FakeResponse:
    """A streamed response of requests.get, which may break off after some bytes."""

    def __init__(
        self,
        status_code: int,
        body: bytes,
        break_after: Optional[int] = None,
    ) -> None:
        """
        Args:
            status_code: The HTTP status.
            body: The bytes sent.
            break_after: Raise a dropped connection after this many bytes.
        """
        self.status_code = status_code
        self.body = body
        self.break_after = break_after
        self.headers = {"Content-Length": str(len(body))}

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args) -> None:
        return None

    def raise_for_status(self) -> None:
        """Raises HTTPError for an error status."""
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error")

    def iter_content(
        self,
        chunk_size: int,
    ) -> Iterator[bytes]:
        """Yields the body, or part of it and then a dropped connection."""
        if self.break_after is None:
            yield self.body
            return
        yield self.body[: self.break_after]
        raise requests.exceptions.ChunkedEncodingError("connection reset")


def test_interrupted_transfer_is_resumed(tmp_path, monkeypatch):
    body = b"hello"
    calls = []

    def fake_get(url, headers, **kwargs):
        calls.append(headers.get("Range"))
        if "Range" not in headers:
            return FakeResponse(200, body, break_after=2)
        start = int(headers["Range"][len("bytes="):-1])
        return FakeResponse(206, body[start:])

    monkeypatch.setattr(sources.requests, "get", fake_get)
    sources.fetch_url("https://example.org/f", tmp_path / "sub" / "f", HELLO_SHA256)
    assert (tmp_path / "sub" / "f").read_bytes() == body
    assert calls == [None, "bytes=2-"]


def test_http_error_is_not_resumed(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, headers, **kwargs):
        calls.append(url)
        return FakeResponse(404, b"")

    monkeypatch.setattr(sources.requests, "get", fake_get)
    with pytest.raises(PermanentDownloadError, match="404"):
        sources.fetch_url("https://example.org/f", tmp_path / "f", HELLO_SHA256)
    assert len(calls) == 1


def test_changed_file_is_rejected_and_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(sources.requests, "get", lambda url, headers, **kwargs: FakeResponse(200, b"hellO"))
    with pytest.raises(PermanentDownloadError, match="has changed since this version was frozen"):
        sources.fetch_url("https://example.org/f", tmp_path / "f", HELLO_SHA256)
    assert not (tmp_path / "f").exists()


def test_server_that_ignores_the_range_restarts_the_file(tmp_path, monkeypatch):
    attempts = iter([FakeResponse(200, b"hello", break_after=3), FakeResponse(200, b"hello")])
    monkeypatch.setattr(sources.requests, "get", lambda url, headers, **kwargs: next(attempts))
    sources.fetch_url("https://example.org/f", tmp_path / "f", HELLO_SHA256)
    assert (tmp_path / "f").read_bytes() == b"hello"


#### GitHub sources


def git(
    folder: Path,
    *args: str,
) -> str:
    """
    Runs git in a folder, as a test user.

    Args:
        folder: The folder.
        args: Arguments for git.

    Returns:
        Its standard output, stripped.
    """
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(command, cwd=folder, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def github(tmp_path, monkeypatch) -> Dict[str, str]:
    """
    A local repository standing in for github.com/owner/repo, with two commits.

    Returns:
        The commits, under "old" and "new".
    """
    repo = tmp_path / "github" / "owner" / "repo.git"
    (repo / "data" / "keep").mkdir(parents=True)
    (repo / "other").mkdir()
    git(repo, "init", "--quiet")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    (repo / "README").write_text("top")
    (repo / "data" / "keep" / "f").write_text("old")
    (repo / "other" / "g").write_text("other")
    git(repo, "add", ".")
    git(repo, "commit", "--quiet", "-m", "old")
    old = git(repo, "rev-parse", "HEAD")
    (repo / "data" / "keep" / "f").write_text("new")
    git(repo, "commit", "--quiet", "-am", "new")
    monkeypatch.setattr(sources, "GITHUB_URL", f"file://{tmp_path / 'github'}")
    return {"old": old, "new": git(repo, "rev-parse", "HEAD")}


def test_github_source_is_checked_out_at_its_commit(tmp_path, github):
    sources.fetch_github("owner/repo", github["old"], tmp_path / "out")
    assert (tmp_path / "out" / "data" / "keep" / "f").read_text() == "old"
    assert (tmp_path / "out" / "other" / "g").exists()
    assert not (tmp_path / "out" / ".git").exists()


def test_github_source_with_a_path_checks_out_only_that_path_and_top_level_files(tmp_path, github):
    sources.fetch_github("owner/repo", github["new"], tmp_path / "out", path="data/keep")
    assert (tmp_path / "out" / "data" / "keep" / "f").read_text() == "new"
    assert (tmp_path / "out" / "README").exists()
    assert not (tmp_path / "out" / "other").exists()


def test_unknown_commit_is_a_permanent_failure(tmp_path, github):
    with pytest.raises(PermanentDownloadError):
        sources.fetch_github("owner/repo", "0" * 40, tmp_path / "out")


def test_missing_git_is_a_permanent_failure_that_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(PermanentDownloadError, match="git is not installed"):
        sources.fetch_github("owner/repo", "0" * 40, tmp_path / "out")


#### Hosted sources


def fake_hf_hub_download(
    content: str,
):
    """
    Builds a replacement for hf_hub_download that writes fixed content.

    Args:
        content: What to write to the file.

    Returns:
        A function with the call signature fetch_hosted uses.
    """
    def fake(repo_id: str, path: str, repo_type: str, revision: str, local_dir: Path) -> str:
        assert repo_type == "dataset" and revision == REVISION
        local_path = Path(local_dir) / path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(content)
        (Path(local_dir) / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
        return str(local_path)
    return fake


def test_hosted_file_is_checked_and_leaves_no_metadata(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download("hello"))
    sources.fetch_hosted("data/file.txt", HELLO_SHA256, tmp_path, REVISION)
    assert (tmp_path / "data" / "file.txt").read_text() == "hello"
    assert not (tmp_path / ".cache").exists()

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download("hellO"))
    with pytest.raises(PermanentDownloadError, match="has changed"):
        sources.fetch_hosted("data/file.txt", HELLO_SHA256, tmp_path, REVISION)


@pytest.mark.parametrize(
    "error_name, status_code, permanent",
    [("RepositoryNotFoundError", 401, True), ("RepositoryNotFoundError", 404, True), ("EntryNotFoundError", 404, False)],
)
def test_only_missing_access_is_permanent_and_explains_the_login(tmp_path, monkeypatch, error_name, status_code, permanent):
    import huggingface_hub
    from huggingface_hub import errors

    response = requests.Response()
    response.status_code = status_code

    # huggingface_hub 1.x raises a subclass for files that the Hub reports as missing.
    error_class = getattr(errors, error_name.replace("Entry", "RemoteEntry"), getattr(errors, error_name))

    def fail(*args, **kwargs):
        raise error_class(f"{status_code} Client Error", response=response)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail)
    with pytest.raises(DownloadError) as raised:
        sources.fetch_hosted("data/file.txt", HELLO_SHA256, tmp_path, REVISION)
    assert isinstance(raised.value, PermanentDownloadError) == permanent
    assert ("hf auth login" in str(raised.value)) == permanent


@pytest.mark.parametrize("error_name", ["CLIENT_ERROR", "LocalEntryNotFoundError"])
def test_unreachable_hub_is_a_download_error(tmp_path, monkeypatch, error_name):
    """So that the install is tried again, and the others continue."""
    import huggingface_hub

    from steb import hub_errors

    def fail(*args, **kwargs):
        raise getattr(hub_errors, error_name)("Connection refused")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail)
    with pytest.raises(DownloadError, match="Connection refused") as raised:
        sources.fetch_hosted("data/file.txt", HELLO_SHA256, tmp_path, REVISION)
    assert not isinstance(raised.value, PermanentDownloadError)


#### Installs


def make_install(
    targets: Dict[str, Optional[str]],
    name: str = "data",
) -> Install:
    """
    Builds an install whose single fake source is handled by ``fake_fetch``.

    Args:
        targets: Targets and their tree hashes.
        name: The install name.

    Returns:
        The install.
    """
    return Install(name=name, targets=targets, sources=[Source(kind="url", location="fake", file="x", sha256="0" * 64)])


def fake_fetch(
    files: Dict[str, str],
    failures: Optional[List[Exception]] = None,
):
    """
    Builds a replacement for fetch_source that writes files, after failing a few times.

    Args:
        files: Files to write, relative to the work folder, and their content.
        failures: Errors to raise on the first calls.

    Returns:
        The replacement, with a ``calls`` counter.
    """
    pending = list(failures or [])

    def fake(source: Source, work_dir: Path, hosted_revision: str) -> None:
        fake.calls += 1
        if pending:
            raise pending.pop(0)
        for name, content in files.items():
            (work_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (work_dir / name).write_text(content)

    fake.calls = 0
    return fake


def hash_of(
    tmp_path: Path,
    files: Dict[str, str],
) -> str:
    """
    Computes the tree hash of a folder with the given files.

    Args:
        tmp_path: A scratch folder.
        files: Files and their content.

    Returns:
        The tree hash.
    """
    folder = tmp_path / "expected"
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(content)
    return tree_sha256(folder)


def run_install(
    install: Install,
    out: Path,
) -> DownloadReport:
    """
    Runs one install into a folder.

    Args:
        install: The install.
        out: The output folder.

    Returns:
        The report.
    """
    out.mkdir(parents=True, exist_ok=True)
    report = DownloadReport()
    (out / ".work").mkdir(exist_ok=True)
    install_one(install, out, out / ".work", REVISION, report)
    return report


def test_install_moves_checked_targets_into_place(tmp_path, monkeypatch):
    monkeypatch.setattr(install_module, "fetch_source", fake_fetch({"data/f": "hi"}))
    report = run_install(make_install({"data": hash_of(tmp_path, {"f": "hi"})}), tmp_path / "out")
    assert report.installed == ["data"] and report.failed == []
    assert (tmp_path / "out" / "data" / "f").read_text() == "hi"
    assert list((tmp_path / "out" / ".work").iterdir()) == []


def test_target_that_differs_is_not_installed_and_not_retried(tmp_path, monkeypatch, caplog):
    fetch = fake_fetch({"data/f": "changed"})
    monkeypatch.setattr(install_module, "fetch_source", fetch)
    report = run_install(make_install({"data": hash_of(tmp_path, {"f": "hi"})}), tmp_path / "out")
    assert report.failed == ["data"]
    assert not (tmp_path / "out" / "data").exists()
    assert fetch.calls == 1
    assert "differs from the data of this version" in caplog.text


def test_transient_failure_is_retried(tmp_path, monkeypatch):
    fetch = fake_fetch({"data/f": "hi"}, failures=[DownloadError("reset"), DownloadError("reset")])
    monkeypatch.setattr(install_module, "fetch_source", fetch)
    report = run_install(make_install({"data": None}), tmp_path / "out")
    assert report.installed == ["data"] and fetch.calls == 3


def test_failure_after_every_attempt_is_reported(tmp_path, monkeypatch):
    fetch = fake_fetch({}, failures=[DownloadError("reset")] * 3)
    monkeypatch.setattr(install_module, "fetch_source", fetch)
    report = run_install(make_install({"data": None}), tmp_path / "out")
    assert report.failed == ["data"] and fetch.calls == 3


def test_missing_target_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(install_module, "fetch_source", fake_fetch({"other/f": "hi"}))
    report = run_install(make_install({"data": None}), tmp_path / "out")
    assert report.failed == ["data"]


def test_only_missing_targets_of_an_install_are_installed(tmp_path, monkeypatch):
    out = tmp_path / "out"
    (out / "a").mkdir(parents=True)
    (out / "a" / "f").write_text("existing")
    (out / "b").mkdir()  # an empty folder left by an earlier failure
    monkeypatch.setattr(install_module, "fetch_source", fake_fetch({"a/f": "new", "b/f": "new"}))
    report = run_install(make_install({"a": None, "b": None}), out)
    assert report.skipped == ["a"] and report.installed == ["b"]
    assert (out / "a" / "f").read_text() == "existing"
    assert (out / "b" / "f").read_text() == "new"


def test_select_installs(tmp_path):
    manifest = Manifest(
        version="test",
        hosted_revision=REVISION,
        huggingface={},
        installs=[make_install({"a": None}, "one"), make_install({"b": None, "c": None}, "two"), Install("three", {"d": None}, [], extra=True)],
    )
    assert [install.name for install in select_installs(manifest)] == ["one", "two"]
    assert [install.name for install in select_installs(manifest, extras=True)] == ["one", "two", "three"]
    assert [install.name for install in select_installs(manifest, only=["c", "one"])] == ["one", "two"]
    with pytest.raises(ValueError, match="Unknown datasets: nope"):
        select_installs(manifest, only=["nope"])


def test_debug_installs_exist_in_v1():
    assert {install.name for install in select_installs(load_manifest("v1"), debug=True)} == set(install_module.DEBUG_INSTALLS)


def test_verify_reports_matching_missing_and_differing_targets(tmp_path):
    out = tmp_path / "out"
    for name, content in (("a", "hi"), ("b", "changed")):
        (out / name).mkdir(parents=True)
        (out / name / "f").write_text(content)
    good = hash_of(tmp_path, {"f": "hi"})
    manifest = Manifest("test", REVISION, {}, [make_install({"a": good, "b": good, "c": good})])
    report = verify(manifest, out)
    assert (report.installed, report.skipped, report.failed) == (["a"], ["c"], ["b"])


def test_download_command_reports_failures_and_writes_a_log(tmp_path, monkeypatch, capsys):
    manifest = Manifest("test", REVISION, {}, [make_install({"a": None})])
    monkeypatch.setattr(download_cli, "load_manifest", lambda version: manifest)
    monkeypatch.setattr(install_module, "fetch_source", fake_fetch({}, failures=[PermanentDownloadError("gone")]))
    out = tmp_path / "out"
    assert download_cli.main(["download", "--output-dir", str(out)]) == 1
    assert "  - a" in capsys.readouterr().out
    assert "gone" in (out / download_cli.LOG_FILE_NAME).read_text()

    monkeypatch.setattr(install_module, "fetch_source", fake_fetch({"a/f": "hi"}))
    assert download_cli.main(["download", "--output-dir", str(out)]) == 0
    assert download_cli.main(["download", "--output-dir", str(out), "--verify"]) == 0
    assert [p.name for p in out.iterdir() if p.name.startswith(".download")] == []


#### Recipes


def write_zip(
    path: Path,
    files: Dict[str, str],
) -> None:
    """
    Writes a zip archive.

    Args:
        path: The archive.
        files: Member names and their content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zip_file:
        for name, content in files.items():
            zip_file.writestr(name, content)


def test_extract_zip_with_patterns_and_junked_paths(tmp_path):
    write_zip(tmp_path / "a.zip", {"top/keep/x": "1", "top/keep/sub/y": "2", "top/skip/z": "3"})
    recipes.extract_zip(tmp_path / "a.zip", tmp_path / "out", members=["top/keep/*"])
    assert sorted(p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*") if p.is_file()) == [
        "top/keep/sub/y", "top/keep/x",
    ]
    recipes.extract_zip(tmp_path / "a.zip", tmp_path / "flat", members=["top/skip/z"], junk_paths=True)
    assert [p.name for p in (tmp_path / "flat").iterdir()] == ["z"]
    with pytest.raises(FileNotFoundError):
        recipes.extract_zip(tmp_path / "a.zip", tmp_path / "none", members=["missing"])


def test_hosted_tar_and_gunzip_all(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "f").write_text("hi")
    (tmp_path / "data").mkdir()
    with tarfile.open(tmp_path / "data" / "a.tar.gz", "w:gz") as tar:
        tar.add(tmp_path / "src" / "f", arcname="f")
    recipes.hosted_tar(tmp_path, archive="data/a.tar.gz", into="data")
    assert [p.name for p in (tmp_path / "data").iterdir()] == ["f"]

    with gzip.open(tmp_path / "data" / "t.tsv.gz", "wt") as f:
        f.write("a\tb\n")
    recipes.gunzip_all(tmp_path, folder="data")
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["f", "t.tsv"]


def test_pan_subsample_matches_the_old_script(tmp_path):
    """The old download script shuffled with random.seed(42) in a fresh interpreter."""
    folder = "pan20-authorship-verification-test"
    pairs = [{"id": str(i), "pair": [f"a{i}", f"b{i}"]} for i in range(1200)]
    truths = [{"id": str(i), "same": i % 3 == 0} for i in range(1200)]
    write_zip(tmp_path / f"{folder}.zip", {
        f"{folder}/{folder}.jsonl": "".join(json.dumps(p) + "\n" for p in pairs),
        f"{folder}/{folder}-truth.jsonl": "".join(json.dumps(t) + "\n" for t in truths),
    })
    recipes.pan_authorship_verification_subsample(tmp_path, folder=folder)

    random.seed(42)
    same = [p for p in pairs if int(p["id"]) % 3 == 0]
    different = [p for p in pairs if int(p["id"]) % 3 != 0]
    random.shuffle(same)
    random.shuffle(different)
    expected = same[:250] + different[:250]
    written = [json.loads(line) for line in (tmp_path / folder / f"{folder}.jsonl").read_text().splitlines()]
    assert written == expected
    kept_truths = [json.loads(line) for line in (tmp_path / folder / f"{folder}-truth.jsonl").read_text().splitlines()]
    assert [t["id"] for t in kept_truths] == [t["id"] for t in truths if t["id"] in {p["id"] for p in expected}]


def test_style_change_keeps_only_validation_sets(tmp_path):
    files = {f"root/{d}/{split}/problem-1.txt": d + split for d in ("easy", "medium", "hard") for split in ("train", "validation")}
    write_zip(tmp_path / "style-change.zip", files)
    recipes.style_change(tmp_path, folder_in_zip="root", target="pan99-style-change")
    assert sorted(p.relative_to(tmp_path / "pan99-style-change").as_posix() for p in (tmp_path / "pan99-style-change").rglob("*.txt")) == [
        "easy/problem-1.txt", "hard/problem-1.txt", "medium/problem-1.txt",
    ]
