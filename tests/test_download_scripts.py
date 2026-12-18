"""Tests of the download scripts. They use local files and no network."""
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import List, Optional

import pytest
import requests
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_hosted_file

HELLO_SHA256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def run_sh(
    args: List[str],
    path: Optional[Path] = None,
) -> subprocess.CompletedProcess:
    """
    Runs a shell command without a delay between download attempts.

    Args:
        args: Arguments for sh.
        path: Folder to put in front of PATH, to replace commands.

    Returns:
        The completed process, with stderr merged into stdout.
    """
    env = dict(os.environ, STEB_RETRY_DELAY="0")
    if path is not None:
        env["PATH"] = f"{path}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        ["sh", *args],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def run_installs(
    output_dir: Path,
    commands: str,
) -> subprocess.CompletedProcess:
    """
    Runs install_dataset commands through scripts/download_lib.sh.

    Args:
        output_dir: The output directory.
        commands: Shell code that defines and installs datasets.

    Returns:
        The completed process.
    """
    lib = REPO_ROOT / "scripts" / "download_lib.sh"
    return run_sh(["-c", f'. "{lib}"\nstart_downloads "{output_dir}"\n{commands}\nreport_missing'])


def write_stubs(
    folder: Path,
    names: List[str],
    log: Path,
) -> None:
    """
    Writes commands that record that they were called, and fail.

    Args:
        folder: Folder to create the commands in.
        names: The commands to replace.
        log: File that receives one line per call.
    """
    folder.mkdir()
    for name in names:
        stub = folder / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log}"\nexit 1\n')
        stub.chmod(0o755)


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """A tar.gz that contains data.txt."""
    (tmp_path / "data.txt").write_text("hello")
    path = tmp_path / "source.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        tar.add(tmp_path / "data.txt", arcname="data.txt")
    return path


def test_failure_is_reported_and_retried_on_the_next_run(tmp_path, archive):
    out = tmp_path / "out"
    source = tmp_path / "server.tar.gz"
    commands = f"""
        get_bad() {{ mkdir bad; fetch "file://{source}" bad/a.tar.gz; tar -xzf bad/a.tar.gz -C bad; rm bad/a.tar.gz; }}
        get_good() {{ mkdir good; echo hello > good/data.txt; }}
        install_dataset bad get_bad
        install_dataset good get_good
    """

    first = run_installs(out, commands)
    assert first.returncode == 1
    assert "Attempt 3/3 failed" in first.stdout
    assert "  - bad\n" in first.stdout
    assert "  - good\n" not in first.stdout
    assert sorted(os.listdir(out)) == ["good"]  # no partial or temporary folder

    shutil.copy(archive, source)
    second = run_installs(out, commands)
    assert second.returncode == 0, second.stdout
    assert "Skipping good (already exists)" in second.stdout
    assert os.listdir(out / "bad") == ["data.txt"]


def test_failure_in_the_middle_of_a_step_is_caught(tmp_path):
    out = tmp_path / "out"
    result = run_installs(out, """
        get_data() { mkdir data; echo x > data/broken.tar.gz; tar -xzf data/broken.tar.gz; echo reached; }
        install_dataset data get_data
    """)
    assert result.returncode == 1
    assert "reached" not in result.stdout
    assert os.listdir(out) == []


def test_transient_failure_is_retried_within_a_run(tmp_path):
    out = tmp_path / "out"
    marker = tmp_path / "failed_once"
    result = run_installs(out, f"""
        get_data() {{ [ -f "{marker}" ] || {{ touch "{marker}"; return 1; }}; echo x > data; }}
        install_dataset data get_data
    """)
    assert result.returncode == 0, result.stdout
    assert "Attempt 1/3 failed" in result.stdout
    assert (out / "data").read_text() == "x\n"


def test_step_that_does_not_produce_its_target_fails(tmp_path):
    result = run_installs(tmp_path / "out", "install_dataset data true")
    assert result.returncode == 1
    assert "did not produce data" in result.stdout


def test_empty_folder_of_an_earlier_failure_is_replaced(tmp_path):
    out = tmp_path / "out"
    (out / "data").mkdir(parents=True)
    result = run_installs(out, """
        get_data() { mkdir data; echo x > data/file; }
        install_dataset data get_data
    """)
    assert result.returncode == 0, result.stdout
    assert os.listdir(out / "data") == ["file"]


def test_only_missing_targets_of_a_group_are_installed(tmp_path):
    out = tmp_path / "out"
    (out / "a").mkdir(parents=True)
    (out / "a" / "file").write_text("existing")
    result = run_installs(out, """
        get_both() { for t in a b; do mkdir $t; echo new > $t/file; done; }
        install_dataset "a b" get_both
    """)
    assert result.returncode == 0, result.stdout
    assert (out / "a" / "file").read_text() == "existing"
    assert (out / "b" / "file").read_text() == "new\n"


def test_download_datasets_reports_everything_when_offline(tmp_path):
    out = tmp_path / "out"
    log = tmp_path / "calls.log"
    write_stubs(tmp_path / "bin", ["curl", "git", "python3"], log)
    script = str(REPO_ROOT / "download_datasets.sh")

    failed = run_sh([script, str(out)], path=tmp_path / "bin")
    assert failed.returncode == 1
    missing = [line[4:] for line in failed.stdout.splitlines() if line.startswith("  - ")]
    assert {"STEL", "M4", "eWAVE", "authbench_attribution_hi", "probing/blog.jsonl"} <= set(missing)
    assert os.listdir(out) == []

    # With every dataset in place, nothing is downloaded.
    for target in missing:
        (out / target).parent.mkdir(exist_ok=True)
        (out / target).write_text("present")
    log.unlink()
    skipped = run_sh([script, str(out)], path=tmp_path / "bin")
    assert skipped.returncode == 0, skipped.stdout
    assert not log.exists()


def test_download_results(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "metrics.json").write_text("{}")
    with tarfile.open(tmp_path / "results.tar.gz", "w:gz") as tar:
        tar.add(tmp_path / "results", arcname="results")
    out = tmp_path / "out" / "my_results"
    script = str(REPO_ROOT / "scripts" / "download_results.sh")
    write_stubs(tmp_path / "bin", ["gdown"], tmp_path / "calls.log")

    failed = run_sh([script, str(out)], path=tmp_path / "bin")
    assert failed.returncode == 1
    assert "  - my_results\n" in failed.stdout
    assert not out.exists()

    (tmp_path / "bin" / "gdown").write_text(f'#!/bin/sh\ncp "{tmp_path}/results.tar.gz" results.tar.gz\n')
    recovered = run_sh([script, str(out)], path=tmp_path / "bin")
    assert recovered.returncode == 0, recovered.stdout
    assert os.listdir(out) == ["metrics.json"]


def fake_download(content: str):
    """
    Builds a replacement for hf_hub_download that writes fixed content.

    Args:
        content: What to write to the file.

    Returns:
        A function with the same call signature as used by the script.
    """
    def download(repo_id: str, path: str, repo_type: str, revision: str, local_dir: str) -> str:
        assert repo_type == "dataset"
        assert len(revision) == 40  # pinned to a full commit hash
        local_path = Path(local_dir) / path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(content)
        return str(local_path)
    return download


def test_hosted_file_with_matching_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_hosted_file, "hf_hub_download", fake_download("hello"))
    fetch_hosted_file.fetch_hosted_file("data/file.txt", HELLO_SHA256, str(tmp_path))
    assert (tmp_path / "data" / "file.txt").read_text() == "hello"


def test_hosted_file_with_checksum_mismatch(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fetch_hosted_file, "hf_hub_download", fake_download("corrupted"))
    monkeypatch.setattr(sys, "argv", ["fetch", "data/file.txt", HELLO_SHA256, str(tmp_path)])
    assert fetch_hosted_file.main() == 1
    assert "checksum mismatch for data/file.txt" in capsys.readouterr().err
    assert not (tmp_path / "data" / "file.txt").exists()


@pytest.mark.parametrize(
    "error_class, status_code, exit_status, explains_login",
    [
        (RepositoryNotFoundError, 401, fetch_hosted_file.NO_RETRY_STATUS, True),
        (RepositoryNotFoundError, 404, fetch_hosted_file.NO_RETRY_STATUS, True),
        (EntryNotFoundError, 404, 1, False),
    ],
)
def test_only_missing_access_explains_the_login(
    tmp_path, monkeypatch, capsys, error_class, status_code, exit_status, explains_login,
):
    response = requests.Response()
    response.status_code = status_code

    def fail(*args, **kwargs):
        raise error_class(f"{status_code} Client Error", response=response)

    monkeypatch.setattr(fetch_hosted_file, "hf_hub_download", fail)
    monkeypatch.setattr(sys, "argv", ["fetch", "data/file.txt", HELLO_SHA256, str(tmp_path)])
    assert fetch_hosted_file.main() == exit_status
    assert ("hf auth login" in capsys.readouterr().err) == explains_login


def test_access_denied_is_not_retried(tmp_path):
    result = run_installs(tmp_path / "out", 'install_dataset data sh -c "exit 120"')
    assert result.returncode == 1
    assert "Attempt 1/3 failed" in result.stdout
    assert "Attempt 2/3" not in result.stdout


def test_interrupted_transfer_is_resumed(tmp_path):
    """A fake curl that writes half the file and fails until it is asked to resume."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "curl.log"
    curl = bin_dir / "curl"
    curl.write_text(f"""#!/bin/sh
echo "$*" >> "{log}"
while [ "$#" -gt 0 ]; do [ "$1" = "-o" ] && file="$2"; shift; done
if [ -s "$file" ]; then printf "lo" >> "$file"; exit 0; fi
printf "hel" > "$file"
exit 56
""")
    curl.chmod(0o755)

    lib = REPO_ROOT / "scripts" / "download_lib.sh"
    result = run_sh(["-c", f'. "{lib}"\ncd "{tmp_path}"\nfetch https://example.org/a.txt a.txt'], path=bin_dir)

    assert result.returncode == 0, result.stdout
    assert (tmp_path / "a.txt").read_text() == "hello"
    assert "resuming (1/5)" in result.stdout
    assert all("-C -" in line for line in log.read_text().splitlines())


def test_http_error_is_not_resumed(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "curl.log"
    curl = bin_dir / "curl"
    curl.write_text(f'#!/bin/sh\necho call >> "{log}"\nexit 22\n')
    curl.chmod(0o755)

    lib = REPO_ROOT / "scripts" / "download_lib.sh"
    result = run_sh(["-c", f'. "{lib}"\ncd "{tmp_path}"\nfetch https://example.org/a.txt a.txt'], path=bin_dir)

    assert result.returncode == 22
    assert log.read_text().count("call") == 1
