"""
Fetches the sources of an install: files from a URL, GitHub repositories at
a commit, and files hosted in steb-benchmark/steb-data at a revision.

Every fetch either produces exactly the pinned bytes or raises:
``DownloadError`` for a failure that another attempt may fix (a dropped
connection), ``PermanentDownloadError`` for one it cannot (a changed file,
a missing commit, no access).
"""
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

from .manifest import HOSTED_REPO_ID, Source
from .tree_hash import file_sha256

CHUNK_SIZE = 1 << 20
CONNECT_TIMEOUT = 30  # seconds
READ_TIMEOUT = 60  # seconds without a byte before a transfer counts as stalled
TRANSFER_ATTEMPTS = 5  # resumed transfers per download attempt
RETRY_DELAY = float(os.environ.get("STEB_RETRY_DELAY", "5"))  # seconds
GITHUB_URL = "https://github.com"

HOSTED_ACCESS_HELP = f"""\
No access to https://huggingface.co/datasets/{HOSTED_REPO_ID}
The repository may still be private. Log in with a Hugging Face account that
can read it (`hf auth login`, check with `hf auth whoami`), then run
`steb download` again. If you have no access, ask the STEB maintainers."""


class DownloadError(Exception):
    """A failed download that another attempt may fix."""


class PermanentDownloadError(DownloadError):
    """A failed download that another attempt cannot fix."""


def fetch_source(
    source: Source,
    work_dir: Path,
    hosted_revision: str,
) -> None:
    """
    Fetches one source into the work folder.

    Args:
        source: The source.
        work_dir: The install's work folder.
        hosted_revision: Commit of steb-data to read hosted files from.

    Raises:
        DownloadError: If the fetch failed.
    """
    if source.kind == "url":
        fetch_url(source.location, work_dir / source.file, source.sha256, insecure=source.insecure)
    elif source.kind == "github":
        fetch_github(source.location, source.commit, work_dir / source.folder, path=source.path)
    elif source.kind == "hosted":
        fetch_hosted(source.location, source.sha256, work_dir, hosted_revision)
    else:
        raise ValueError(f"Unknown source kind {source.kind!r}")


def fetch_url(
    url: str,
    file: Path,
    sha256: Optional[str],
    insecure: bool = False,
) -> None:
    """
    Downloads a URL to a file and checks its SHA-256.

    An interrupted transfer is resumed where it stopped, because some servers
    (Zenodo) reset long transfers at about the same point every time.
    An HTTP error status is not resumed, since resuming cannot fix it.

    Args:
        url: The URL.
        file: Where to save it. Missing parent folders are created.
        sha256: Expected SHA-256, or None to skip the check (extras only).
        insecure: Do not verify the server's TLS certificate.

    Raises:
        DownloadError: If the transfer failed after every resumed attempt.
        PermanentDownloadError: On an HTTP error, or if the checksum differs.
    """
    file.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, TRANSFER_ATTEMPTS + 1):
        try:
            transfer(url, file, insecure)
            break
        except requests.HTTPError as error:
            raise PermanentDownloadError(f"{url}: {error}") from error
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as error:
            if attempt == TRANSFER_ATTEMPTS:
                raise DownloadError(f"{url}: {error}") from error
            tqdm.write(f"Transfer of {file.name} interrupted ({error}), resuming ({attempt}/{TRANSFER_ATTEMPTS})")
            time.sleep(RETRY_DELAY)
    check_sha256(file, sha256, url)


def transfer(
    url: str,
    file: Path,
    insecure: bool,
) -> None:
    """
    Downloads a URL, continuing a partial file if the server allows it.

    Args:
        url: The URL.
        file: The file to write or continue.
        insecure: Do not verify the server's TLS certificate.

    Raises:
        requests.HTTPError: On an HTTP error status.
        requests.RequestException: If the connection fails or stalls.
    """
    done = file.stat().st_size if file.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(
        url,
        headers=headers,
        stream=True,
        timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        verify=not insecure,
    ) as response:
        if response.status_code == 416:  # the partial file is already complete
            return
        response.raise_for_status()
        if done and response.status_code != 206:  # the server ignored the range
            done = 0
        total = int(response.headers.get("Content-Length", 0)) + done or None
        with open(file, "ab" if done else "wb") as f, tqdm(
            total=total,
            initial=done,
            unit="B",
            unit_scale=True,
            desc=file.name,
            leave=False,
        ) as progress:
            for chunk in response.iter_content(CHUNK_SIZE):
                f.write(chunk)
                progress.update(len(chunk))


def fetch_github(
    repo: str,
    commit: Optional[str],
    folder: Path,
    path: Optional[str] = None,
) -> None:
    """
    Checks out a GitHub repository at a commit, without its history.

    Args:
        repo: "owner/repo".
        commit: The commit to check out, or None for the default branch (extras only).
        folder: Folder to check it out into. Its ``.git`` is removed afterwards.
        path: Check out only this path, plus the top-level files.

    Raises:
        DownloadError: If git failed, e.g. on a dropped connection.
        PermanentDownloadError: If the repository or commit does not exist.
    """
    url = f"{GITHUB_URL}/{repo}.git"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    git(["init", "--quiet"], folder)
    git(["remote", "add", "origin", url], folder)
    if path is not None:
        git(["sparse-checkout", "set", "--cone", path], folder)
    fetched = git(["fetch", "--depth", "1", "--quiet", "origin", commit or "HEAD"], folder, check=False)
    if fetched.returncode != 0:
        message = f"git fetch of {repo} at {commit or 'HEAD'} failed: {fetched.stderr.strip()}"
        not_found = "not found" in fetched.stderr or "not our ref" in fetched.stderr
        raise (PermanentDownloadError if not_found else DownloadError)(message)
    git(["checkout", "--quiet", "FETCH_HEAD"], folder)
    shutil.rmtree(folder / ".git")


def git(
    args: list,
    folder: Path,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """
    Runs git in a folder, never asking for a login.

    Args:
        args: Arguments for git.
        folder: Folder to run it in.
        check: Raise DownloadError if git fails.

    Returns:
        The completed process, with text output.

    Raises:
        DownloadError: If check is set and git fails.
        PermanentDownloadError: If git is not installed.
    """
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        completed = subprocess.run(["git", *args], cwd=folder, env=env, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise PermanentDownloadError("git is not installed. Install it, then run `steb download` again.") from error
    if check and completed.returncode != 0:
        raise DownloadError(f"git {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed


def fetch_hosted(
    path: str,
    sha256: Optional[str],
    work_dir: Path,
    revision: str,
) -> None:
    """
    Downloads a file of steb-data at a revision and checks its SHA-256.

    Args:
        path: Path of the file in the repository. It is saved under the same
            path in the work folder.
        sha256: Expected SHA-256, or None to skip the check (extras only).
        work_dir: The install's work folder.
        revision: Commit of the repository.

    Raises:
        DownloadError: If the download failed.
        PermanentDownloadError: Without access, or if the checksum differs.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError

    from steb.hub_errors import HUB_REQUEST_ERRORS

    try:
        local_path = hf_hub_download(
            HOSTED_REPO_ID,
            path,
            repo_type="dataset",
            revision=revision,
            local_dir=work_dir,
        )
    except HUB_REQUEST_ERRORS as error:
        # Hugging Face reports a private repository as not found.
        response = getattr(error, "response", None)
        forbidden = response is not None and response.status_code == 403
        if forbidden or isinstance(error, RepositoryNotFoundError):
            raise PermanentDownloadError(f"{error}\n{HOSTED_ACCESS_HELP}") from error
        raise DownloadError(str(error)) from error
    # hf_hub_download keeps metadata in the local folder; it is not data.
    shutil.rmtree(work_dir / ".cache", ignore_errors=True)
    check_sha256(Path(local_path), sha256, f"{HOSTED_REPO_ID}/{path}")


def check_sha256(
    file: Path,
    sha256: Optional[str],
    origin: str,
) -> None:
    """
    Checks a downloaded file against its pinned SHA-256, removing it if it differs.

    Args:
        file: The downloaded file.
        sha256: Expected SHA-256, or None to skip the check.
        origin: Where the file came from, for the error message.

    Raises:
        PermanentDownloadError: If the checksum differs.
    """
    if sha256 is None:
        return
    actual = file_sha256(file)
    if actual != sha256:
        file.unlink()
        raise PermanentDownloadError(
            f"{origin} has changed since this version was frozen: "
            f"expected SHA-256 {sha256}, got {actual}."
        )
