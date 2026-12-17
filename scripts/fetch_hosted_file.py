"""
Downloads one file of the steb-benchmark/steb-data dataset repository on
Hugging Face at a pinned revision, and verifies its SHA-256.

Used by download_datasets.sh, which lists the files and their checksums.

Usage:
    python scripts/fetch_hosted_file.py <path in repo> <sha256> [output_dir]

The file is written to <output_dir>/<path in repo>.
"""
import argparse
import hashlib
import os
import sys

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

REPO_ID = "steb-benchmark/steb-data"
REVISION = "4b30021211ed2de2707d8df3df9ead9ab556e623"

NO_RETRY_STATUS = 120  # must match scripts/download_lib.sh

ACCESS_HELP = f"""\
ERROR: no access to https://huggingface.co/datasets/{REPO_ID}
The repository may still be private. Log in with a Hugging Face account that
can read it (`hf auth login`, check with `hf auth whoami`), then run the
download script again. If you have no access, ask the STEB maintainers."""


def main() -> int:
    """
    Parses the command line and fetches the file.

    Returns:
        The exit status: 0 on success, 1 for a failure worth retrying, and
        NO_RETRY_STATUS if access was denied.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Path of the file in the repository.")
    parser.add_argument("sha256", help="Expected SHA-256 of the file.")
    parser.add_argument("output_dir", nargs="?", default=".")
    args = parser.parse_args()

    try:
        fetch_hosted_file(args.path, args.sha256, args.output_dir)
    except HfHubHTTPError as error:
        print(error, file=sys.stderr)
        # Hugging Face reports a private repository as not found.
        forbidden = error.response is not None and error.response.status_code == 403
        if forbidden or isinstance(error, RepositoryNotFoundError):
            print(ACCESS_HELP, file=sys.stderr)
            return NO_RETRY_STATUS
        return 1
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


def fetch_hosted_file(
    path: str,
    sha256: str,
    output_dir: str,
) -> None:
    """
    Downloads a file from the dataset repository and verifies it.

    Args:
        path: Path of the file in the repository.
        sha256: Expected SHA-256 of the file.
        output_dir: Directory to download into.

    Raises:
        ValueError: If the checksum does not match. The file is removed.
    """
    local_path = hf_hub_download(
        REPO_ID,
        path,
        repo_type="dataset",
        revision=REVISION,
        local_dir=output_dir,
    )
    actual = file_sha256(local_path)
    if actual != sha256:
        os.remove(local_path)
        raise ValueError(f"checksum mismatch for {path}: expected {sha256}, got {actual}")


def file_sha256(path: str) -> str:
    """
    Computes the SHA-256 of a file.

    Args:
        path: Path to the file.

    Returns:
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
