"""
Content hash of an installed dataset, a file or a folder.

The hash covers the relative path and the bytes of every file, and nothing
else (no timestamps, permissions or empty folders), so the same data hashes
the same on every machine, however it was downloaded or unpacked. Files that
macOS Finder writes on its own (``.DS_Store``) are left out, so opening a
folder on a Mac does not change its hash.
"""
import hashlib
import os
from pathlib import Path
from typing import Iterator, Tuple

CHUNK_SIZE = 1 << 20
IGNORED_FILES = frozenset({".DS_Store"})


def tree_sha256(
    path: Path,
) -> str:
    """
    Hashes a file or a folder.

    A folder is hashed as the sorted list of its files, one line per file
    with the path relative to the folder (with "/" separators), a NUL byte
    and the file's SHA-256. A single file is hashed the same way, as a
    folder holding only that file under its own name.

    Args:
        path: The file or folder.

    Returns:
        The hexadecimal digest.

    Raises:
        FileNotFoundError: If the path does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    for relative_path, file_digest in iter_file_hashes(path):
        digest.update(f"{relative_path}\0{file_digest}\n".encode("utf-8"))
    return digest.hexdigest()


def iter_file_hashes(
    path: Path,
) -> Iterator[Tuple[str, str]]:
    """
    Lists the files under a path with their SHA-256, sorted by relative path.

    Symbolic links are followed, as a loader reading the folder would. Files
    named in ``IGNORED_FILES`` are skipped at any depth, unless the path is
    that file itself.

    Args:
        path: The file or folder.

    Yields:
        (relative path with "/" separators, hexadecimal SHA-256) pairs.
    """
    if path.is_file():
        yield path.name, file_sha256(path)
        return
    relative_paths = []
    for root, _, files in os.walk(path, followlinks=True):
        for name in files:
            if name in IGNORED_FILES:
                continue
            relative_paths.append(Path(root, name).relative_to(path).as_posix())
    for relative_path in sorted(relative_paths):
        yield relative_path, file_sha256(path / relative_path)


def file_sha256(
    path: Path,
) -> str:
    """
    Computes the SHA-256 of a file.

    Args:
        path: Path to the file.

    Returns:
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    import sys

    for argument in sys.argv[1:]:
        print(f"{tree_sha256(Path(argument))}  {argument}")
