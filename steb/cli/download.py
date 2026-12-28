"""``steb download``: downloads the raw datasets of a benchmark version.

Every dataset comes from its original source, pinned to the exact version
the benchmark was scored on, and is checked against its hash before it is
kept. See ``steb/downloads/manifests/<version>.yaml``.
"""
import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from steb.downloads.install import DEBUG_INSTALLS, DownloadReport, download, verify
from steb.downloads.manifest import CURRENT_VERSION, load_manifest
from steb.utils import RAW_DATASETS_DIR

LOG_FILE_NAME = "steb_download.log"


def create_download_parser() -> argparse.ArgumentParser:
    """
    Creates the parser of ``steb download``.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="steb download",
        description="Download the raw datasets of a STEB version from their original sources, pinned and checked.",
    )
    parser.add_argument("download", help=argparse.SUPPRESS)
    parser.add_argument("--version", default=CURRENT_VERSION, help=f"Benchmark version (default: {CURRENT_VERSION}).")
    parser.add_argument(
        "--output-dir",
        default=RAW_DATASETS_DIR,
        help=f"Folder to download into (default: {RAW_DATASETS_DIR}, set by STEB_RAW_DATASETS_DIR or ~/.steb/config.ini).",
    )
    parser.add_argument("--only", nargs="+", metavar="DATASET", help="Only these installs or target folders.")
    parser.add_argument("--extras", action="store_true", help="Also download datasets that no board scores.")
    parser.add_argument("--verify", action="store_true", help="Check what is already downloaded, without downloading.")
    parser.add_argument("--purge", action="store_true", help="Delete the output folder before downloading.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"Download only {', '.join(DEBUG_INSTALLS)}, showing every step.",
    )
    parser.add_argument("--log-file", default=None, help=f"Log file (default: <output-dir>/{LOG_FILE_NAME}).")
    return parser


def run_download_command(
    args: argparse.Namespace,
) -> int:
    """
    Runs ``steb download``.

    Args:
        args: The parsed arguments.

    Returns:
        The exit status: 0 if everything is present and matches, else 1.
    """
    output_dir = Path(args.output_dir).expanduser().resolve()
    if args.purge and output_dir.exists():
        print(f"Deleting {output_dir}...")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = Path(args.log_file) if args.log_file else output_dir / LOG_FILE_NAME
    setup_logging(log_file, debug=args.debug)
    logger = logging.getLogger("steb.download")
    logger.info("STEB %s datasets into %s (log: %s)", args.version, output_dir, log_file)

    try:
        manifest = load_manifest(args.version)
        if args.verify:
            report = verify(manifest, output_dir, only=args.only, extras=args.extras)
        else:
            report = download(manifest, output_dir, only=args.only, extras=args.extras, debug=args.debug)
    except ValueError as error:
        logger.error("%s", error)
        return 1
    return print_report(report, output_dir, verified=args.verify)


def print_report(
    report: DownloadReport,
    output_dir: Path,
    verified: bool,
) -> int:
    """
    Prints what a download or check did.

    Args:
        report: The report.
        output_dir: The raw datasets folder.
        verified: Whether this was ``--verify``.

    Returns:
        The exit status: 0 if nothing failed (or, for a check, nothing is
        missing or differs), else 1.
    """
    logger = logging.getLogger("steb.download")
    if verified:
        logger.info("%d match, %d missing, %d differ.", len(report.installed), len(report.skipped), len(report.failed))
        return 1 if report.failed or report.skipped else 0
    if not report.failed:
        logger.info("Done. Everything is in %s.", output_dir)
        return 0
    lines = "\n".join(f"  - {target}" for target in report.failed)
    logger.error(
        "These downloads failed and are missing from %s:\n%s\n"
        "The errors are shown above. Run the command again to retry only these.",
        output_dir,
        lines,
    )
    return 1


def setup_logging(
    log_file: Path,
    debug: bool,
) -> None:
    """
    Logs to the console and to a file that can be followed with ``tail -f``.

    Args:
        log_file: The log file. Missing parent folders are created.
        debug: Also show debug messages on the console.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("steb.download")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if debug else logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(console)
    logger.addHandler(file_handler)


def main(
    argv: Optional[List[str]] = None,
) -> int:
    """
    Parses the arguments and runs ``steb download``.

    Args:
        argv: The arguments after the program name, starting with "download".

    Returns:
        The exit status.
    """
    return run_download_command(create_download_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
