"""``steb submit``: submits a model's results to the leaderboard, and optionally to the shared task.

Checks the results as ``steb score`` does, packs them into one JSON file, and
opens a pull request with it on Hugging Face. See ``steb/submission.py``.
"""
import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi
from huggingface_hub.errors import LocalTokenNotFoundError, RepositoryNotFoundError, RevisionNotFoundError
from termcolor import colored

from steb.cli.score import DEFAULT_VERSION, find_token_cap_runs, format_score, get_model_folder_name
from steb.hub_errors import HUB_REQUEST_ERRORS
from steb.models.loading import resolve_default_revision
from steb.scoring import collect_scores, get_board_path, load_boards
from steb.submission import (
    FIELD_PATTERNS,
    SUBMISSIONS_REPO_ID,
    TRACKS,
    SubmissionCheck,
    build_submission,
    check_submission,
    describe_tracks,
    is_valid_tracks,
    open_pull_request,
    read_submission,
    resolve_model,
    write_submission,
)
from steb.utils import RESULTS_DIR

WRITE_TOKEN_HELP = (
    "Log in with a token of type Write (hf auth login), or put one in the HF_TOKEN "
    "environment variable if you set it, because it takes precedence over the login."
)


def run_submit_command(
    args: argparse.Namespace,
) -> int:
    """
    Runs ``steb submit``.

    Args:
        args: Parsed arguments, see ``create_submit_parser``.

    Returns:
        The exit code: 0 if the submission is fine (and, unless it was only
        checked, sent), else 1.
    """
    try:
        if args.check:
            submission = read_submission(args.check)
            return 1 if print_check(submission, check_submission(submission)).errors else 0
        return submit(args)
    except (EOFError, KeyboardInterrupt):
        return fail("Cancelled, nothing was submitted.")
    except (ValueError, OSError, *HUB_REQUEST_ERRORS) as error:
        return fail(describe_error(error))


def submit(
    args: argparse.Namespace,
) -> int:
    """
    Builds, checks and sends a submission.

    Args:
        args: The parsed arguments.

    Returns:
        The exit code.
    """
    if not args.model:
        return fail("Give the model's Hugging Face id with --model <org/model>.")
    api = HfApi()
    folder = get_model_folder_name(args.model)
    boards = load_boards(get_board_path(args.version))
    records = collect_scores([args.results_dir], models=[folder], boards=boards, progress_bar=args.debug)
    if not records:
        return fail(f"No results of {folder} in {args.results_dir}.")
    if args.debug:
        for record in records:
            print(f"[debug] {record['dataset']} {record['task']} {record['episode_config']}: {record['metrics']}")

    account = api.whoami()
    user = account["name"]
    if is_read_only(account):
        print(colored(f"Your Hugging Face token is read-only, so it cannot open the pull request. {WRITE_TOKEN_HELP}", "yellow"))
    revision, restriction = resolve_model(args.model, resolve_default_revision(args.model, args.revision) or "main", api)
    if not args.revision:
        print(colored(f"No --revision given, so submitting the commit of {args.model} that STEB loads now: {revision}", "yellow"))
    if restriction:
        print(colored(describe_restriction(args.model, restriction, user), "yellow"))

    details = {
        "name": args.name or folder,
        "hf_id": args.model,
        "revision": revision,
        "run_command": args.run_command or f'steb "{args.model}" --preset shared-task --revision {revision}',
        "submitted_by": user,
        "version": args.version,
        "team": args.team or ask_team(),
    }
    submission = build_submission(records, details, resolve_tracks(args))
    check = print_check(submission, check_submission(submission))
    for warning in find_token_cap_runs([args.results_dir], [folder]):
        print(colored(warning, "yellow"))
    if check.errors:
        return fail("Nothing was submitted.")

    output = Path(args.output or f"{submission['name']}.submission.json")
    write_submission(submission, output)
    print(f"\nWrote {output} ({output.stat().st_size / 1024:.0f} KB).")
    if args.dry_run:
        print("Dry run, so nothing was submitted.")
        return 0

    print(f"This opens a pull request on {SUBMISSIONS_REPO_ID}. Everything shown above will be public.")
    if not args.yes and input("Submit? [y/N] ").strip().lower() not in ("y", "yes"):
        return fail("Cancelled, nothing was submitted.")
    print(colored(f"Submitted: {open_pull_request(submission, output, api)}", "green"))
    print("The organizers review it there. To correct it, run the command again with the same name, and close this pull request.")
    return 0


def create_submit_parser() -> argparse.ArgumentParser:
    """
    Creates the parser of ``steb submit``.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="steb submit",
        description="Check a model's results and submit them to the leaderboard, as a pull request on Hugging Face.",
    )
    parser.add_argument("cmd", help=argparse.SUPPRESS)
    parser.add_argument("results_dir", nargs="?", default=RESULTS_DIR, help=f"The results folder (default {RESULTS_DIR}).")
    parser.add_argument("--model", help="The model's Hugging Face id, e.g. org/my-model.")
    parser.add_argument("--revision", help="The commit you evaluated. Default: the one that STEB loads now without --revision.")
    parser.add_argument("--name", help="Name on the leaderboard (letters, digits, '.', '_', '-'). Default: the model's name.")
    parser.add_argument("--team", help="Team or author name. Asked for if not given.")
    shared_task = parser.add_mutually_exclusive_group()
    shared_task.add_argument("--track", nargs="+", choices=TRACKS, help="Submit to these tracks of the shared task. Asked for if not given.")
    shared_task.add_argument("--no-shared-task", action="store_true", help="Submit to the leaderboard only.")
    parser.add_argument("--run-command", help="How to reproduce the results, if you used other options than the default.")
    parser.add_argument("--version", default=DEFAULT_VERSION, help=f"Board version (default {DEFAULT_VERSION}).")
    parser.add_argument("--output", help="The submission file to write (default <name>.submission.json).")
    parser.add_argument("--dry-run", action="store_true", help="Check and write the file, but do not submit it.")
    parser.add_argument("--yes", action="store_true", help="Submit without asking for confirmation.")
    parser.add_argument("--check", metavar="FILE", help="Only check an existing submission file, as the organizers do.")
    parser.add_argument("--debug", action="store_true", help="Print every result that is read.")
    return parser


def resolve_tracks(
    args: argparse.Namespace,
) -> Optional[List[str]]:
    """
    Finds out whether the model enters the shared task, and in which tracks.

    Args:
        args: The parsed arguments.

    Returns:
        The tracks, or None if the model is only for the leaderboard.

    Raises:
        ValueError: If neither option is given and there is no terminal to ask on.
    """
    if args.no_shared_task or args.track:
        return args.track
    if not sys.stdin.isatty():
        raise ValueError("Give --track or --no-shared-task: there is no terminal to ask for it.")
    while True:
        answer = input("Are you submitting to the shared task? [y/n] ").strip().lower()
        if answer in ("n", "no"):
            return None
        if answer in ("y", "yes"):
            break
        print(colored("Answer y or n.", "yellow"))
    while True:
        tracks = input(f"Which tracks? One or more of {', '.join(TRACKS)}: ").lower().replace(",", " ").split()
        if tracks and is_valid_tracks(tracks):
            return tracks
        print(colored("Not a valid answer, try again.", "yellow"))


def ask_team() -> str:
    """
    Asks for the team name on the terminal until the answer is valid.

    Returns:
        The team name.

    Raises:
        ValueError: If there is no terminal to ask on.
    """
    if not sys.stdin.isatty():
        raise ValueError("Give --team: there is no terminal to ask for it.")
    while True:
        answer = input("Team or author name: ").strip()
        if re.fullmatch(FIELD_PATTERNS["team"], answer):
            return answer
        print(colored("Not a valid answer, try again.", "yellow"))


def print_check(
    submission: Any,
    check: SubmissionCheck,
) -> SubmissionCheck:
    """
    Prints a submission's details, its scores and what is wrong with it.

    Args:
        submission: The submission.
        check: From ``check_submission``.

    Returns:
        The same check.
    """
    if check.results:
        print()
        for name in FIELD_PATTERNS:
            print(f"{name.replace('_', ' '):<14} {submission[name]}")
        print(describe_tracks(submission["tracks"]))
        print(f"\n{'Board':<34} {'Score':>7}")
        for board_id, result in check.results.items():
            print(f"{board_id:<34} {format_score(result.score):>7}")
        print()
    for warning in check.warnings:
        print(colored(f"Warning: {warning}", "yellow"))
    for error in check.errors:
        print(colored(f"Error: {error}", "red"), file=sys.stderr)
    if not check.errors:
        print(colored("All checks passed.", "green"))
    return check


def is_read_only(
    account: Dict[str, Any],
) -> bool:
    """
    Finds out whether the user's token can only read.

    Args:
        account: From ``HfApi.whoami``.

    Returns:
        True for a token of type Read. False for other tokens, even if a
        fine-grained one lacks the permission to open pull requests.
    """
    token = (account.get("auth") or {}).get("accessToken") or {}
    return token.get("role") == "read"


def describe_restriction(
    hf_id: str,
    restriction: str,
    user: str,
) -> str:
    """
    Explains how the organizers can get to a model that not everyone can download.

    Args:
        hf_id: The model's Hub id.
        restriction: ``"private"`` or ``"gated"``, from ``resolve_model``.
        user: The submitter's Hugging Face user name.

    Returns:
        The message.
    """
    if restriction == "gated":
        return (
            f"{hf_id} is gated. The organizers need it to evaluate the model, so if its owner approves access "
            "requests by hand, make sure that the organizers' request is approved."
        )
    if hf_id.split("/")[0].lower() == user.lower():
        return (
            f"{hf_id} is private and belongs to your personal account, so nobody else can read it. The organizers need "
            "it to evaluate the model: move it to an organization that they can read, or make it public."
        )
    return (
        f"{hf_id} is private, so give the organizers access to it, or make it public. "
        "They need it to evaluate the model."
    )


def describe_error(
    error: Exception,
) -> str:
    """
    Explains an error in terms of what the submitter can do about it.

    Args:
        error: The error.

    Returns:
        The message.
    """
    status: Optional[int] = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(error, LocalTokenNotFoundError):
        return "Log in to Hugging Face first: hf auth login"
    if status == 401 and not isinstance(error, RepositoryNotFoundError):
        return (
            "Hugging Face does not accept your token. Log in again with hf auth login, "
            f"or correct the HF_TOKEN environment variable if you set it. ({error})"
        )
    if isinstance(error, RevisionNotFoundError):
        return f"The model has no such revision. Give a commit that is on Hugging Face with --revision. ({error})"
    if isinstance(error, RepositoryNotFoundError):
        return f"Hugging Face does not find the model or {SUBMISSIONS_REPO_ID}, or your account cannot see it: {error}"
    if status == 403:
        return f"Your Hugging Face token may not open pull requests. {WRITE_TOKEN_HELP} ({error})"
    if isinstance(error, HUB_REQUEST_ERRORS):
        return f"Hugging Face request failed, try again: {error}"
    return str(error)


def fail(
    message: str,
) -> int:
    """
    Prints an error.

    Args:
        message: The message.

    Returns:
        The exit code 1.
    """
    print(colored(message, "red"), file=sys.stderr)
    return 1
