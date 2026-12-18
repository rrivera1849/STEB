"""Build the public STEB leaderboard from a benchmark Excel workbook or a scores file.

By default, reads ``scores.xlsx`` produced by ``python -m scripts.benchmark_clustering``
(specifically the ``STEB_operational`` and ``STEB_definitional`` sheets)
and emits a single Markdown page at ``docs/leaderboard.md`` with one
table per score. Numbers are scaled by 100 and rounded to 2 decimals to
match the format used in the paper.

With ``--scores`` and ``--version``, the tables are built instead from a
tidy ``scores.jsonl`` file and the frozen boards of that version, through
the same payload as the static leaderboard page
(``scripts/build_leaderboard_data.py``), so both views come from one source.
This mode also adds the multilingual and application boards.

The maintainer regenerates this file after refreshing the scores;
the docs workflow then deploys it to GitHub Pages as part of the
mkdocs build.

Usage:
    python scripts/build_leaderboard.py [--excel PATH] [--output PATH]
    python scripts/build_leaderboard.py --scores scores_v1.jsonl --version v1 [--output PATH]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List

import pandas as pd

from build_leaderboard_data import DEFAULT_MODELS_FILE, build_payload, get_frozen_date, read_model_info
from steb.scoring import get_board_path, load_boards, read_scores

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_EXCEL = _REPO_ROOT / "scores.xlsx"
_DEFAULT_OUTPUT = _REPO_ROOT / "docs" / "leaderboard.md"

_OPERATIONAL_SHEET = "STEB_operational"
_OPERATIONAL_SORT_COLUMN = "STEB_score (avg)"
_DEFINITIONAL_SHEET = "STEB_definitional"
_DEFINITIONAL_SORT_COLUMN = "Definitional score"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--excel",
        type=Path,
        default=_DEFAULT_EXCEL,
        help=f"Path to scores.xlsx (default: {_DEFAULT_EXCEL.relative_to(_REPO_ROOT)}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help=f"Path to the generated Markdown (default: {_DEFAULT_OUTPUT.relative_to(_REPO_ROOT)}).",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=None,
        help="Tidy scores.jsonl file. If given, it is read instead of --excel.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Board version to score --scores on, e.g. v1 or paper.",
    )
    parser.add_argument(
        "--models-file",
        type=Path,
        default=DEFAULT_MODELS_FILE,
        help="Model list that names the model categories (with --scores).",
    )
    args = parser.parse_args()
    if (args.scores is None) != (args.version is None):
        parser.error("--scores and --version go together.")
    return args


def _drop_metadata_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the leading '# datasets' bookkeeping row from a sheet.

    Args:
        df: A DataFrame loaded from a benchmark_clustering sheet whose
            first row may be the '# datasets' summary.

    Returns:
        The same DataFrame with the '# datasets' row removed if present.
    """
    if "# datasets" in df.index:
        return df.drop("# datasets")
    return df


def _format_value(
    val: float,
    is_best: bool,
    is_second: bool,
) -> str:
    """Render a single score cell for the Markdown table.

    Args:
        val: The score value (already scaled to 0–100).
        is_best: Whether this cell holds the column's best score.
        is_second: Whether this cell holds the column's second-best score.

    Returns:
        A formatted string. Best is wrapped in ``**…**``, second is wrapped
        in ``*…*`` to stand out in rendered Markdown.
    """
    if pd.isna(val):
        return "—"
    s = f"{val:.2f}"
    if is_best:
        return f"**{s}**"
    if is_second:
        return f"*{s}*"
    return s


def _render_table(
    df: pd.DataFrame,
    sort_column: str,
    caption: str,
    unranked_columns: Collection[str] = (),
) -> str:
    """Render a model-table DataFrame as a sortable-ish Markdown table.

    The best per column is bolded; the second-best is italicized. Rows
    are sorted by ``sort_column`` descending.

    Args:
        df: Models × columns DataFrame with score values (already scaled
            by 100).
        sort_column: Column to sort rows by, descending.
        caption: Optional caption to render above the table.
        unranked_columns: Columns whose best and second best are not marked.

    Returns:
        The Markdown table as a single string.
    """
    if sort_column not in df.columns:
        raise ValueError(
            f"Expected sort column {sort_column!r} not in DataFrame columns: "
            f"{list(df.columns)}"
        )

    df = df.sort_values(sort_column, ascending=False)

    best_per_col = {}
    second_per_col = {}
    for col in df.columns:
        valid = df[col].dropna().sort_values(ascending=False)
        if valid.empty or col in unranked_columns:
            best_per_col[col] = None
            second_per_col[col] = None
            continue
        best_per_col[col] = valid.iloc[0]
        worse = valid[valid < valid.iloc[0]]
        second_per_col[col] = worse.iloc[0] if len(worse) > 0 else None

    lines: List[str] = []
    if caption:
        lines.append(caption)
        lines.append("")
    header_cells = ["Model"] + list(df.columns)
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("|" + "|".join(["---"] * len(header_cells)) + "|")
    for model, row in df.iterrows():
        cells = [str(model)]
        for col in df.columns:
            val = row[col]
            is_best = best_per_col[col] is not None and val == best_per_col[col]
            is_second = (
                second_per_col[col] is not None
                and val == second_per_col[col]
                and not is_best
            )
            cells.append(_format_value(val, is_best, is_second))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build(
    excel_path: Path,
    output_path: Path,
) -> None:
    """Generate the leaderboard Markdown page from the benchmark workbook.

    Args:
        excel_path: Path to the benchmark Excel workbook.
        output_path: Where to write the Markdown.
    """
    if not excel_path.exists():
        raise FileNotFoundError(
            f"Benchmark workbook not found at {excel_path}. Run "
            f"`python -m scripts.benchmark_clustering` first."
        )

    op_df = pd.read_excel(excel_path, sheet_name=_OPERATIONAL_SHEET, index_col=0)
    op_df = _drop_metadata_rows(op_df) * 100

    def_df = pd.read_excel(excel_path, sheet_name=_DEFINITIONAL_SHEET, index_col=0)
    def_df = _drop_metadata_rows(def_df) * 100

    op_table = _render_table(
        op_df,
        _OPERATIONAL_SORT_COLUMN,
        caption="Sorted by `STEB_score (avg)` descending. **Bold** = best per column, *italic* = second best.",
    )
    def_table = _render_table(
        def_df,
        _DEFINITIONAL_SORT_COLUMN,
        caption="Sorted by `Definitional score` descending. **Bold** = best per column, *italic* = second best.",
    )

    md = f"""# Leaderboard

The canonical STEB leaderboard. Numbers reproduce the headline tables in the [STEB paper](https://github.com/rrivera1849/STEB/blob/main/STEB_paper.pdf) and are regenerated whenever the maintainer refreshes `scores.xlsx` from the latest benchmark runs.

There are two STEB scores, with different aggregation philosophies:

- **Operational** mirrors how the field has historically organized style work: macro-average within auto-discovered redundancy clusters per task, then across tasks. See `STEB_operational` below.
- **Definitional** scores embeddings against the style definition of Wegmann et al. (2026): the average of three axes — Object of Study (Genre, Register, Time, Demographics, Dialect, Idiolect), Linguistic Features, and Content Independence. See `STEB_definitional` below.

To submit a new model, see the [Submitting your model](https://github.com/rrivera1849/STEB/blob/main/README.md#submitting-your-model) section of the README.

## STEB (Operational)

{op_table}

## STEB (Definitional)

{def_table}
"""

    _write_page(md, output_path, op_df, def_df)


def build_from_scores(
    scores_path: Path,
    version: str,
    output_path: Path,
    models_file: Path = DEFAULT_MODELS_FILE,
) -> None:
    """Generate the leaderboard Markdown page from a tidy scores file.

    Args:
        scores_path: Path to a ``scores.jsonl`` file.
        version: The board version to score on, e.g. ``"v1"``.
        output_path: Where to write the Markdown.
        models_file: Model list that names the model categories.
    """
    board_path = get_board_path(version)
    payload = build_payload(
        read_scores(scores_path),
        load_boards(board_path),
        version=version,
        model_info=read_model_info(models_file),
        frozen_date=get_frozen_date(board_path),
        scores_file=scores_path.name,
    )
    tables = payload_to_tables(payload)
    unranked = [_application_label(b) for b in payload["boards"] if b["track"] == "applications" and not b["ranked"]]

    def render(
        name: str,
        sort_column: str,
    ) -> str:
        """Renders one of the tables as Markdown.

        Args:
            name: The table name in ``tables``.
            sort_column: The column to sort by.

        Returns:
            The Markdown table with its caption.
        """
        return _render_table(
            tables[name],
            sort_column,
            caption=f"Sorted by `{sort_column}` descending. **Bold** = best per column, *italic* = second best. — = the model has not run the whole board.",
            unranked_columns=unranked,
        )

    md = f"""# Leaderboard

The canonical STEB leaderboard, version `{version}`: the boards frozen on {payload['frozen_date']}, scored by `steb.scoring` from `{scores_path.name}`. The [Hugging Face leaderboard](https://huggingface.co/spaces/steb-benchmark/steb-leaderboard) shows the same scores, with per-dataset results.

There are two STEB scores, with different aggregation philosophies:

- **Operational** mirrors how the field has historically organized style work: macro-average within frozen redundancy clusters per task, then across tasks. See `STEB_operational` below.
- **Definitional** scores embeddings against the style definition of Wegmann et al. (2026): the average of three axes — Object of Study (Genre, Register, Time, Demographics, Dialect, Idiolect), Linguistic Features, and Content Independence. See `STEB_definitional` below.

To submit a new model, see the [Submitting your model](https://github.com/rrivera1849/STEB/blob/main/README.md#submitting-your-model) section of the README.

## STEB (Operational)

{render("operational", _OPERATIONAL_SORT_COLUMN)}

## STEB (Definitional)

{render("definitional", _DEFINITIONAL_SORT_COLUMN)}

## Multilingual

The mean of the verification and retrieval means, over non-English datasets only.

{render("multilingual", "Multilingual score")}

## Applications

Each application is a plain mean over its datasets. Adversarial detection is shown but not ranked: it has three datasets, and it only asks human or machine, while the main detection board asks models to tell individual generators apart.

{render("applications", _application_label(_get_board(payload, "ai_text_detection")))}
"""
    _write_page(md, output_path, tables["operational"], tables["definitional"])


def payload_to_tables(
    payload: Dict[str, Any],
) -> Dict[str, pd.DataFrame]:
    """Turns a leaderboard payload into one models x columns table per section.

    The operational and definitional tables use the column names of the
    ``scores.xlsx`` sheets. Missing scores are NaN.

    Args:
        payload: The payload from ``build_leaderboard_data.build_payload``.

    Returns:
        A dict with the ``operational``, ``definitional``, ``multilingual``
        and ``applications`` tables, values times 100 and unrounded.
    """
    def name_task_column(
        column: Dict[str, Any],
    ) -> str:
        """Names a task column after its task and metric, as in ``scores.xlsx``.

        Args:
            column: A column of the payload.

        Returns:
            The column name, e.g. ``"clustering (v_measure)"``.
        """
        return f"{column['name']} ({', '.join(column['metrics'])})"

    return {
        "operational": _board_table(payload, "operational", name_task_column, _OPERATIONAL_SORT_COLUMN),
        "definitional": _board_table(payload, "definitional", lambda c: c["name"], _DEFINITIONAL_SORT_COLUMN),
        "multilingual": _board_table(payload, "multilingual", name_task_column, "Multilingual score"),
        "applications": pd.DataFrame({
            _application_label(board): {r["model"]: r["score"] for r in board["results"]}
            for board in payload["boards"]
            if board["track"] == "applications"
        }, dtype=float),
    }


def _board_table(
    payload: Dict[str, Any],
    board_id: str,
    name_column: Callable[[Dict[str, Any]], str],
    score_column: str,
) -> pd.DataFrame:
    """Builds a models x columns table of one board's components and score.

    Args:
        payload: The leaderboard payload.
        board_id: The board to tabulate.
        name_column: Maps a payload column to its table column name.
        score_column: The table column name of the board score.

    Returns:
        The table, values times 100 and unrounded, missing values NaN.
    """
    board = _get_board(payload, board_id)
    rows = {
        result["model"]: {
            **{name_column(c): result["components"].get(c["name"]) for c in board["columns"]},
            score_column: result["score"],
        }
        for result in board["results"]
    }
    return pd.DataFrame.from_dict(rows, orient="index", dtype=float)


def _get_board(
    payload: Dict[str, Any],
    board_id: str,
) -> Dict[str, Any]:
    """Returns one board of a leaderboard payload.

    Args:
        payload: The leaderboard payload.
        board_id: The board id.

    Returns:
        The board.
    """
    return next(board for board in payload["boards"] if board["id"] == board_id)


def _application_label(
    board: Dict[str, Any],
) -> str:
    """Returns the table column name of an application board.

    Args:
        board: A board of the leaderboard payload.

    Returns:
        The board title, marked when the board is not ranked.
    """
    return board["title"] if board["ranked"] else f"{board['title']} (not ranked)"


def _write_page(
    md: str,
    output_path: Path,
    op_df: pd.DataFrame,
    def_df: pd.DataFrame,
) -> None:
    """Writes the Markdown page and reports its size.

    Args:
        md: The page.
        output_path: Where to write it.
        op_df: The operational table, for the summary line.
        def_df: The definitional table, for the summary line.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md)
    resolved = output_path.resolve()
    try:
        display_path = resolved.relative_to(_REPO_ROOT)
    except ValueError:
        display_path = resolved
    print(f"Wrote {display_path} "
          f"({len(op_df)} models x {len(op_df.columns)} operational cols, "
          f"{len(def_df.columns)} definitional cols).")


def main() -> None:
    """Entry point for the leaderboard builder."""
    args = parse_args()
    if args.scores is not None:
        build_from_scores(args.scores, args.version, args.output, args.models_file)
    else:
        build(args.excel, args.output)


if __name__ == "__main__":
    main()
