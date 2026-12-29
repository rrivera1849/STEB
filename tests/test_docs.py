"""Tests of the commands in the README and the docs."""
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHELL_BLOCK = re.compile(
    r"^[ \t]*```[ \t]*(?:bash|sh|shell|zsh|console)\b[^\n]*\n(.*?)^[ \t]*```",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)


def test_shell_blocks_have_no_comments():
    """A pasted comment is an error in zsh, the default shell of macOS."""
    pages = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").rglob("*.md"))]
    blocks = [(page.name, block) for page in pages for block in SHELL_BLOCK.findall(page.read_text(encoding="utf-8"))]
    assert blocks
    comments = [(page, line) for page, block in blocks for line in block.splitlines() if re.search(r"(^|\s)#", line)]
    assert comments == []
