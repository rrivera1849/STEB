import os
from typing import Any, Dict, List

from datasets import load_dataset

from steb.downloads.manifest import hf_revision

HF_PATH = "barilan/blog_authorship_corpus"


def _age_bucket(
    age: int,
) -> str | None:
    """
    Maps a blogger's integer age to one of the three Schler et al. (2006)
    age groups, or returns ``None`` if the age falls outside them.
    Categories extracted from https://u.cs.biu.ac.il/~koppel/BlogCorpus.htm

    Args:
        age: The blogger's self-reported age.

    Returns:
        ``"10s"`` for ages 13-17, ``"20s"`` for 23-27, ``"30s"`` for 33-47,
        or ``None`` if the age falls in one of the gap ranges (18-22, 28-32)
        or outside 13-47.
    """
    if 13 <= age <= 17:
        return "10s"
    if 23 <= age <= 27:
        return "20s"
    if 33 <= age <= 47:
        return "30s"
    return None


def load_blog(
    data_dir: str,
) -> List[Dict[str, Any]]:
    """
    Loads the Blog Authorship Corpus (validation split) from Hugging Face
    and labels each post by a single demographic attribute.

    The *data_dir* argument encodes the target attribute as its last path
    component: ``"age"`` produces three classes (``"10s"``, ``"20s"``,
    ``"30s"``) following the Schler et al. (2006) age groupings, while
    ``"gender"`` produces two classes (``"male"``, ``"female"``).

    Args:
        data_dir: Path whose last component is ``"age"`` or ``"gender"``.

    Returns:
        A list of records with ``text`` and ``label`` keys.
    """
    attribute = os.path.basename(data_dir)
    if attribute not in {"age", "gender"}:
        raise ValueError(
            f"Unknown blog attribute '{attribute}'. Expected 'age' or 'gender'."
        )

    ds = load_dataset(
        HF_PATH,
        split="validation",
        revision=hf_revision(HF_PATH),
        trust_remote_code=True,
    )

    records: List[Dict[str, Any]] = []
    for row in ds:
        text = row.get("text")
        if not text or not isinstance(text, str):
            continue

        if attribute == "age":
            label = _age_bucket(row.get("age"))
        else:
            gender = row.get("gender")
            label = gender if gender in {"male", "female"} else None

        if label is None:
            continue

        records.append({"text": text, "label": label})

    return records
