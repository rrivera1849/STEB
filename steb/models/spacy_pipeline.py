"""Loads the spaCy pipeline of the baselines that need one."""
from typing import Sequence

import spacy

# The version behind the published baseline scores. It is not a requirement of
# the package, because PyPI does not accept requirements given as a URL.
EN_CORE_WEB_SM_URL = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
)


def load_spacy_pipeline(
    name: str,
    disable: Sequence[str],
) -> spacy.language.Language:
    """
    Loads a spaCy pipeline, or explains how to install it.

    Args:
        name: The pipeline, e.g. ``"en_core_web_sm"``.
        disable: The components to leave out.

    Returns:
        The loaded pipeline.

    Raises:
        OSError: If the pipeline is not installed.
    """
    try:
        return spacy.load(name, disable=list(disable))
    except OSError as error:
        if spacy.util.is_package(name) or name != "en_core_web_sm":
            raise
        raise OSError(
            f"This baseline needs the spaCy pipeline '{name}'. Install it with: pip install {EN_CORE_WEB_SM_URL}"
        ) from error
