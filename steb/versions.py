"""The board versions of STEB, and the data version that each one evaluates."""

# The version that every command uses by default, and that the shared task scores.
CURRENT_VERSION = "v1.1"

# Versions that score the data of an earlier one. They share its download pins and
# data fingerprints, so that the two cannot drift apart.
DATA_VERSIONS = {"v1.1": "v1"}


def get_data_version(
    version: str,
) -> str:
    """
    Returns the version that defines the data of a board version.

    Args:
        version: The board version, e.g. ``"v1.1"``.

    Returns:
        The version whose download manifest and data reference apply, e.g. ``"v1"``.
    """
    return DATA_VERSIONS.get(version, version)
