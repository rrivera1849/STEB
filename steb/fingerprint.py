"""Fingerprints of the data that a run evaluates.

``evaluate`` writes the fingerprint of every run to ``data.json``, next to its
``metrics.json``. The shared-task boards ship the fingerprint that each scored
run must have (``steb/scoring/boards/<version>_data.json``), so an incomplete
download or a stale processed-data cache is caught when the run is scored.

A fingerprint describes the loaded dataset, ``{label: [entry, ...]}``, where an
entry is the list of strings of one record (one text, a pair, or an ordered
sequence). It holds the number of classes and entries, and a SHA-256 over the
sorted entries, so it does not depend on the order of labels or records, on
hash randomization, on the process or on the platform.
"""
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional

# The file that ``evaluate`` writes next to ``metrics.json``.
DATA_FILE = "data.json"

# Version of the fingerprint definition. Fingerprints of different schemes are
# not compared, so a new definition makes old runs unverified, not mismatched.
FINGERPRINT_SCHEME = 1

FINGERPRINT_FIELDS = (
    "scheme",
    "n_classes",
    "n_texts",
    "min_texts_per_class",
    "max_texts_per_class",
    "sha256",
)

# Results of comparing a run's fingerprint with the reference.
VERIFIED = "verified"
UNVERIFIED = "unverified"
DATA_MISMATCH = "data_mismatch"


def fingerprint_dataset(
    dataset: Mapping[Any, List[Any]],
) -> Dict[str, Any]:
    """
    Computes the fingerprint of a loaded dataset.

    Labels and entries are first put through a JSON round trip, which is what
    the processed-data cache does to them: a label that is an int on a fresh
    load and a str on a cached load gets the same fingerprint. Each
    ``[label, entry]`` pair is serialized as ASCII JSON, the lines are sorted
    (duplicates kept) and hashed, one per line.

    Args:
        dataset: The dataset as ``DatasetLoader.load`` returns it, mapping each
            label to its entries.

    Returns:
        A dict with the keys of ``FINGERPRINT_FIELDS``. ``n_texts`` counts
        entries, not strings: a pair or an ordered sequence is one entry.
    """
    canonical = json.loads(json.dumps(dataset))
    lines = sorted(
        json.dumps([label, entry], separators=(",", ":"))
        for label, entries in canonical.items()
        for entry in entries
    )
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("ascii") + b"\n")

    sizes = [len(entries) for entries in canonical.values()]
    return {
        "scheme": FINGERPRINT_SCHEME,
        "n_classes": len(canonical),
        "n_texts": sum(sizes),
        "min_texts_per_class": min(sizes, default=0),
        "max_texts_per_class": max(sizes, default=0),
        "sha256": digest.hexdigest(),
    }


def is_fingerprint(
    value: Any,
) -> bool:
    """
    Checks that a value read from ``data.json`` or a reference is a fingerprint.

    Args:
        value: The parsed JSON value.

    Returns:
        True if it is a dict with every field of ``FINGERPRINT_FIELDS``.
    """
    return isinstance(value, dict) and all(field in value for field in FINGERPRINT_FIELDS)


def compare_fingerprints(
    expected: Optional[Dict[str, Any]],
    found: Optional[Dict[str, Any]],
) -> str:
    """
    Compares a run's fingerprint with the reference.

    Args:
        expected: The reference fingerprint, or None if there is none.
        found: The run's fingerprint, or None if the run has no ``data.json``.

    Returns:
        ``VERIFIED`` if they agree, ``DATA_MISMATCH`` if they differ, and
        ``UNVERIFIED`` if either is absent or they use different schemes.
    """
    if expected is None or found is None or expected["scheme"] != found["scheme"]:
        return UNVERIFIED
    return VERIFIED if expected["sha256"] == found["sha256"] else DATA_MISMATCH


def describe_fingerprint(
    fingerprint: Dict[str, Any],
) -> str:
    """
    Describes the size of a fingerprinted dataset in words.

    Args:
        fingerprint: A fingerprint.

    Returns:
        E.g. ``"53 classes, 1537 texts (29 per class)"``.
    """
    low, high = fingerprint["min_texts_per_class"], fingerprint["max_texts_per_class"]
    per_class = f"{low}" if low == high else f"{low}-{high}"
    return f"{fingerprint['n_classes']} classes, {fingerprint['n_texts']} texts ({per_class} per class)"
