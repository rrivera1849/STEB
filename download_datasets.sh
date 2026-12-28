#!/bin/sh

# Usage: ./download_datasets.sh [--purge] [output_dir]
#   --purge      Remove all existing datasets before downloading
#   output_dir   Directory to download datasets into (default: the raw
#                datasets folder of your STEB settings, see `steb download --help`)
#
# Kept for existing instructions: it runs `steb download`, which fetches
# every dataset from its original source, pinned to the exact version the
# benchmark was scored on (steb/downloads/manifests/v1.yaml), and checks it.
# Exits with status 1 and lists what is missing if anything failed.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

ARGS=""
for arg in "$@"; do
    if [ "$arg" = "--purge" ]; then
        ARGS="${ARGS} --purge"
    else
        OUTPUT_DIR="$arg"
    fi
done

if [ -n "${OUTPUT_DIR:-}" ]; then
    PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" exec python3 -m steb.cli.download download ${ARGS} --output-dir "$OUTPUT_DIR"
fi
PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" exec python3 -m steb.cli.download download ${ARGS}
