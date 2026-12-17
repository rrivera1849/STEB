#!/bin/sh

# Download the canonical STEB benchmark results from the maintainer's
# Google Drive. The results tree is needed to:
#   - Regenerate the Excel workbook (`python -m scripts.benchmark_clustering`).
#   - Reproduce the public leaderboard locally.
#   - Compare a newly-evaluated model against the existing baselines.
#
# Usage: ./scripts/download_results.sh [--purge] [output_dir]
#   --purge      Remove the existing results/ tree before downloading.
#   output_dir   Directory to extract into (default: ./results).
#
# The results are moved into output_dir only when complete. Exits with
# status 1 if the download failed.

# A *single tarball* rather than a folder of JSON files, because gdown's
# folder mode hits Drive's rate limits with the ~15k files in this tree.
RESULTS_URL="https://drive.google.com/file/d/1EC-PLHlMdvS-eKRC8bBfQLOGNg-wiRC7/view?usp=sharing"

. "$(dirname "$0")/download_lib.sh"

PURGE=false
RESULTS_DIR=""

for arg in "$@"; do
    if [ "$arg" = "--purge" ]; then
        PURGE=true
    else
        RESULTS_DIR="$arg"
    fi
done

RESULTS_DIR="${RESULTS_DIR:-./results}"

if [ "$PURGE" = "true" ]; then
    echo "Purging existing ${RESULTS_DIR}..."
    rm -rf "$RESULTS_DIR"
fi

if is_present "$RESULTS_DIR"; then
    echo "${RESULTS_DIR}/ already exists and is non-empty."
    echo "Pass --purge to force a fresh download."
    exit 0
fi

# get_results <folder>: the tarball contains a single results/ folder.
get_results() {
    gdown "$RESULTS_URL" -O results.tar.gz --fuzzy
    mkdir extracted
    tar -xzf results.tar.gz -C extracted
    mv extracted/results "$1"
}

start_downloads "$(dirname "$RESULTS_DIR")"
RESULTS_NAME="$(basename "$RESULTS_DIR")"
install_dataset "$RESULTS_NAME" get_results "$RESULTS_NAME"
report_missing
