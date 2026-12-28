# Helpers shared by download_datasets.sh and scripts/download_results.sh.
# Meant to be sourced by a POSIX shell, not run.

MAX_ATTEMPTS=3
RETRY_DELAY="${STEB_RETRY_DELAY:-5}"  # seconds
FETCH_ATTEMPTS=5  # resumed transfers per download attempt
CURL_HTTP_ERROR=22  # exit status of curl -f on an HTTP error, which resuming cannot fix
NO_RETRY_STATUS=120  # exit status of failures that a retry cannot fix
MISSING=""

# Fail on a deleted or private GitHub repository instead of asking for a login.
export GIT_TERMINAL_PROMPT=0

# start_downloads <output_dir>
# Creates the output directory, and a work directory inside it so that the
# final move is a rename. The work directory is removed on exit.
start_downloads() {
    mkdir -p "$1" || exit 1
    OUTPUT_DIR="$(cd "$1" && pwd)" || exit 1
    WORK_DIR="$(mktemp -d "${OUTPUT_DIR}/.download.XXXXXX")" || exit 1
    trap 'rm -rf "$WORK_DIR"' EXIT
    trap 'exit 130' INT TERM HUP
}

# install_dataset "<target>..." <command> [args...]
# Runs the command in an empty work directory, where it must create every
# target, then moves the targets into the output directory. Targets that are
# already present are kept. A failure is retried, then recorded in MISSING.
install_dataset() {
    wanted=""
    for target in $1; do
        if is_present "${OUTPUT_DIR}/${target}"; then
            echo "Skipping ${target} (already exists)"
        else
            wanted="${wanted} ${target}"
        fi
    done
    shift
    if [ -z "$wanted" ]; then
        return 0
    fi

    echo "Downloading${wanted}..."
    attempt=1
    while [ "$attempt" -le "$MAX_ATTEMPTS" ]; do
        rm -rf "${WORK_DIR:?}/step"
        mkdir "${WORK_DIR}/step"
        # Do not put this subshell in an if, && or ||: that disables set -e.
        ( set -e; cd "${WORK_DIR}/step"; "$@" )
        status=$?
        if [ "$status" -eq 0 ] && move_into_place; then
            return 0
        fi
        echo "Attempt ${attempt}/${MAX_ATTEMPTS} failed (exit status ${status}) for${wanted}" >&2
        if [ "$status" -eq "$NO_RETRY_STATUS" ]; then
            break
        fi
        attempt=$((attempt + 1))
        if [ "$attempt" -le "$MAX_ATTEMPTS" ]; then
            sleep "$RETRY_DELAY"
        fi
    done
    MISSING="${MISSING}${wanted}"
}

# Moves the wanted targets out of the work directory, if all of them exist.
move_into_place() {
    for target in $wanted; do
        if ! is_present "${WORK_DIR}/step/${target}"; then
            echo "The download did not produce ${target}" >&2
            return 1
        fi
    done
    for target in $wanted; do
        mkdir -p "$(dirname "${OUTPUT_DIR}/${target}")"
        # An empty folder left by an earlier failure would otherwise become the parent.
        rmdir "${OUTPUT_DIR}/${target}" 2>/dev/null
        mv "${WORK_DIR}/step/${target}" "${OUTPUT_DIR}/${target}" || return 1
    done
}

# is_present <path>: true for a non-empty file or folder.
is_present() {
    if [ -d "$1" ]; then
        [ -n "$(ls -A "$1")" ]
    else
        [ -s "$1" ]
    fi
}

# Prints the targets that could not be downloaded. Fails if there are any.
report_missing() {
    if [ -z "$MISSING" ]; then
        echo "Done. Everything is in ${OUTPUT_DIR}."
        return 0
    fi
    echo "" >&2
    echo "ERROR: these downloads failed and are missing from ${OUTPUT_DIR}:" >&2
    for target in $MISSING; do
        echo "  - ${target}" >&2
    done
    echo "The errors are shown above. Run the script again to retry only these." >&2
    return 1
}

# fetch <url> <file> [curl options...]: fails on HTTP errors and stalled transfers.
# An interrupted transfer is resumed where it stopped, because some servers
# reset long transfers at about the same point every time.
fetch() {
    url="$1"
    file="$2"
    shift 2
    fetch_try=1
    while :; do
        curl -fL --progress-bar --connect-timeout 30 --speed-limit 1 --speed-time 60 -C - "$@" -o "$file" "$url" && return 0
        fetch_status=$?
        if [ "$fetch_status" -eq "$CURL_HTTP_ERROR" ] || [ "$fetch_try" -ge "$FETCH_ATTEMPTS" ]; then
            return "$fetch_status"
        fi
        echo "Transfer of ${file} interrupted (curl exit status ${fetch_status}), resuming (${fetch_try}/${FETCH_ATTEMPTS})" >&2
        fetch_try=$((fetch_try + 1))
        sleep "$RETRY_DELAY"
    done
}

# extract_zip [unzip options...] <zip> [members...]: unzip, where status 1 is only a warning.
extract_zip() {
    unzip -q -o "$@" || [ $? -eq 1 ]
}

# clone_github <owner/repo> <folder>
clone_github() {
    git clone --depth 1 "https://github.com/$1.git" "$2"
    rm -rf "$2/.git"
}

# clone_github_folder <owner/repo> <folder> <path in repo>: top-level files plus one path.
clone_github_folder() {
    git clone --depth 1 --filter=blob:none --sparse "https://github.com/$1.git" "$2"
    git -C "$2" sparse-checkout set "$3"
    rm -rf "$2/.git"
}
