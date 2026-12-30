# Sourced by the Bash launchers before they change directories.
AUTOMATION_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(CDPATH= cd -- "$AUTOMATION_DIR/../.." && pwd -P)"
NOTES_DIR="${NANOCHAT_NOTES_DIR:-$REPO_DIR/dev-ignore/automation}"
if [[ "$NOTES_DIR" != /* ]]; then
    echo "NANOCHAT_NOTES_DIR must be an absolute path" >&2
    exit 2
fi
if [[ "${1:-}" == --print-paths ]]; then
    printf '%s\n' "$REPO_DIR" "$AUTOMATION_DIR" "$NOTES_DIR"
    exit 0
fi
