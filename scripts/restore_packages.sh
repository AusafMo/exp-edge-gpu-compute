#!/usr/bin/env bash
set -euo pipefail

# Re-enables / restores any package listed in bench/removed_packages.txt (or passed as args)
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ADB="$PROJECT_DIR/tools/platform-tools/adb"
REMOVED_LOG="$PROJECT_DIR/bench/removed_packages.txt"

if [[ $# -gt 0 ]]; then
    TARGETS=("$@")
elif [[ -f "$REMOVED_LOG" ]]; then
    mapfile -t TARGETS < "$REMOVED_LOG"
else
    echo "Usage: $0 [package.name ...]"
    exit 1
fi

for pkg in "${TARGETS[@]}"; do
    [[ -z "$pkg" ]] && continue
    echo "Restoring $pkg ..."
    "$ADB" shell "cmd package install-existing $pkg" || true
    "$ADB" shell "pm enable $pkg" || true
done
