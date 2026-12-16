#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif command -v python >/dev/null 2>&1; then
  PY=python
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  echo "python not found; set PYTHON to the interpreter to use" >&2
  exit 127
fi

LOG="${TEST_LOG:-tests/test_history.log}"
mkdir -p "$(dirname "$LOG")"
timestamp="$(date '+%Y-%m-%d %H:%M:%S%z')"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT

set +e
"$PY" -m unittest -v tests.test_lajepa 2>&1 | tee "$tmp"
status=${PIPESTATUS[0]}
set -e

summary="$(grep -E '^(Ran |OK|FAILED)' "$tmp" | tr '\n' ' ' || true)"
printf '%s | exit=%s | %s\n' "$timestamp" "$status" "$summary" >> "$LOG"
exit "$status"
