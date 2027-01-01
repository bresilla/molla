#!/usr/bin/env bash
# Runs `cargo test ... -- --ignored ...` given as arguments and fails when no test ran.
# GAPS holds the names of known gaps, which are skipped; T names the test file.
set -uo pipefail

LOG=$(mktemp)
trap 'rm -f "$LOG"' EXIT

skips=()
for gap in ${GAPS:-}; do skips+=(--skip "$gap"); done

"$@" ${skips[@]+"${skips[@]}"} | tee "$LOG" || exit $?

ran=$(grep -oE '[0-9]+ passed; [0-9]+ failed' "$LOG" | awk '{ n += $1 + $3 } END { print n + 0 }')
[ "$ran" -gt 0 ] && exit 0

matched=$("$@" --list 2>/dev/null | sed -n 's/: test$//p')
known=0
for gap in ${GAPS:-}; do
    if grep -qF -- "$gap" <<< "$matched"; then
        echo "skipped as a known gap: $gap" >&2
        known=1
    fi
done
[ $known = 1 ] || echo "no GPU test matched T=${T:-}" >&2
exit 1
