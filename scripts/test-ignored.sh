#!/usr/bin/env bash
# Runs every ignored test of the workspace, each in its own process, discovered from
# the test binaries themselves (`--ignored --list`).
#
#   MODE=build  builds the test binaries of every member and writes PLAN
#   MODE=run    runs the tests of PLAN not yet in OUT and appends their results
#   MODE=all    both (default)
#
# OUT holds one line per test: id, seconds, result (pass, skipped, fail, timeout), cause.
# A passing test that prints "skipping: <reason>" counts as skipped.
# A run skips ids already in OUT, so an interrupted run resumes where it stopped.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${IGNORED_DIR:-$ROOT/target/ignored}
PLAN=${PLAN:-$DIR/plan.tsv}
OUT=${OUT:-$DIR/results.tsv}
LOGS=${LOGS:-$DIR/logs}
MODE=${MODE:-all}
CARGO=${CARGO:-cargo}
RUN_WITH=${RUN_WITH:-}
RELEASE=${RELEASE:-}
CRATES=${CRATES:-}
FEATURE_ORDER=${FEATURE_ORDER:-gpu gpu,resource-counters gpu,lazy-paired-drift gpu,native-lazy-geometry-drift gpu,resource-counters,native-geometry-drift gpu,russell}
FEATURE_SETS=${FEATURE_SETS:-$FEATURE_ORDER}
TIMEOUT=${TIMEOUT:-600}
TIMEOUTS=${TIMEOUTS:-}
BUDGET=${BUDGET:-0}
FIRST=${FIRST:-}
MATCH=${MATCH:-}
SKIP_PATTERN='(skipping|skipped)( [^:—]{0,40})?(:| —)'
SKIPPED=${SKIPPED:-$SKIP_PATTERN}

mkdir -p "$DIR" "$LOGS"

# Workspace members as "name<TAB>directory".
members() {
    sed -n '/^members = \[/,/^\]/p' "$ROOT/Cargo.toml" | grep -o '"[^"]*"' | tr -d '"' |
        while read -r path; do
            name=$(sed -n 's/^name = "\(.*\)"/\1/p' "$ROOT/$path/Cargo.toml" | head -1)
            if [ -z "$CRATES" ] || [[ " $CRATES " == *" $name "* ]]; then
                printf '%s\t%s\n' "$name" "$ROOT/$path"
            fi
        done
}

# Builds each member's test targets once per FEATURE_SETS entry, reduced to the features the
# member defines, and lists their ignored tests with the feature set of their binary and the
# rank of that set in FEATURE_ORDER. Lines of a rebuilt crate and set are replaced, all
# others kept, so one feature set at a time can be added to an existing plan.
build() {
    local profile=${RELEASE:+--release}
    touch "$PLAN"
    : > "$PLAN.new"
    : > "$PLAN.built"
    while IFS=$'\t' read -r crate dir; do
        local sets=() ranks=()
        for set in $FEATURE_SETS; do
            local kept="" rank=0 known=0
            for feature in ${set//,/ }; do
                grep -q "^$feature *=" "$dir/Cargo.toml" && kept="$kept,$feature"
            done
            kept=${kept#,}
            for other in ${sets[@]+"${sets[@]}"}; do [ "$other" == "$kept" ] && known=1; done
            [ $known = 1 ] && continue
            for order in $FEATURE_ORDER; do
                [ "$order" == "$set" ] && break
                rank=$((rank + 1))
            done
            sets+=("$kept")
            ranks+=("$rank")
        done
        for i in "${!sets[@]}"; do
            local features=${sets[$i]} rank=${ranks[$i]}
            local log="$DIR/build.$crate.${features:-default}.log"
            if ! (cd "$ROOT" && $CARGO test $profile -p "$crate" ${features:+--features "$features"} --tests --no-run) > "$log" 2>&1; then
                echo "build failed: $crate [${features:-default}] (see $log)" >&2
                continue
            fi
            printf '%s\t%s\n' "$crate" "${features:-default}" >> "$PLAN.built"
            grep -E '^ +Executable ' "$log" | sed -E 's/^ +Executable (unittests )?([^ ]+) \(([^)]+)\)$/\2\t\3/' |
                while IFS=$'\t' read -r source binary; do
                    local target
                    case "$source" in
                        src/lib.rs) target=lib ;;
                        src/main.rs) target=bin ;;
                        src/bin/*) target="bin-$(basename "$source" .rs)" ;;
                        *) target=$(basename "$source" .rs) ;;
                    esac
                    [[ "$binary" == /* ]] || binary="$ROOT/$binary"
                    (cd "$dir" && "$binary" --ignored --list --format terse 2>/dev/null) |
                        sed -n 's/: test$//p' |
                        while read -r test; do
                            printf '%s/%s::%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$crate" "$target" "$test" \
                                "$crate" "$dir" "$binary" "$test" "${features:-default}" "$rank"
                        done >> "$PLAN.new"
                done
        done
    done < <(members)
    awk -F'\t' 'FILENAME == ARGV[1] { built[$1 FS $2] = 1; next }
        FILENAME == ARGV[2] { if (!(($2 FS $6) in built)) print; next } { print }' \
        "$PLAN.built" "$PLAN" "$PLAN.new" > "$PLAN.merged"
    mv "$PLAN.merged" "$PLAN"
    rm -f "$PLAN.new" "$PLAN.built"
    echo "planned $(cut -f1 "$PLAN" | sort -u | wc -l) ignored tests in $PLAN ($(wc -l < "$PLAN") builds of them)"
}

# Seconds allowed for a test id: the longest TIMEOUTS entry whose prefix matches, else TIMEOUT.
allowed() {
    local id=$1 best="" seconds=$TIMEOUT
    for entry in $TIMEOUTS; do
        local prefix=${entry%=*}
        if [[ "$id" == "$prefix"* ]] && [ ${#prefix} -gt ${#best} ]; then
            best=$prefix
            seconds=${entry#*=}
        fi
    done
    echo "$seconds"
}

# Runs the planned tests not yet in OUT, FIRST ids first, until BUDGET seconds would be exceeded.
run() {
    [ -f "$PLAN" ] || { echo "no plan at $PLAN; run MODE=build first" >&2; exit 1; }
    touch "$OUT"
    declare -A seen
    while IFS=$'\t' read -r id _; do seen[$id]=1; done < "$OUT"
    local ordered="$DIR/order.tsv" unique="$DIR/unique.tsv"
    awk -F'\t' '{ rank = $7 == "" ? 0 : $7 + 0 }
        !($1 in best) { ids[++n] = $1 }
        !($1 in best) || rank < best[$1] { best[$1] = rank; line[$1] = $0 }
        END { for (i = 1; i <= n; i++) print line[ids[i]] }' "$PLAN" > "$unique"
    {
        if [ -n "$FIRST" ] && [ -f "$FIRST" ]; then
            awk -F'\t' 'NR == FNR { first[$1] = 1; next } $1 in first' "$FIRST" "$unique"
            awk -F'\t' 'NR == FNR { first[$1] = 1; next } !($1 in first)' "$FIRST" "$unique"
        else
            cat "$unique"
        fi
    } > "$ordered"
    local begin=$SECONDS ran=0
    while IFS=$'\t' read -r id crate dir binary test features _; do
        [ -n "${seen[$id]:-}" ] && continue
        [ -n "$MATCH" ] && [[ "$id" != *"$MATCH"* ]] && continue
        local seconds
        seconds=$(allowed "$id")
        if [ "$BUDGET" -gt 0 ] && [ $((SECONDS - begin + seconds)) -gt "$BUDGET" ]; then
            echo "budget reached after $ran tests"
            break
        fi
        local log="$LOGS/${id//[\/:]/_}.log" start rc
        start=$(date +%s.%N)
        (cd "$dir" && CARGO_MANIFEST_DIR="$dir" timeout --kill-after=10s "$seconds" $RUN_WITH "$binary" \
            --ignored --exact "$test" --test-threads=1 --nocapture) > "$log" 2>&1 < /dev/null
        rc=$?
        local took result cause=""
        took=$(echo "$(date +%s.%N) $start" | awk '{ printf "%.1f", $1 - $2 }')
        case $rc in
            0)
                result=pass
                cause=$(grep -m1 -oE "$SKIPPED.*" "$log" | tr '\t' ' ' | cut -c1-200)
                [ -n "$cause" ] && result=skipped
                ;;
            124 | 137) result=timeout; cause="no result after ${seconds} s" ;;
            *)
                result=fail
                cause=$(grep -m1 -A1 'panicked at' "$log" | tail -1 | tr '\t' ' ' | cut -c1-200)
                [ -z "$cause" ] && cause=$(grep -m1 -iE 'error' "$log" | tr '\t' ' ' | cut -c1-200)
                [ -z "$cause" ] && cause="exit $rc"
                ;;
        esac
        grep -q 'running on software adapter' "$log" && cause="software adapter; $cause"
        printf '%s\t%s\t%s\t%s\n' "$id" "$took" "$result" "$cause" >> "$OUT"
        ran=$((ran + 1))
    done < "$ordered"
    echo "results: $(grep -c . "$OUT") of $(wc -l < "$unique") planned;" \
        "$(for result in pass skipped fail timeout; do printf '%s %s, ' $result "$(awk -F'\t' -v r=$result '$3 == r' "$OUT" | wc -l)"; done | sed 's/, $//')"
}

case $MODE in
    build) build ;;
    run) run ;;
    all) build && run ;;
    *) echo "MODE must be build, run or all" >&2; exit 2 ;;
esac
