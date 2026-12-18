#!/bin/sh
# Run with a local oQ4e or 8bit snapshot containing both MTP and dflash2/.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
checker=$(dirname "$0")/audit_logits.py
exe=$(cd "$1" && pwd)/kernstride
model=$(cd "$2" && pwd)
work=$(mktemp -d "${TMPDIR:?set TMPDIR}/ks-experts.XXXXXX")
server=
stop() {
    if [ -n "$server" ]; then
        kill "$server" 2>/dev/null || true
        wait "$server" || true
        server=
    fi
}
trap 'stop; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM
export KERNSTRIDE_HOME="$work" KERNSTRIDE_HOST="127.0.0.1:${KS_TEST_PORT:-31489}"
unset KERNSTRIDE_API_KEY KS_VISION_AUDIT_BY_SLOT
tokens=${KS_TEST_TOKENS:-1024}
case $tokens in 1024) context=2048 ;; 2052) context=4096 ;; 131060) context=131072 ;; *) exit 2 ;; esac
printf 'FROM "%s"\nPARAMETER num_ctx %s\n' "$model" "$context" >"$work/Modelfile"
"$exe" create test -f "$work/Modelfile"
awk -v n="$tokens" 'BEGIN {printf "{\"model\":\"test\",\"input\":\"";for(i=0;i<n-10;i++)printf " A";print "\",\"temperature\":0,\"max_output_tokens\":12}"}' >"$work/input"
bits=$(plutil -extract descriptor.bits raw "$work/model-test.json")
case "$bits" in
    4) layer=432 ;;
    8) layer=816 ;;
    *) exit 2 ;;
esac
pool=${KS_TEST_POOL_MIB:-$layer}
slots=$((pool * 256 / layer))
test "$slots" -ge 8
export KS_VISION_AUDIT=1
run() {
    variant=$1
    out="$work/$mode-$rows-$order-$variant"
    mkdir "$out"
    export KS_VISION_AUDIT_DIR="$out"
    set -- --sessions 1 --cache-ram-mib 0
    if [ "$mode" != native ]; then set -- "$@" "--$mode"; fi
    if [ "$mode" = dflash2 ]; then set -- "$@" --verify-rows "$rows"; fi
    # Use identical prefill boundaries for resident and streamed comparisons.
    if [ "$slots" -lt 256 ]; then set -- "$@" --prefill-rows "$((slots/8))"; fi
    if [ "$variant" != full ]; then
        set -- "$@" --expert-cache-mib "$pool"
        if [ "${KS_TEST_PIPELINE:-0}" = 1 ]; then set -- "$@" --expert-pipeline; fi
        if [ -n "${KS_TEST_PACK_DIR:-}" ]; then set -- "$@" --expert-pack-dir "$KS_TEST_PACK_DIR"; fi
        if [ -n "${KS_TEST_MEMORY_MIB:-}" ]; then set -- "$@" --memory-mib "$KS_TEST_MEMORY_MIB"; fi
    fi
    if [ "$variant" = overlap ]; then set -- "$@" --overlap; fi
    "$exe" serve "$@" >"$out/log" 2>&1 &
    server=$!
    until grep -q 'KernStride http' "$out/log"; do
        kill -0 "$server" || { tail "$out/log"; exit 1; }
        sleep .1
    done
    for trial in cold hot; do
        offset=$(wc -c <"$out/log")
        curl -fsS --max-time 3600 -H 'Content-Type: application/json' --data-binary "@$work/input" \
            "http://$KERNSTRIDE_HOST/v1/responses" >"$out/response" || { tail "$out/log"; exit 1; }
        "$exe" ps --json >"$out/$trial.stats"
        grep '^test input ' "$out/log" | tail -1 | grep -Eq "^test input $tokens cached 0 output 12 response_id=resp_[0-9a-f]{32} request_id=req_[0-9a-f]{32}$"
        test "$(plutil -extract usage.input_tokens_details.cached_tokens raw "$out/response")" = 0
        expected_rows=12
        if [ "$trial" = hot ]; then expected_rows=24; fi
        test "$(grep -c '^audit token=' "$out/log")" -eq "$expected_rows"
        grep '^audit token=' "$out/log" | tail -12 >"$out/$trial.positions"
        test "$(wc -l <"$out/$trial.positions")" -eq 12
        if [ "$mode" != native ]; then
            grep '^decode=' "$out/log" | tail -1 | grep -Eq "^decode=$mode verified=[1-9][0-9]* rounds=[1-9][0-9]* request_id=req_[0-9a-f]{32}$"
        fi
        if [ "$mode" = mtp ]; then
            # A paired trace can match every token and still miss the production tree.
            details=usage.output_tokens_details
            test "$(plutil -extract "$details.max_physical_rows" raw "$out/response")" = 3
            test "$(plutil -extract "$details.max_valid_rows" raw "$out/response")" = 3
            proposed=$(plutil -extract "$details.draft_tokens" raw "$out/response")
            accepted=$(plutil -extract "$details.accepted_draft_tokens" raw "$out/response")
            rejected=$(plutil -extract "$details.rejected_draft_tokens" raw "$out/response")
            test "$proposed" -eq "$((accepted + rejected))"
            rounds=$(plutil -extract "$details.verification_batches" raw "$out/response")
            grep '^audit round=' "$out/log" | tail -n "$rounds" >"$out/$trial.tree"
            grep -Eq 'valid=3 parents=0,0,[01], .*physical=3 depth=[12]$' "$out/$trial.tree"
            if [ "$variant" = full ] && [ "$trial" = cold ] && [ "$order" = forward ]; then
                cp "$out/$trial.tree" "$ref.tree"
            fi
            cmp "$ref.tree" "$out/$trial.tree"
        fi
        if [ "$mode" = dflash2 ]; then
            grep '^proposed=' "$out/log" | tail -1 | grep -Eq " tree_rows=$rows request_id=req_[0-9a-f]{32}$"
        fi
        plutil -extract status raw "$out/response" >>"$out/$trial.positions"
        python3 "$checker" "$out/log" "$offset" 12 "$out/output.f32"
        mv "$out/output.f32" "$out/$trial.f32"
        if [ "$variant" = full ] && [ "$trial" = cold ] && [ "$order" = forward ]; then
            cp "$out/$trial.f32" "$ref.f32"
            cp "$out/$trial.positions" "$ref.positions"
        fi
        cmp "$ref.positions" "$out/$trial.positions"
        cmp "$ref.f32" "$out/$trial.f32"
        cmp "$work/native-0.positions" "$out/$trial.positions"
        cmp "$work/native-0.f32" "$out/$trial.f32"
        printf '%s rows=%s %s %s %s ' "$mode" "$rows" "$order" "$variant" "$trial"
        if [ "$variant" != full ]; then
            for metric in expert_hits expert_misses expert_evictions expert_packed_planes expert_read_bytes expert_worker_disk_bytes expert_disk_unavailable expert_load_ns expert_wait_ns expert_independent_gpu_ns expert_overlap_ns expert_gpu_unavailable; do
                value=$(plutil -extract "sessions.0.$metric" raw "$out/$trial.stats")
                if [ "$trial" = hot ]; then
                    prev=$(plutil -extract "sessions.0.$metric" raw "$out/cold.stats")
                    value=$((value-prev))
                fi
                printf '%s=%s ' "$metric" "$value"
                if [ "$metric" = expert_misses ] && [ "$trial" = cold ]; then test "$value" -gt 0; fi
            done
        fi
        grep -E '^worker_(first_token|decode)_ms' "$out/log" | tail -2 | tr '\n' ' '
        grep '^execution_ms ' "$out/log" | tail -1
    done
    stop
}
mode=native rows=0 order=forward ref="$work/native-0"
run full
for mode in ${KS_TEST_MODES:-native mtp dflash2}; do
    case "$mode" in native|mtp|dflash2) ;; *) exit 2 ;; esac
    widths=0
    if [ "$mode" = dflash2 ]; then widths=${KS_TEST_ROWS:-4 8 16}; fi
    for rows in $widths; do
        ref="$work/$mode-$rows"
        order=forward
        if [ "$mode" != native ]; then run full; fi
        for variant in serial overlap; do run "$variant"; done
        if [ "${KS_TEST_REVERSE:-0}" = 1 ]; then
            order=reverse
            for variant in overlap serial full; do run "$variant"; done
        fi
    done
done
