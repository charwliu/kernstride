#!/bin/sh
# Same checkpoint, prompt and persistent cache across worker restarts.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
checker=$(dirname "$0")/audit_logits.py
exe="$1/kernstride"
id=${2:-Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16}
work=$(mktemp -d "${TMPDIR:?}/ks-kv.XXXXXX")
export KERNSTRIDE_HOME="$work" KERNSTRIDE_HOST="127.0.0.1:${KS_TEST_PORT:-31893}" HF_HUB_OFFLINE=1
unset KERNSTRIDE_API_KEY KS_VISION_AUDIT_BY_SLOT
pid=
stop() {
    if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; pid=; fi
}
trap 'stop; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM
printf 'FROM %s\nPARAMETER num_ctx 4096\n' "$id" >"$work/Modelfile"
"$exe" create test -f "$work/Modelfile"
export KS_VISION_AUDIT=1 KS_VISION_AUDIT_DIR="$work"
for kv in bf16 int8 int8; do
    "$exe" serve --sessions 1 --kv-format "$kv" --cache-ssd-mib 512 >"$work/log" 2>&1 &
    pid=$!
    until grep -q 'KernStride http' "$work/log"; do
        kill -0 "$pid" || { tail "$work/log"; exit 1; }
        sleep .2
    done
    test "$("$exe" ps --json | plutil -extract kv_format raw -)" = "$kv"
    curl -fsS -H 'Content-Type: application/json' --data '{"model":"test","input":"Repeat this sentence exactly as written. This sentence should contain enough tokens to create a persistent prefix for the next run.","max_output_tokens":8,"temperature":0}' "http://$KERNSTRIDE_HOST/v1/responses" >"$work/out" || { tail "$work/log"; exit 1; }
    cached=$(plutil -extract usage.input_tokens_details.cached_tokens raw "$work/out")
    echo "kv=$kv cached=$cached"
    count=$(plutil -extract usage.output_tokens raw "$work/out")
    test "$count" -gt 0
    python3 "$checker" "$work/log" 0 "$count" "$work/output.f32"
    if test -f "$work/$kv.f32"; then
        inputs=$(plutil -extract usage.input_tokens raw "$work/out")
        test "$cached" -eq $((inputs - 1))
        cmp "$work/output.f32" "$work/$kv.f32"
    else
        test "$cached" -eq 0
        mv "$work/output.f32" "$work/$kv.f32"
    fi
    stop
done
if cmp -s "$work/int8.f32" "$work/bf16.f32"; then exit 1; fi
