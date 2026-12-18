#!/bin/sh
# Requires an isolated -DKS_TEST_EXPERT_IO=ON build. The fixture never writes a shard.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
checker=$(dirname "$0")/audit_logits.py
exe=$(cd "$1" && pwd)/kernstride
model=$(cd "$2" && pwd)
work=$(mktemp -d "${TMPDIR:?}/ks-expert-fault.XXXXXX")
export KERNSTRIDE_HOME=$work KERNSTRIDE_HOST=127.0.0.1:${KS_TEST_PORT:-31625}
export KS_TEST_SHORT_EXPERT_READ="$work/trigger" KS_VISION_AUDIT=1 KS_VISION_AUDIT_DIR=$work
unset KERNSTRIDE_API_KEY KS_VISION_AUDIT_BY_SLOT
server=
trap 'status=$?; if [ -n "$server" ]; then kill "$server" 2>/dev/null || :; wait "$server" || :; fi; if [ "$status" != 0 ]; then tail -16 "$work/log"; fi; rm -rf "$work"' EXIT
printf 'FROM "%s"\nPARAMETER num_ctx 2048\n' "$model" >"$work/Modelfile"
"$exe" create test -f "$work/Modelfile"
"$exe" serve --sessions 1 --cache-ram-mib 512 --expert-cache-mib 816 --overlap >"$work/log" 2>&1 &
server=$!
until grep -q 'KernStride http' "$work/log"; do kill -0 "$server"; sleep .1; done
request() {
    curl -sS --max-time 360 -o "$work/result" -w '%{http_code}' -H 'Content-Type: application/json' \
        --data '{"model":"test","input":" A A A A A A A A A A A A A A A A A A A A A A A A","max_output_tokens":4}' \
        "http://$KERNSTRIDE_HOST/v1/responses"
}
# A different clean prompt avoids priming a reusable prefix for the failure.
curl -fsS --max-time 360 -H 'Content-Type: application/json' --data '{"model":"test","input":"Hello","max_output_tokens":1}' \
    "http://$KERNSTRIDE_HOST/v1/responses" >"$work/warm"
mv "$work/output.f32" "$work/warm.f32"
"$exe" ps --json >"$work/before"
: >"$KS_TEST_SHORT_EXPERT_READ"
test "$(request)" = 503
grep -q 'expert EOF fixture layer=20' "$work/log"
grep -q 'worker_execution_failed' "$work/result"
test ! -s "$work/output.f32"
rm -f "$work/output.f32" "$KS_TEST_SHORT_EXPERT_READ"
"$exe" ps --json >"$work/failed"
test "$(plutil -extract sessions.0.phase raw "$work/failed")" = failed
test "$(plutil -extract sessions.0.position raw "$work/failed")" = 0
test "$(plutil -extract sessions.0.generation raw "$work/failed")" -gt "$(plutil -extract sessions.0.generation raw "$work/before")"
offset=$(wc -c <"$work/log")
test "$(request)" = 200
python3 "$checker" "$work/log" "$offset" 4 "$work/output.f32"
test "$(plutil -extract usage.input_tokens_details.cached_tokens raw "$work/result")" = 0
mv "$work/output.f32" "$work/recovered.f32"
"$exe" clear-cache
offset=$(wc -c <"$work/log")
test "$(request)" = 200
python3 "$checker" "$work/log" "$offset" 4 "$work/output.f32"
cmp "$work/recovered.f32" "$work/output.f32"
echo 'Layer 20 short read discarded the generation, no bad prefix, recovered logits identical'
