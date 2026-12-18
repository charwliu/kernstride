#!/bin/sh
# Two workers share expert weights, but keep independent output and state.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
checker=$(dirname "$0")/audit_logits.py
exe=$(cd "$1" && pwd)/kernstride
model=$(cd "$2" && pwd)
work=$(mktemp -d "${TMPDIR:?}/ks-expert-share.XXXXXX")
export KERNSTRIDE_HOME=$work KERNSTRIDE_HOST=127.0.0.1:${KS_TEST_PORT:-31626}
export KS_VISION_AUDIT_BY_SLOT=1 KS_VISION_AUDIT=1 KS_VISION_AUDIT_DIR=$work
unset KERNSTRIDE_API_KEY
server=
trap 'status=$?; if [ -n "$server" ]; then kill "$server" 2>/dev/null || :; wait "$server" || :; fi; if [ "$status" != 0 ]; then tail -16 "$work/log"; fi; rm -rf "$work"' EXIT
printf 'FROM "%s"\nPARAMETER num_ctx 2048\n' "$model" >"$work/Modelfile"
"$exe" create test -f "$work/Modelfile"
case "$(plutil -extract descriptor.bits raw "$work/model-test.json")" in
    4) pool=17280 ;;
    8) pool=32640 ;;
    *) exit 2 ;;
esac
"$exe" serve --sessions 2 --cache-ram-mib 0 --expert-cache-mib "$pool" --overlap >"$work/log" 2>&1 &
server=$!
until grep -q 'KernStride http' "$work/log"; do kill -0 "$server"; sleep .1; done
request() {
    curl -fsS --max-time 300 -H "X-KernStride-Session: $1" -H 'Content-Type: application/json' \
        --data '{"model":"test","input":"请用一段简单的话介绍一下中国的万里长城。","temperature":0,"max_output_tokens":16}' \
        "http://$KERNSTRIDE_HOST/v1/responses" >"$work/$1.json"
}
request red &
red=$!
request blue &
blue=$!
wait "$red"
wait "$blue"
"$exe" ps --json >"$work/stats"
hits=0
for slot in 0 1; do
    count=$(plutil -extract "sessions.$slot.expert_cross_session_hits" raw "$work/stats")
    hits=$((hits+count))
done
test "$hits" -gt 0
python3 "$checker" "$work/log" 0 16 "$work/output.0.f32" "$work/output.1.f32"
cmp "$work/output.0.f32" "$work/output.1.f32"
for session in red blue; do
    plutil -extract output.0.content.0.text raw "$work/$session.json" >"$work/$session.txt"
done
cmp "$work/red.txt" "$work/blue.txt"
echo "Shared expert hits $hits, text and logits identical"
