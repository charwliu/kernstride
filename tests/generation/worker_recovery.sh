#!/bin/sh
# Isolate the service and target only its own single resident child.
set -eu
umask 077
exe=$(cd "$1" && pwd)/kernstride
model=$(cd "$2" && pwd)
work=$(mktemp -d "${TMPDIR:?}/ks-recovery.XXXXXX")
export KERNSTRIDE_HOME=$work KERNSTRIDE_HOST=127.0.0.1:${KS_TEST_PORT:-31509}
unset KERNSTRIDE_API_KEY KS_VISION_AUDIT_DIR
server=
trap 'status=$?; if [ -n "$server" ]; then kill "$server" 2>/dev/null || :; wait "$server" || :; fi; if [ "$status" != 0 ]; then tail -25 "$work/log"; fi; rm -rf "$work"' EXIT
printf 'FROM "%s"\nPARAMETER num_ctx 2048\n' "$model" >"$work/Modelfile"
"$exe" create test -f "$work/Modelfile"
"$exe" serve --sessions 1 --warmup-all --cache-ram-mib 0 --expert-cache-mib 816 >"$work/log" 2>&1 &
server=$!
await_match() {
    for i in $(seq 1 6000); do
        grep -q "$1" "$2" && return 0
        kill -0 "$server"
        sleep .04
    done
    return 1
}
interrupt_worker() {
    pid=$(ps -A -o pid=,ppid=,command= | awk -v p="$server" -v exe="$exe" '$2==p && $3==exe && $4=="--resident-worker" {print $1}')
    test -n "$pid"
    kill -KILL "$pid"
}
await_match 'KernStride http' "$work/log"
request() {
    curl -sSN -D "$work/headers" --max-time 300 -H 'Content-Type: application/json' --data "$1" "http://$KERNSTRIDE_HOST/v1/responses"
}
prompt=$(awk 'BEGIN {for(i=0;i<1014;i++) printf " A"}')
request "{\"model\":\"test\",\"input\":\"$prompt\",\"max_output_tokens\":1}" >"$work/result" &
client=$!
await_match '^prefix ' "$work/log"
interrupt_worker
wait "$client"
request_id() {
    awk 'tolower($1)=="x-request-id:" {gsub(/\r/,"",$2); print $2}' "$work/headers"
}
first_id=$(request_id)
echo "$first_id" | grep -Eq '^req_[0-9a-f]{32}$'
if [ "${KS_VISION_AUDIT+x}" = x ]; then
    grep -q '^HTTP/1.1 503 ' "$work/headers"
    grep -q '"error"' "$work/result"
    grep -q "^request failed .*request_id=$first_id" "$work/log"
    if grep -q '^prefill recovery ' "$work/log"; then exit 1; fi
    echo 'Logit audit failed without prefill replay'
    exit 0
fi
grep -q '^HTTP/1.1 200 ' "$work/headers"
grep -q '"output"' "$work/result"
await_match "^execution_ms .*request_id=$first_id" "$work/log"
for stage in session cache prefix worker_first_token_ms worker_decode_ms 'decode=native' execution_ms 'prefill recovery' 'test input'; do
    grep -q "^$stage .*request_id=$first_id" "$work/log"
done
test "$(grep -c "^session .*request_id=$first_id" "$work/log")" = 2
request '{"model":"test","input":"请依次列出一到一百。","stream":true,"max_output_tokens":128}' >"$work/stream" &
client=$!
await_match '^event: response.output_text.delta' "$work/stream"
interrupt_worker
wait "$client"
second_id=$(request_id)
test "$second_id" != "$first_id"
grep -q "^request failed .*request_id=$second_id" "$work/log"
python3 - "$work/stream" <<'PYTHON'
import json, sys
with open(sys.argv[1]) as stream:
    events = [json.loads(line[6:]) for line in stream if line.startswith("data: ")]
assert [e["sequence_number"] for e in events] == list(range(len(events)))
assert events[0]["type"] == "response.created"
assert [e["type"] for e in events if e["type"] in
        ("response.failed", "response.completed", "response.incomplete")] == ["response.failed"]
assert events[-1]["type"] == "response.failed"
first, last = events[0]["response"], events[-1]["response"]
assert all(first[k] == last[k] for k in ("id", "model", "created_at"))
assert last["status"] == "failed" and last["error"]["message"]
assert last["error"]["code"] == "worker_exit" and last["error"]["type"] == "server_error", last["error"]
text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
assert text and last["output"][0]["content"][0]["text"] == text
PYTHON
test "$(grep -c '^event: response.created' "$work/stream")" = 1
test "$(grep -c '^prefill recovery ' "$work/log")" = 1
grep -E '^warmup_pipelines|^prefill recovery' "$work/log"
"$exe" ps --json > "$work/status"
python3 - "$work/status" <<'PYTHON'
import json, sys
with open(sys.argv[1]) as status:
    slot, = json.load(status)["sessions"]
assert slot["phase"] == "failed" and slot["identity"], slot
assert slot["failure"] == "decode" and slot["command"] == "select", slot
assert slot["batch_width"] == 1 and slot["failure_code"] == "worker_exit", slot
PYTHON
grep -q "^worker failure .*stage=prefill .*request_id=$first_id" "$work/log"
echo 'Recovered once before publication, failed without replay after publication'
