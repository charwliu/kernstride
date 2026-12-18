#!/bin/sh
# Repeat one greedy token with and without logit auditing.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
checker=$(dirname "$0")/audit_logits.py
exe="$1/kernstride"
id=${2:-Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16}
work=$(mktemp -d "${TMPDIR:?}/ks-prefix.XXXXXX")
export KERNSTRIDE_HOME="$work" KERNSTRIDE_HOST="127.0.0.1:${KS_TEST_PORT:-31948}" HF_HUB_OFFLINE=1
unset KERNSTRIDE_API_KEY
pid=
stop() {
    if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; pid=; fi
}
trap 'rc=$?; stop; if [ "$rc" != 0 ]; then tail -30 "$work/log"; fi; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM
printf 'FROM "%s"\nPARAMETER num_ctx 4096\n' "$id" >"$work/Modelfile"
"$exe" create test -f "$work/Modelfile"
unset KS_VISION_AUDIT KS_VISION_AUDIT_DIR KS_VISION_AUDIT_BY_SLOT
for mode in ${KS_TEST_PREFIX_MODES:-live cold ram ssd}; do
    ram=0 disk=0
    case "$mode" in
        ram) ram=512 ;;
        ssd) disk=512 ;;
    esac
    unset KS_VISION_AUDIT KS_VISION_AUDIT_DIR KS_VISION_AUDIT_BY_SLOT
    audit_file="$work/output.f32"
    if [ "$mode" != live ]; then export KS_VISION_AUDIT=1 KS_VISION_AUDIT_DIR="$work"; fi
    # These legacy audit flags are presence-based, including a literal zero.
    if [ "$mode" = ram ]; then
        export KS_VISION_AUDIT=0 KS_VISION_AUDIT_BY_SLOT=0
        audit_file="$work/output.0.f32"
    fi
    "$exe" serve --video --sessions 1 --cache-ram-mib "$ram" --cache-ssd-mib "$disk" >"$work/log" 2>&1 &
    pid=$!
    until grep -q 'KernStride http' "$work/log"; do kill -0 "$pid"; sleep .2; done
    runs="first second"
    if [ "$mode" = ssd ]; then
        runs="first second incompatible repaired"
        python3 - "$KERNSTRIDE_HOST" <<'PYTHON'
import http.client, json, sys

def reject(fields, param, code="invalid_request", endpoint="/v1/responses"):
    request = {"model":"test", "stream":True}
    if endpoint.endswith("completions"):
        request["messages"] = [{"role":"user", "content":"hi"}]
    else:
        request["input"] = "hi"
    request.update(fields)
    conn = http.client.HTTPConnection(sys.argv[1], timeout=120)
    conn.request("POST", endpoint, json.dumps(request), {"Content-Type":"application/json"})
    response = conn.getresponse()
    assert response.status == 400 and response.getheader("Content-Type") == "application/json", param
    error = json.load(response)["error"]
    assert (error["code"], error["param"]) == (code, param), error
    conn.close()

def media(part):
    return {"input":[{"role":"user","content":[{"type":"input_text","text":"hi"},part]}]}

reject({"text":{"verbosity":"unsupported"}}, "text.verbosity")
reject({"temperature":"bad"}, "temperature")
reject({"input":[{"role":"user","content":"hi","reasoning":{"effort":"bad"}}]}, "input[0].reasoning")
reject(media({"type":"input_image","detail":"bad"}), "input[0].content[1].detail")
reject(media({"type":"input_video","start_us":0}), "input[0].content[1].end_us",
       endpoint="/kernstride/v1/responses")
reject({"tools":[{"type":"function","name":"read","parameters":{
    "type":"object","properties":{"when":{"format":"date"}}}}]}, "tools[0].parameters.properties.when.format")
reject({"input":[{"type":"function_call","call_id":"a","name":"read","arguments":'{"x":1,"x":2}'},
                 {"type":"function_call_output","call_id":"a","output":"done"}]}, "input[0].arguments")
for count in (4097, 131073):
    reject({"max_output_tokens":count}, "max_output_tokens", "context_length_exceeded")
    for key in ("max_tokens", "max_completion_tokens"):
        reject({key:count}, key, "context_length_exceeded", "/v1/chat/completions")
PYTHON
    fi
    for run in $runs; do
        if [ "$run" = incompatible ]; then
            # Preserve the position plan and all payload digests, change one graph block name.
            python3 - "$work" <<'PYTHON'
import hashlib, json, pathlib, struct, sys
snapshot, = pathlib.Path(sys.argv[1]).rglob("*.ksp")
with snapshot.open("r+b") as file:
    length, = struct.unpack("=Q", file.read(8))
    digest = file.read(64)
    header = file.read(length)
    assert hashlib.sha256(header).hexdigest().encode() == digest
    name = json.loads(header)[4][0][0].encode()
    assert name != b"qwen4.position.v1" and name[0] != ord("!")
    changed = header.replace(b'"' + name + b'"', b'"!' + name[1:] + b'"', 1)
    assert changed != header and len(changed) == length
    file.seek(8)
    file.write(hashlib.sha256(changed).hexdigest().encode() + changed)
PYTHON
        fi
        offset=$(wc -c <"$work/log")
        curl -fsS --max-time 300 -H 'Content-Type: application/json' --data '{"model":"test","input":"Repeat this sentence exactly as written. This sentence should contain enough tokens to create a persistent prefix for the next run.","max_output_tokens":1,"temperature":0}' "http://$KERNSTRIDE_HOST/v1/responses" >"$work/out"
        cached=$(plutil -extract usage.input_tokens_details.cached_tokens raw "$work/out")
        inputs=$(plutil -extract usage.input_tokens raw "$work/out")
        expected=0
        if [ "$run" = second ] || [ "$run" = repaired ]; then
            case "$mode" in
                live) expected=$inputs ;;
                ram|ssd) expected=$((inputs-1)) ;;
            esac
        fi
        echo "$mode $run cached=$cached inputs=$inputs"
        test "$cached" -eq "$expected"
        if [ "$mode" != live ]; then
            python3 "$checker" "$work/log" "$offset" 1 "$audit_file"
            if [ -f "$work/reference" ]; then cmp "$work/reference" "$audit_file"; fi
            mv "$audit_file" "$work/reference"
        fi
        if [ "$mode" = ssd ] && [ "$expected" = 0 ]; then
            publications=1
            if [ "$run" = incompatible ]; then publications=2; fi
            for i in $(seq 1 300); do
                if [ "$(grep -c 'prefix published' "$work/log")" -ge "$publications" ]; then break; fi
                sleep .1
            done
            test "$(grep -c 'prefix published' "$work/log")" -ge "$publications"
        fi
    done
    if [ "$mode" = cold ]; then
        offset=$(wc -c <"$work/log")
        curl -fsS --max-time 300 -H 'Content-Type: application/json' --data '{"model":"test","input":"Repeat this sentence exactly as written. This sentence should contain enough tokens to create a persistent prefix for the next run.","max_output_tokens":3,"temperature":0.7}' "http://$KERNSTRIDE_HOST/v1/responses" >"$work/sampled"
        count=$(plutil -extract usage.output_tokens raw "$work/sampled")
        test "$count" -gt 0
        python3 "$checker" --sampled "$work/log" "$offset" "$count" "$work/output.f32"
        head -c 993280 "$work/output.f32" | cmp "$work/reference" -
        mv "$work/output.f32" "$work/sample.f32"
        echo "sampled audit rows=$count"
    fi
    grep -q "^prefix $mode " "$work/log"
    grep -q 'suffix_prefill_ms=.*selection_ms=' "$work/log"
    if [ "$mode" = ssd ]; then
        python3 - "$work/log" <<'PYTHON'
import pathlib, re, sys
log = pathlib.Path(sys.argv[1]).read_text()
published = re.findall(r'prefix published tokens=\d+ bytes=(\d+) ms=[\d.]+ request_id=(req_\w+)', log)
assert published
for size, request in published:
    rows = re.findall(r'cache ssd_write_bytes=(\d+) ssd_write_ms=([\d.]+) ssd_write_success=(\d+) '
                      r'ssd_write_failed=0 ssd_write_skipped=\d+ request_id=' + request, log)
    assert len(rows) == 1 and int(rows[0][0]) >= int(size) and float(rows[0][1]) > 0 and int(rows[0][2]) > 0, rows
PYTHON
        grep -E 'ssd_read_bytes=[1-9][0-9]* .*ssd_verify_ms=.*upload_ms=' "$work/log"
    fi
    stop
done
