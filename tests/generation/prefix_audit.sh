#!/bin/sh
# Repeat one greedy token with and without logit auditing.
set -eu
umask 077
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
    unset KS_VISION_AUDIT KS_VISION_AUDIT_DIR
    if [ "$mode" != live ]; then export KS_VISION_AUDIT=1 KS_VISION_AUDIT_DIR="$work"; fi
    "$exe" serve --sessions 1 --cache-ram-mib "$ram" --cache-ssd-mib "$disk" >"$work/log" 2>&1 &
    pid=$!
    until grep -q 'KernStride http' "$work/log"; do kill -0 "$pid"; sleep .2; done
    runs="first second"
    if [ "$mode" = ssd ]; then
        runs="first second incompatible repaired"
        status=$(curl -sS -o "$work/error" -w '%{http_code}' -H 'Content-Type: application/json' --data '{"model":"test","input":"Hello","text":{"verbosity":"unsupported"}}' "http://$KERNSTRIDE_HOST/v1/responses")
        test "$status" = 400
        test "$(plutil -extract error.param raw "$work/error")" = text.verbosity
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
            test "$(wc -c <"$work/output.f32")" -eq $((248320 * 4))
            if [ -f "$work/reference" ]; then cmp "$work/reference" "$work/output.f32"; fi
            mv "$work/output.f32" "$work/reference"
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
        curl -fsS --max-time 300 -H 'Content-Type: application/json' --data '{"model":"test","input":"Repeat this sentence exactly as written. This sentence should contain enough tokens to create a persistent prefix for the next run.","max_output_tokens":3,"temperature":0.7}' "http://$KERNSTRIDE_HOST/v1/responses" >"$work/sampled"
        count=$(plutil -extract usage.output_tokens raw "$work/sampled")
        test "$count" -gt 0
        test "$(wc -c <"$work/output.f32")" -eq $((count * 248320 * 4))
        head -c 993280 "$work/output.f32" | cmp "$work/reference" -
        mv "$work/output.f32" "$work/sample.f32"
        echo "sampled audit rows=$count"
    fi
    grep -q "^prefix $mode " "$work/log"
    grep -q 'suffix_prefill_ms=.*selection_ms=' "$work/log"
    if [ "$mode" = ssd ]; then
        grep -E 'ssd_read_bytes=[1-9][0-9]* .*ssd_verify_ms=.*upload_ms=' "$work/log"
    fi
    stop
done
