#!/bin/sh
# Two registrations, no shared snapshots. Only the resident slot can serve a live hit.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
exe=$(cd "$1" && pwd)/kernstride
model=$(cd "$2" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/ks-resident.XXXXXX")
export KERNSTRIDE_HOME=$work KERNSTRIDE_HOST=127.0.0.1:${KS_TEST_PORT:-31627}
unset KERNSTRIDE_API_KEY KS_VISION_AUDIT KS_VISION_AUDIT_DIR
server=
trap 'status=$?; if [ -n "$server" ]; then kill "$server" 2>/dev/null || :; wait "$server" || :; fi; if [ "$status" != 0 ] && [ -f "$work/log" ]; then tail -16 "$work/log"; fi; rm -rf "$work"' EXIT
printf 'FROM "%s"\nPARAMETER num_ctx 2048\n' "$model" >"$work/Modelfile"
for name in first second; do
    "$exe" create "$name" -f "$work/Modelfile"
done
"$exe" serve --expert-cache-mib 816 --sessions 2 --cache-ram-mib 0 >"$work/log" 2>&1 &
server=$!
until grep -q 'KernStride http' "$work/log"; do kill -0 "$server"; sleep .2; done
python3 - "$exe" <<'PY'
import http.client, json, os, subprocess, sys

for name in ("first", "second", "first"):
    conn = http.client.HTTPConnection(os.environ["KERNSTRIDE_HOST"], timeout=300)
    body = dict(model=name, input="请计算一加一，直接给出数字。", max_output_tokens=1)
    conn.request("POST", "/v1/responses", json.dumps(body),
                 {"X-KernStride-Session": name, "Content-Type": "application/json"})
    response = conn.getresponse()
    data = json.load(response)
    conn.close()
    assert response.status == 200, data
    status = json.loads(subprocess.check_output([sys.argv[1], "ps", "--json"]))
    slots = {s["model"]: s["slot"] for s in status["sessions"]}
    if name == "second":
        assert set(slots) == {"first", "second"} and len(set(slots.values())) == 2, slots
        resident = slots
assert slots == resident, slots
usage = data["usage"]
assert usage["input_tokens_details"]["cached_tokens"] == usage["input_tokens"] > 0, usage
print("Both registrations retained, live prefix hit", usage["input_tokens"])
PY
