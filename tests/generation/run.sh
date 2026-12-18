#!/bin/sh
# Local cached Qwen4. The first request must run without a registry or service.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
exe="$(cd "$1" && pwd)/kernstride"
id=${2:-Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16}
work=$(mktemp -d "${TMPDIR:?}/ks-run.XXXXXX")
export HF_HUB_OFFLINE=1 KERNSTRIDE_HOME="$work/registry"
export KERNSTRIDE_HOST="127.0.0.1:${KS_TEST_PORT:-31976}" KERNSTRIDE_API_KEY=run-test
pid=
interactive() {
    expect -f - "$exe" "$1" <<'EXPECT'
set timeout 300
spawn -noecho [lindex $argv 0] run [lindex $argv 1]
proc prompt {} {
    expect {
        -exact "you> " { return }
        timeout { exit 1 }
        eof { exit 1 }
    }
}
prompt
send -- "What is 2+3? Answer only with a number.\r"
expect {
    -re {\r?\n5} {}
    timeout { exit 1 }
    eof { exit 1 }
}
prompt
send -- "Count from 1 to 500, one number per line.\r"
expect {
    -re {\r?\n1} {}
    timeout { exit 1 }
    eof { exit 1 }
}
send -- "\003"
expect {
    -exact "Cancelled" {}
    timeout { exit 1 }
    eof { exit 1 }
}
prompt
send -- "What was the result of the first calculation? Only the number.\r"
expect {
    -re {\r?\n5} {}
    timeout { exit 1 }
    eof { exit 1 }
}
prompt
send -- "/reset\r"
prompt
send -- "/exit\r"
expect {
    eof {}
    timeout { exit 1 }
}
exit [lindex [wait] 3]
EXPECT
}
stop() {
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" || true
        pid=
    fi
}
trap 'stop; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM
if curl -s --noproxy '*' -o /dev/null --max-time 2 "http://$KERNSTRIDE_HOST/v1/models"; then
    echo "Test port already in use" >&2
    exit 1
fi
prompt='What is 2+3? Answer only with a number.'
printf '%s' "$prompt" | "$exe" run "$id" >"$work/local"
grep -q 5 "$work/local"
test ! -e "$KERNSTRIDE_HOME"
echo "Offline Hub run passed"
"$exe" serve --sessions 1 >"$work/log" 2>&1 &
pid=$!
until grep -q 'KernStride http' "$work/log"; do
    kill -0 "$pid" || { tail "$work/log"; exit 1; }
    sleep .2
done
if KERNSTRIDE_HOME="$work/other" "$exe" run "$id" "$prompt" </dev/null >"$work/bad" 2>"$work/error"; then exit 1; fi
grep -q 'No matching KernStride control socket' "$work/error"
test ! -e "$work/other"
test ! -s "$work/bad"
if KERNSTRIDE_API_KEY=wrong "$exe" run "$id" "$prompt" </dev/null >"$work/bad" 2>"$work/error"; then exit 1; fi
grep -q 'HTTP 401' "$work/error"
test ! -s "$work/bad"
test -z "$("$exe" list)"
if "$exe" run no-such-alias "$prompt" </dev/null >"$work/bad" 2>"$work/error"; then exit 1; fi
grep -q 'HTTP 404' "$work/error"
echo "Authentication and missing model errors passed"
"$exe" run "$id" "$prompt" </dev/null >"$work/server" || { tail "$work/log"; exit 1; }
grep -q 5 "$work/server"
printf 'Answer only with a number.' | "$exe" run "$id" "What is 3+4?" >"$work/second"
grep -q 7 "$work/second"
test "$(grep -c "^$id input " "$work/log")" -eq 2
interactive "$id"
snapshot=$("$exe" show "$id" | cut -f4)
test -d "$snapshot"
echo "Online Hub registration and server reuse passed"
# Explicit options and paths bypass the server even if its API key is unavailable.
KERNSTRIDE_API_KEY=wrong "$exe" run "$id" --max-tokens 8 "$prompt" </dev/null >"$work/options"
grep -q 5 "$work/options"
KERNSTRIDE_API_KEY=wrong interactive "$snapshot"
test "$(grep -c "^$id input " "$work/log")" -eq 4
echo "Explicit options and local snapshot passed"
