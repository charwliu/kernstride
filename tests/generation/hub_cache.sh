#!/bin/sh
# Offline integration with a cached, vision-capable Qwen4 and no pre-existing registry.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
build=$(cd "$1" && pwd)
id=${2:-Synomancer/Qwen4-35B-A3B-oQ4e-mtp-bf16}
work=$(mktemp -d "${TMPDIR:?}/ks-hub.XXXXXX")
export HF_HUB_OFFLINE=1 KERNSTRIDE_HOME="$work/registry" CODEX_HOME="$work/codex"
export KERNSTRIDE_HOST="127.0.0.1:${KS_TEST_PORT:-31849}"
unset KERNSTRIDE_API_KEY
mkdir "$KERNSTRIDE_HOME" "$CODEX_HOME"
exe="$build/kernstride"
server=
cleanup() {
    if [ -n "$server" ]; then
        kill "$server" 2>/dev/null || true
        wait "$server" || true
    fi
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
"$exe" serve --sessions 1 >"$work/log" 2>&1 &
server=$!
until grep -q 'KernStride http' "$work/log"; do
    kill -0 "$server" || { tail "$work/log"; exit 1; }
    sleep .2
done
# First request must resolve a cold image lease without a prior text or image request.
"$exe" launch codex --model "$id" --config >"$work/profile"
catalog=$(sed -n 's/^model_catalog_json = "\(.*\)"/\1/p' "$CODEX_HOME/kernstride.config.toml")
test "$(plutil -extract models.0.slug raw "$catalog")" = "$id"
test "$(plutil -extract models.0.context_window raw "$catalog")" = 65536
grep -qx 'model_context_window = 65536' "$CODEX_HOME/kernstride.config.toml"
grep -qx 'model_auto_compact_token_limit = 52428' "$CODEX_HOME/kernstride.config.toml"
test "$(plutil -extract models.0.input_modalities.1 raw "$catalog")" = image
snapshot=$("$exe" show "$id" | cut -f4)
test -d "$snapshot"
"$build/ks_inspect" "$id" >"$work/short"
"$build/ks_inspect" "$snapshot" >"$work/full"
cmp "$work/short" "$work/full"
"$exe" rm "$id"
test -d "$snapshot"
echo "Local Hub ID, cold image probe, snapshot identity and registration removal passed"
