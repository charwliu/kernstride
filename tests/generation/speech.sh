#!/bin/sh
set -eu
build=$(cd "$1" && pwd)
shift
case $# in
    0) audit=speech ;;
    2) audit=qwen_tts
       python3 tests/generation/tts_snapshot.py "$build" "$2" "$1" ;;
    *) echo "usage: speech.sh BUILD [CUSTOM_VOICE BASE]" >&2; exit 2 ;;
esac
work=$(mktemp -d "${TMPDIR:-/tmp}/ks-speech-test.XXXXXX")
trap 'rm -rf "$work"' EXIT
swiftc -I swift swift/Inference.swift swift/Image.swift tests/generation/SpeechChecks.swift "tests/generation/$audit.swift" \
    -L"$build" -lks_inference -Xlinker -rpath -Xlinker "$build" -o "$work/audit"
python3 "$(dirname "$0")/model_lock.py" "$work/audit" "$build/kernstride" "$@"
