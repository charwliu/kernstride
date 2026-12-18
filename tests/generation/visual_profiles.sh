#!/bin/sh
# Run each language checkpoint and KV format in a fresh server-audit process.
set -eu
if [ "$#" -ne 5 ]; then
    echo "usage: $0 BUILD OQ4E_MODEL EIGHT_BIT_MODEL ABC_DIR OUTPUT" >&2
    exit 2
fi
build=$1
fixture=$4
unset KS_MATRIX_WIDTH
python3 - "$2" "$3" <<'PYTHON'
import json
from pathlib import Path
import sys

for model, bits in zip(sys.argv[1:], (4, 8)):
    config = json.loads((Path(model) / "config.json").read_text())
    widths = [config[key]["bits"] for key in ("quantization", "quantization_config") if key in config]
    if not widths or any(width != bits for width in widths):
        raise SystemExit(f"expected {bits}-bit base quantization in {model}")
PYTHON
mkdir "$5"
failed=0
for profile in oq4e eight_bit; do
    case $profile in
        oq4e) model=$2 ;;
        eight_bit) model=$3 ;;
    esac
    for kv in bf16 int8; do
        name=$profile-$kv
        cases=$5/$name-fixed
        if KS_MATRIX_EXPORT="$cases" KS_MATRIX_KV=$kv "$build/ks_server_audit" "$build/kernstride" "$model" --matrix-export \
            "$fixture/1.png" "$fixture/2.png" "$fixture/3.png" "$fixture/clip.mp4" >"$5/$name-export.log" 2>&1; then
            for width in 2 4 8 16; do
                for sample in image frames video paired duplicate; do
                    "$build/ks_qwen4_prefix_audit" "$model" --visual-fixed "$width" "$cases/$sample" \
                        >"$5/$name-$sample-$width.log" 2>&1 || {
                        echo "failed: $name $sample width $width" >&2
                        failed=1
                    }
                done
            done
        else
            echo "failed: $name export" >&2
            failed=1
        fi
        for suite in matrix-full matrix-long; do
            name=$profile-$kv-$suite
            echo "$name"
            KS_MATRIX_KV=$kv "$build/ks_server_audit" "$build/kernstride" "$model" "--$suite" \
                "$fixture/1.png" "$fixture/2.png" "$fixture/3.png" "$fixture/clip.mp4" >"$5/$name.log" 2>&1 || { echo "failed: $name" >&2; failed=1; }
        done
    done
done
exit "$failed"
