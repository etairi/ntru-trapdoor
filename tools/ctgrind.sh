#!/bin/sh
# Memcheck's constant-time check: builds tests/ctgrind.rs with the given features (default
# `ctgrind`) and runs it under Valgrind. Any report fails (exit status 1).
#
#   tools/ctgrind.sh                 # key generation, decoding, expansion, SampPre
#   tools/ctgrind.sh ctgrind,simd    # the same through the SIMD kernels Valgrind runs
set -eu
features=${1:-ctgrind}
# without colors, which would split the line that names the binary (CI sets CARGO_TERM_COLOR)
out=$(CARGO_TERM_COLOR=never cargo test --locked --release --features "$features" --test ctgrind \
    --no-run 2>&1) || { printf '%s\n' "$out" >&2; echo "tools/ctgrind.sh: the build failed" >&2; exit 2; }
bin=$(printf '%s\n' "$out" | sed -n 's/.*Executable tests\/ctgrind\.rs (\(.*\))/\1/p' | tail -1)
if [ -z "$bin" ]; then
    printf '%s\n' "$out" >&2
    echo "tools/ctgrind.sh: the test binary was not found in cargo's output" >&2
    exit 2
fi
exec valgrind --error-exitcode=1 --error-limit=no --track-origins=yes --num-callers=30 \
    "$bin" --nocapture --test-threads=1
