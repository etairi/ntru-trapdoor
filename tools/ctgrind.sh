#!/bin/sh
# Memcheck's constant-time check: builds tests/ctgrind.rs with the given features (default
# `ctgrind`) and runs it under Valgrind. Any report fails (exit status 1).
#
#   tools/ctgrind.sh                 # key generation, decoding, expansion, SampPre
#   tools/ctgrind.sh ctgrind,simd    # the same through the SIMD kernels Valgrind runs
set -eu
features=${1:-ctgrind}
bin=$(cargo test --locked --release --features "$features" --test ctgrind --no-run 2>&1 |
    sed -n 's/.*Executable tests\/ctgrind\.rs (\(.*\))/\1/p' | tail -1)
if [ -z "$bin" ]; then
    echo "tools/ctgrind.sh: the test binary was not built" >&2
    exit 2
fi
exec valgrind --error-exitcode=1 --error-limit=no --track-origins=yes --num-callers=30 \
    "$bin" --nocapture --test-threads=1
