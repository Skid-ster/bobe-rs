#!/usr/bin/env sh
# Runs the Bob parity test where Bob is installed (Linux, macOS, CI).
#
#   BOB_PARITY_BOB=bob BOB_PARITY_CHECKOUT=/src/bob ./parity/run-parity.sh
#
# BOB_PARITY_BOB defaults to `bob` on PATH; any extra arguments go to cargo test.
set -eu
cd "$(dirname "$0")/.."
: "${BOB_PARITY_BOB:=bob}"
export BOB_PARITY_BOB
cargo test --test parity -- --ignored parity_against_the_real_bob_engine --nocapture "$@"
