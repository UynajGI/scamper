set dotenv-path := ".env/test"
set dotenv-required := false

tool_bin := env('SCAMPER_TOOL_BIN', '')
export PATH := if tool_bin == '' { env('PATH') } else { tool_bin + ':' + env('PATH') }

# Install lefthook git hooks (pre-commit, commit-msg, pre-push)
hooks:
    lefthook install
    @echo "lefthook hooks installed (verify: lefthook check-install)"

# Show lefthook install status
hooks-status:
    @lefthook check-install 2>&1 || echo "(lefthook not installed — run: just hooks)"

# Uninstall lefthook git hooks
hooks-disable:
    lefthook uninstall
    @echo "lefthook hooks uninstalled"

# Quick feedback (format + lint + parallel quick tests). Lint level is set in
# [workspace.lints] (Cargo.toml) — clippy here picks it up automatically.
check:
    cargo fmt --check
    cargo clippy --all-targets --workspace
    just complexity
    just test-fast

# Format code
fmt:
    cargo fmt

# Build release
build:
    cargo build --release

# Build with MPI support (requires MPI installed)
build-mpi:
    cargo build --release --features mpi

# Submit the default-feature workspace suite and return the run ID.
test: test-bg

# Optimized native tests with debug assertions. TEST_JOBS limits parallel binaries.
[positional-arguments]
test-fast *args:
    if [ "$#" -eq 0 ]; then set -- --workspace; fi; python3 .github/scripts/test-parallel.py --profile test-fast "$@"

# Release regression for production packages, with optional Cargo target selection.
[positional-arguments]
test-release *args:
    if [ "$#" -eq 0 ]; then set -- -p carlo-rs -p cmc-rs -p qmc-rs -p scamper; fi; python3 .github/scripts/test-parallel.py --release --all-features "$@"

# Inspect local changes against HEAD, or give explicit paths or --base REF.
[positional-arguments]
test-plan *args:
    @python3 -B .github/scripts/test-changed.py --plan "$@"

# Type-check affected targets without linking or executing tests.
[positional-arguments]
check-changed *args:
    @python3 -B .github/scripts/test-changed.py --check-only "$@"

# Submit checks and related tests without waiting for compilation.
[positional-arguments]
test-changed *args:
    @python3 -B .github/scripts/test-background.py changed "$@"

# Submit changes since the last successful incremental run, initially against HEAD.
[positional-arguments]
test-incremental *args:
    @python3 -B .github/scripts/test-background.py changed --incremental "$@"

# Explicit foreground selection for callers requiring a synchronous exit code.
[positional-arguments]
test-changed-sync *args:
    @python3 -B .github/scripts/test-changed.py "$@"

# Optional per-test process isolation. Native tests only. Use test-fast for doctests.
[positional-arguments]
test-nextest *args:
    if [ "$#" -eq 0 ]; then set -- --workspace; fi; RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}" cargo nextest run --locked --cargo-profile test-fast --no-fail-fast --test-threads "${TEST_JOBS:-8}" "$@"

# Launch an isolated regression. Modes are fast, all, release and long.
[positional-arguments]
test-bg mode="fast" *args:
    @python3 -B .github/scripts/test-background.py "$@"

# Show the latest regression or a previous run by ID.
[positional-arguments]
test-status *args:
    @python3 -B .github/scripts/test-background.py status "$@"

# Wait for a regression and reject failed, interrupted or outdated results.
[positional-arguments]
test-wait *args:
    @python3 -B .github/scripts/test-background.py wait "$@"

# Exercise the test infrastructure with offline Cargo fixtures.
test-system:
    @python3 -B -m unittest discover -s .github/tests -v

# Long #[ignore] physics tests (release, all features). CI runs these in
# nightly.yml; locally they need libhdf5/libopenmpi (`just install-deps`).
test-long:
    cargo test --release --workspace --all-features --no-fail-fast -- --ignored --nocapture

# Quick tests with every optional feature enabled (hdf5, mpi, allocation
# probe). Requires the system libraries installed by `just install-deps`.
test-all:
    python3 .github/scripts/test-parallel.py --profile test-fast --workspace --all-features

# Test unit tests only
test-unit:
    cargo test --lib

# Test integration tests only
test-integration:
    cargo test --test '*'

# Test the MPI backend (requires MPI and mpirun; this machine uses MPICH).
# Each MPI test runs in its OWN mpirun invocation with an --exact filter:
# MPI cannot be initialized twice in one process, and a single cargo test
# process per rank would otherwise run every matched #[test] back-to-back.
# Usage: just mpi-test [np=2] — np 1/2/4 recommended. Rank-count notes:
# np 1 runs only the singleton-safe suites; the pt_exchange end-to-end test
# hardcodes a 2-chain config (its entry point owns the MPI init, so it
# cannot probe the world size first) and therefore runs at np 2 only.
mpi-test np="2":
    #!/usr/bin/env bash
    if command -v mpirun &> /dev/null; then
        if [ "{{ np }}" -eq 2 ]; then
            tests=(
                "mpi_backend_distributed::mpi_backend_distributed_suite"
                "mpi_test::mpi_tests::mpi_backend_smoke_suite"
                "mpi_distributed::distributed_tests::dynamic_scheduler_completes_and_merges_runs"
                "mpi_pt_exchange::pt_exchange_completes_and_returns_results"
                "mpi_pt_dynamics::pt_exchange_dynamics_suite"
            )
        elif [ "{{ np }}" -gt 2 ]; then
            tests=(
                "mpi_backend_distributed::mpi_backend_distributed_suite"
                "mpi_test::mpi_tests::mpi_backend_smoke_suite"
                "mpi_distributed::distributed_tests::dynamic_scheduler_completes_and_merges_runs"
                "mpi_pt_dynamics::pt_exchange_dynamics_suite"
            )
        else
            tests=(
                "mpi_backend_distributed::mpi_backend_distributed_suite"
                "mpi_pt_dynamics::pt_exchange_dynamics_suite"
            )
        fi
        for test in "${tests[@]}"; do
            echo "=== mpirun -np {{ np }} :: ${test} ==="
            mpirun -np {{ np }} cargo test -p carlo-rs --features mpi,hdf5 --test suite -- --ignored --nocapture --exact "${test}" || exit 1
        done
    else
        echo "MPI not installed. Install with:"
        echo "  Ubuntu/Debian: sudo apt-get install libopenmpi-dev openmpi-bin"
        echo "  macOS: brew install open-mpi"
        exit 1
    fi

# Multi-seed z-score monitoring — local equivalent of the nightly.yml
# `zscore-monitor` job (P2.8). Raises the seed count of every z-score test
# via SCUTTLE_ZSCORE_SEEDS. Usage: just nightly-zscore [seeds=64]
nightly-zscore seeds="64":
    SCUTTLE_ZSCORE_SEEDS={{ seeds }} cargo test --release -p cmc-rs --all-features --test suite zscore -- --nocapture --include-ignored
    SCUTTLE_ZSCORE_SEEDS={{ seeds }} cargo test --release -p qmc-rs --all-features --test suite zscore -- --nocapture --include-ignored
    SCUTTLE_ZSCORE_SEEDS={{ seeds }} cargo test --release -p qmc-rs --all-features --test suite ergodicity_multi_seed -- --nocapture --include-ignored

# Generate docs
doc:
    cargo doc --workspace --no-deps --open

# Check docs without opening
doc-check:
    cargo doc --workspace --no-deps

# Clean build artifacts
clean:
    cargo clean

# Dependency audit (advisories + licenses). Requires cargo-deny:
#   cargo install cargo-deny
# CI runs the same via cargo-deny-action.
deny:
    cargo deny --all-features check advisories licenses

# Spelling check (config: .typos.toml). Requires typos:
# cargo install typos-cli
typos:
    typos

# Install the pinned complexity analyzer (Lizard) into the project venv.
complexity-setup:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ ! -x .venv/bin/python ]; then
        python3 -m venv .venv
    fi
    .venv/bin/python -m ensurepip --upgrade >/dev/null
    .venv/bin/python -m pip install --quiet --upgrade 'lizard==1.24.1'
    .venv/bin/lizard --version

# Code complexity gate (Lizard). Ratchet thresholds: CCN 20, function NLOC 150,
# parameters 10. The tree is clean at these thresholds, so any new warning
# fails; tighten the thresholds further when refactoring. Skips when lizard is
# absent (CI runs the authoritative gate). Install: just complexity-setup
complexity:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -x .venv/bin/lizard ]; then
        LIZARD=.venv/bin/lizard
    elif command -v lizard >/dev/null 2>&1; then
        LIZARD=lizard
    else
        echo "lizard not installed; skipping (CI runs it). Install: just complexity-setup" >&2
        exit 0
    fi
    "$LIZARD" -l rust -C 20 -L 150 -a 10 -w -i 0 -t 4 \
        Carlo.rs/src CMC.rs/src QMC.rs/src StatMC.rs/src scamper/src

# Cargo rewrites workspace paths to registry dependencies during packaging, so
# dependent dev versions cannot be packaged until carlo-rs has landed. The tag
# workflow publishes and verifies the remaining dependency layers in order.
publish-dry:
    cargo package -p carlo-rs --no-verify

# Run benchmarks
bench:
    cargo bench --manifest-path Carlo.rs/Cargo.toml

# Compare with Julia baseline (requires Julia)
bench-compare:
    cargo bench --manifest-path Carlo.rs/Cargo.toml
    @echo "To compare with Carlo.jl, run:"
    @echo "  cd Carlo.jl && julia --project -e 'using Pkg; Pkg.instantiate(); include(\"benchmark/bench.jl\")'"

# Quick compile check
check-fast:
    cargo check

# Run single-threaded test
test-st:
    cargo test -- --test-threads=1

# Install system dependencies (Ubuntu/Debian)
install-deps:
    #!/usr/bin/env bash
    if command -v apt-get &> /dev/null; then
        sudo apt-get update
        sudo apt-get install -y libhdf5-dev openmpi-bin libopenmpi-dev
    else
        echo "Please install dependencies manually:"
        echo "  libhdf5-dev: HDF5 library"
        echo "  openmpi-bin libopenmpi-dev: MPI library"
    fi
