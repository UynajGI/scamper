# Scamper

Monte Carlo simulation framework in Rust, ported from [Carlo.jl](https://github.com/lukas-weber/Carlo.jl).

The published entry point is [`scamper`](https://crates.io/crates/scamper), a
facade crate that re-exports the classical, quantum, and framework layers.
Current releases are prereleases and make no API or behavioral stability
guarantees.

## Crates

| Crate | Purpose |
|-------|---------|
| [`carlo-rs`](https://crates.io/crates/carlo-rs) | Core framework — scheduler, measurements, MPI backend, checkpointing |
| [`qmc-rs`](https://crates.io/crates/qmc-rs) | Quantum Monte Carlo — general continuous-time lattice QMC (arbitrary graph/spin) + quantum impurity (retarded-interaction) wormhole QMC |
| [`cmc-rs`](https://crates.io/crates/cmc-rs) | Classical Monte Carlo — lattice (CSR graph, Ising/Potts/O(N), Metropolis/Wolff/SW/Heat-bath/Microcanonical, multi-spin coding, JSON snapshot v2) + particle (periodic cells, Lennard-Jones NVT/NPT/μVT, rigid molecules with dipolar external fields, cell lists, Metropolis-Hastings) + generalized ensembles (Wang-Landau, multicanonical, umbrella sampling) + classical worm (Ising HT graph, persistent physical/worm sectors, multi-component lattices) + classical dynamics (Kawasaki, Gillespie/BKL, hard-sphere event-chain, explicit event time) |
| [`statmc-rs`](StatMC.rs/README.md) | Workspace-only statistical MCMC — RW/slice/Gibbs/composed kernels, static HMC, NUTS, adaptive unit/diagonal/dense metrics, differentiable constrained transforms, replica exchange, traces and multi-chain diagnostics (E-BFMI). Not yet published. |

## Quick Start

```bash
cargo add scamper@=0.1.0-dev10.1
```

The [Rust examples](scamper/README.md#extending-scamper-from-rust) cover a constrained classical model, a quantum bond estimator and a custom Carlo sampler. The [research workflow](scamper/README.md#research-workflow-in-this-checkout) uses the `research` executable and an optional Python reader.

To create a portable project from this checkout, run `python3 -B .github/scripts/bundle_research.py` with Python 3.11+, Git, Cargo, uv and cached dependencies. The resulting archive under `target/scamper-upgrade/dist/` contains editable Rust sources, the four local crates, vendored dependencies, a lockfile, the command-line program source and a Python wheel.

## Development

```bash
just hooks     # install git hooks (requires lefthook: brew install lefthook / go install ...)
just test-plan          # preview targets selected from the diff against HEAD
just check-changed      # type-check the selection without linking tests
just test-incremental   # check and test changes since the last successful run
just test-changed QMC.rs/tests/r2b_matrix.rs  # restrict selection to a file
just test-bg fast       # run a workspace snapshot in a separate build directory
just test-bg release    # all features for carlo-rs, cmc-rs, qmc-rs and scamper
just test-status        # show progress and the log path, optionally by run ID
just test-wait          # wait for the latest run, fail on errors or changed sources
just test-system        # exercise the test runners with offline Cargo fixtures
just check              # fmt + clippy + test (all crates)
just deny      # cargo deny (advisories + licenses) — requires cargo-deny
just typos     # spelling check — requires typos
```

The runners require Python 3.11+ and Git. `just test`, `just test-changed`
and `just test-incremental` submit background jobs and return a run ID when
there is work. Use `just test-status ID` to inspect a run or `just test-wait ID`
when its exit status is required. Selected tests and full regressions have
separate build directories and Unix file locks. Linux workers share a budget
of at most 12 logical CPUs and run at reduced priority.

The first incremental run compares against `HEAD`. Subsequent runs compare file
contents against the last successful selection. `just test-changed-sync` and
`just test-fast` run in the foreground. `just test-nextest` requires cargo-nextest
and runs native tests only. Set `TEST_JOBS` to limit parallel binaries. Local
overrides in `.env/test` are optional and untracked. The nightly workflow runs
all-feature release tests and doctests for the four production packages.

Git hooks (via [lefthook](https://github.com/evilmartians/lefthook)) enforce
`cargo fmt` + clippy + typos on commit, Conventional Commits on `commit-msg`,
and `cargo deny` on push. Tests run in CI, not the pre-push hook — use
`just test` locally before pushing. Lint level (including `unsafe_code = "deny"`)
is set in `[workspace.lints]` (`Cargo.toml`). Skip with `LEFTHOOK=0`. CI runs
fmt + clippy + test + deny as parallel jobs with `--all-features`, and a
[nightly workflow](.github/workflows/nightly.yml) runs the long (`--ignored`)
physics tests plus multi-seed z-score monitoring (`just nightly-zscore`
reproduces it locally), and a `carlo-framework` job exercises the Carlo.rs
HDF5 suite and every MPI test under `mpirun` at 1/2/4 ranks
(`just mpi-test [np]` reproduces it locally).

## Acknowledgments

This project is a Rust port of [Carlo.jl](https://github.com/lukas-weber/Carlo.jl)
by Lukas Weber (Max Planck Institute). The core architecture (scheduler,
measurements, MPI backend, checkpointing, parallel tempering) follows the
original design. See the accompanying paper: [arXiv:2408.03386](https://arxiv.org/abs/2408.03386).

## License

Apache-2.0