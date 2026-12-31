# Lefthook helpers for Scuttle

Thin scripts invoked by `lefthook.yml`. They encapsulate logic that's awkward
to express inline in YAML (file-list → crate mapping, Conventional Commits
regex). All are plain bash, executable, and testable standalone.

## Files

| Script                 | Called from      | Purpose                                                 |
| ---------------------- | ---------------- | ------------------------------------------------------- |
| `fmt-check.sh`         | pre-commit / fmt | `cargo fmt --check` with a helpful failure hint.        |
| `check.sh <files...>`  | pre-commit / check | `cargo check` scoped to affected crates (fast gate).  |
| `clippy.sh <files...>` | pre-commit / clippy | `cargo clippy` scoped to affected crates. (deny level  |
|                        |                  | lives in `[workspace.lints]` in `Cargo.toml`.)          |
| `typos.sh`             | pre-commit / typos | `typos` spelling check (skips if not installed).      |
| `affected-crates.sh`   | (by check.sh /   | Map file paths → deduped `-p <crate>` flags.            |
|                        |  clippy.sh /     |                                                         |
|                        |  pre-push-test.sh)|                                                        |
| `commit-msg-check.sh <msg-file>` | commit-msg | Conventional Commits validation.              |
| `pre-push-test.sh`     | (manual)        | `cargo test` scoped to affected crates of push range.   |
|                        |                 | Not wired into lefthook — test moved to CI. Run by hand |
|                        |                 | or via `just test`.                                     |
| `deny-check.sh`        | pre-push / deny  | `cargo deny check advisories licenses` (skips if not    |
|                        |                  | installed).                                             |

## Crate mapping

```
Carlo.rs/* → -p carlo-rs
QMC.rs/*   → -p qmc-rs
CMC.rs/*   → -p cmc-rs
StatMC.rs/*  → -p statmc-rs
scamper/*  → -p scamper
```

Files outside these dirs (or no Rust files staged) fall back to `--workspace`.

## Standalone testing

```bash
./.lefthook/affected-crates.sh CMC.rs/src/x.rs QMC.rs/y.rs   # → "-p cmc-rs -p qmc-rs "
./.lefthook/commit-msg-check.sh /path/to/COMMIT_EDITMSG       # exit 0/1
./.lefthook/clippy.sh CMC.rs/src/lib.rs                       # runs clippy on cmc-rs
./.lefthook/check.sh CMC.rs/src/lib.rs                        # runs cargo check on cmc-rs
./.lefthook/fmt-check.sh                                      # runs cargo fmt --check
./.lefthook/typos.sh                                          # runs typos (exit 0 if missing)
./.lefthook/pre-push-test.sh                                  # runs cargo test on push range
./.lefthook/deny-check.sh                                     # runs cargo deny (exit 0 if missing)
```

## Test flow

| Command | Scope | Where |
| --- | --- | --- |
| `just test-fast` | non-ignored workspace tests, parallel across crates | local default |
| `just test-changed` | same, scoped to crates touched since the upstream merge base | local pre-push |
| `just test-all` | every feature (hdf5, mpi, allocation probe) | needs `just install-deps` |
| `just test-long` | `#[ignore]` physics tests (release) | local opt-in / CI nightly |
| `just complexity` | pinned Lizard ratchet (CCN 20 / NLOC 150 / params 10) | local / CI |
| `just complexity-setup` | install `lizard==1.24.1` into `.venv` | one-time |

CI runs the quick suites as a per-crate matrix (`cargo test -p <crate>
--all-features --no-fail-fast`); long `#[ignore]` suites and the multi-seed
z-score monitor live in `nightly.yml`.

## See also

- [`../lefthook.yml`](../lefthook.yml) — the hook configuration.
- [`../AGENTS.md`](../AGENTS.md) — top-level project notes (hooks section).
