#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --check -p cmc-rs
cargo check --locked -p cmc-rs --no-default-features --lib
cargo clippy --locked -p cmc-rs --all-features --all-targets -- -D warnings
cargo test --locked --release -p cmc-rs
cargo test --locked --release -p cmc-rs --all-features -- --include-ignored
cargo test --locked --release -p cmc-rs --all-features --examples

mkdir -p "${CARGO_TARGET_DIR:-target}"
export CARGO_TARGET_DIR="$(cd "${CARGO_TARGET_DIR:-target}" && pwd -P)"
check_dir=$(mktemp -d "$CARGO_TARGET_DIR/cmc-consumer.XXXXXXXX")
trap 'rm -rf -- "$check_dir"' EXIT
ln -s "$(pwd -P)" "$check_dir/scuttle"
mkdir -p "$check_dir/app/src"
read_block() {
    awk -v fence="\`\`\`$1" '
        inside && $0 == "```" { found=1; exit }
        inside { print }
        $0 == fence { inside=1 }
        END { if (!found) exit 1 }
    ' CMC.rs/README.md
}
{
    printf '[workspace]\n[package]\nname = "cmc-consumer"\nversion = "0.0.0"\nedition = "2021"\n'
    read_block toml
} > "$check_dir/app/Cargo.toml"
read_block rust > "$check_dir/app/src/main.rs"
cp Cargo.lock "$check_dir/app/"
cargo run --manifest-path "$check_dir/app/Cargo.toml" --release
