#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from verify_packages import ROOT, digest, package, require, save


MODULES = (
    "bond_measure", "capabilities", "classical_update", "custom_classical",
    "custom_quantum", "custom_sampler",
)


def run(cwd, *command, log_output=True):
    if log_output:
        print(*command, flush=True)
    try:
        result = subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        print(error.stderr, flush=True)
        raise
    return result.stdout


def project(root, local, version):
    src = root / "src"
    src.mkdir()
    examples = local["scamper"] / "tests/research"
    shutil.copy2(examples / "extensions.rs", src / "main.rs")
    for module in MODULES:
        shutil.copy2(examples / f"{module}.rs", src)
    patches = "".join(f'{name}.path = "local/{path.name}"\n' for name, path in local.items())
    save(root / "Cargo.toml", f'''[workspace]
resolver = "2"
members = ["cli"]
default-members = ["."]
exclude = ["local/*"]

[package]
name = "scamper-research"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
scamper = "={version}"

[features]
hdf5 = ["scamper/hdf5"]
mpi = ["scamper/mpi"]

[patch.crates-io]
{patches}''')
    cli = root / "cli"
    cli.mkdir()
    save(cli / "Cargo.toml", f'''[package]
name = "scamper-research-cli"
version = "0.1.0"
edition = "2021"
publish = false

[[bin]]
name = "research"
path = "../local/{local['scamper'].name}/src/bin/research.rs"

[dependencies]
scamper = "={version}"
serde = {{ version = "1.0", features = ["derive"] }}
serde_json = {{ version = "1.0", features = ["float_roundtrip"] }}
''')
    shutil.copy2(local["scamper"] / "Cargo.lock", root)
    metadata = json.loads(run(root, "cargo", "metadata", "--offline", "--all-features",
                              "--format-version=1"))
    resolved = [Path(p["manifest_path"]).parent.resolve() for p in metadata["packages"]
                if p["name"] in local]
    require(sorted(resolved) == sorted(p.resolve() for p in local.values()),
            "Cargo did not resolve exactly the four local packages")


def python_wheel(work, root):
    source = work / "python"
    shutil.copytree(ROOT / "python/scamper_io", source / "scamper_io",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "python/pyproject.toml", source)
    output = root / "python"
    run(source, "uv", "build", "--wheel", "--offline", "--out-dir", str(output))
    wheel, = output.glob("*.whl")
    return wheel


def assemble(work, cached):
    local, version = package(work, run, print)
    root = work / f"scamper-research-{version}"
    root.mkdir()
    archives = root / "crates"
    archives.mkdir()
    packages = work / "packaging-retry"
    if not packages.is_dir():
        packages = work / "packaging"
    for path in local.values():
        shutil.copy2(packages / "package" / f"{path.name}.crate", archives)
    (work / "local").rename(root / "local")
    local = {name: root / "local" / path.name for name, path in local.items()}
    project(root, local, version)
    wheel = python_wheel(work, root)
    if not cached:
        config = run(root, "cargo", "vendor", "--locked", "--offline", "vendor")
        (root / ".cargo").mkdir()
        save(root / ".cargo/config.toml", config)
    shutil.copy2(work / "inputs.json", root / "rust-inputs.json")
    shutil.copy2(ROOT / "LICENSE", root)
    save(root / "README.md", f'''# Scamper {version}

Use the directory containing this file as the working directory. Install Rust and Cargo.
{"The third-party Rust dependencies must already be in the Cargo cache." if cached else "The vendor directory contains the locked third-party Rust sources."}
The optional `hdf5` and `mpi` features require their native libraries.

```bash
cargo run --locked --offline -- classical
cargo run --locked --offline -- quantum
cargo run --locked --offline -- sampler two-level
```

Edit `src/custom_classical.rs`, `src/custom_quantum.rs` or `src/custom_sampler.rs`.
Choose a new output directory for each sampler run. The sampler saves paired measurements
in `two-level/custom-sampler-raw` and a separate analysis in `two-level/custom-sampler-analysis.json`.
The four unpacked dependencies in `local/` travel with the project. `crates/` contains the original archives.

The optional Python reader requires Python 3.10 or newer. In a virtual environment use

```bash
python -m pip install --no-index python/{wheel.name}
python -c "from scamper_io import read_archive; print(len(read_archive('two-level/custom-sampler-raw')))"
```

The JSON reader works with the Python standard library. To run a four-site Ising job from Python,
build the included command-line program in the same directory. Choose a fresh output path for each job.

```bash
cargo build --offline --locked -p scamper-research-cli --bin research
```

```python
import json
from pathlib import Path
from scamper_io.jobs import Job

config = dict(model="cmc", task_id=1, seed=122901, thermalization=2048, target=16384, interval=1024)
with Path("ring.json").open("x", encoding="utf-8") as stream:
    json.dump(config, stream)
job = Job("target/debug/research", "ring.json", "ring-output")
job.validate()
job.run()
print(job.results())
```
''')
    files = [*archives.glob("*.crate"), wheel, root / "Cargo.lock", root / "rust-inputs.json"]
    save(root / "SHA256SUMS", "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(files)))
    return root


def main():
    parser = argparse.ArgumentParser(description="Build a portable local Scamper project")
    parser.add_argument("--use-cargo-cache", action="store_true",
                        help="omit third-party Rust sources and use the recipient's Cargo cache")
    args = parser.parse_args()
    dest = (ROOT / "target/scamper-upgrade/dist").resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        work = Path(scratch)
        root = assemble(work, args.use_cargo_cache)
        artifact = work / "bundle.tar.gz"
        with tarfile.open(artifact, "w:gz", compresslevel=4) as output:
            output.add(root, arcname=root.name)
        checksum = digest(artifact)
        target = dest / f"{root.name}-{checksum[:12]}.tar.gz"
        os.link(artifact, target)
        print(f"{target} ({target.stat().st_size} bytes) sha256={checksum}")


if __name__ == "__main__":
    main()
