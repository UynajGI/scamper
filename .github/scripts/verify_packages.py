#!/usr/bin/env python3
"""Offline J01 verification (Python 3.11+). Run after integrating research modes.

python3 .github/scripts/verify_packages.py
python3 .github/scripts/verify_packages.py --matrix default --skip-calibrate

Requires Git, installed Rust, cached registry dependencies and the selected native
libraries. All evidence, including failed attempts, stays in a fresh target tree.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import traceback
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
MEMBERS = {"carlo-rs": "Carlo.rs", "cmc-rs": "CMC.rs", "qmc-rs": "QMC.rs", "scamper": "scamper"}
MATRIX = {"default": [], "hdf5": ["hdf5"], "mpi": ["mpi"], "combined": ["hdf5", "mpi"]}
MODES = {
    "legacy": ["legacy "],
    "package": ["package "],
    "smoke": ["sites=4 bonds=4 beta=0.5 J=1 h=0", "completed=4 missing=0 nonfinite=0"],
    "models": ["custom_classical ", "custom_quantum "],
    "sampler": ["custom_sampler"],
    "restart": [f"restart stage={s} boundary={b} samples=32 rng=equal counts=equal"
                for s, b in [("warmup", 4), ("measurement", 17), ("write", 22)]],
    "precision": ["precision seed=122941 reason=Precision samples="],
    "diagnostics": ["disorder", "weights"],
    "calibrate": ["summary solver=cmc ", "summary solver=sse ", "difference cmc_minus_sse=",
                  "completed=128 missing=0 nonfinite=0"],
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def snapshot(work, run):
    # --workspace may include even unpublished members. Limit its membership
    # without touching the checkout, its lockfile or its normal target tree.
    src = work / "source"
    src.mkdir()
    paths = run(ROOT, "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                "--", *MEMBERS.values(), log_output=False)
    for item in sorted(set(paths.split("\0")) - {""}):
        origin = ROOT / item
        require(not origin.is_symlink(), f"unsupported source symlink: {item}")
        if origin.is_file():
            dest = src / item
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, dest)
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    members = list(MEMBERS.values())
    text = re.sub(r"(?m)^members\s*=\s*\[[^]]*\]", "members = " + json.dumps(members), text, count=1)
    workspace = tomllib.loads(text)["workspace"]
    require(workspace["members"] == members, "unexpected workspace layout")
    save(src / "Cargo.toml", text)
    shutil.copy2(ROOT / "Cargo.lock", src / "Cargo.lock")
    hashes = {str(p.relative_to(src)): digest(p) for p in sorted(src.rglob("*")) if p.is_file()}
    save(work / "inputs.json", json.dumps(hashes, indent=2))
    return src, workspace["package"]["version"]


def unpack(archive, dest):
    # Accept only ordinary files inside the expected name-version directory.
    with tarfile.open(archive, "r:gz") as bundle:
        for entry in bundle:
            parts = Path(entry.name).parts
            require(parts and parts[0] == archive.stem and ".." not in parts, entry.name)
            if entry.isdir():
                continue
            require(entry.isfile() and len(parts) > 1, entry.name)
            path = dest / entry.name
            path.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(entry) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
    return dest / archive.stem


def package(work, run, note):
    src, version = snapshot(work, run)
    note(f"source sha256={digest(work / 'inputs.json')} version={version}")
    # Cargo's workspace packaging stages unpublished dependencies in its own
    # temporary registry. Pin the four selections to the snapshot via membership.
    flags = [flag for name in MEMBERS for flag in ("-p", name)]
    command = ["cargo", "package", "--workspace", *flags, "--allow-dirty", "--no-verify", "--offline"]
    destination = work / "packaging"
    try:
        run(src, *command, "--target-dir", str(destination))
    except subprocess.CalledProcessError as error:
        # Some Cargo versions resolve the normalized lockfile against the
        # offline index before making the sibling workspace crates visible.
        if not any(f"`{name}`" in error.stderr or f"`{name} =" in error.stderr
                   for name in MEMBERS if name != "scamper"):
            raise
        note("retry with local versions for packaging only")
        destination = work / "packaging-retry"
        patches = ["[patch.crates-io]"]
        for name, member in MEMBERS.items():
            if name != "scamper":
                patches.append(f"{name}.path = {json.dumps(str(src / member))}")
        config = work / "package-config.toml"
        save(config, "\n".join(patches) + "\n")
        run(src, *command, "--config", str(config), "--target-dir", str(destination))
    src.rename(work / "packaged-source")
    directory = destination / "package"
    require({p.name for p in directory.glob("*.crate")} ==
            {f"{name}-{version}.crate" for name in MEMBERS}, "unexpected package set")
    local = {}
    for name in MEMBERS:
        archive = directory / f"{name}-{version}.crate"
        note(f"{archive.name} sha256={digest(archive)}")
        path = unpack(archive, work / "local")
        manifest = tomllib.loads((path / "Cargo.toml").read_text(encoding="utf-8"))
        pkg = manifest["package"]
        require((pkg["name"], pkg["version"]) == (name, version), f"wrong package {name}")
        for dep, spec in manifest.get("dependencies", {}).items():
            require(not isinstance(spec, dict) or "path" not in spec, f"path dependency {name}/{dep}")
        local[name] = path
    return local, version


def consumer(work, local, version):
    project = work / "consumer"
    source = project / "src"
    source.mkdir(parents=True)
    for path in (local["scamper"] / "tests/research").glob("*.rs"):
        shutil.copy2(path, source / path.name)
    for module in ("main", "legacy", "package"):
        require((source / f"{module}.rs").is_file(), f"missing packaged {module}.rs")
    # Relative patches point exclusively at unpacked normalized manifests.
    patches = "".join(f'{name} = {{ path = "../local/{path.name}" }}\n'
                      for name, path in local.items())
    save(project / "Cargo.toml", f'''[workspace]
[package]
name = "j01-consumer"
version = "0.0.0"
edition = "2021"
publish = false
[dependencies]
scamper = "={version}"
[features]
hdf5 = ["scamper/hdf5"]
mpi = ["scamper/mpi"]
[profile.dev]
debug = 0
[patch.crates-io]
{patches}''')
    shutil.copy2(local["scamper"] / "Cargo.lock", project / "Cargo.lock")
    return project


def audit(metadata, project, local, version, features, note):
    require(Path(metadata["workspace_root"]).resolve() == project, "consumer workspace escaped")
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    root = nodes[metadata["resolve"]["root"]]
    found = {}
    for pkg in metadata["packages"]:
        name = pkg["name"]
        path = Path(pkg["manifest_path"]).resolve()
        if pkg["id"] == root["id"]:
            require(path == project / "Cargo.toml", "wrong root")
        elif name in local:
            require(name not in found and pkg["source"] is None and pkg["version"] == version
                    and path == local[name] / "Cargo.toml", f"unexpected {name} source: {path}")
            actual = set(nodes[pkg["id"]]["features"])
            require(actual & {"hdf5", "mpi"} == set(features), f"{name} features: {actual}")
            found[name] = pkg["id"]
            note(f"verified {path} features={sorted(actual)}")
        else:
            require((pkg["source"] or "").startswith("registry+"), f"unexpected source: {path}")
    require(found.keys() == local.keys(), "missing local packages")
    require(root["dependencies"] == [found["scamper"]], "unexpected consumer dependencies")
    return found


def verify(work, args, run, note):
    run(ROOT, "git", "show", "-s", "--format=%H", "HEAD")
    run(work, "cargo", "--version")
    rust = run(work, "rustc", "-vV")
    host = next(line.split()[1] for line in rust.splitlines() if line.startswith("host: "))
    local, version = package(work, run, note)
    project = consumer(work, local, version)
    failures = []
    for index, label in enumerate(args.matrix):
        features = MATRIX[label]
        flags = ["--features", ",".join(features)] if features else []
        case = work / label
        case.mkdir()
        try:
            raw = run(project, "cargo", "metadata", "--format-version=1", "--offline",
                      "--filter-platform", host, *flags, *(["--locked"] if index else []), log_output=False)
            save(case / "metadata.json", raw)
            found = audit(json.loads(raw), project, local, version, features, note)
            note(f"consumer lock sha256={digest(project / 'Cargo.lock')}")
            modes = [m for m in MODES if m != "calibrate" or not args.skip_calibrate]
            for profile in ("debug", "release"):
                selected = [m for m in modes if (m == "calibrate") == (profile == "release")]
                if not selected:
                    continue
                build = run(project, "cargo", "build", "--offline", "--locked", *flags,
                            *(["--release"] if profile == "release" else []),
                            "--message-format=json-render-diagnostics", log_output=False)
                save(case / f"{profile}.jsonl", build)
                artifacts = [json.loads(line) for line in build.splitlines()]
                compiled = {a["package_id"] for a in artifacts if a["reason"] == "compiler-artifact"}
                require(set(found.values()) <= compiled, "build did not consume all local packages")
                binary, = [a["executable"] for a in artifacts if a.get("executable")
                           and a["target"]["name"] == "j01-consumer"]
                note(f"{label}/{profile} binary sha256={digest(Path(binary))}")
                for mode in selected:
                    folder = case / mode
                    folder.mkdir()
                    output = run(folder, binary, mode)
                    lines = output.splitlines()
                    for prefix in MODES[mode]:
                        require(any(line.startswith(prefix) for line in lines), f"{mode} missing {prefix}")
                    if mode in ("smoke", "calibrate"):
                        count = 2 if mode == "smoke" else 64
                        for solver in ("cmc", "sse"):
                            require(sum(s.startswith(f"chain solver={solver} ") for s in lines) == count,
                                    f"{mode} wrong chain count for {solver}")
                    note(f"PASS {label}/{mode}")
        except Exception:
            note(traceback.format_exc())
            failures.append(label)
    require(not failures, f"failed combinations: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", nargs="+", choices=MATRIX, default=list(MATRIX))
    parser.add_argument("--skip-calibrate", action="store_true", help="omit the 64-chain release runs")
    args = parser.parse_args()
    args.matrix = list(dict.fromkeys(args.matrix))
    parent = ROOT / "target/scamper-upgrade/j01"
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=parent, prefix="verify-")).resolve()
    print(work, flush=True)
    env = os.environ.copy()
    env.setdefault("RUSTUP_TOOLCHAIN", "1.100.0")
    env.update(RUSTUP_AUTO_INSTALL="0", CARGO_NET_OFFLINE="true", CARGO_TERM_COLOR="never",
               CARGO_TARGET_DIR=str(work / "build"), CARGO_BUILD_BUILD_DIR=str(work / "build"))
    with (work / "run.log").open("x", encoding="utf-8") as log:
        def note(message):
            print(datetime.now(timezone.utc).isoformat(), message, file=log, flush=True)

        def run(cwd, *command, log_output=True):
            note(f"cwd={cwd} argv={command!r}")
            result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
            if log_output or result.returncode:
                print(result.stdout, file=log)
            print(result.stderr, file=log)
            note(f"exit={result.returncode}")
            result.check_returncode()
            return result.stdout

        note(f"{args} toolchain={env['RUSTUP_TOOLCHAIN']} script sha256={digest(Path(__file__))}")
        try:
            verify(work, args, run, note)
        except Exception:
            note(traceback.format_exc())
            note("FAIL")
            raise
        note("PASS selected checks")


if __name__ == "__main__":
    main()
