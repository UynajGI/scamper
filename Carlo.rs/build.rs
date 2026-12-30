use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

use sha2::{Digest, Sha256};

fn input(hash: &mut Sha256, name: &str, value: &[u8]) {
    for bytes in [name.as_bytes(), value] {
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
}

fn sources(hash: &mut Sha256, dir: &Path) {
    let mut paths: Vec<_> = fs::read_dir(dir)
        .expect("read source directory")
        .map(|entry| entry.expect("read source entry").path())
        .collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            sources(hash, &path);
        } else {
            let name = path.to_str().expect("UTF-8 source path").replace('\\', "/");
            input(hash, &name, &fs::read(path).expect("read source file"));
        }
    }
}

fn main() {
    let mut hash = Sha256::new();
    println!("cargo:rerun-if-changed=src");
    sources(&mut hash, Path::new("src"));
    for path in ["build.rs", "Cargo.toml"] {
        println!("cargo:rerun-if-changed={path}");
        input(&mut hash, path, &fs::read(path).expect("read build input"));
    }

    // In this checkout the workspace is one level up. A packaged crate
    // can have its own lockfile or no visible lockfile at all.
    let workspace = Path::new("../Cargo.toml").is_file() && !Path::new("Cargo.toml.orig").exists();
    let lock = if workspace {
        println!("cargo:rerun-if-changed=../Cargo.toml");
        input(
            &mut hash,
            "workspace/Cargo.toml",
            &fs::read("../Cargo.toml").expect("read workspace manifest"),
        );
        "../Cargo.lock"
    } else {
        "Cargo.lock"
    };
    if Path::new(lock).is_file() {
        println!("cargo:rerun-if-changed={lock}");
        input(
            &mut hash,
            "Cargo.lock",
            &fs::read(lock).expect("read lockfile"),
        );
    }

    let rustc = Command::new(env::var_os("RUSTC").expect("Cargo sets RUSTC"))
        .arg("-vV")
        .output()
        .expect("query rustc version");
    assert!(rustc.status.success(), "rustc -vV failed");
    input(&mut hash, "rustc", &rustc.stdout);

    // Cargo tracks its own build settings. Only the digest reaches the binary.
    for key in [
        "TARGET",
        "PROFILE",
        "OPT_LEVEL",
        "DEBUG",
        "CARGO_PKG_VERSION",
    ] {
        input(
            &mut hash,
            key,
            env::var(key).expect("Cargo build setting").as_bytes(),
        );
    }
    let mut keys: Vec<_> = env::vars_os()
        .filter_map(|(key, _)| key.into_string().ok())
        .filter(|key| key.starts_with("CARGO_FEATURE_") || key.starts_with("CARGO_CFG_"))
        .collect();
    keys.sort();
    for key in keys {
        input(
            &mut hash,
            &key,
            env::var(&key).expect("Cargo cfg").as_bytes(),
        );
    }
    let flags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let root = env::current_dir().expect("package directory");
    let mut flags = flags.replace(root.to_string_lossy().as_ref(), "$PACKAGE");
    if workspace {
        if let Some(parent) = root.parent() {
            flags = flags.replace(parent.to_string_lossy().as_ref(), "$WORKSPACE");
        }
    }
    input(&mut hash, "rustflags", flags.as_bytes());
    println!("cargo:rustc-env=CARLO_BUILD_SHA256={:x}", hash.finalize());
}
