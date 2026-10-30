//! Mechanical enforcement of the family boundaries described in
//! `docs/plans/2026-10-30-qmc-rs-development-plan.md` (rules R1-R6).
//!
//! These checks are intentionally textual: they catch the accidental
//! `use crate::<other_family>` and flat re-export that a review can miss,
//! without adding a dependency or a build script.

use std::fs;
use std::path::{Path, PathBuf};

fn source_files(root: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(root).expect("read src directory") {
        let entry = entry.expect("directory entry");
        let path = entry.path();
        if path.is_dir() {
            source_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

fn all_sources() -> Vec<(PathBuf, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut paths = Vec::new();
    source_files(&root, &mut paths);
    paths
        .into_iter()
        .map(|path| {
            let text = fs::read_to_string(&path).expect("read source file");
            (path, text)
        })
        .collect()
}

fn relative(path: &Path) -> String {
    path.strip_prefix(Path::new(env!("CARGO_MANIFEST_DIR")))
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn code_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines().filter(|line| {
        let trimmed = line.trim_start();
        !trimmed.starts_with("//")
    })
}

fn mentions(text: &str, needle: &str) -> bool {
    code_lines(text).any(|line| line.contains(needle))
}

#[test]
fn lib_rs_has_no_flat_reexports() {
    let lib = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lib.rs"))
        .expect("read lib.rs");
    let offenders: Vec<&str> = code_lines(&lib)
        .filter(|line| line.trim_start().starts_with("pub use "))
        .collect();
    assert!(
        offenders.is_empty(),
        "lib.rs must expose modules only; move these into prelude or the owning module:\n{}",
        offenders.join("\n")
    );
}

const FAMILIES: [&str; 5] = ["lattice", "impurity", "variational", "fermion", "steady"];

#[test]
fn families_do_not_import_each_other() {
    for (path, text) in all_sources() {
        let rel = relative(&path);
        let Some(rest) = rel.strip_prefix("src/") else {
            continue;
        };
        let Some((family, _)) = rest.split_once('/') else {
            continue; // top-level leaf such as algorithm.rs / graph.rs
        };
        if !FAMILIES.contains(&family) {
            continue;
        }
        for other in FAMILIES.iter().filter(|other| **other != family) {
            let needle = format!("crate::{other}::");
            assert!(
                !mentions(&text, &needle),
                "{rel} imports `{needle}`; families must not depend on each other"
            );
        }
    }
}

#[test]
fn graph_is_shared_and_not_family_owned() {
    for (path, text) in all_sources() {
        let rel = relative(&path);
        if rel.contains("src/impurity/") || rel.contains("src/variational/") {
            assert!(
                !mentions(&text, "crate::graph::"),
                "{rel} imports the shared CSR graph; only lattice-based families may use it"
            );
        }
        if rel.ends_with("src/graph.rs")
            || rel.ends_with("src/algorithm.rs")
            || rel.contains("src/capabilities/")
        {
            for family in FAMILIES {
                let needle = format!("crate::{family}::");
                assert!(
                    !mentions(&text, &needle),
                    "{rel} must remain a family-independent leaf, but imports `{needle}`"
                );
            }
        }
    }
}

#[test]
fn hosting_types_stay_in_adapters() {
    let hosting = [
        "CarloError",
        "Context",
        "FromParams",
        "MonteCarlo",
        "Params",
        "Scheduler",
    ];
    for (path, text) in all_sources() {
        let rel = relative(&path);
        let allowed = rel.ends_with("/mc.rs")
            || rel.ends_with("/adapters/carlo.rs")
            || rel.ends_with("/prelude.rs")
            || rel.ends_with("/lib.rs");
        if allowed {
            continue;
        }
        for line in code_lines(&text) {
            if !line.contains("carlo_rs::") {
                continue;
            }
            // Evaluator registration helpers are the documented exception:
            // they live next to the physics observables they register.
            if line.contains("Evaluator") {
                continue;
            }
            for name in hosting {
                assert!(
                    !line.contains(name),
                    "{rel} uses Carlo hosting type `{name}` outside an adapter: {line}"
                );
            }
        }
    }
}
