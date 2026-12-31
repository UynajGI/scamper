//! Mechanical enforcement of the family boundaries described in
//! `docs/plans/2026-10-30-qmc-rs-development-plan.md` (rules R1-R6 and R9).
//!
//! R1 — `lib.rs` exposes modules only. R2 — families never import each other.
//! R3 — the shared leaves (`capabilities`, `adapters`, `analysis`, `graph`,
//! `algorithm`) stay family-free. R4 — Carlo.rs hosting types appear only in the
//! adapters. R5 — physics modules return their own family error, so the host
//! `CarloError` is converted in the adapter alone. R6 — `CsrGraph` lives in
//! `graph`. R9 — a family is a new top-level module, and every top-level module
//! that carries a Carlo adapter must be registered in [`FAMILIES`].
//!
//! These checks are intentionally textual: they catch the accidental
//! `use crate::<other_family>` and flat re-export that a review can miss,
//! without adding a dependency or a build script.

use std::collections::BTreeSet;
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

/// Source lines with the `//`-prefixed ones removed. `///` and `//!` start
/// with `//`, so doc comments and intra-doc links are filtered out too.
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

/// Registered product lines. R9 makes a new family a new top-level module, so a
/// directory listed here owns its own state, kernels, and measurement types.
const FAMILIES: [&str; 6] = [
    "lattice",
    "impurity",
    "variational",
    "fermion",
    "steady",
    "diagrammatic",
];

/// Shared leaves that are directories. No family-specific knowledge is allowed.
const SHARED_LEAF_DIRS: [&str; 3] = ["capabilities", "adapters", "analysis"];

/// Shared leaves that are single files.
const SHARED_LEAF_FILES: [&str; 2] = ["src/graph.rs", "src/algorithm.rs"];

fn is_family_file(rel: &str) -> Option<&str> {
    let rest = rel.strip_prefix("src/")?;
    let (family, _) = rest.split_once('/')?;
    FAMILIES.contains(&family).then_some(family)
}

/// True for the files R4/R5 let speak to Carlo.rs directly.
fn is_carlo_adapter(rel: &str) -> bool {
    rel.ends_with("/mc.rs")
        || rel.ends_with("/adapters/carlo.rs")
        || rel.ends_with("/prelude.rs")
        || rel.ends_with("/lib.rs")
}

/// R9: a top-level module that carries a Carlo adapter (`mc.rs`) is a family
/// and must be registered. `src/adapters/` holds `carlo.rs`, not `mc.rs`, so it
/// is not mistaken for a family. The reverse direction is allowed: `variational`
/// has no `mc.rs` yet and is legitimately registered ahead of its adapter.
#[test]
fn every_family_with_a_carlo_adapter_is_listed() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut missing = BTreeSet::new();
    for entry in fs::read_dir(&root).expect("read src directory") {
        let path = entry.expect("directory entry").path();
        if !path.is_dir() {
            continue;
        }
        let mut sources = Vec::new();
        source_files(&path, &mut sources);
        let adapted = sources
            .iter()
            .any(|source| source.file_name().is_some_and(|file| file == "mc.rs"));
        let name = path
            .file_name()
            .expect("directory name")
            .to_string_lossy()
            .into_owned();
        if adapted && !FAMILIES.contains(&name.as_str()) {
            missing.insert(name);
        }
    }
    assert!(
        missing.is_empty(),
        "these top-level modules contain a Carlo adapter (`mc.rs`) but are missing from \
         FAMILIES: {}; register the family (R9) or move the adapter out of a top-level module",
        missing.into_iter().collect::<Vec<_>>().join(", ")
    );
}

#[test]
fn families_do_not_import_each_other() {
    for (path, text) in all_sources() {
        let rel = relative(&path);
        let Some(family) = is_family_file(&rel) else {
            continue; // top-level leaf such as algorithm.rs / graph.rs
        };
        for other in FAMILIES.iter().filter(|other| **other != family) {
            let needle = format!("crate::{other}::");
            assert!(
                !mentions(&text, &needle),
                "{rel} imports `{needle}`; families must not depend on each other"
            );
        }
    }
}

/// R6: `CsrGraph` belongs to the shared `graph` module, so only the
/// lattice-based families may depend on it. The other half of the old check —
/// that `graph`, `algorithm`, and `capabilities` never import a family — now
/// lives in [`shared_leaves_do_not_depend_on_families`], which covers all five
/// shared leaves in one place instead of two.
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
    }
}

/// R3: the shared leaves carry no family knowledge, in either direction of the
/// dependency. `analysis/resummation.rs` links `crate::diagrammatic::cdet` from
/// its `//!` header and `///` doc comments; [`code_lines`] drops those lines, so
/// only real code is asserted on.
#[test]
fn shared_leaves_do_not_depend_on_families() {
    for (path, text) in all_sources() {
        let rel = relative(&path);
        let shared = SHARED_LEAF_DIRS
            .iter()
            .any(|leaf| rel.starts_with(&format!("src/{leaf}/")))
            || SHARED_LEAF_FILES.iter().any(|leaf| rel == *leaf);
        if !shared {
            continue;
        }
        for family in FAMILIES {
            let needle = format!("crate::{family}::");
            assert!(
                !mentions(&text, &needle),
                "{rel} is a family-independent shared leaf, but imports `{needle}`"
            );
        }
    }
}

/// R5: a family module returns its own error; the host `CarloError` is
/// converted in the adapter. Files allowed to name it are the Carlo adapters
/// (`*/mc.rs`, `*/adapters/carlo.rs`) and the crate facade (`prelude.rs`,
/// `lib.rs`).
///
/// The impurity estimator registration used to be the one exception: the
/// physics modules named `CarloError` because the `Evaluator` closure
/// signature forces it. Those helpers now live in
/// `src/impurity/adapters/carlo.rs`, so the exemption list is empty and the
/// rule holds without asterisks.
#[test]
fn family_errors_do_not_leak_the_host_error() {
    let mut violations = Vec::new();
    for (path, text) in all_sources() {
        let rel = relative(&path);
        if is_family_file(&rel).is_none() || is_carlo_adapter(&rel) {
            continue;
        }
        for (index, line) in text.lines().enumerate() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            if line.contains("CarloError") {
                violations.push(format!("{rel}:{}: {}", index + 1, line.trim()));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "family modules must not name the Carlo.rs host error; convert it in the adapter \
         (`*/mc.rs`, `*/adapters/carlo.rs`) instead:\n{}",
        violations.join("\n")
    );
}

#[test]
fn hosting_identifiers_respect_token_boundaries() {
    assert!(names_identifier(
        "use carlo_rs::{Context, MpiBackend};",
        "Context"
    ));
    assert!(names_identifier("carlo_rs::Context::new()", "Context"));
    assert!(!names_identifier(
        "use carlo_rs::ComputeContext;",
        "Context"
    ));
    assert!(!names_identifier("carlo_rs::Context_v2", "Context"));
}

fn names_identifier(line: &str, name: &str) -> bool {
    line.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|token| token == name)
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
        if is_carlo_adapter(&rel) {
            continue;
        }
        for line in code_lines(&text) {
            if !line.contains("carlo_rs::") {
                continue;
            }
            for name in hosting {
                assert!(
                    !names_identifier(line, name),
                    "{rel} uses Carlo hosting type `{name}` outside an adapter: {line}"
                );
            }
        }
    }
}
