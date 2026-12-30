use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Consumer(PathBuf);

impl Consumer {
    fn create(mode: &str) -> std::io::Result<Self> {
        let package = Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = Path::new(env!("CARGO_TARGET_TMPDIR"));
        let path = root.join(format!("research-{mode}-{}", std::process::id()));
        fs::create_dir_all(root)?;
        fs::create_dir(&path)?;
        let project = Self(path);
        let src = project.0.join("src");
        fs::create_dir(&src)?;
        for entry in fs::read_dir(package.join("tests/research"))? {
            let entry = entry?;
            if entry.path().extension().is_some_and(|ext| ext == "rs") {
                fs::copy(entry.path(), src.join(entry.file_name()))?;
            }
        }
        fs::write(
            project.0.join("Cargo.toml"),
            format!(
                "[workspace]\n[package]\nname = \"ring-consumer\"\nversion = \"0.0.0\"\nedition = \"2021\"\n\n\
                 [dependencies]\nscamper = {{ path = {package:?} }}\n\n[profile.dev]\ndebug = 0\n"
            ),
        )?;
        // Seed resolution with the versions already built by the parent workspace.
        fs::copy(package.join("../Cargo.lock"), project.0.join("Cargo.lock"))?;
        Ok(project)
    }

    fn run(&self, mode: &str, locked: bool) -> String {
        let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("research-build");
        let parent_cargo = Path::new(env!("CARGO"));
        let mut cargo = Command::new(parent_cargo);
        // The standalone project is outside the parent workspace's toolchain override.
        let rustc = parent_cargo.with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX));
        if std::env::var_os("RUSTC").is_none() && rustc.is_file() {
            cargo.env("RUSTC", rustc);
        }
        cargo
            .current_dir(&self.0)
            .env("RUSTUP_AUTO_INSTALL", "0")
            .env("CARGO_TARGET_DIR", &target)
            .env("CARGO_BUILD_BUILD_DIR", &target)
            .args(["run", "--quiet", "--offline"]);
        if locked {
            cargo.arg("--locked");
        }
        if mode == "calibrate" {
            cargo.arg("--release");
        }
        let output = cargo.args(["--", mode]).output().expect("run consumer");
        let stdout = String::from_utf8(output.stdout).expect("consumer UTF-8 output");
        assert!(
            output.status.success(),
            "{mode} failed with {}\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        stdout
    }
}

impl Drop for Consumer {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            eprintln!("could not remove {}: {error}", self.0.display());
        }
    }
}

#[test]
fn independent_ring_consumer_replays() {
    let project = Consumer::create("smoke").expect("create independent Rust consumer");
    let first = project.run("smoke", false);
    assert_eq!(first, project.run("smoke", true));
    assert!(first.contains("sites=4 bonds=4 beta=0.5 J=1 h=0"));
    for solver in ["cmc", "sse"] {
        let prefix = format!("chain solver={solver} ");
        assert_eq!(first.lines().filter(|s| s.starts_with(&prefix)).count(), 2);
    }
    print!("{first}");
}

#[test]
fn independent_scan_appends_and_reloads() {
    let project = Consumer::create("scan").expect("create scan consumer");
    let output = project.run("scan", false);
    for solver in ["cmc", "sse"] {
        let expected = format!(
            "scan solver={solver} baseline=24 temperature=32 chains=40 offline=40 conflict=rejected"
        );
        assert_eq!(
            output.lines().filter(|s| *s == expected).count(),
            1,
            "{output}"
        );
    }
    print!("{output}");
}

#[test]
fn independent_models_use_public_extensions() {
    let project = Consumer::create("models").expect("create model consumer");
    let output = project.run("models", false);
    assert!(
        output.contains("custom_classical states=16 sectors=5 trials=64 forbidden=32 particles=ok")
    );
    assert!(output.contains("custom_quantum XY J=1,2 N_up=0..3 matrix=8x8 rejected=5"));
    print!("{output}");
}

fn check_mode(mode: &str, expected: &[&str]) {
    let project = Consumer::create(mode).expect("create research consumer");
    let output = project.run(mode, false);
    for prefix in expected {
        assert!(output.lines().any(|s| s.starts_with(prefix)), "{output}");
    }
    print!("{output}");
}

#[test]
fn independent_physics_analysis() {
    check_mode("free_energy", &["free_energy"]);
    check_mode("scaling", &["scaling"]);
    check_mode("quantum_analysis", &["quantum_analysis"]);
}

#[test]
fn independent_parallel_jobs_and_costs() {
    check_mode("batch", &["batch"]);
    check_mode("mpi_resume", &["mpi_resume"]);
    check_mode("cost", &["cost"]);
}

#[test]
fn independent_compatibility() {
    check_mode("legacy", &["legacy"]);
    check_mode("package", &["package"]);
}

#[test]
fn independent_sampler_archives_and_analyzes() {
    check_mode("sampler", &["custom_sampler"]);
}

#[test]
fn independent_diagnostics_preserve_sampling_levels() {
    check_mode("diagnostics", &["disorder", "weights"]);
}

#[test]
fn independent_precision_uses_real_measurements() {
    let project = Consumer::create("precision").expect("create precision consumer");
    let output = project.run("precision", false);
    assert!(output.contains("precision seed=122941 reason=Precision samples="));
    print!("{output}");
}

#[test]
fn independent_restart_matches_uninterrupted_chain() {
    let project = Consumer::create("restart").expect("create restart consumer");
    let output = project.run("restart", false);
    for (stage, boundary) in [("warmup", 4), ("measurement", 17), ("write", 22)] {
        let expected =
            format!("restart stage={stage} boundary={boundary} samples=32 rng=equal counts=equal");
        assert!(output.lines().any(|line| line == expected), "{output}");
    }
    print!("{output}");
}

#[test]
fn independent_reanalysis_preserves_pairs() {
    let project = Consumer::create("rebin").expect("create reanalysis consumer");
    let output = project.run("rebin", false);
    for (width, blocks, used, dropped) in [(1, 67, 67, 0), (4, 16, 64, 3), (16, 4, 64, 3)] {
        let expected = format!(
            "rebin width={width} blocks={blocks} used={used} dropped={dropped} diff=0 stderr=0"
        );
        assert_eq!(
            output.lines().filter(|s| *s == expected).count(),
            1,
            "{output}"
        );
    }
}

#[test]
#[ignore = "64 chains per solver, release physics calibration"]
fn independent_ring_consumer_calibrates() {
    let project = Consumer::create("calibrate").expect("create calibration consumer");
    let output = project.run("calibrate", false);
    print!("{output}");
    for solver in ["cmc", "sse"] {
        let prefix = format!("chain solver={solver} ");
        assert_eq!(
            output.lines().filter(|s| s.starts_with(&prefix)).count(),
            64
        );
        assert!(output.contains(&format!("summary solver={solver} ")));
        let prefix = format!("mixing solver={solver} chains=64 draws=16384 discarded=0 ");
        assert_eq!(output.lines().filter(|s| s.starts_with(&prefix)).count(), 1);
    }
    assert!(output.contains("difference cmc_minus_sse="));
}
