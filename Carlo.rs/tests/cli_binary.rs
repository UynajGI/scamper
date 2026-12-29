//! CLI process tests run in their own executable. Spawning children while other
//! threads in the same process have HDF5 files open can prolong file locks.

/// Run the real `carlo-rs` binary in `cwd` with `args`.
fn run_binary(cwd: &std::path::Path, args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_carlo-rs"))
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("the carlo-rs binary must be runnable")
}

#[test]
fn plan_honours_an_absolute_job_dir_from_the_documented_option_position() {
    let cwd = tempfile::tempdir().unwrap();
    let root = cwd.path();
    let job = root.join("deep").join("ising");
    let output = run_binary(root, &["plan", "--job-dir", &job.to_string_lossy()]);
    assert!(
        output.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    assert!(
        job.join(".data").is_dir(),
        "job directory {} was not created; stdout was {}",
        job.join(".data").display(),
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        !root.join("ising").exists(),
        "the job was created under the basename in the current directory"
    );
}

#[test]
fn restart_with_a_sibling_config_only_resets_the_requested_job() {
    let cwd = tempfile::tempdir().unwrap();
    let root = cwd.path();
    let job = root.join("jobs/ising");
    for dir in [root, job.as_path()] {
        std::fs::create_dir_all(dir.join(".data")).unwrap();
        std::fs::write(dir.join(".data/old"), "old").unwrap();
        std::fs::write(dir.join("study.results.json"), "[]").unwrap();
    }
    std::fs::write(
        job.with_extension("json"),
        r#"{"name":"study","tasks":[{"name":"cold","params":{"sweeps":8,"thermalization":2,"binsize":1}}]}"#,
    )
    .unwrap();

    let output = run_binary(root, &["plan", "--job-dir", "jobs/ising", "--restart"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        root.join(".data/old").is_file(),
        "restart touched the working directory"
    );
    assert!(root.join("study.results.json").is_file());
    assert!(!job.join(".data/old").exists());
    assert!(!job.join("study.results.json").exists());
    assert!(job.join(".data/cold").is_dir());
}

#[test]
fn restart_rejects_paths_in_configured_names_before_deleting_data() {
    let cwd = tempfile::tempdir().unwrap();
    let root = cwd.path();
    let job = root.join("ising");
    std::fs::create_dir_all(job.join(".data")).unwrap();
    std::fs::write(job.join(".data/old"), "old").unwrap();
    std::fs::write(root.join("other.results.json"), "[]").unwrap();

    for (name, task) in [("../other", "cold"), ("study", "../other")] {
        let config = serde_json::json!({
            "name": name,
            "tasks": [{"name": task, "params": {"sweeps": 8, "thermalization": 2, "binsize": 1}}]
        });
        std::fs::write(job.with_extension("json"), config.to_string()).unwrap();
        let output = run_binary(root, &["plan", "--job-dir", "ising", "--restart"]);
        assert!(!output.status.success(), "accepted job {name}, task {task}");
        assert!(root.join("other.results.json").is_file());
        assert!(job.join(".data/old").is_file());
    }
}

#[test]
fn restart_does_not_clear_data_when_a_configured_task_is_invalid() {
    let cwd = tempfile::tempdir().unwrap();
    let root = cwd.path();
    std::fs::create_dir_all(root.join("ising/.data")).unwrap();
    std::fs::write(root.join("ising/.data/old"), "old").unwrap();
    let missing_binsize = r#"{"tasks":[{"name":"cold","params":{"sweeps":8,"thermalization":2}}]}"#;
    // Library callers still get the legacy behavior of skipping incomplete tasks.
    assert!(carlo_rs::JobInfo::from_config(missing_binsize)
        .unwrap()
        .tasks
        .is_empty());
    for (input, field) in [
        (missing_binsize, "binsize"),
        (r#"{"tasks":{}}"#, "tasks"),
        ("[]", "job"),
    ] {
        std::fs::write(root.join("ising.json"), input).unwrap();
        let output = run_binary(root, &["plan", "--job-dir", "ising", "--restart"]);
        assert!(!output.status.success(), "accepted {input}");
        assert!(String::from_utf8_lossy(&output.stderr).contains(field));
        assert!(root.join("ising/.data/old").is_file());
    }
}

#[test]
fn plan_with_the_default_job_dir_does_not_fail_on_the_current_directory() {
    // `Path::with_extension("json")` leaves `.` unchanged; the old code then
    // tried to read the current directory as a config file and exited with
    // `Is a directory (os error 21)`.
    let cwd = tempfile::tempdir().unwrap();
    let root = cwd.path();
    let output = run_binary(root, &["plan"]);
    assert!(
        output.status.success(),
        "plan with the default job dir failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(root.join(".data").is_dir());
}

#[test]
fn the_old_run_subcommand_is_rejected_by_the_binary_too() {
    let cwd = tempfile::tempdir().unwrap();
    let output = run_binary(cwd.path(), &["run"]);
    assert_eq!(
        output.status.code(),
        Some(2),
        "clap usage errors exit with 2"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("unrecognized subcommand"),
        "unexpected stderr: {stderr}"
    );
}
