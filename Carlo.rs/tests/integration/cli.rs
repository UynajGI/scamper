// CLI tests — driven through the real command surface.
//
// This file used to re-declare a private copy of `Cli`/`Commands` and parse
// that instead, so it proved clap works, not that `carlo-rs` works. The real
// types are public now (`carlo_rs::CliArgs`, `carlo_rs::CliCommands`) and
// these tests parse them.

use carlo_rs::{CliArgs, CliCommands};
use clap::Parser;

#[test]
fn test_cli_status_command() {
    let cli = CliArgs::try_parse_from(["carlo-rs", "status"]).unwrap();
    assert!(matches!(cli.command, CliCommands::Status));
    assert_eq!(cli.job_dir, std::path::PathBuf::from("."));
}

#[test]
fn test_cli_merge_and_delete_commands() {
    assert!(matches!(
        CliArgs::try_parse_from(["carlo-rs", "merge"])
            .unwrap()
            .command,
        CliCommands::Merge
    ));
    assert!(matches!(
        CliArgs::try_parse_from(["carlo-rs", "delete"])
            .unwrap()
            .command,
        CliCommands::Delete
    ));
}

#[test]
fn test_cli_plan_command_with_options() {
    let cli = CliArgs::try_parse_from(["carlo-rs", "plan", "--single", "--restart"]).unwrap();
    match cli.command {
        CliCommands::Plan { single, restart } => {
            assert!(single);
            assert!(restart);
        }
        _ => panic!("Expected Plan command"),
    }
}

#[test]
fn test_cli_plan_is_the_renamed_run_command() {
    // `run` never ran anything: it materialised the job layout and printed it.
    // The name now says so, and the old spelling must not silently come back.
    assert!(
        CliArgs::try_parse_from(["carlo-rs", "run"]).is_err(),
        "`run` was renamed to `plan`; keeping both would re-teach the wrong contract"
    );
}

#[test]
fn test_cli_job_dir_option() {
    let cli = CliArgs::try_parse_from(["carlo-rs", "--job-dir", "/tmp/job", "status"]).unwrap();
    assert_eq!(cli.job_dir, std::path::PathBuf::from("/tmp/job"));
}

#[test]
fn documented_option_order_parses() {
    // README.md and the module docs both spell the usage as
    // `carlo-rs plan --job-dir my_job/`. clap only accepts an option after the
    // subcommand when it is declared `global`, so this pins the documented form.
    let cli = CliArgs::try_parse_from(["carlo-rs", "plan", "--job-dir", "my_job"]).unwrap();
    assert_eq!(cli.job_dir, std::path::PathBuf::from("my_job"));
    assert!(matches!(cli.command, CliCommands::Plan { .. }));

    let cli = CliArgs::try_parse_from(["carlo-rs", "--job-dir", "my_job", "plan"]).unwrap();
    assert_eq!(cli.job_dir, std::path::PathBuf::from("my_job"));
}

#[test]
fn default_job_dir_is_not_read_as_its_own_config_file() {
    // `Path::with_extension("json")` leaves `.` unchanged, and `.` exists — it
    // is a directory. Treating that as a config file made every
    // `carlo-rs plan` without `--job-dir` fail with EISDIR.
    assert_eq!(carlo_rs::config_file_for(std::path::Path::new(".")), None);
    assert_eq!(carlo_rs::config_file_for(std::path::Path::new("..")), None);
    assert_eq!(
        carlo_rs::config_file_for(std::path::Path::new("/definitely/absent/job")),
        None
    );
}

#[test]
fn config_file_is_the_sibling_json_next_to_the_job_directory() {
    let cwd = tempfile::tempdir().unwrap();
    let root = cwd.path();

    let job = root.join("ising");
    std::fs::create_dir_all(&job).unwrap();
    let config = root.join("ising.json");
    std::fs::write(&config, "{}").unwrap();

    assert_eq!(carlo_rs::config_file_for(&job), Some(config));
}
