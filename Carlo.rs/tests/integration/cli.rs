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
