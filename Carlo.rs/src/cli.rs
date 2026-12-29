//! Command line interface for Carlo.
//!
//! The CLI provides tools for managing Monte Carlo simulations:
//!
//! # Commands
//!
//! - `carlo-rs plan`: Create job infrastructure for an application-owned simulation
//!   (the subcommand does not run the simulation; see `carlo-rs plan --help`)
//! - `carlo-rs status`: Check simulation progress
//! - `carlo-rs merge`: Combine results from completed runs
//! - `carlo-rs delete`: Remove simulation data
//!
//! # Usage
//!
//! ```bash
//! # Create job infrastructure for an application-owned simulation
//! carlo-rs plan --job-dir my_job/
//!
//! # Check progress
//! carlo-rs status --job-dir my_job/
//!
//! # Merge results (requires hdf5 feature)
//! carlo-rs merge --job-dir my_job/
//!
//! # Clean up
//! carlo-rs delete --job-dir my_job/
//! ```
//!
//! # Options
//!
//! - `-s, --single`: Plan for a single-threaded application simulation
//! - `-r, --restart`: Delete existing data and start fresh
//!
//! # Job Directory Structure
//!
//! ```text
//! my_job.json           # Optional configuration beside the job directory
//! my_job/
//! └── .data/
//!     ├── task1/
//!     │   ├── run1.meas.h5
//!     │   ├── run2.meas.h5
//!     │   └── results.json
//!     └── task2/
//!         └── ...
//! ```

use crate::{job::JobInfo, progress::print_status_table, CarloError};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

#[cfg(feature = "hdf5")]
use crate::merge::{merge_results, MergeOptions};

#[derive(Parser)]
#[command(name = "carlo-rs")]
#[command(about = "Monte Carlo simulation framework", version)]
pub struct Cli {
    /// Directory containing the job's .data folder
    ///
    /// For --job-dir jobs/ising, the optional configuration is jobs/ising.json.
    #[arg(short, long, global = true, default_value = ".")]
    pub job_dir: PathBuf,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Prepare job directories without running a simulation
    ///
    /// Run your application to perform the simulation sweeps.
    Plan {
        /// Prepare for a single-threaded application simulation
        #[arg(short, long)]
        single: bool,
        /// Delete existing files and start fresh
        #[arg(short, long)]
        restart: bool,
    },
    /// Check simulation progress
    Status,
    /// Merge results from runs
    Merge,
    /// Delete simulation data
    Delete,
}

/// Entry point used by the `carlo-rs` binary.
pub fn run() -> Result<(), CarloError> {
    let cli = Cli::parse();
    dispatch(cli)
}

/// Execute a parsed [`Cli`].
///
/// Public so tests can drive the real command surface instead of a copy of it.
pub fn dispatch(cli: Cli) -> Result<(), CarloError> {
    let job = build_job_info(&cli.job_dir)?;

    match cli.command {
        Commands::Plan { single, restart } => cli_plan(&job, single, restart),
        Commands::Status => cli_status(&job),
        Commands::Merge => cli_merge(&job),
        Commands::Delete => cli_delete(&job),
    }
}

/// Return the sibling JSON file, if present. `with_extension` leaves `.` and
/// `..` unchanged, so checking that the candidate is a file matters here.
pub fn config_file_for(job_dir: &Path) -> Option<PathBuf> {
    let config_file = job_dir.with_extension("json");
    config_file.is_file().then_some(config_file)
}

// The job name forms a results filename and each task name forms a directory.
// Check both before a command such as `plan --restart` can delete any files.
fn check_name(field: &str, name: &str) -> Result<(), CarloError> {
    if Path::new(name).file_name() != Some(std::ffi::OsStr::new(name)) {
        return Err(CarloError::InvalidConfig {
            field: field.into(),
            reason: format!("expected a single file name, got {name:?}"),
        });
    }
    Ok(())
}

fn build_job_info(job_dir: &Path) -> Result<JobInfo, CarloError> {
    let job = if let Some(config_file) = config_file_for(job_dir) {
        let content =
            std::fs::read_to_string(&config_file).map_err(|source| CarloError::IoError {
                path: config_file,
                source,
            })?;
        let job = JobInfo::from_cli_config(&content)?;
        check_name("name", job.name())?;
        for task in &job.tasks {
            check_name("tasks.name", task.name())?;
        }
        job
    } else {
        JobInfo::new(
            &job_dir.to_string_lossy(),
            "unknown",
            "Xoshiro256PlusPlus",
            vec![],
            std::time::Duration::from_secs(3600),
            std::time::Duration::from_secs(86400),
            1,
        )
    };
    // Keep the original OS path for all I/O, even if the display name is lossy.
    Ok(job.with_job_dir(job_dir))
}

fn cli_plan(job: &JobInfo, single: bool, restart: bool) -> Result<(), CarloError> {
    if restart {
        cli_delete(job)?;
    }

    // Create directories
    job.create_directories()?;

    let mode = if single {
        "single-threaded"
    } else {
        "MPI parallel"
    };
    tracing::info!(
        "Preparing simulation '{}' infrastructure in {} mode",
        job.name(),
        mode
    );

    // The simulation loop is owned by the application crate; this command
    // only materialises the job layout those runs will write into.
    println!(
        "Job directory (infrastructure only, no sweeps executed): {:?}",
        job.dir()
    );
    println!("Tasks: {}", job.tasks.len());
    println!("Run time: {:?}", job.run_time());
    println!("Checkpoint interval: {:?}", job.checkpoint_time());

    Ok(())
}

fn cli_status(job: &JobInfo) -> Result<(), CarloError> {
    let tasks = job.read_progress();

    if tasks.is_empty() {
        println!("No progress data found. Has the simulation been started?");
        return Ok(());
    }

    print_status_table(&tasks);

    let all_done = tasks.iter().all(|t| t.sweeps >= t.target_sweeps);
    if all_done {
        std::process::exit(0);
    } else {
        std::process::exit(1);
    }
}

fn cli_merge(job: &JobInfo) -> Result<(), CarloError> {
    println!("Merging results for job '{}'...", job.name());

    #[cfg(feature = "hdf5")]
    {
        let mut success_count = 0;
        let mut error_count = 0;

        for task in &job.tasks {
            let task_dir = job.task_dir(task);
            match merge_results(&task_dir, &MergeOptions::default()) {
                Ok(results) => {
                    // Convert params (String→String) to JSON with typed values
                    let params_json: serde_json::Map<String, serde_json::Value> = task
                        .params()
                        .iter()
                        .map(|(k, v)| {
                            // Try integer, then float, fall back to string
                            let val = v
                                .parse::<i64>()
                                .map(serde_json::Value::from)
                                .or_else(|_| v.parse::<f64>().map(serde_json::Value::from))
                                .unwrap_or_else(|_| serde_json::Value::String(v.clone()));
                            (k.clone(), val)
                        })
                        .collect();

                    // Build Carlo.jl-compatible task result wrapper.
                    //
                    // `results` is a `HashMap`, but `serde_json::Map` is
                    // `BTreeMap`-backed here (this workspace does not enable
                    // `preserve_order`), so the observables come out sorted and
                    // two identical merges write identical bytes.
                    let task_result = serde_json::json!({
                        "task": task.name(),
                        "parameters": params_json,
                        "results": results,
                    });

                    let result_file = task_dir.join("results.json");
                    let output = serde_json::to_string_pretty(&task_result)
                        .map_err(CarloError::SerializationError)?;
                    std::fs::write(&result_file, output).map_err(|e| CarloError::IoError {
                        path: result_file,
                        source: e,
                    })?;
                    success_count += 1;
                    println!("  ✓ Merged {}", task.name());
                }
                Err(e) => {
                    tracing::warn!("Failed to merge {}: {}", task.name(), e);
                    error_count += 1;
                }
            }
        }

        // Concatenate all results
        job.concatenate_results()?;

        println!(
            "Merged {}/{} tasks successfully",
            success_count,
            job.tasks.len()
        );
        if error_count > 0 {
            println!("{} tasks had errors", error_count);
        }
    }

    #[cfg(not(feature = "hdf5"))]
    {
        println!("Merge requires 'hdf5' feature. Recompile with --features hdf5");
        // Still try to concatenate existing results
        job.concatenate_results()?;
    }

    Ok(())
}

fn cli_delete(job: &JobInfo) -> Result<(), CarloError> {
    let results_file = job.result_filename();
    if results_file.exists() {
        std::fs::remove_file(&results_file).map_err(|e| CarloError::IoError {
            path: results_file,
            source: e,
        })?;
    }

    if job.dir().exists() {
        std::fs::remove_dir_all(job.dir()).map_err(|e| CarloError::IoError {
            path: job.dir().clone(),
            source: e,
        })?;
    }

    println!("Deleted job data for '{}'", job.name());
    Ok(())
}
