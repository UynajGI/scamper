mod bond_measure;
mod capabilities;
mod classical_update;
mod custom_classical;
mod custom_quantum;
mod custom_sampler;

use std::path::PathBuf;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "cargo run -p scamper --example extensions -- \
                     <classical | quantum | sampler NEW_DIRECTORY>";

fn main() -> Fallible<()> {
    let mut args = std::env::args_os().skip(1);
    let mode = args.next();
    let directory = args.next();
    if args.next().is_some() {
        return Err(USAGE.into());
    }
    match (mode.as_deref().and_then(|s| s.to_str()), directory) {
        (Some("classical"), None) => custom_classical::run(),
        (Some("quantum"), None) => custom_quantum::run(),
        (Some("sampler"), Some(path)) => {
            let root = PathBuf::from(path);
            std::fs::create_dir(&root)
                .map_err(|error| format!("cannot create {}: {error}", root.display()))?;
            custom_sampler::run(&root)
        }
        (Some("-h" | "--help"), None) => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}
