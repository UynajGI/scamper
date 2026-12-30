use crate::{disorder_example, weights_example, Fallible};

pub fn run() -> Fallible<()> {
    disorder_example::run()?;
    weights_example::run()
}
