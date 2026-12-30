mod backend;
mod components;
mod winding;

pub(super) use backend::analyze_rows;
pub use backend::{analyze_configurations_with_backend, ConfigurationAnalysis};

pub use components::{analyze, analyze_with_labels, AnalysisError, AnalysisResult};
pub use winding::{analyze_winding, ComponentWinding, WindingError, WindingResult, WindingSummary};
