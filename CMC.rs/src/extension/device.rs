use super::{Hamiltonian, Implementation, Outcome};
use carlo_rs::compute::dense::{DenseBackend, DenseMatrix, DenseShape};
use carlo_rs::ComputeConfig;

pub(super) fn check(device: &str) -> Outcome<()> {
    match device {
        "cpu" | "gpu" | "auto" => Ok(()),
        _ => Err(format!("invalid device {device}, expected cpu/gpu/auto")),
    }
}

fn prepare(weights: &[f64]) -> Outcome<DenseMatrix> {
    let context = ComputeConfig::default()
        .build()
        .map_err(|e| e.to_string())?;
    let shape = DenseShape {
        rows: 1,
        inner: weights.len(),
        cols: 1,
    };
    let mut errors = Vec::new();
    for backend in [DenseBackend::CudaNative, DenseBackend::VulkanGpu] {
        let attempt = context
            .prepare_dense(backend, shape, weights)
            .and_then(|mut matrix| {
                // Check dispatch and readback as well as driver availability before sampling.
                matrix.apply(&vec![0.0; weights.len()])?;
                Ok(matrix)
            });
        match attempt {
            Ok(matrix) => return Ok(matrix),
            Err(e) => errors.push(format!("{backend:?}: {e}")),
        }
    }
    Err(errors.join(", "))
}

pub(super) fn select(
    h: &Hamiltonian,
    operation: &str,
    kernel: &str,
    request: &str,
) -> Outcome<(Implementation, String, Option<DenseMatrix>)> {
    check(request)?;
    let mut implementation = Implementation {
        name: format!("cmc.{kernel}"),
        device: "cpu".into(),
        precision: "f64".into(),
        workers: 1,
    };
    if request == "cpu" {
        return Ok((implementation, "requested cpu".into(), None));
    }
    let device = match operation {
        "energy" => prepare(&h.weights()),
        "magnetization" => prepare(&vec![1.0; h.topology().sites.len()]),
        _ => Err(format!("{kernel} has only a CPU implementation")),
    };
    match device {
        Ok(matrix) => {
            implementation.device = "gpu".into();
            implementation.name = format!(
                "cmc.{kernel}.dense_dot.{:?}.{}",
                matrix.plan().backend,
                matrix.name()
            );
            Ok((
                implementation,
                format!("{request}: CPU feature lookup, hardware GPU f64 dot product"),
                Some(matrix),
            ))
        }
        Err(e) if request == "auto" => {
            Ok((implementation, format!("auto selected cpu: {e}"), None))
        }
        Err(e) => Err(format!(
            "gpu unavailable: {e}. Select cpu or auto for {operation}"
        )),
    }
}
