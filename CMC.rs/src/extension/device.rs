use super::{Hamiltonian, Implementation, Outcome};
use carlo_rs::compute::dense::{DenseBackend, DenseMatrix, DenseShape};
use carlo_rs::compute::{fleet::DeviceSpec, selection::Environment, ComputeContext};
use carlo_rs::ComputeConfig;

// DenseMatrix reports the worker's visible CUDA index and device name. Enrich
// it with the physical UUID when Carlo can capture the calibration environment.
fn cuda_uuid(context: &ComputeContext) -> Option<String> {
    let ordinal = context.cuda_ordinal().unwrap_or(0);
    let layout = vec![DeviceSpec::CudaNative {
        ordinal,
        capacity: 1,
        memory_limit_bytes: context.memory_limit_bytes(),
    }];
    let environment = Environment::capture(context, &[layout]).ok()?;
    let value = serde_json::to_value(environment).ok()?;
    let bytes: [u8; 16] = serde_json::from_value(value["cuda"][0]["uuid"].clone()).ok()?;
    Some(format!("{:032x}", u128::from_be_bytes(bytes)))
}

pub(super) fn check(device: &str) -> Outcome<()> {
    match device {
        "cpu" | "gpu" | "auto" => Ok(()),
        _ => Err(format!("invalid device {device}, expected cpu/gpu/auto")),
    }
}

fn prepare(weights: &[f64]) -> Outcome<(DenseMatrix, String)> {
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
                // One nonzero product avoids reduction roundoff while exercising
                // input bits that would vanish on conversion to single precision.
                let mut input = vec![0.0; weights.len()];
                let mut expected = 0.0;
                if let Some(i) = weights.iter().position(|w| *w != 0.0) {
                    input[i] = 1.0 - 2.0_f64.powi(-30);
                    expected = weights[i] * input[i];
                }
                let output = matrix.apply(&input)?;
                Ok((matrix, output == [expected]))
            });
        match attempt {
            Ok((matrix, true)) if !matrix.name().trim().is_empty() => {
                let identity = if backend == DenseBackend::CudaNative {
                    format!(
                        "{}; uuid={}",
                        matrix.name(),
                        cuda_uuid(&context).as_deref().unwrap_or("unavailable")
                    )
                } else {
                    format!("{}; uuid=unavailable", matrix.name())
                };
                return Ok((matrix, identity));
            }
            Ok(_) => errors.push(format!(
                "{backend:?}: invalid f64 readback or missing device name"
            )),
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
    remote: bool,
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
    if remote && matches!(operation, "energy" | "magnetization") {
        implementation.device = "gpu".into();
        implementation.name = format!("cmc.{kernel}.dense_dot");
        return Ok((
            implementation,
            "GPU f64 availability pending launch".into(),
            None,
        ));
    }
    let device = match operation {
        "energy" => prepare(&h.weights()),
        "magnetization" => prepare(&vec![1.0; h.topology().sites.len()]),
        _ => Err(format!("{kernel} has only a CPU implementation")),
    };
    match device {
        Ok((matrix, identity)) => {
            implementation.device = "gpu".into();
            implementation.name = format!(
                "cmc.{kernel}.dense_dot.{:?}.{identity}",
                matrix.plan().backend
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
