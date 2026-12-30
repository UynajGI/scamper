//! Fixed-shape, row-major f64 GEMM on a Vulkan compute device.

use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::Duration;

use wgpu::{BufferUsages, DeviceType};

use super::ComputeError;

// Must match both axes of @workgroup_size in dense.wgsl.
const SIDE: u32 = 8;
const ELEMENT_BYTES: u64 = size_of::<f64>() as u64;

fn select_adapter(
    software: bool,
    largest_buffer: u64,
    groups: (u32, u32),
) -> Result<wgpu::Adapter, ComputeError> {
    let backends = wgpu::Backends::VULKAN;
    if !wgpu::Instance::enabled_backend_features().contains(backends) {
        return Err(ComputeError::Unsupported(
            "Vulkan unavailable on this target",
        ));
    }
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        ..Default::default()
    });
    let mut missing = None;
    for adapter in instance.enumerate_adapters(backends) {
        match adapter.get_info().device_type {
            DeviceType::Cpu if software => {}
            DeviceType::IntegratedGpu | DeviceType::DiscreteGpu if !software => {}
            _ => continue,
        }
        if !adapter.features().contains(wgpu::Features::SHADER_F64) {
            missing.get_or_insert("Vulkan adapter lacks SHADER_F64");
            continue;
        }
        let limits = adapter.limits();
        if largest_buffer > limits.max_buffer_size
            || largest_buffer > u64::from(limits.max_storage_buffer_binding_size)
            || limits.max_bind_groups < 1
            || limits.max_bindings_per_bind_group < 3
            || limits.max_storage_buffers_per_shader_stage < 3
            || limits.max_compute_workgroup_size_x < SIDE
            || limits.max_compute_workgroup_size_y < SIDE
            || limits.max_compute_workgroup_size_z < 1
            || limits.max_compute_invocations_per_workgroup < SIDE * SIDE
            || limits.max_compute_workgroups_per_dimension < groups.0.max(groups.1)
        {
            missing = Some("insufficient Vulkan buffer or compute limits for f64 GEMM");
            continue;
        }
        return Ok(adapter);
    }
    let no_adapter = if software {
        "no Vulkan CPU adapter"
    } else {
        "no integrated or discrete Vulkan GPU"
    };
    Err(ComputeError::Unsupported(missing.unwrap_or(no_adapter)))
}

pub(super) struct VulkanDense {
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    // The bind group retains the immutable left buffer for the plan's lifetime.
    bindings: wgpu::BindGroup,
    right: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    groups: (u32, u32),
    failure: Arc<OnceLock<String>>,
}

impl VulkanDense {
    pub(super) fn new(
        software: bool,
        m: usize,
        k: usize,
        n: usize,
        left: &[f64],
    ) -> Result<Self, ComputeError> {
        // The common layer has checked all three element counts against u32::MAX.
        let groups = ((n as u32).div_ceil(SIDE), (m as u32).div_ceil(SIDE));
        let left_size = (m * k) as u64 * ELEMENT_BYTES;
        let right_size = (k * n) as u64 * ELEMENT_BYTES;
        let output_size = (m * n) as u64 * ELEMENT_BYTES;
        let largest = left_size.max(right_size).max(output_size);
        let adapter = select_adapter(software, largest, groups)?;
        let name = adapter.get_info().name;
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("Carlo dense"),
            required_features: wgpu::Features::SHADER_F64,
            required_limits: adapter.limits(),
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .map_err(|e| ComputeError::Execution(format!("Vulkan device {name}: {e}")))?;

        let failure = Arc::new(OnceLock::new());
        let errors = Arc::clone(&failure);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let _ = errors.set(format!("Vulkan: {error}"));
        }));
        let lost = Arc::clone(&failure);
        device.set_device_lost_callback(move |reason, message| {
            let _ = lost.set(format!("Vulkan device lost ({reason:?}): {message}"));
        });

        let module = device.create_shader_module(wgpu::include_wgsl!("dense.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Carlo dense"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("M", m as f64), ("K", k as f64), ("N", n as f64)],
                ..Default::default()
            },
            cache: None,
        });
        if let Some(message) = failure.get() {
            return Err(ComputeError::Execution(message.clone()));
        }

        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = BufferUsages::STORAGE | BufferUsages::COPY_DST;
        let lhs = buffer("dense left", left_size, input);
        let right = buffer("dense right", right_size, input);
        let output = buffer(
            "dense output",
            output_size,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let readback = buffer(
            "dense readback",
            output_size,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        );
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dense buffers"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lhs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: right.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let plan = Self {
            name,
            device,
            queue,
            pipeline,
            bindings,
            right,
            output,
            readback,
            groups,
            failure,
        };
        plan.check()?;
        plan.upload(&lhs, left)?;
        Ok(plan)
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    fn check(&self) -> Result<(), ComputeError> {
        match self.failure.get() {
            Some(message) => Err(ComputeError::Execution(message.clone())),
            None => Ok(()),
        }
    }

    fn upload(&self, buffer: &wgpu::Buffer, values: &[f64]) -> Result<(), ComputeError> {
        let size = wgpu::BufferSize::new(buffer.size())
            .ok_or(ComputeError::InvalidInput("empty Vulkan buffer"))?;
        let mut staging = self
            .queue
            .write_buffer_with(buffer, 0, size)
            .ok_or_else(|| ComputeError::Execution("Vulkan dense upload failed".into()))?;
        for (dst, value) in staging.as_chunks_mut::<8>().0.iter_mut().zip(values) {
            *dst = value.to_le_bytes();
        }
        drop(staging);
        self.check()
    }

    pub(super) fn apply(&mut self, right: &[f64]) -> Result<Vec<f64>, ComputeError> {
        self.check()?;
        let mut result = Vec::new();
        result
            .try_reserve_exact((self.output.size() / ELEMENT_BYTES) as usize)
            .map_err(|e| ComputeError::Execution(e.to_string()))?;
        self.upload(&self.right, right)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.readback, 0, self.output.size());
        let submission = self.queue.submit([encoder.finish()]);
        self.check()?;
        self.map_readback(submission)?;
        {
            let bytes = self.readback.get_mapped_range(..);
            let (values, _) = bytes.as_chunks::<8>();
            result.extend(values.iter().copied().map(f64::from_le_bytes));
        }
        self.readback.unmap();
        self.check()?;
        Ok(result)
    }

    fn map_readback(&self, submission: wgpu::SubmissionIndex) -> Result<(), ComputeError> {
        let (sender, receiver) = mpsc::sync_channel(1);
        self.readback
            .map_async(wgpu::MapMode::Read, .., move |status| {
                let _ = sender.send(status);
            });
        let timeout = Duration::from_secs(60);
        let wait = wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(timeout),
        };
        // A failed or pending map cannot safely be reused. Retire the plan on
        // any failure, including wgpu 27's panic on fatal native poll errors.
        let status = match catch_unwind(AssertUnwindSafe(|| self.device.poll(wait))) {
            Ok(Ok(_)) => receiver
                .recv_timeout(timeout)
                .map_err(|e| format!("Vulkan readback callback: {e}"))
                .and_then(|status| status.map_err(|e| format!("Vulkan mapping: {e}"))),
            Ok(Err(e)) => Err(format!("Vulkan poll: {e}")),
            Err(_) => Err("Vulkan device failed during poll".into()),
        };
        if let Err(message) = status {
            let _ = self.failure.set(message);
        }
        self.check()
    }
}
