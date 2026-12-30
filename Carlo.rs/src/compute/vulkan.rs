//! Vulkan word execution. Only the pipeline and device state persist across chunks.

use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::Duration;

use wgpu::{BufferUsages, DeviceType};

use super::words::{WordBackend, WordDevice, WordOp, MAX_WORD_OPS};
use super::ComputeError;

// Must match @workgroup_size in words.wgsl.
const WORKGROUP_SIZE: u32 = 128;
const WORD_BYTES: u64 = size_of::<u32>() as u64;

fn capacity(limits: &wgpu::Limits) -> usize {
    let bytes = limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size))
        .min(isize::MAX as u64);
    if limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
        || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
        || limits.max_storage_buffers_per_shader_stage < 3
        || bytes / WORD_BYTES < MAX_WORD_OPS as u64
    {
        return 0;
    }
    let groups = u64::from(limits.max_compute_workgroups_per_dimension);
    (bytes / WORD_BYTES).min(groups * u64::from(WORKGROUP_SIZE)) as usize
}

fn adapters() -> Result<Vec<(wgpu::Adapter, WordDevice)>, ComputeError> {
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
    let mut devices = Vec::new();
    for adapter in instance.enumerate_adapters(backends) {
        let info = adapter.get_info();
        let backend = match info.device_type {
            DeviceType::Cpu => WordBackend::VulkanSoftware,
            DeviceType::IntegratedGpu | DeviceType::DiscreteGpu => WordBackend::VulkanGpu,
            _ => continue,
        };
        let max_elements = capacity(&adapter.limits());
        if max_elements == 0 {
            continue;
        }
        let device = WordDevice {
            backend,
            name: info.name,
            driver: format!("{} {}", info.driver, info.driver_info)
                .trim()
                .into(),
            max_elements,
        };
        devices.push((adapter, device));
    }
    Ok(devices)
}

pub(super) fn devices() -> Result<Vec<WordDevice>, ComputeError> {
    Ok(adapters()?.into_iter().map(|(_, info)| info).collect())
}

pub(super) struct Vulkan {
    info: WordDevice,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    failure: Arc<OnceLock<String>>,
}

impl Vulkan {
    pub(super) fn open(backend: WordBackend) -> Result<Self, ComputeError> {
        let missing = match backend {
            WordBackend::VulkanSoftware => "no Vulkan CPU adapter",
            WordBackend::VulkanGpu => "no integrated or discrete Vulkan GPU",
            WordBackend::Cpu => {
                return Err(ComputeError::InvalidInput("expected a Vulkan backend"))
            }
        };
        let (adapter, mut info) = adapters()?
            .into_iter()
            .find(|(_, info)| info.backend == backend)
            .ok_or(ComputeError::Unsupported(missing))?;
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("Carlo words"),
            required_limits: adapter.limits(),
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .map_err(|e| ComputeError::Execution(format!("Vulkan device {}: {e}", info.name)))?;
        info.max_elements = capacity(&device.limits());
        if info.max_elements == 0 {
            return Err(ComputeError::Unsupported(
                "insufficient Vulkan device limits",
            ));
        }

        // Replace wgpu's default panic handler. Never reuse a failed device or
        // report results from a submission affected by an asynchronous error.
        let failure = Arc::new(OnceLock::new());
        let errors = Arc::clone(&failure);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let _ = errors.set(format!("Vulkan: {error}"));
        }));
        let lost = Arc::clone(&failure);
        device.set_device_lost_callback(move |reason, message| {
            let _ = lost.set(format!("Vulkan device lost ({reason:?}): {message}"));
        });
        let module = device.create_shader_module(wgpu::include_wgsl!("words.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Carlo words"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let engine = Self {
            info,
            device,
            queue,
            pipeline,
            layout,
            failure,
        };
        engine.check()?;
        Ok(engine)
    }

    pub(super) fn info(&self) -> &WordDevice {
        &self.info
    }

    fn check(&self) -> Result<(), ComputeError> {
        match self.failure.get() {
            Some(message) => Err(ComputeError::Execution(message.clone())),
            None => Ok(()),
        }
    }

    // Encode directly into wgpu's upload staging memory, without host byte vectors.
    fn upload(
        &self,
        label: &str,
        words: impl ExactSizeIterator<Item = u32>,
        usage: BufferUsages,
    ) -> Result<wgpu::Buffer, ComputeError> {
        let size = wgpu::BufferSize::new(words.len() as u64 * WORD_BYTES)
            .ok_or(ComputeError::InvalidInput("empty Vulkan buffer"))?;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.get(),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | usage,
            mapped_at_creation: false,
        });
        self.check()?;
        let mut staging = self
            .queue
            .write_buffer_with(&buffer, 0, size)
            .ok_or_else(|| ComputeError::Execution(format!("Vulkan upload failed: {label}")))?;
        for (dst, word) in staging.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *dst = word.to_le_bytes();
        }
        drop(staging);
        self.check()?;
        Ok(buffer)
    }

    pub(super) fn run(
        &self,
        left: &[u32],
        right: &[u32],
        ops: &[WordOp],
    ) -> Result<Vec<u32>, ComputeError> {
        self.check()?;
        let n = left.len();
        if n == 0 || n != right.len() || n > self.info.max_elements {
            return Err(ComputeError::InvalidInput("invalid Vulkan word chunk size"));
        }
        if ops.is_empty() || ops.len() > MAX_WORD_OPS {
            return Err(ComputeError::InvalidInput(
                "invalid Vulkan word program size",
            ));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(n)
            .map_err(|e| ComputeError::Execution(e.to_string()))?;
        // For n elements and k ops: storage + upload each use 8n + 4k bytes;
        // readback and the returned chunk each use 4n bytes.
        let codes = ops.iter().map(|&op| op as u32);
        let acc = self.upload("left/result", left.iter().copied(), BufferUsages::COPY_SRC)?;
        let rhs = self.upload("right", right.iter().copied(), BufferUsages::empty())?;
        let program = self.upload("ops", codes, BufferUsages::empty())?;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("word readback"),
            size: acc.size(),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("word buffers"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: acc.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rhs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: program.as_entire_binding(),
                },
            ],
        });
        self.check()?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&acc, 0, &readback, 0, acc.size());
        let submission = self.queue.submit([encoder.finish()]);
        self.check()?;

        self.map_readback(&readback, submission)?;
        {
            let bytes = readback.get_mapped_range(..);
            let (words, tail) = bytes.as_chunks::<4>();
            if words.len() != n || !tail.is_empty() {
                return Err(ComputeError::Execution(
                    "Vulkan readback size mismatch".into(),
                ));
            }
            result.extend(words.iter().copied().map(u32::from_le_bytes));
        }
        readback.unmap();
        self.check()?;
        Ok(result)
    }

    fn map_readback(
        &self,
        readback: &wgpu::Buffer,
        submission: wgpu::SubmissionIndex,
    ) -> Result<(), ComputeError> {
        let (sender, receiver) = mpsc::sync_channel(1);
        readback.map_async(wgpu::MapMode::Read, .., move |status| {
            let _ = sender.send(status);
        });
        // wgpu 27 reports timeouts via PollError, but panics for fatal device
        // errors in native poll. Retire this device on either failure path.
        let timeout = Duration::from_secs(60);
        let wait = wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(timeout),
        };
        match catch_unwind(AssertUnwindSafe(|| self.device.poll(wait))) {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                let _ = self.failure.set(format!("Vulkan poll: {e}"));
            }
            Err(_) => {
                let _ = self.failure.set("Vulkan device failed during poll".into());
            }
        }
        self.check()?;
        receiver
            .recv_timeout(timeout)
            .map_err(|e| {
                let message = format!("Vulkan readback callback: {e}");
                let _ = self.failure.set(message.clone());
                ComputeError::Execution(message)
            })?
            .map_err(|e| ComputeError::Execution(format!("Vulkan mapping: {e}")))
    }
}
