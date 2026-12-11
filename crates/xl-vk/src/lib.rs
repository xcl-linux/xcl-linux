//! The Vulkan device under D3D12.X.
//!
//! * [`Gpu`]: the instance, the device and its one queue (graphics, compute,
//!   transfer and sparse binding: RADV's and NVIDIA's first family has them
//!   all), with the features the console's work needs.
//! * [`space::Space`]: the title's address space on the GPU, a sparse buffer
//!   whose offset `va - SPACE_START` is the title's address `va`; pool
//!   chunks are imported (udmabuf dma-bufs or host pointers,
//!   [`space::HostMemory`]) and bound into it page by page.
//!
//! Tests that need a device call [`skip_test`] and return when there is none.

pub mod space;

use std::ffi::{CStr, c_char};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;

pub use ash;

/// A device test with no device prints why and passes.
pub fn skip_test(test: &str, reason: &str) {
    eprintln!("SKIPPED {test}: {reason}");
}

pub struct Gpu {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub family: u32,
    /// The queue, for submissions and sparse binds alike (one at a time).
    pub queue: Mutex<vk::Queue>,
    pub properties: vk::PhysicalDeviceProperties,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub subgroup: (u32, u32),
    pub mesh_shaders: bool,
    /// `VK_KHR_external_memory_fd` (loaded only when [`Self::dma_buf_import`]).
    pub dma_buf: ash::khr::external_memory_fd::Device,
    /// Whether dma-bufs can be imported (`VK_EXT_external_memory_dma_buf`
    /// and `VK_KHR_external_memory_fd` on).
    pub dma_buf_import: bool,
    /// `VK_EXT_external_memory_host`, when the device has it, and its
    /// `minImportedHostPointerAlignment`.
    pub host_pointer: Option<(ash::ext::external_memory_host::Device, u64)>,
    /// The driver (`VkPhysicalDeviceDriverProperties`): its id, name and
    /// info (version) string.
    pub driver: (vk::DriverId, String, String),
    pub descriptors: ash::ext::descriptor_buffer::Device,
    pub descriptor_props: vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static>,
    pub mesh: Option<ash::ext::mesh_shader::Device>,
    pub name: String,
    /// Ray tracing on the host ([`RayTracing`]): acceleration structures
    /// and ray queries, when the device has them (and `XEL_VK_RT` is not
    /// `0`).
    pub rt: Option<RayTracing>,
    /// A queue of a transfer-only family (`XEL_VK_TRANSFER_QUEUE=1`, when the
    /// device has one): its family and the queue, for texture uploads.
    pub transfer: Option<(u32, Mutex<vk::Queue>)>,
}

/// `VK_KHR_acceleration_structure` and `VK_KHR_ray_query` (with deferred
/// host operations, which the first needs): the host's own ray tracing,
/// in place of the console's structure builder (`xl-gpu` `rt`).
pub struct RayTracing {
    pub accel: ash::khr::acceleration_structure::Device,
    /// `minAccelerationStructureScratchOffsetAlignment` and the rest.
    pub properties: vk::PhysicalDeviceAccelerationStructurePropertiesKHR<'static>,
}

/// The extensions of [`RayTracing`], all or none.
const RT_EXTENSIONS: [&CStr; 3] = [
    ash::khr::acceleration_structure::NAME,
    ash::khr::ray_query::NAME,
    ash::khr::deferred_host_operations::NAME,
];

/// Whether the device's ray tracing may be turned on (`XEL_VK_RT`, on
/// unless `0`). Only turned on: what uses it has switches of its own
/// (`XEL_HOST_RT`).
fn rt_wanted() -> bool {
    std::env::var("XEL_VK_RT").map_or(true, |v| v.trim() != "0")
}

/// `XEL_VK_TRANSFER_QUEUE=1`: texture uploads on a transfer-only queue
/// (off unless `1`). On RADV the family is there only with
/// `RADV_EXPERIMENTAL=transfer_queue`, which [`Gpu::new`] adds.
pub fn transfer_queue_wanted() -> bool {
    std::env::var("XEL_VK_TRANSFER_QUEUE").is_ok_and(|v| v.trim() == "1")
}

/// `RADV_EXPERIMENTAL` with `transfer_queue` among its words, if it lacks it.
fn radv_experimental_with_transfer(now: Option<&str>) -> Option<String> {
    match now.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) if v.split(',').any(|w| w.trim() == "transfer_queue") => None,
        Some(v) => Some(format!("{v},transfer_queue")),
        None => Some("transfer_queue".into()),
    }
}

// SAFETY: the Vulkan handles and loaders are plain values; the queue is
// behind its lock. The properties' `p_next` is null.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// Whether buffer accesses are to be bounds-checked (`XEL_VK_ROBUST`, on
/// unless `0`).
fn robust_wanted() -> bool {
    std::env::var("XEL_VK_ROBUST").map_or(true, |v| v.trim() != "0")
}

const DEVICE_EXTENSIONS: &[&CStr] = &[
    ash::ext::descriptor_buffer::NAME,
    ash::ext::robustness2::NAME,
];
const OPTIONAL_EXTENSIONS: &[&CStr] = &[
    // The title's memory on the GPU (`space`): a dma-buf of udmabuf, or the
    // host pointer of its mapping; one of the two is needed.
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::external_memory_host::NAME,
    ash::khr::swapchain::NAME,
    ash::ext::mesh_shader::NAME,
    // What the driver says each heap may still take (the image budget).
    ash::ext::memory_budget::NAME,
    // The console's wave operations inside divergent loops (the ray-tracing
    // structure builder's node allocator: a whole-wave sum, then a prefix,
    // under the same lanes) need the lanes that diverged to come back
    // together as they would on the console: dxil-spirv asks for that
    // (`MaximalReconvergesKHR`, quad control), which the driver honours only
    // with these turned on.
    ash::khr::shader_maximal_reconvergence::NAME,
    ash::khr::shader_quad_control::NAME,
    ash::khr::shader_subgroup_uniform_control_flow::NAME,
];

static INSTANCE_EXTENSIONS: Mutex<Vec<std::ffi::CString>> = Mutex::new(Vec::new());

/// Instance extensions the device's instance gets (the window system's, for
/// presenting): call before the first [`gpu`].
pub fn want_instance_extensions(names: Vec<std::ffi::CString>) {
    INSTANCE_EXTENSIONS.lock().unwrap_or_else(|e| e.into_inner()).extend(names);
}

/// The one device of the process, made on first use; `None` (and why) when
/// there is none that can run the console's work.
pub fn gpu() -> std::result::Result<&'static Gpu, &'static str> {
    static GPU: OnceLock<std::result::Result<Gpu, String>> = OnceLock::new();
    GPU.get_or_init(|| {
        let names = INSTANCE_EXTENSIONS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let ptrs: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        Gpu::new(&ptrs).map_err(|e| {
            tracing::warn!("no Vulkan device: {e:#}");
            format!("{e:#}")
        })
    })
    .as_ref()
    .map_err(|e| e.as_str())
}

impl Gpu {
    /// A device; `instance_extensions` are added for presenting (from the
    /// window system).
    pub fn new(instance_extensions: &[*const c_char]) -> Result<Gpu> {
        // RADV exposes its SDMA queues as a transfer-only family only when
        // asked, read when the instance is made.
        if transfer_queue_wanted()
            && let Some(v) = radv_experimental_with_transfer(std::env::var("RADV_EXPERIMENTAL").ok().as_deref())
        {
            // SAFETY: once, before the device exists (no driver thread reads
            // the environment yet); asked for by the user's switch.
            unsafe { std::env::set_var("RADV_EXPERIMENTAL", v) };
        }
        // SAFETY: loading the system's Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.context("no Vulkan loader")?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"xel-linux")
            .engine_name(c"xel-linux")
            .api_version(vk::API_VERSION_1_3);
        // Every window system's surface extension the loader has, besides
        // those asked for: the window system SDL picks is known only later.
        // SAFETY: a plain query of the loader.
        let have = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let mut names: Vec<*const c_char> = instance_extensions.to_vec();
        for want in [
            c"VK_KHR_surface",
            c"VK_KHR_wayland_surface",
            c"VK_KHR_xlib_surface",
            c"VK_KHR_xcb_surface",
            c"VK_EXT_headless_surface",
        ] {
            let listed = have.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == want));
            // SAFETY: the asked-for names are NUL-terminated strings.
            let already = names.iter().any(|&n| unsafe { std::ffi::CStr::from_ptr(n) } == want);
            if listed && !already {
                names.push(want.as_ptr());
            }
        }
        let info = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&names);
        // SAFETY: valid create info.
        let instance = unsafe { entry.create_instance(&info, None) }.context("vkCreateInstance")?;
        // SAFETY: a live instance.
        let devices = unsafe { instance.enumerate_physical_devices() }?;
        let pick = |want: vk::PhysicalDeviceType| devices.iter().copied().find(|&d| {
            // SAFETY: a device of the instance.
            let p = unsafe { instance.get_physical_device_properties(d) };
            p.device_type == want && p.api_version >= vk::API_VERSION_1_3
        });
        let physical = std::env::var("XEL_GPU")
            .ok()
            .and_then(|i| i.parse::<usize>().ok())
            .and_then(|i| devices.get(i).copied())
            .or_else(|| pick(vk::PhysicalDeviceType::DISCRETE_GPU))
            .or_else(|| pick(vk::PhysicalDeviceType::INTEGRATED_GPU))
            .ok_or_else(|| anyhow!("no Vulkan 1.3 GPU"))?;
        // SAFETY: as above.
        let (properties, memory, families, available) = unsafe {
            (
                instance.get_physical_device_properties(physical),
                instance.get_physical_device_memory_properties(physical),
                instance.get_physical_device_queue_family_properties(physical),
                instance.enumerate_device_extension_properties(physical)?,
            )
        };
        let name = properties.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let want = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::SPARSE_BINDING;
        let family = families
            .iter()
            .position(|f| f.queue_flags.contains(want))
            .ok_or_else(|| anyhow!("{name}: no queue with graphics, compute and sparse binding"))? as u32;
        let has = |e: &CStr| available.iter().any(|a| a.extension_name_as_c_str() == Ok(e));
        for e in DEVICE_EXTENSIONS {
            if !has(e) {
                bail!("{name}: no {}", e.to_string_lossy());
            }
        }
        let mut extensions: Vec<*const c_char> = DEVICE_EXTENSIONS.iter().map(|e| e.as_ptr()).collect();
        extensions.extend(OPTIONAL_EXTENSIONS.iter().filter(|e| has(e)).map(|e| e.as_ptr()));
        let mesh_shaders = has(ash::ext::mesh_shader::NAME);
        let reconverge = has(ash::khr::shader_maximal_reconvergence::NAME) && std::env::var("XEL_VK_RECONVERGE").map_or(true, |v| v.trim() != "0");
        let quad = has(ash::khr::shader_quad_control::NAME) && reconverge;
        let uniform_cf = has(ash::khr::shader_subgroup_uniform_control_flow::NAME);
        if !reconverge {
            extensions.retain(|e| {
                // SAFETY: the names are static C strings.
                let n = unsafe { CStr::from_ptr(*e) };
                n != ash::khr::shader_maximal_reconvergence::NAME && n != ash::khr::shader_quad_control::NAME
            });
        }

        // What the device has, then what we turn on.
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut dbuf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let rt_listed = rt_wanted() && RT_EXTENSIONS.iter().all(|e| has(e));
        let mut all = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut dbuf)
            .push_next(&mut rob2);
        if mesh_shaders {
            all = all.push_next(&mut mesh);
        }
        if rt_listed {
            all = all.push_next(&mut accel).push_next(&mut query);
        }
        // SAFETY: a chain of feature structures.
        unsafe { instance.get_physical_device_features2(physical, &mut all) };
        let core = all.features;
        let needed = [
            ("sparseBinding", core.sparse_binding),
            ("sparseResidencyBuffer", core.sparse_residency_buffer),
            ("shaderInt64", core.shader_int64),
            ("bufferDeviceAddress", v12.buffer_device_address),
            ("timelineSemaphore", v12.timeline_semaphore),
            ("descriptorIndexing", v12.descriptor_indexing),
            ("runtimeDescriptorArray", v12.runtime_descriptor_array),
            ("synchronization2", v13.synchronization2),
            ("dynamicRendering", v13.dynamic_rendering),
            ("subgroupSizeControl", v13.subgroup_size_control),
            ("descriptorBuffer", dbuf.descriptor_buffer),
            ("nullDescriptor", rob2.null_descriptor),
        ];
        for (n, on) in needed {
            if on == 0 {
                bail!("{name}: no {n}");
            }
        }
        let (mesh_on, task_on) = (mesh.mesh_shader, mesh.task_shader);
        let rt_on = rt_listed && accel.acceleration_structure != 0 && query.ray_query != 0 && v12.buffer_device_address != 0;
        if rt_on {
            extensions.extend(RT_EXTENSIONS.iter().map(|e| e.as_ptr()));
        }
        let mut v11 = vk::PhysicalDeviceVulkan11Features { p_next: std::ptr::null_mut(), ..v11 };
        let mut v12 = vk::PhysicalDeviceVulkan12Features { p_next: std::ptr::null_mut(), ..v12 };
        let mut v13 = vk::PhysicalDeviceVulkan13Features { p_next: std::ptr::null_mut(), ..v13 };
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(mesh_on != 0).task_shader(task_on != 0);
        let mut dbuf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        // Bounds-checked buffer access, as the console's buffer descriptors
        // give (a store past a view's end is dropped, a load reads 0) and
        // D3D12 promises (vkd3d-proton, which VIctoria ran on, enables it).
        // Without it a store past a view's end lands on what follows in the
        // title's memory: during the world's load pointers of the title's
        // read as floats (+inf/-inf, half floats). `XEL_VK_ROBUST=0`: off.
        let robust = robust_wanted() && core.robust_buffer_access != 0 && rob2.robust_buffer_access2 != 0;
        let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default().null_descriptor(true).robust_buffer_access2(robust);
        // Everything the device offers of these (the console's shaders use
        // a wide set).
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .features(vk::PhysicalDeviceFeatures { robust_buffer_access: u32::from(robust), ..core })
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut dbuf)
            .push_next(&mut rob2);
        if mesh_shaders {
            features = features.push_next(&mut mesh);
        }
        let mut maximal = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
        let mut quad_control = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true);
        let mut uniform = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default().shader_subgroup_uniform_control_flow(true);
        if reconverge {
            features = features.push_next(&mut maximal);
        }
        if quad {
            features = features.push_next(&mut quad_control);
        }
        if uniform_cf {
            features = features.push_next(&mut uniform);
        }
        tracing::info!(reconverge, quad, uniform_cf, "vulkan: wave reconvergence features");
        let mut accel_on = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut query_on = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        if rt_on {
            features = features.push_next(&mut accel_on).push_next(&mut query_on);
        }
        let priorities = [1.0f32];
        // A transfer-only family (no graphics, no compute), when wanted.
        let transfer_family = transfer_queue_wanted()
            .then(|| {
                families.iter().position(|f| {
                    f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::TRANSFER) && !f.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
            })
            .flatten()
            .map(|f| f as u32);
        if transfer_queue_wanted() {
            eprintln!("xel-linux: XEL_VK_TRANSFER_QUEUE=1: {}", transfer_family.map_or("no transfer-only queue family: uploads on the graphics queue".to_string(), |f| format!("texture uploads on queue family {f}")));
        }
        let mut queues = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
        if let Some(f) = transfer_family {
            queues.push(vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&priorities));
        }
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .push_next(&mut features);
        // SAFETY: valid create info for this physical device.
        let device = unsafe { instance.create_device(physical, &info, None) }.with_context(|| format!("{name}: vkCreateDevice"))?;
        // SAFETY: the queue we asked for.
        let queue = unsafe { device.get_device_queue(family, 0) };
        // SAFETY: as above.
        let transfer = transfer_family.map(|f| (f, Mutex::new(unsafe { device.get_device_queue(f, 0) })));
        let mut sub = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut dprops = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut hostp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let host_ext = has(ash::ext::external_memory_host::NAME);
        let mut aprops = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub).push_next(&mut dprops).push_next(&mut driver);
        if host_ext {
            p2 = p2.push_next(&mut hostp);
        }
        if rt_on {
            p2 = p2.push_next(&mut aprops);
        }
        // SAFETY: a properties chain.
        unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
        let subgroup = (sub.min_subgroup_size, sub.max_subgroup_size);
        let dma_buf = ash::khr::external_memory_fd::Device::new(&instance, &device);
        let dma_buf_import = has(ash::khr::external_memory_fd::NAME) && has(ash::ext::external_memory_dma_buf::NAME);
        let host_pointer = host_ext.then(|| (ash::ext::external_memory_host::Device::new(&instance, &device), hostp.min_imported_host_pointer_alignment.max(1)));
        let driver = (
            driver.driver_id,
            driver.driver_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            driver.driver_info_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        );
        // On every run, whatever the log level: testers' logs need it.
        eprintln!(
            "xel-linux: gpu: {name} ({:04x}:{:04x}), driver {:?} \"{}\" \"{}\" version {}, Vulkan {}.{}.{}; dma-buf import {}, host pointer import {}",
            properties.vendor_id,
            properties.device_id,
            driver.0,
            driver.1,
            driver.2,
            driver_version(properties.vendor_id, properties.driver_version),
            vk::api_version_major(properties.api_version),
            vk::api_version_minor(properties.api_version),
            vk::api_version_patch(properties.api_version),
            if dma_buf_import { "yes" } else { "no" },
            host_pointer.as_ref().map_or("no".to_string(), |h| format!("yes (alignment {})", h.1)),
        );
        let descriptors = ash::ext::descriptor_buffer::Device::new(&instance, &device);
        let mesh = mesh_shaders.then(|| ash::ext::mesh_shader::Device::new(&instance, &device));
        let descriptor_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT { p_next: std::ptr::null_mut(), ..dprops };
        let rt = rt_on.then(|| RayTracing {
            accel: ash::khr::acceleration_structure::Device::new(&instance, &device),
            properties: vk::PhysicalDeviceAccelerationStructurePropertiesKHR { p_next: std::ptr::null_mut(), ..aprops },
        });
        tracing::info!(device = %name, family, ?subgroup, mesh_shaders, robust, ray_tracing = rt.is_some(), "Vulkan device");
        Ok(Gpu { entry, instance, physical, device, family, queue: Mutex::new(queue), properties, memory, subgroup, mesh_shaders, dma_buf, dma_buf_import, host_pointer, driver, descriptors, descriptor_props, mesh, name, rt, transfer })
    }

    /// Whether the driver is Mesa's RADV.
    pub fn is_radv(&self) -> bool {
        self.driver.0 == vk::DriverId::MESA_RADV
    }

    /// The driver, for logs: name, info and id.
    pub fn driver_text(&self) -> String {
        format!("{} {} ({:?}, version {})", self.driver.1, self.driver.2, self.driver.0, driver_version(self.properties.vendor_id, self.properties.driver_version))
    }

    /// The first memory type in `bits` with `flags`.
    pub fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|&i| bits & (1 << i) != 0 && self.memory.memory_types[i as usize].property_flags.contains(flags))
    }

    /// Runs `record` on a one-time command buffer and waits for it.
    pub fn run_once(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let d = &self.device;
        // SAFETY: plain object creation, use and destruction on our device.
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.family), None)?;
            let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            record(cb);
            d.end_command_buffer(cb)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cbs = [cb];
            {
                let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                // Behind a bind of the title's pages still waiting for the
                // work before it (`space::gate`).
                let gate = space::gate(self);
                let sems: Vec<vk::Semaphore> = gate.iter().map(|g| g.0).collect();
                let values: Vec<u64> = gate.iter().map(|g| g.1).collect();
                let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; sems.len()];
                let mut timeline = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
                let mut info = vk::SubmitInfo::default().command_buffers(&cbs);
                if gate.is_some() {
                    info = info.wait_semaphores(&sems).wait_dst_stage_mask(&stages).push_next(&mut timeline);
                }
                d.queue_submit(*q, &[info], fence)?;
            }
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        Ok(())
    }

    /// A host-visible, coherent buffer of `size` bytes and its mapping.
    pub fn host_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<HostBuffer> {
        self.host_buffer_in(size, usage, false)
    }

    /// [`host_buffer`](Self::host_buffer), in the card's own memory where
    /// it can be mapped (`card`): for what the CPU only writes and the GPU
    /// reads at every draw, which from the PC's memory comes over the bus.
    /// The CPU must not read it (uncached, write-combined).
    pub fn host_buffer_in(&self, size: u64, usage: vk::BufferUsageFlags, card: bool) -> Result<HostBuffer> {
        let d = &self.device;
        // SAFETY: creation, allocation and mapping of our own objects.
        unsafe {
            let buffer = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
            let req = d.get_buffer_memory_requirements(buffer);
            let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = card
                .then(|| self.memory_type(req.memory_type_bits, visible | vk::MemoryPropertyFlags::DEVICE_LOCAL))
                .flatten()
                .or_else(|| self.memory_type(req.memory_type_bits, visible))
                .ok_or_else(|| anyhow!("no host-visible memory"))?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
            if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
                info = info.push_next(&mut flags);
            }
            let memory = d.allocate_memory(&info, None)?;
            d.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = d.map_memory(memory, 0, size, vk::MemoryMapFlags::empty())? as *mut u8;
            Ok(HostBuffer { buffer, memory, ptr, size })
        }
    }
}

/// `driverVersion` as its vendor packs it (NVIDIA: 10.8.8.6 bits; the
/// others: Vulkan's 10.10.12).
pub fn driver_version(vendor: u32, v: u32) -> String {
    if vendor == 0x10de {
        format!("{}.{}.{}.{}", v >> 22, (v >> 14) & 0xff, (v >> 6) & 0xff, v & 0x3f)
    } else {
        format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
    }
}

pub struct HostBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub ptr: *mut u8,
    pub size: u64,
}

impl HostBuffer {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: our mapping of `size` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.size as usize) }
    }

    pub fn destroy(self, gpu: &Gpu) {
        // SAFETY: our objects, no longer in use.
        unsafe {
            gpu.device.destroy_buffer(self.buffer, None);
            gpu.device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_with_what_the_console_needs() {
        let gpu = match gpu() {
            Ok(g) => g,
            Err(e) => return skip_test("a_device_with_what_the_console_needs", e),
        };
        assert!(gpu.subgroup.0 <= 32 && gpu.subgroup.1 >= 32, "{:?}", gpu.subgroup);
        let b = gpu.host_buffer(4096, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        gpu.run_once(|cb| unsafe { gpu.device.cmd_fill_buffer(cb, b.buffer, 0, 4096, 0xabcd_1234) }).unwrap();
        assert_eq!(&b.bytes()[..4], &0xabcd_1234u32.to_le_bytes());
        b.destroy(gpu);
    }

    /// Where the device lists acceleration structures and ray queries, the
    /// device has them on, with the scratch alignment the builds keep.
    #[test]
    fn ray_tracing_is_on_where_the_device_has_it() {
        let gpu = match gpu() {
            Ok(g) => g,
            Err(e) => return skip_test("ray_tracing_is_on_where_the_device_has_it", e),
        };
        // SAFETY: a plain query.
        let listed = unsafe { gpu.instance.enumerate_device_extension_properties(gpu.physical) }.unwrap();
        let has = |e: &CStr| listed.iter().any(|a| a.extension_name_as_c_str() == Ok(e));
        if !rt_wanted() || !RT_EXTENSIONS.iter().all(|e| has(e)) {
            return skip_test("ray_tracing_is_on_where_the_device_has_it", "no ray tracing on this device");
        }
        let rt = gpu.rt.as_ref().expect("ray tracing on");
        let align = rt.properties.min_acceleration_structure_scratch_offset_alignment;
        assert!(align.is_power_of_two() && align <= 256, "{align}");
        assert!(rt.properties.max_instance_count >= 1 << 16);
}

    #[test]
    fn radv_is_asked_for_its_transfer_queue_once() {
        assert_eq!(radv_experimental_with_transfer(None).as_deref(), Some("transfer_queue"));
        assert_eq!(radv_experimental_with_transfer(Some(" ")).as_deref(), Some("transfer_queue"));
        assert_eq!(radv_experimental_with_transfer(Some("sparse")).as_deref(), Some("sparse,transfer_queue"));
        assert_eq!(radv_experimental_with_transfer(Some("sparse, transfer_queue")), None);
        assert_eq!(radv_experimental_with_transfer(Some("transfer_queue")), None);
    }
}
