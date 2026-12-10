//! Runs of the title's single-draw `ExecuteIndirect`s drawn as one
//! multi-draw (`XEL_VK_MERGE_INDIRECT`, on unless `0`).
//!
//! The title issues some 4,300 indirect draws of one record a frame in the
//! world, most of them in a row with the same pipeline and roots. Their
//! records are bounded into our ring together before the run
//! (`Replay::clamp_run`), one 256-byte slot each, so consecutive ones lie
//! a fixed stride apart: one `vkCmdDraw*Indirect` with that stride and a
//! count draws them all, as the singles did, in the same order (Vulkan
//! draws a multi-draw's records in order, and nothing of D3D12's draw
//! reads which record it came from). What each single re-sent (pipeline,
//! push constants, vertex and index buffers) and the CP's per-draw cost
//! is paid once.
//!
//! The commands between two of them may only be state that leaves the
//! draw as it was: a set to what is set already, or roots of the compute
//! side, which draws do not read. Anything else ends the run.

use std::collections::VecDeque;

use super::record::Cmd;

/// `XEL_VK_MERGE_INDIRECT=0`: each indirect draw drawn on its own.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_MERGE_INDIRECT").map_or(true, |v| v.trim() != "0"))
}

/// The most records one merged draw takes.
pub(crate) const MOST: u32 = 4096;

/// A run of indirect draws drawn as one.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Merge {
    /// The command after the last one drawn with the first.
    pub end: usize,
    /// Records after the first.
    pub extra: u32,
    /// Bytes from one record in the ring to the next.
    pub stride: u32,
}

/// Dwords of one record of an indirect draw of `kind` (0 draw, 1 indexed,
/// 3 mesh).
fn words(kind: u32) -> u32 {
    match kind {
        0 => 4,
        1 => 5,
        _ => 3,
    }
}

/// The run that the indirect draw `cmds[at]` heads, up to `until` (the end
/// of its clamped run of draws): `clamped` holds the ring addresses of the
/// records of `cmds[at]` and of each indirect draw after it, in order
/// ([`super::record`]'s `clamped`); `keeps` says whether a command between
/// two leaves what a draw sees as it is. `most` bounds the records drawn
/// at once. `None`: the command is drawn on its own.
pub(crate) fn plan(cmds: &[Cmd], at: usize, until: usize, clamped: &VecDeque<Result<u64, &'static str>>, most: u32, mut keeps: impl FnMut(&Cmd) -> bool) -> Option<Merge> {
    let Some(&Cmd::Indirect { kind, max: 1, .. }) = cmds.get(at) else { return None };
    if kind == 2 || most < 2 {
        return None;
    }
    let Some(&Ok(first)) = clamped.front() else { return None };
    let (mut last, mut prev, mut stride, mut extra) = (at, first, 0u64, 0u32);
    for (j, c) in cmds.iter().enumerate().take(until.min(cmds.len())).skip(at + 1) {
        match *c {
            Cmd::Indirect { kind: k, max, .. } => {
                // Its record's place, if bounded (an indirect draw's
                // entry comes with every indirect draw of the run).
                let Some(&Ok(dst)) = clamped.get(extra as usize + 1) else { break };
                if k != kind || max != 1 || dst <= prev {
                    break;
                }
                let step = dst - prev;
                if stride == 0 {
                    if step % 4 != 0 || step < u64::from(words(kind) * 4) || step > u64::from(u32::MAX) {
                        break;
                    }
                    stride = step;
                } else if step != stride {
                    break;
                }
                prev = dst;
                last = j;
                extra += 1;
                if extra + 1 >= most {
                    break;
                }
            }
            ref c if keeps(c) => {}
            _ => break,
        }
    }
    (extra > 0).then_some(Merge { end: last + 1, extra, stride: stride as u32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ind(kind: u32) -> Cmd {
        Cmd::Indirect { kind, stride: 64, max: 1, args: 0x1000, count: 0 }
    }

    fn ring(n: usize) -> VecDeque<Result<u64, &'static str>> {
        (0..n).map(|i| Ok(0x10_0000 + 256 * i as u64)).collect()
    }

    /// Indirect draws in a row, with state between that changes nothing,
    /// go as one; the run ends at the first that cannot follow.
    #[test]
    fn a_run_of_single_indirect_draws_is_drawn_as_one() {
        let same = |c: &Cmd| matches!(c, Cmd::Pipeline(7));
        let cmds = [ind(3), ind(3), Cmd::Pipeline(7), ind(3), ind(3), Cmd::Pipeline(8), ind(3)];
        assert_eq!(plan(&cmds, 0, cmds.len(), &ring(5), MOST, same), Some(Merge { end: 5, extra: 3, stride: 256 }));
        // From the one after the change: one alone is no run.
        assert_eq!(plan(&cmds, 6, cmds.len(), &ring(1), MOST, same), None);
        // The run of clamped draws ends it too.
        assert_eq!(plan(&cmds, 0, 2, &ring(5), MOST, same), Some(Merge { end: 2, extra: 1, stride: 256 }));
    }

    /// Not merged: another kind, more than one record, a record dropped or
    /// not a stride on, an indirect dispatch, and work between.
    #[test]
    fn a_run_ends_where_a_draw_could_differ() {
        let none = |_: &Cmd| false;
        let multi = Cmd::Indirect { kind: 0, stride: 16, max: 4, args: 0x1000, count: 0 };
        assert_eq!(plan(&[ind(0), ind(1)], 0, 2, &ring(2), MOST, none), None, "another kind");
        assert_eq!(plan(&[ind(0), multi.clone()], 0, 2, &ring(2), MOST, none), None, "more than one record");
        assert_eq!(plan(&[multi, ind(0)], 0, 2, &ring(2), MOST, none), None, "a first of more than one record");
        assert_eq!(plan(&[ind(2), ind(2)], 0, 2, &ring(2), MOST, none), None, "dispatches are not draws");
        let mut dropped = ring(3);
        dropped[1] = Err("indirect: the ring is full");
        assert_eq!(plan(&[ind(0), ind(0), ind(0)], 0, 3, &dropped, MOST, none), None, "a dropped record");
        let mut uneven = ring(3);
        uneven[2] = Ok(0x10_0000 + 1024);
        assert_eq!(plan(&[ind(0), ind(0), ind(0)], 0, 3, &uneven, MOST, none), Some(Merge { end: 2, extra: 1, stride: 256 }), "uneven: up to there");
        let backwards: VecDeque<_> = [Ok(0x2000), Ok(0x1000)].into_iter().collect();
        assert_eq!(plan(&[ind(0), ind(0)], 0, 2, &backwards, MOST, none), None, "the ring wrapped");
        let tight: VecDeque<_> = [Ok(0x2000), Ok(0x2010)].into_iter().collect();
        assert_eq!(plan(&[ind(1), ind(1)], 0, 2, &tight, MOST, none), None, "closer than a record");
        let draw = Cmd::Draw { vertices: 3, instances: 1, first: 0, first_instance: 0 };
        assert_eq!(plan(&[ind(0), draw, ind(0)], 0, 3, &ring(2), MOST, |c| !matches!(c, Cmd::Draw { .. })), None, "a draw between");
        assert_eq!(plan(&[ind(0), Cmd::Barrier, ind(0)], 0, 3, &ring(2), MOST, none), None, "a barrier between");
        assert_eq!(plan(&[ind(0), ind(0)], 0, 2, &VecDeque::new(), MOST, none), None, "not clamped with its run");
    }

    /// No more records at once than asked.
    #[test]
    fn a_merged_draw_takes_at_most_so_many_records() {
        let cmds: Vec<Cmd> = (0..10).map(|_| ind(1)).collect();
        assert_eq!(plan(&cmds, 0, 10, &ring(10), 4, |_| false), Some(Merge { end: 4, extra: 3, stride: 256 }));
        assert_eq!(plan(&cmds, 0, 10, &ring(10), 1, |_| false), None);
    }

    /// On the card: what a run of single-record indirect draws draws, one
    /// draw a record as before, and the same run as one multi-draw over
    /// the clamped records (256 bytes apart, as the ring lays them out).
    mod card {
        use xl_vk::Gpu;
        use xl_vk::ash::vk;

        use super::super::super::record::{ClampJob, clamp_batch_pipeline, full_barrier, record_clamp_batch};

        /// A record's slot in the ring.
        const SLOT: u64 = 256;
        /// The histogram's words: (vertex & 255) + 256 * (instance & 255).
        const COUNTS: u64 = 256 * 256;

        struct Rig {
            gpu: &'static Gpu,
            pipeline: vk::Pipeline,
            layout: vk::PipelineLayout,
            image: vk::Image,
            view: vk::ImageView,
            memory: vk::DeviceMemory,
        }

        fn words(bytes: &[u8]) -> Vec<u32> {
            bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        }

        fn address(gpu: &Gpu, b: &xl_vk::HostBuffer) -> u64 {
            // SAFETY: our buffer, made with SHADER_DEVICE_ADDRESS.
            unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buffer)) }
        }

        fn buffer(gpu: &Gpu, size: u64) -> xl_vk::HostBuffer {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
            gpu.host_buffer(size, usage).expect("a buffer")
        }

        fn rig(name: &str) -> Option<Rig> {
            let gpu = match xl_vk::gpu() {
                Ok(g) => g,
                Err(e) => {
                    xl_vk::skip_test(name, e);
                    return None;
                }
            };
            let d = &gpu.device;
            let module = |bytes: &[u8]| {
                // SAFETY: valid SPIR-V (glslc).
                unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words(bytes)), None) }.expect("a module")
            };
            let (vs, fs) = (module(include_bytes!("shaders/merge_test_vert.spv")), module(include_bytes!("shaders/merge_test_frag.spv")));
            // SAFETY: plain object creation on our device.
            unsafe {
                let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::VERTEX).size(8)];
                let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).unwrap();
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
                ];
                let vertex = vk::PipelineVertexInputStateCreateInfo::default();
                let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }];
                let scissors = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 1, height: 1 } }];
                let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
                let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0).cull_mode(vk::CullModeFlags::NONE);
                let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R)];
                let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
                let formats = [vk::Format::R32_UINT];
                let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&samples)
                    .color_blend_state(&blend)
                    .layout(layout)
                    .push_next(&mut rendering);
                let pipeline = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|e| e.1).expect("a pipeline")[0];
                d.destroy_shader_module(vs, None);
                d.destroy_shader_module(fs, None);
                let image = d
                    .create_image(
                        &vk::ImageCreateInfo::default()
                            .image_type(vk::ImageType::TYPE_2D)
                            .format(vk::Format::R32_UINT)
                            .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
                            .mip_levels(1)
                            .array_layers(1)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC),
                        None,
                    )
                    .unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
                let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).unwrap();
                d.bind_image_memory(image, memory, 0).unwrap();
                let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
                let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R32_UINT).subresource_range(range), None).unwrap();
                gpu.run_once(|cb| {
                    let b = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(image)
                        .subresource_range(range)];
                    d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b));
                })
                .unwrap();
                Some(Rig { gpu, pipeline, layout, image, view, memory })
            }
        }

        impl Drop for Rig {
            fn drop(&mut self) {
                let d = &self.gpu.device;
                // SAFETY: ours, the GPU done with them (run_once waits).
                unsafe {
                    d.destroy_image_view(self.view, None);
                    d.destroy_image(self.image, None);
                    d.free_memory(self.memory, None);
                    d.destroy_pipeline(self.pipeline, None);
                    d.destroy_pipeline_layout(self.layout, None);
                }
            }
        }

        /// The title's draws: `records` (vertex count, instances, first
        /// vertex, first instance), `stride` bytes apart, `count` of them
        /// live (0: all), bounded into a ring a slot each by the clamp
        /// program as a run's are; then drawn one by one (`merged` false:
        /// the pipeline and constants sent again at each, as the replay
        /// does) or as one. The histogram, the pixel, and the GPU time of
        /// the draws (ns).
        fn draw(rig: &Rig, records: &[[u32; 4]], count: u32, merged: bool) -> (Vec<u32>, u32, f64) {
            let (gpu, d) = (rig.gpu, &rig.gpu.device);
            let n = records.len() as u64;
            let title_stride = 24u64;
            let src = buffer(gpu, n * title_stride + 16);
            let counted = buffer(gpu, 16);
            let ring = buffer(gpu, n * SLOT);
            let table = buffer(gpu, n * std::mem::size_of::<ClampJob>() as u64 + 16);
            let counts = buffer(gpu, COUNTS * 4);
            let pixel = buffer(gpu, 16);
            // SAFETY: our mappings, in bounds.
            unsafe {
                for (i, r) in records.iter().enumerate() {
                    std::ptr::copy_nonoverlapping(r.as_ptr(), src.ptr.add(i * title_stride as usize).cast::<u32>(), 4);
                    // What the title keeps after its argument.
                    src.ptr.add(i * title_stride as usize + 16).cast::<u32>().write(0xdead_beef);
                }
                counted.ptr.cast::<u32>().write(count);
                std::ptr::write_bytes(ring.ptr, 0xff, ring.size as usize);
                std::ptr::write_bytes(counts.ptr, 0, counts.size as usize);
            }
            let (s, c, r) = (address(gpu, &src), address(gpu, &counted), address(gpu, &ring));
            // One count for the whole run here: a record's place in the run
            // is its index against it (as a command's records are).
            let jobs: Vec<ClampJob> = (0..n)
                .map(|i| ClampJob { src: s + i * title_stride, dst: r + i * SLOT, count: if count == 0 { 0 } else { c }, index: i as u32, shape: 4 })
                .collect();
            // SAFETY: plain data into our mapping.
            unsafe { std::ptr::copy_nonoverlapping(jobs.as_ptr().cast::<u8>(), table.ptr, std::mem::size_of_val(&jobs[..])) };
            let program = clamp_batch_pipeline(gpu).expect("the batch clamp program");
            // SAFETY: plain object creation; recording into `cb` below.
            let pool = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }.unwrap();
            let push = address(gpu, &counts).to_le_bytes();
            gpu.run_once(|cb| unsafe {
                d.cmd_reset_query_pool(cb, pool, 0, 2);
                full_barrier(gpu, cb);
                record_clamp_batch(gpu, cb, program, address(gpu, &table), n as u32);
                full_barrier(gpu, cb);
                let colour = [vk::RenderingAttachmentInfo::default()
                    .image_view(rig.view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { uint32: [0xffff_ffff; 4] } })
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 1, height: 1 } })
                    .layer_count(1)
                    .color_attachments(&colour);
                d.cmd_begin_rendering(cb, &info);
                d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 0);
                if merged {
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, rig.pipeline);
                    d.cmd_push_constants(cb, rig.layout, vk::ShaderStageFlags::VERTEX, 0, &push);
                    d.cmd_draw_indirect(cb, ring.buffer, 0, n as u32, SLOT as u32);
                } else {
                    for i in 0..n {
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, rig.pipeline);
                        d.cmd_push_constants(cb, rig.layout, vk::ShaderStageFlags::VERTEX, 0, &push);
                        d.cmd_draw_indirect(cb, ring.buffer, i * SLOT, 1, 16);
                    }
                }
                d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 1);
                d.cmd_end_rendering(cb);
                full_barrier(gpu, cb);
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                    .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 });
                d.cmd_copy_image_to_buffer(cb, rig.image, vk::ImageLayout::GENERAL, pixel.buffer, &[region]);
                full_barrier(gpu, cb);
            })
            .unwrap();
            let mut t = [0u64; 2];
            // SAFETY: written by the submission waited for.
            unsafe {
                d.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
                d.destroy_query_pool(pool, None);
            }
            let ns = t[1].saturating_sub(t[0]) as f64 * f64::from(gpu.properties.limits.timestamp_period);
            let out = (words(counts.bytes()), words(pixel.bytes())[0], ns);
            for b in [src, counted, ring, table, counts, pixel] {
                b.destroy(gpu);
            }
            out
        }

        /// The histogram the records draw (those past the count draw nothing).
        fn expected(records: &[[u32; 4]], count: u32) -> Vec<u32> {
            let mut h = vec![0u32; COUNTS as usize];
            let live = if count == 0 { records.len() } else { count as usize };
            for r in &records[..live.min(records.len())] {
                for i in r[3]..r[3] + r[1] {
                    for v in r[2]..r[2] + r[0] {
                        h[((v & 255) + 256 * (i & 255)) as usize] += 1;
                    }
                }
            }
            h
        }

        /// The same vertices and instances run, and the last record's last
        /// instance is the one left in the pixel: drawn in the same order.
        #[test]
        fn a_merged_run_draws_what_its_singles_draw_in_order() {
            let Some(rig) = rig("a_merged_run_draws_what_its_singles_draw_in_order") else { return };
            let records: Vec<[u32; 4]> = (0..300u32).map(|k| [3 * (1 + k % 3), 1 + k % 2, 3 * (k % 5), k % 200]).collect();
            let last = |count: usize| {
                let r = records[count - 1];
                r[3] + r[1] - 1
            };
            for count in [0u32, 297] {
                let (h1, p1, _) = draw(&rig, &records, count, false);
                let (h2, p2, _) = draw(&rig, &records, count, true);
                let want = expected(&records, count);
                assert!(h1 == want, "the singles draw every live record (count {count})");
                assert!(h2 == want, "the merged draw draws every live record (count {count})");
                let live = if count == 0 { records.len() } else { count as usize };
                assert_eq!((p1, p2), (last(live), last(live)), "the last record drawn is the last live one (count {count})");
            }
        }

        /// GPU time of a world frame's single-record indirect draws (4,300)
        /// one by one against merged.
        #[test]
        #[ignore = "a benchmark: cargo test --release -p xl-gpu --lib -- --ignored merged_indirect_draw_cost --nocapture"]
        fn merged_indirect_draw_cost() {
            let Some(rig) = rig("merged_indirect_draw_cost") else { return };
            for vertices in [3u32, 96] {
                let records: Vec<[u32; 4]> = (0..4300u32).map(|k| [vertices, 1, 0, k % 200]).collect();
                let best = |merged| (0..15).map(|_| draw(&rig, &records, 0, merged).2).fold(f64::INFINITY, f64::min);
                let (one, all) = (best(false), best(true));
                eprintln!("merged_indirect_draw_cost: 4300 draws of {vertices} vertices one by one {:.3} ms, merged {:.3} ms (best of 15)", one / 1e6, all / 1e6);
            }
        }
    }
}
