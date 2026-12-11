//! Fewer copies of depth images into their colour twins
//! (`XEL_VK_DEPTH_TWIN`, on unless `0`).
//!
//! Shaders read a depth image through its twins ([`super::images::Image::twins`]),
//! so each pass with that depth target ended with a copy of the image into
//! them: two copies through a buffer and three full barriers, 57 a frame in
//! the world for 1.7 ms of GPU time. A pass none of whose draws can write
//! depth or stencil (depth tested only: lighting, decals, particles) leaves
//! the image as it found it, and the twins with it: no copy is needed.

use super::pipes::{Face, Fixed};
use xl_vk::ash::vk;

/// `XEL_VK_DEPTH_TWIN=0`: every pass's depth copied into its twins, as before.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_DEPTH_TWIN").map_or(true, |v| v.trim() != "0"))
}

/// Whether a draw of a pipeline with this fixed state may write the depth
/// target: depth writes on, or a stencil operation that changes a value
/// under a write mask that lets some bit through.
pub(crate) fn writes_depth(f: &Fixed) -> bool {
    let changes = |face: &Face, write_mask: u32| write_mask & 0xff != 0 && [face.fail, face.pass, face.depth_fail].iter().any(|op| *op != vk::StencilOp::KEEP);
    f.depth_write || f.stencil && (changes(&f.front_face, f.stencil_masks.1) || changes(&f.back_face, f.stencil_masks_back.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Depth writes, or stencil writes on either face, count; a depth
    /// test alone, a stencil test that keeps, or a write mask of 0 do not.
    #[test]
    fn only_draws_that_can_change_depth_or_stencil_write_it() {
        let keep = Face { fail: vk::StencilOp::KEEP, pass: vk::StencilOp::KEEP, depth_fail: vk::StencilOp::KEEP, compare: vk::CompareOp::ALWAYS };
        let base = Fixed { depth_test: true, front_face: keep, back_face: keep, stencil_masks: (0xff, 0xff), stencil_masks_back: (0xff, 0xff), ..Fixed::default() };
        assert!(!writes_depth(&base), "tested only");
        assert!(writes_depth(&Fixed { depth_write: true, ..base }));
        assert!(!writes_depth(&Fixed { stencil: true, ..base }), "a stencil test that keeps");
        let replace = Face { pass: vk::StencilOp::REPLACE, ..keep };
        assert!(writes_depth(&Fixed { stencil: true, front_face: replace, ..base }));
        assert!(writes_depth(&Fixed { stencil: true, back_face: Face { depth_fail: vk::StencilOp::INCREMENT_AND_CLAMP, ..keep }, ..base }));
        assert!(!writes_depth(&Fixed { stencil: true, front_face: replace, stencil_masks: (0xff, 0), ..base }), "write mask 0");
        assert!(!writes_depth(&Fixed { stencil: false, front_face: replace, ..base }), "stencil off");
    }

    /// On the card: a draw of a pipeline [`writes_depth`] says leaves the
    /// target alone leaves its depth and stencil as they were, over many
    /// depth and stencil states (built as the title's pipelines are,
    /// [`super::super::pipes::depth_stencil`]).
    #[test]
    fn a_pass_said_not_to_write_depth_leaves_it_as_it_was() {
        let name = "a_pass_said_not_to_write_depth_leaves_it_as_it_was";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let d = &gpu.device;
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let words = |b: &[u8]| b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_DST;
        let counts = gpu.host_buffer(256 * 256 * 4, usage).unwrap();
        let out = gpu.host_buffer(4096, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        // SAFETY: plain object creation and use on our device; every
        // submission waited for before what it used goes.
        unsafe {
            let address = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(counts.buffer));
            let module = |bytes: &[u8]| d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words(bytes)), None).unwrap();
            let (vs, fs) = (module(include_bytes!("shaders/merge_test_vert.spv")), module(include_bytes!("shaders/merge_test_frag.spv")));
            let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::VERTEX).size(8)];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).unwrap();
            let image = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D { width: 4, height: 4, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC),
                    None,
                )
                .unwrap();
            let req = d.get_image_memory_requirements(image);
            let ty = gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
            let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).unwrap();
            d.bind_image_memory(image, memory, 0).unwrap();
            let aspects = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            let sub = vk::ImageSubresourceRange::default().aspect_mask(aspects).level_count(1).layer_count(1);
            let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(sub), None).unwrap();
            let general = |cb| {
                let b = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(image)
                    .subresource_range(sub)];
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b));
            };
            gpu.run_once(general).unwrap();
            let ops = [vk::StencilOp::KEEP, vk::StencilOp::REPLACE, vk::StencilOp::INCREMENT_AND_CLAMP, vk::StencilOp::ZERO, vk::StencilOp::INVERT];
            let compares = [vk::CompareOp::ALWAYS, vk::CompareOp::NEVER, vk::CompareOp::LESS, vk::CompareOp::GREATER];
            let (mut seed, mut kept, mut written, mut changed) = (0x2545_f491_4f6c_dd1du64, 0, 0, 0);
            let mut pick = |n: usize| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % n as u64) as usize
            };
            for case in 0..160 {
                let face = |pick: &mut dyn FnMut(usize) -> usize| Face { fail: ops[pick(5)], pass: ops[pick(5)], depth_fail: ops[pick(5)], compare: compares[pick(4)] };
                let (front, back) = (face(&mut pick), face(&mut pick));
                // Most cases leave the target alone, so that both answers are tried.
                let keep = Face { fail: vk::StencilOp::KEEP, pass: vk::StencilOp::KEEP, depth_fail: vk::StencilOp::KEEP, compare: front.compare };
                let f = Fixed {
                    depth_test: pick(2) == 0,
                    depth_write: pick(3) == 0,
                    depth_compare: compares[pick(4)],
                    stencil: pick(2) == 0,
                    front_face: if pick(2) == 0 { keep } else { front },
                    back_face: if pick(2) == 0 { Face { compare: back.compare, ..keep } } else { back },
                    stencil_masks: (0xff, [0, 0xff, 0x10][pick(3)]),
                    stencil_masks_back: (0xff, [0, 0xff][pick(2)]),
                    ..Fixed::default()
                };
                let depth = super::super::pipes::depth_stencil(&f, format);
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
                ];
                let vertex = vk::PipelineVertexInputStateCreateInfo::default();
                let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 }];
                let scissors = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 4, height: 4 } }];
                let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
                let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0).cull_mode(vk::CullModeFlags::NONE);
                let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let blend = vk::PipelineColorBlendStateCreateInfo::default();
                let mut rendering = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(format).stencil_attachment_format(format);
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&samples)
                    .depth_stencil_state(&depth)
                    .color_blend_state(&blend)
                    .layout(layout)
                    .push_next(&mut rendering);
                let pipeline = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|e| e.1).unwrap()[0];
                let push = address.to_le_bytes();
                gpu.run_once(|cb| {
                    let attachment = vk::RenderingAttachmentInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.25, stencil: 7 } })
                        .store_op(vk::AttachmentStoreOp::STORE);
                    let info = vk::RenderingInfo::default()
                        .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 4, height: 4 } })
                        .layer_count(1)
                        .depth_attachment(&attachment)
                        .stencil_attachment(&attachment);
                    d.cmd_begin_rendering(cb, &info);
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX, 0, &push);
                    d.cmd_draw(cb, 3, 1, 0, 0);
                    d.cmd_end_rendering(cb);
                    super::super::record::full_barrier(gpu, cb);
                    let region = |aspect, at| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(at)
                            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                            .image_extent(vk::Extent3D { width: 4, height: 4, depth: 1 })
                    };
                    d.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::GENERAL, out.buffer, &[region(vk::ImageAspectFlags::DEPTH, 0), region(vk::ImageAspectFlags::STENCIL, 1024)]);
                    super::super::record::full_barrier(gpu, cb);
                })
                .unwrap();
                d.destroy_pipeline(pipeline, None);
                let b = out.bytes();
                let depths: Vec<f32> = words(&b[..64]).into_iter().map(f32::from_bits).collect();
                let stencils = &b[1024..1040];
                let same = depths.iter().all(|&v| v == 0.25) && stencils.iter().all(|&s| s == 7);
                if writes_depth(&f) {
                    written += 1;
                    changed += u32::from(!same);
                } else {
                    kept += 1;
                    assert!(same, "case {case}: said not to write, but the target changed: depth {depths:?} stencil {stencils:?} with {f:?}");
                }
            }
            assert!(kept >= 20 && written >= 20, "both answers tried: {kept} kept, {written} written");
            assert!(changed > 0, "the draws reach the target ({written} said to write, none changed it)");
            d.destroy_image_view(view, None);
            d.destroy_image(image, None);
            d.free_memory(memory, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_shader_module(vs, None);
            d.destroy_shader_module(fs, None);
        }
        counts.destroy(gpu);
        out.destroy(gpu);
    }

    /// GPU time of one pass's copy into the twins of the world's depth
    /// target (1706x960, depth and stencil): what each pass left out saves.
    #[test]
    #[ignore = "a benchmark: cargo test --release -p xl-gpu --lib -- --ignored depth_twin_copy_cost --nocapture"]
    fn depth_twin_copy_cost() {
        use std::sync::Arc;
        use std::sync::atomic::Ordering;
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test("depth_twin_copy_cost", e),
        };
        let mut w = [0u32; 14];
        // 2D 1706x960, 1 mip, D32_FLOAT_S8X24_UINT (20), depth-stencil allowed.
        (w[0], w[4], w[6], w[7], w[8], w[9], w[12]) = (3, 1706, 960, 1 | 1 << 16, 20, 1, 2);
        let image = Arc::new(super::super::images::make_for_test(gpu, &crate::resource::ResourceDesc::from_words(&w)).expect("a depth image"));
        let twins = image.twins(gpu).clone();
        for x in [Some(&image), twins[0].as_ref(), twins[1].as_ref()].into_iter().flatten() {
            x.ready.store(false, Ordering::Relaxed);
        }
        let d = &gpu.device;
        let mut best = f64::INFINITY;
        for _ in 0..15 {
            // SAFETY: our pool and command buffer; waited for before read.
            unsafe {
                let pool = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).unwrap();
                gpu.run_once(|cb| {
                    d.cmd_reset_query_pool(cb, pool, 0, 2);
                    super::super::record::full_barrier(gpu, cb);
                    d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 0);
                    super::super::images::twin_copy(gpu, cb, &image, &twins, true, Some((0, 0, 1)));
                    d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 1);
                })
                .unwrap();
                let mut t = [0u64; 2];
                d.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
                d.destroy_query_pool(pool, None);
                best = best.min(t[1].saturating_sub(t[0]) as f64 * f64::from(gpu.properties.limits.timestamp_period));
            }
        }
        eprintln!("depth_twin_copy_cost: one copy into the twins of a 1706x960 depth-stencil target {:.1} us (best of 15); a pass that writes no depth now skips it", best / 1e3);
    }
}
