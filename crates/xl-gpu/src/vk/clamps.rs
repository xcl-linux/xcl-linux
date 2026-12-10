//! Fewer passes of the clamp program (`XEL_VK_CLAMPS`, on unless `0`).
//!
//! The title's indirect records are bounded into our ring before a run of
//! draws or of dispatches reads them (`Replay::clamp_run`): a pass of the
//! clamp program between barriers. Three of those did nothing useful:
//!
//! * A run of dispatches was clamped at its first indirect dispatch, so a
//!   plain dispatch before it in the same stretch between two title
//!   barriers cost a barrier of its own before the clamp. Those
//!   dispatches cannot have written the records (D3D12 asks for a barrier
//!   between a write and its read as arguments), so the clamp now goes
//!   first in the stretch, where nothing ran since the title's barrier.
//! * A run of draws was clamped at its first indirect draw, ending the
//!   render pass the plain draws before it had begun (and, for a depth
//!   target with twins, copying it). It now goes before the run's first
//!   draw, unless a title barrier lies between that draw and the first
//!   indirect one (the draws before it may then have written the records):
//!   then at the first draw after that barrier.
//! * Records of commands that are dropped whatever happens (the
//!   ray-tracing structure builder's, while it does not run) were clamped
//!   all the same; they are not now, and a run of only those has no pass.

use super::record::Cmd;

/// `XEL_VK_CLAMPS=0`: clamped where and as before.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_CLAMPS").map_or(true, |v| v.trim() != "0"))
}

/// Where the clamp of the run of draws `cmds[at..end]` goes, seen from
/// its command `at`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Start {
    /// No indirect draw in it: nothing to clamp.
    Nothing,
    /// Here.
    Here,
    /// At the first draw after the title barrier at this index.
    After(usize),
}

pub(crate) fn draw_run_start(cmds: &[Cmd], at: usize, end: usize) -> Start {
    let end = end.min(cmds.len());
    let Some(first) = (at..end).find(|&i| matches!(cmds[i], Cmd::Indirect { kind, .. } if kind != 2)) else { return Start::Nothing };
    match (at..first).rev().find(|&i| matches!(cmds[i], Cmd::Barrier)) {
        Some(b) => Start::After(b),
        None => Start::Here,
    }
}

/// Whether `c` begins a run of draws to clamp before (`hoisted`: any
/// draw; else an indirect draw only).
pub(crate) fn draws_from(c: &Cmd, hoisted: bool) -> bool {
    match c {
        Cmd::Indirect { kind, .. } => *kind != 2,
        Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::Mesh(..) => hoisted,
        _ => false,
    }
}

/// Whether `c` begins a run of dispatches to clamp before (`hoisted`: any
/// dispatch; else an indirect dispatch only).
pub(crate) fn dispatches_from(c: &Cmd, hoisted: bool) -> bool {
    match c {
        Cmd::Indirect { kind, .. } => *kind == 2,
        Cmd::Dispatch(..) | Cmd::DispatchThreads(..) => hoisted,
        _ => false,
    }
}

/// Whether `cmds` hold an indirect dispatch.
pub(crate) fn any_indirect_dispatch(cmds: &[Cmd]) -> bool {
    cmds.iter().any(|c| matches!(c, Cmd::Indirect { kind: 2, .. }))
}

/// Why the indirect commands of the title's pipeline `pipeline` are
/// dropped whatever their records say (then they are not clamped).
pub(crate) fn dropped(pipeline: usize) -> Option<&'static str> {
    (on() && pipeline != 0 && crate::pipeline::is_builder(pipeline as crate::object::This) && !crate::pipeline::builder_runs())
        .then_some("indirect: the ray-tracing structure builder, which is off")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ind(kind: u32) -> Cmd {
        Cmd::Indirect { kind, stride: 16, max: 1, args: 0x1000, count: 0 }
    }
    const DRAW: Cmd = Cmd::Draw { vertices: 3, instances: 1, first: 0, first_instance: 0 };

    /// Before the run's first draw, unless a title barrier lies between it
    /// and the first indirect draw; nothing without an indirect draw.
    #[test]
    fn a_run_of_draws_is_clamped_before_its_first_draw() {
        let cmds = [DRAW.clone(), Cmd::Pipeline(1), DRAW.clone(), ind(0), DRAW.clone(), ind(3)];
        assert_eq!(draw_run_start(&cmds, 0, cmds.len()), Start::Here);
        let cmds = [DRAW.clone(), Cmd::Barrier, DRAW.clone(), Cmd::Barrier, Cmd::Pipeline(1), DRAW.clone(), ind(1)];
        assert_eq!(draw_run_start(&cmds, 0, cmds.len()), Start::After(3), "the last barrier before the first indirect draw");
        assert_eq!(draw_run_start(&cmds, 5, cmds.len()), Start::Here, "past it");
        assert_eq!(draw_run_start(&cmds, 0, 6), Start::Nothing, "the run ends before the indirect draw");
        assert_eq!(draw_run_start(&[DRAW.clone(), ind(2)], 0, 2), Start::Nothing, "a dispatch is not a draw");
        assert_eq!(draw_run_start(&[ind(0)], 0, 1), Start::Here);
    }

    /// Which commands begin a run, as before and hoisted.
    #[test]
    fn runs_begin_at_any_draw_or_dispatch_when_hoisted() {
        for hoisted in [false, true] {
            assert!(draws_from(&ind(0), hoisted) && draws_from(&ind(1), hoisted) && draws_from(&ind(3), hoisted));
            assert!(!draws_from(&ind(2), hoisted) && dispatches_from(&ind(2), hoisted));
            assert_eq!(draws_from(&DRAW, hoisted), hoisted);
            assert_eq!(draws_from(&Cmd::Mesh(1, 1, 1), hoisted), hoisted);
            assert_eq!(dispatches_from(&Cmd::Dispatch(1, 1, 1), hoisted), hoisted);
            assert_eq!(dispatches_from(&Cmd::DispatchThreads(1, 1, 1), hoisted), hoisted);
            assert!(!dispatches_from(&DRAW, hoisted) && !draws_from(&Cmd::Barrier, hoisted));
        }
        assert!(any_indirect_dispatch(&[Cmd::Dispatch(1, 1, 1), ind(2)]));
        assert!(!any_indirect_dispatch(&[Cmd::Dispatch(1, 1, 1), ind(0)]));
        assert_eq!(dropped(0), None, "no pipeline: decided where it is run");
    }

    /// GPU time of 108 runs of dispatches a frame (the world's), each a
    /// plain dispatch then an indirect one between two title barriers,
    /// clamped as before (a barrier after the plain dispatch, the clamp, a
    /// barrier) and hoisted (the clamp first in the stretch, one barrier).
    /// The plain dispatch is a pass of the clamp program over 4096 jobs.
    #[test]
    #[ignore = "a benchmark: cargo test --release -p xl-gpu --lib -- --ignored hoisted_clamp_cost --nocapture"]
    fn hoisted_clamp_cost() {
        use super::super::record::{ClampJob, clamp_batch_pipeline, full_barrier, record_clamp_batch};
        use xl_vk::ash::vk;
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test("hoisted_clamp_cost", e),
        };
        let d = &gpu.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::INDIRECT_BUFFER;
        let n = 4096u64;
        let data = gpu.host_buffer(n * 64 + (n + 1) * 32 * 2, usage).unwrap();
        // SAFETY: our buffer, made with SHADER_DEVICE_ADDRESS.
        let base = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(data.buffer)) };
        let (src, dst, jobs) = (base, base + n * 16, base + n * 32);
        let job = |i: u64| ClampJob { src: src + 12 * (i % 64), dst: dst + 12 * i, count: 0, index: 0, shape: 3 | 2 << 8 };
        let table: Vec<ClampJob> = (0..=n).map(|i| if i == n { job(0) } else { job(i) }).collect();
        // SAFETY: plain data into our mapping, in bounds.
        unsafe {
            std::ptr::write_bytes(data.ptr, 0, (n * 16) as usize);
            std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), data.ptr.add((n * 32) as usize), std::mem::size_of_val(&table[..]));
        }
        let program = clamp_batch_pipeline(gpu).expect("the clamp program");
        let one = jobs + n * std::mem::size_of::<ClampJob>() as u64;
        let time = |hoisted: bool| {
            let mut best = f64::INFINITY;
            for _ in 0..9 {
                // SAFETY: our pool, buffer and programs; waited for before read.
                unsafe {
                    let pool = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).unwrap();
                    gpu.run_once(|cb| {
                        d.cmd_reset_query_pool(cb, pool, 0, 2);
                        full_barrier(gpu, cb);
                        d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 0);
                        for _ in 0..108 {
                            // The title's barrier.
                            full_barrier(gpu, cb);
                            if hoisted {
                                record_clamp_batch(gpu, cb, program, one, 1);
                                full_barrier(gpu, cb);
                                record_clamp_batch(gpu, cb, program, jobs, n as u32);
                            } else {
                                record_clamp_batch(gpu, cb, program, jobs, n as u32);
                                full_barrier(gpu, cb);
                                record_clamp_batch(gpu, cb, program, one, 1);
                                full_barrier(gpu, cb);
                            }
                            // The indirect dispatch (the program again, one group).
                            d.cmd_dispatch(cb, 1, 1, 1);
                        }
                        d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 1);
                    })
                    .unwrap();
                    let mut t = [0u64; 2];
                    d.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
                    d.destroy_query_pool(pool, None);
                    best = best.min(t[1].saturating_sub(t[0]) as f64 * f64::from(gpu.properties.limits.timestamp_period));
                }
            }
            best / 1e6
        };
        let (before, after) = (time(false), time(true));
        eprintln!("hoisted_clamp_cost: 108 runs of dispatches: clamped as before {before:.3} ms, hoisted {after:.3} ms (best of 9)");
        data.destroy(gpu);
    }
}
