//! The title's queue signals, set when the GPU has run what was submitted
//! before them (submissions no longer wait for the GPU: [`super::record`]).
//! A signal with nothing in flight is set at once; else it waits in line
//! for a thread that follows the submission timeline. The line keeps the
//! title's order, so a fence never moves back.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

use crate::object::This;

/// (timeline value to reach, fence, value to set).
static LINE: Mutex<VecDeque<(u64, usize, u64)>> = Mutex::new(VecDeque::new());
static MOVED: Condvar = Condvar::new();

/// The title's `Signal(fence, value)` on a queue: set once the GPU has run
/// every submission made before it.
pub(crate) fn signal(fence: This, value: u64) {
    let Some(gpu) = super::gpu() else {
        gpu_set(fence, value);
        return;
    };
    let target = super::record::submitted();
    let mut line = LINE.lock().unwrap_or_else(|e| e.into_inner());
    if line.is_empty() && super::record::completed(gpu) >= target {
        // Set under the line's lock: the follower sets what it took from
        // the line under it too, so an older value cannot land after this.
        gpu_set(fence, value);
        return;
    }
    line.push_back((target, fence as usize, value));
    drop(line);
    start();
    MOVED.notify_one();
}

/// Signals still waiting for the GPU (tests).
#[cfg(test)]
pub(crate) fn waiting() -> usize {
    LINE.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Sets `fence` as the GPU's completion (for `XCL_CALL_TIMES=1`'s
/// breakdown of the title's waits: its events are a GPU fence's).
fn gpu_set(fence: This, value: u64) {
    xl_nt::k32::sync::signalling_as(xl_nt::handles::Source::GpuFence, || crate::fence::signal(fence, value));
}

fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        std::thread::Builder::new().name("xcl-signals".into()).spawn(follow).expect("the signal thread");
    });
}

fn follow() {
    let Some(gpu) = super::gpu() else { return };
    loop {
        let target = {
            let mut line = LINE.lock().unwrap_or_else(|e| e.into_inner());
            while line.is_empty() {
                line = MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line[0].0
        };
        super::record::wait_for(gpu, target);
        let done = super::record::completed(gpu);
        super::timing::event("the GPU reached timeline value (waited for, reached)", target, done);
        // Set while the line is held: a signal with nothing in flight
        // (set at once in `signal`) waits for these, older ones, to land
        // first, so the fence never moves back. Setting a fence takes only
        // its own locks.
        let mut line = LINE.lock().unwrap_or_else(|e| e.into_inner());
        let n = line.iter().take_while(|(t, ..)| *t <= done).count();
        for (_, fence, value) in line.drain(..n) {
            gpu_set(fence as This, value);
        }
        drop(line);
    }
}
