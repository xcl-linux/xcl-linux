//! Ray tracing on the host GPU in place of the console's structure
//! builder (`XboxBvhBuilder.dll`). `XEL_HOST_RT=1` turns it on (off by
//! default until the trace programs query host structures).
//!
//! Without it the builder's own programs are the only way the title's
//! structures get made, and they are dropped (`XEL_BVH_BUILDER`, off):
//! every structure is empty and every ray misses. With it:
//!
//! - [`hooks`]: the title's build, rehydrate and copy calls are ours, and
//!   its structure memory's frees are seen;
//! - [`inputs`]: what each call asks, read from title memory at the call;
//! - [`host`]: at the replay of the list, host structures built with
//!   `VK_KHR_acceleration_structure`, named by the title's addresses, for
//!   programs that query them (`VK_KHR_ray_query`);
//! - [`bind`]: the trace programs whose walks are host ray queries
//!   (`xl_shader::emit::sites`, the same switch) get the host top level
//!   their structure view names.

pub(crate) mod bind;
pub(crate) mod hooks;
pub(crate) mod host;
pub(crate) mod inputs;
#[cfg(test)]
mod tests;

pub use hooks::{import, register};
pub(crate) use host::{Op, Space};

/// `XEL_HOST_RT=1`: the title's structures are built on the host.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XEL_HOST_RT").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("host ray tracing on (XEL_HOST_RT=1): the title's ray-tracing structures are built on the host");
        }
        on
    })
}
