//! D3D12 sampler descriptions as Vulkan samplers, made once per distinct
//! description and kept for the run (there are as many as the title has
//! sampler states).

use std::collections::HashMap;
use std::sync::Mutex;

use xl_vk::ash::vk;

/// A D3D12 sampler: filter, address U/V/W, LOD bias, anisotropy,
/// comparison, border color (RGBA floats or a static border enum), LOD
/// range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Desc {
    pub filter: u32,
    pub address: [u32; 3],
    pub bias: f32,
    pub anisotropy: u32,
    pub comparison: u32,
    pub border: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
}

impl Desc {
    /// `D3D12_SAMPLER_DESC` as 13 words.
    pub(crate) fn from_words(w: &[u32; 13]) -> Desc {
        let f = |i: usize| f32::from_bits(w[i]);
        Desc {
            filter: w[0],
            address: [w[1], w[2], w[3]],
            bias: f(4),
            anisotropy: w[5],
            comparison: w[6],
            border: [f(7), f(8), f(9), f(10)],
            min_lod: f(11),
            max_lod: f(12),
        }
    }

    pub(crate) fn from_static(s: &xl_shader::emit::StaticSampler) -> Desc {
        let border = match s.border {
            1 => [0.0, 0.0, 0.0, 1.0],
            2 => [1.0; 4],
            _ => [0.0; 4],
        };
        Desc {
            filter: s.filter,
            address: s.address,
            bias: s.mip_lod_bias,
            anisotropy: s.max_anisotropy,
            comparison: s.comparison,
            border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
        }
    }

    /// The console's sampler description (`CreateSamplerX`, 27 words),
    /// which names the hardware's fields: 1 magnification, 2 minification
    /// (point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3),
    /// 3 mip filter (none 0, point 1, linear 2), 5 mode (plain 0, minimum 1,
    /// maximum 2), 6-8 address modes (D3D12's), 9 min LOD, 10 max LOD, 11 LOD
    /// bias, 13 anisotropy, 16 comparison (D3D12's), 17-20 border color.
    pub(crate) fn from_console(w: &[u32; 27]) -> Desc {
        let f = |i: usize| f32::from_bits(w[i]);
        let (mag, min, mip, mode) = (w[1], w[2], w[3], w[5]);
        let linear = |x: u32| u32::from(x == 1 || x == 3);
        let anisotropic = mag >= 2 || min >= 2;
        // A real test (less .. greater-or-equal) makes a comparison
        // sampler; never, always and none are plain ones.
        let compares = (2..=7).contains(&w[16]);
        let reduction = match mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let mip_linear = u32::from(mip == 2);
        let filter = if anisotropic { 0x54 | mip_linear } else { linear(min) << 4 | linear(mag) << 2 | mip_linear };
        let lod = |v: f32, fallback: f32| if v.is_nan() { fallback } else { v.clamp(-f32::MAX, f32::MAX) };
        let min_lod = lod(f(9), 0.0);
        // Without a mip filter the console samples at `min_lod` only.
        let max_lod = if mip == 0 { min_lod } else { lod(f(10), min_lod).max(min_lod) };
        let address = |m: u32| if (1..=5).contains(&m) { m } else { 3 };
        Desc {
            filter: reduction << 7 | filter,
            address: [address(w[6]), address(w[7]), address(w[8])],
            bias: if f(11).is_nan() { 0.0 } else { f(11) },
            anisotropy: if anisotropic { w[13].clamp(1, 16) } else { 1 },
            comparison: if reduction == 1 { w[16] } else { 1 },
            border: [f(17), f(18), f(19), f(20)],
            min_lod,
            max_lod,
        }
    }

    /// A linear, wrapping sampler: what a sampler of unknown layout becomes.
    pub(crate) fn linear() -> Desc {
        Desc { filter: 0x15, address: [1; 3], bias: 0.0, anisotropy: 1, comparison: 0, border: [0.0; 4], min_lod: 0.0, max_lod: 1000.0 }
    }

    fn key(&self) -> [u32; 13] {
        [
            self.filter,
            self.address[0],
            self.address[1],
            self.address[2],
            self.bias.to_bits(),
            self.anisotropy,
            self.comparison,
            self.border[0].to_bits(),
            self.border[1].to_bits(),
            self.border[2].to_bits(),
            self.border[3].to_bits(),
            self.min_lod.to_bits(),
            self.max_lod.to_bits(),
        ]
    }
}

fn address_mode(m: u32) -> vk::SamplerAddressMode {
    match m {
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::REPEAT,
    }
}

fn border_color(c: [f32; 4]) -> vk::BorderColor {
    match c {
        [0.0, 0.0, 0.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        [1.0, 1.0, 1.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
    }
}

static MADE: Mutex<Option<HashMap<[u32; 13], vk::Sampler>>> = Mutex::new(None);

/// The Vulkan sampler of `d`, made on first use.
pub(crate) fn sampler(gpu: &xl_vk::Gpu, d: &Desc) -> vk::Sampler {
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if let Some(&s) = made.get(&d.key()) {
        return s;
    }
    let linear = |bit: u32| if d.filter & bit != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let anisotropic = d.filter & 0x40 != 0;
    let reduction = (d.filter >> 7) & 3;
    let mut reduce = vk::SamplerReductionModeCreateInfo::default().reduction_mode(match reduction {
        2 => vk::SamplerReductionMode::MIN,
        3 => vk::SamplerReductionMode::MAX,
        _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
    });
    let mut info = vk::SamplerCreateInfo::default()
        .mag_filter(if anisotropic { vk::Filter::LINEAR } else { linear(0x4) })
        .min_filter(if anisotropic { vk::Filter::LINEAR } else { linear(0x10) })
        // Bit 0 alone: anisotropic filtering with point mips exists (0x54).
        .mipmap_mode(if d.filter & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
        .address_mode_u(address_mode(d.address[0]))
        .address_mode_v(address_mode(d.address[1]))
        .address_mode_w(address_mode(d.address[2]))
        .mip_lod_bias(d.bias.clamp(-15.99, 15.99))
        .anisotropy_enable(anisotropic && d.anisotropy > 1)
        .max_anisotropy(d.anisotropy.clamp(1, 16) as f32)
        .compare_enable(reduction == 1)
        .compare_op(vk::CompareOp::from_raw(d.comparison.clamp(1, 8) as i32 - 1))
        .min_lod(d.min_lod.max(0.0))
        .max_lod(d.max_lod.max(d.min_lod.max(0.0)))
        .border_color(border_color(d.border));
    if reduction >= 2 {
        info = info.push_next(&mut reduce);
    }
    // SAFETY: a valid create info on our device.
    let s = unsafe { gpu.device.create_sampler(&info, None) }.unwrap_or_else(|e| {
        tracing::error!("vkCreateSampler: {e}");
        vk::Sampler::null()
    });
    made.insert(d.key(), s);
    s
}

#[cfg(test)]
mod tests {
    use super::Desc;

    /// The console's description: filters, comparison, address modes and
    /// LOD range as D3D12 has them.
    #[test]
    fn console_samplers_keep_their_fields() {
        let mut w = [0u32; 27];
        (w[1], w[2], w[3]) = (1, 0, 2); // bilinear mag, point min, linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = Desc::from_console(&w);
        assert_eq!(d.filter, 0x5, "min point, mag and mip linear");
        assert_eq!(d.address, [3; 3], "clamp, not wrap");
        assert_eq!(d.max_lod, 1000.0);
        // Less-or-equal: a comparison sampler; never: a plain one.
        w[16] = 4;
        assert_eq!((Desc::from_console(&w).filter, Desc::from_console(&w).comparison), (0x85, 4));
        w[16] = 1;
        assert_eq!(Desc::from_console(&w).filter, 0x5);
        // Anisotropic with point mips; minimum reduction.
        (w[1], w[2], w[3], w[5], w[13]) = (3, 3, 1, 1, 8);
        let d = Desc::from_console(&w);
        assert_eq!((d.filter, d.anisotropy), (2 << 7 | 0x54, 8));
        // No mip filter: sampled at min LOD; out-of-range address: clamp.
        (w[3], w[9], w[10]) = (0, 3.0f32.to_bits(), 8.0f32.to_bits());
        w[6] = 9;
        let d = Desc::from_console(&w);
        assert_eq!((d.min_lod, d.max_lod, d.address[0]), (3.0, 3.0, 3));
        // NaN LODs and bias: safe values.
        (w[3], w[9], w[10], w[11]) = (2, f32::NAN.to_bits(), f32::NAN.to_bits(), f32::NAN.to_bits());
        let d = Desc::from_console(&w);
        assert_eq!((d.min_lod, d.max_lod, d.bias), (0.0, 0.0, 0.0));
    }
}
