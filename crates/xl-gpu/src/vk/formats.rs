//! DXGI formats (the numbers titles pass) as Vulkan formats.

use xl_vk::ash::vk::Format as F;

/// The Vulkan format of DXGI format `dxgi`; `UNDEFINED` if there is none.
pub(crate) fn vk(dxgi: u32) -> F {
    match dxgi {
        2 => F::R32G32B32A32_SFLOAT,
        3 => F::R32G32B32A32_UINT,
        4 => F::R32G32B32A32_SINT,
        1 => F::R32G32B32A32_UINT,
        6 => F::R32G32B32_SFLOAT,
        7 => F::R32G32B32_UINT,
        8 => F::R32G32B32_SINT,
        5 => F::R32G32B32_UINT,
        10 => F::R16G16B16A16_SFLOAT,
        11 => F::R16G16B16A16_UNORM,
        12 => F::R16G16B16A16_UINT,
        13 => F::R16G16B16A16_SNORM,
        14 => F::R16G16B16A16_SINT,
        9 => F::R16G16B16A16_UINT,
        16 => F::R32G32_SFLOAT,
        17 => F::R32G32_UINT,
        18 => F::R32G32_SINT,
        15 => F::R32G32_UINT,
        19 | 20 => F::D32_SFLOAT_S8_UINT,
        21 => F::R32_SFLOAT,
        22 => F::R32_UINT,
        24 => F::A2B10G10R10_UNORM_PACK32,
        25 => F::A2B10G10R10_UINT_PACK32,
        23 => F::A2B10G10R10_UNORM_PACK32,
        26 => F::B10G11R11_UFLOAT_PACK32,
        28 => F::R8G8B8A8_UNORM,
        29 => F::R8G8B8A8_SRGB,
        30 => F::R8G8B8A8_UINT,
        31 => F::R8G8B8A8_SNORM,
        32 => F::R8G8B8A8_SINT,
        27 => F::R8G8B8A8_UNORM,
        34 => F::R16G16_SFLOAT,
        35 => F::R16G16_UNORM,
        36 => F::R16G16_UINT,
        37 => F::R16G16_SNORM,
        38 => F::R16G16_SINT,
        33 => F::R16G16_UINT,
        40 => F::D32_SFLOAT,
        41 => F::R32_SFLOAT,
        42 => F::R32_UINT,
        43 => F::R32_SINT,
        39 => F::R32_UINT,
        // D24_UNORM_S8_UINT has no depth or sampling support on AMD (RADV
        // offers it for nothing): the D24S8 family is held as D32S8, its
        // depth and stencil views (46, 47) as the image's aspects.
        45 => F::D32_SFLOAT_S8_UINT,
        44 => F::D32_SFLOAT_S8_UINT,
        46 => F::R32_SFLOAT,
        47 => F::R8_UINT,
        49 => F::R8G8_UNORM,
        50 => F::R8G8_UINT,
        51 => F::R8G8_SNORM,
        52 => F::R8G8_SINT,
        48 => F::R8G8_UNORM,
        54 => F::R16_SFLOAT,
        55 => F::D16_UNORM,
        56 => F::R16_UNORM,
        57 => F::R16_UINT,
        58 => F::R16_SNORM,
        59 => F::R16_SINT,
        53 => F::R16_UINT,
        61 => F::R8_UNORM,
        62 => F::R8_UINT,
        63 => F::R8_SNORM,
        64 => F::R8_SINT,
        60 => F::R8_UNORM,
        65 => F::R8_UNORM,
        67 => F::E5B9G9R9_UFLOAT_PACK32,
        71 => F::BC1_RGBA_UNORM_BLOCK,
        72 => F::BC1_RGBA_SRGB_BLOCK,
        70 => F::BC1_RGBA_UNORM_BLOCK,
        74 => F::BC2_UNORM_BLOCK,
        75 => F::BC2_SRGB_BLOCK,
        73 => F::BC2_UNORM_BLOCK,
        77 => F::BC3_UNORM_BLOCK,
        78 => F::BC3_SRGB_BLOCK,
        76 => F::BC3_UNORM_BLOCK,
        80 => F::BC4_UNORM_BLOCK,
        81 => F::BC4_SNORM_BLOCK,
        79 => F::BC4_UNORM_BLOCK,
        83 => F::BC5_UNORM_BLOCK,
        84 => F::BC5_SNORM_BLOCK,
        82 => F::BC5_UNORM_BLOCK,
        // DXGI names packed channels from the lowest bit up, Vulkan from
        // the highest down ([`pack16`]).
        85 if pack16() => F::R5G6B5_UNORM_PACK16,
        86 if pack16() => F::A1R5G5B5_UNORM_PACK16,
        115 if pack16() => F::A4R4G4B4_UNORM_PACK16,
        85 => F::B5G6R5_UNORM_PACK16,
        86 => F::B5G5R5A1_UNORM_PACK16,
        87 => F::B8G8R8A8_UNORM,
        88 => F::B8G8R8A8_UNORM,
        90 => F::B8G8R8A8_UNORM,
        91 => F::B8G8R8A8_SRGB,
        92 => F::B8G8R8A8_UNORM,
        93 => F::B8G8R8A8_SRGB,
        95 => F::BC6H_UFLOAT_BLOCK,
        96 => F::BC6H_SFLOAT_BLOCK,
        94 => F::BC6H_UFLOAT_BLOCK,
        98 => F::BC7_UNORM_BLOCK,
        99 => F::BC7_SRGB_BLOCK,
        97 => F::BC7_UNORM_BLOCK,
        115 => F::B4G4R4A4_UNORM_PACK16,
        // The console's D16_UNORM_S8_UINT and its views.
        118 => F::D16_UNORM_S8_UINT,
        119 => F::R16_UNORM,
        120 => F::R8_UINT,
        _ => F::UNDEFINED,
    }
}

/// `XEL_VK_PACK16=0`: the 16-bit packed DXGI formats B5G6R5 (85),
/// B5G5R5A1 (86) and B4G4R4A4 (115) are made as Vulkan's B5G6R5,
/// B5G5R5A1 and B4G4R4A4, as before.
///
/// DXGI names a packed format's channels from bit 0 up (B5G5R5A1: blue in
/// bits 0-4, alpha in bit 15), Vulkan its `PACK16` formats from the top
/// bit down (B5G5R5A1_UNORM_PACK16: blue in bits 11-15, alpha in bit 0).
/// The same bits are Vulkan's R5G6B5, A1R5G5B5 and A4R4G4B4 (as DXVK and
/// vkd3d-proton map them). The old mapping read the title's texels with
/// red and blue swapped, and B5G5R5A1's alpha from blue's lowest bit; the
/// title has full-screen targets in 86 and 115 (`resource::target_format`),
/// so any texel that crosses between such an image and the title's bytes
/// (uploads, copies to buffers, R16 views of it) was scrambled.
pub(crate) fn pack16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_PACK16").map_or(true, |v| v.trim() != "0"))
}

/// Bytes of one element of an uncompressed format (texel buffers).
pub(crate) fn element_bytes(dxgi: u32) -> Option<u32> {
    Some(match dxgi {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 => 4,
        48..=59 => 2,
        60..=65 => 1,
        67 | 85..=93 => if dxgi == 85 || dxgi == 86 { 2 } else { 4 },
        // Block-compressed: a 4x4 block. BC1, BC4: 8 bytes; BC2, BC3,
        // BC5, BC6H, BC7: 16.
        70..=72 | 79..=81 => 8,
        73..=78 | 82..=84 | 94..=99 => 16,
        _ => return None,
    })
}

/// Whether the format is a depth (or depth-stencil) format.
pub(crate) fn is_depth(f: F) -> bool {
    matches!(f, F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::D24_UNORM_S8_UINT | F::D16_UNORM | F::D16_UNORM_S8_UINT)
}

pub(crate) fn has_stencil(f: F) -> bool {
    matches!(f, F::D32_SFLOAT_S8_UINT | F::D24_UNORM_S8_UINT | F::D16_UNORM_S8_UINT)
}

#[cfg(test)]
mod tests {
    #[test]
    fn common_formats() {
        use xl_vk::ash::vk::Format as F;
        assert_eq!(super::vk(28), F::R8G8B8A8_UNORM);
        assert_eq!(super::vk(87), F::B8G8R8A8_UNORM);
        assert_eq!(super::vk(40), F::D32_SFLOAT);
        assert_eq!(super::element_bytes(41), Some(4));
        assert_eq!(super::element_bytes(71), Some(8), "BC1");
        assert_eq!(super::element_bytes(80), Some(8), "BC4");
        assert_eq!(super::element_bytes(77), Some(16), "BC3");
        assert_eq!(super::element_bytes(98), Some(16), "BC7");
        assert_eq!(super::element_bytes(10), Some(8));
    }

    /// The 16-bit packed formats keep the title's bits: DXGI B5G5R5A1 has
    /// blue in bits 0-4 and alpha in bit 15, which is Vulkan's A1R5G5B5
    /// (Vulkan names from the top bit down).
    #[test]
    fn packed_16_bit_formats_keep_the_titles_bits() {
        use xl_vk::ash::vk::Format as F;
        if !super::pack16() {
            return; // XEL_VK_PACK16=0 in the test's environment.
        }
        assert_eq!(super::vk(85), F::R5G6B5_UNORM_PACK16, "B5G6R5: red in bits 11-15");
        assert_eq!(super::vk(86), F::A1R5G5B5_UNORM_PACK16, "B5G5R5A1: alpha in bit 15");
        assert_eq!(super::vk(115), F::A4R4G4B4_UNORM_PACK16, "B4G4R4A4: alpha in bits 12-15");
        // A texel of DXGI B5G5R5A1, opaque pure blue: blue's bits are 0-4.
        let texel: u16 = 1 << 15 | 0x1f;
        // Vulkan A1R5G5B5_UNORM_PACK16: A bit 15, R 10-14, G 5-9, B 0-4.
        let (a, r, g, b) = (texel >> 15, (texel >> 10) & 31, (texel >> 5) & 31, texel & 31);
        assert_eq!((a, r, g, b), (1, 0, 0, 31));
        // The old B5G5R5A1_UNORM_PACK16 (B 11-15, G 6-10, R 1-5, A 0) read it
        // as half red, half blue, its alpha from blue's lowest bit.
        let (b, g, r, a) = (texel >> 11, (texel >> 6) & 31, (texel >> 1) & 31, texel & 1);
        assert_eq!((a, r, g, b), (1, 15, 0, 16), "scrambled, not blue");
    }
}

/// Bytes a texel of an uncompressed color format takes (those a view of
/// another format may stand in for); `None` for others.
pub(crate) fn texel_bytes(f: F) -> Option<u32> {
    Some(match f {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT | F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT | F::R16_SFLOAT => 2,
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::A2R10G10B10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::R32_SFLOAT => 4,
        F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT | F::R16G16B16A16_SFLOAT | F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT => 8,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => 16,
        _ => return None,
    })
}

/// The integer and float formats of `f`'s texel size a view may take (a
/// storage view of an R11G11B10 or sRGB image is one of these).
pub(crate) fn same_size(f: F) -> &'static [F] {
    match texel_bytes(f) {
        Some(1) => &[F::R8_UINT, F::R8_UNORM],
        Some(2) => &[F::R16_UINT, F::R16_SFLOAT, F::R8G8_UNORM],
        Some(4) => &[F::R32_UINT, F::R32_SFLOAT, F::R8G8B8A8_UNORM, F::R16G16_SFLOAT],
        Some(8) => &[F::R32G32_UINT, F::R16G16B16A16_SFLOAT],
        Some(16) => &[F::R32G32B32A32_UINT, F::R32G32B32A32_SFLOAT],
        _ => &[],
    }
}

/// Whether `f` holds integers: `Some(true)` signed, `Some(false)`
/// unsigned, `None` for normalized and float formats.
pub(crate) fn integer(f: F) -> Option<bool> {
    match f {
        F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT | F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT | F::R32_UINT | F::R32G32_UINT | F::R32G32B32_UINT | F::R32G32B32A32_UINT | F::A2B10G10R10_UINT_PACK32 => Some(false),
        F::R8_SINT | F::R8G8_SINT | F::R8G8B8A8_SINT | F::R16_SINT | F::R16G16_SINT | F::R16G16B16A16_SINT | F::R32_SINT | F::R32G32_SINT | F::R32G32B32_SINT | F::R32G32B32A32_SINT => Some(true),
        _ => None,
    }
}

/// A clear color for a target of `format`: D3D12 gives floats, converted
/// to integers for an integer format (Vulkan takes the value as given).
pub(crate) fn clear_color(format: F, c: [f32; 4]) -> xl_vk::ash::vk::ClearColorValue {
    use xl_vk::ash::vk::ClearColorValue as V;
    match integer(format) {
        Some(false) => V { uint32: c.map(|v| v as u32) },
        Some(true) => V { int32: c.map(|v| v as i32) },
        None => V { float32: c },
    }
}
