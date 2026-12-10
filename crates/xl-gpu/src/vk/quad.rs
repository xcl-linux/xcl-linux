//! The console's quad sample mask (list method 142, `0x470`) on Vulkan.
//!
//! The title sends a `u64` from its state flush before a draw: sixteen bits
//! of sample enables for each pixel of a 2 x 2 quad, from the low bits up
//! the pixels at (x even, y even), (x odd, y even), (x even, y odd) and
//! (x odd, y odd) of the window. It stands in place of the pipeline's
//! sample mask until the next pipeline set. The title fades entities and
//! cross-fades levels of detail with it (a dither by quad position):
//! ignored, entities and levels of detail popped instead of dissolving,
//! and two levels drew at once during a cross-fade.
//! After LarpCity `larp-gpu/src/list.rs` and `draw.rs` (larpcity/larp,
//! GPL-3.0-or-later), which draw with a pipeline variant that kills the
//! pixels the mask leaves out.
//!
//! Here the variant is a Vulkan pipeline of the same title pipeline, keyed
//! by its targets with [`Targets::quad`](super::pipes::Targets) set: its
//! pixel stage (made from the pipeline's own, or from an empty one when it
//! has none) begins by writing the mask's word for its quad position into
//! `SampleMask` ([`patch`]). The mask itself is two push constant words after
//! the pipeline's own ([`Pipe::quad_at`](super::pipes::Pipe)), so one
//! variant serves every mask. Only pipelines drawn with a mask that leaves
//! pixels out get a variant; `used-pipelines.txt` names them (a `q` after
//! the targets), so later runs make them at startup with the rest.
//!
//! Our targets have one sample: a pixel is drawn when bit 0 of its field is
//! set (the hardware's rule for one sample). The shader writes the whole
//! field, which is also right for more samples.
//!
//! `XEL_VK_QUAD_MASK=0`: the mask is ignored (every pixel drawn, as before).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use anyhow::{Result, bail};

/// Whether the mask is honoured (`XEL_VK_QUAD_MASK`, on unless `0`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_switch(std::env::var("XEL_VK_QUAD_MASK").ok().as_deref());
        if !on {
            tracing::info!("vulkan: XEL_VK_QUAD_MASK=0: the quad sample mask is ignored");
        }
        on
    })
}

fn parse_switch(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// The pixel of a quad at window position (`x`, `y`): its field's number
/// (what the pixel stage computes).
#[cfg(test)]
fn pixel_of(x: u32, y: u32) -> usize {
    ((x & 1) | (y & 1) << 1) as usize
}

/// The sample enables of pixel `pixel` (0 to 3, [`pixel_of`]).
pub(crate) fn field(mask: u64, pixel: usize) -> u16 {
    (mask >> (16 * pixel)) as u16
}

/// The pixels of the quad a one-sample target draws under `mask`: bit `i`
/// for pixel `i`.
pub(crate) fn pixels(mask: u64) -> u32 {
    (0..4).fold(0, |b, i| b | u32::from(field(mask, i) & 1 != 0) << i)
}

/// What a draw does under the mask set since the pipeline (none: no mask):
/// `None` when every pixel is drawn (the pipeline as it is), else the
/// pixels drawn ([`pixels`]; 0: none).
pub(crate) fn masked(mask: Option<u64>) -> Option<u32> {
    let p = pixels(mask?);
    (p != 0xf).then_some(p)
}

/// Counts since the start: masks set, of them leaving pixels out; draws
/// with the variant, drawn whole because it was not made yet, left out
/// (no pixel, variant not made); variants made, refused.
pub(crate) static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) const SET: usize = 0;
pub(crate) const SET_MASKING: usize = 1;
pub(crate) const VARIANT: usize = 2;
pub(crate) const WHOLE: usize = 3;
pub(crate) const LEFT_OUT: usize = 4;
pub(crate) const MADE: usize = 5;
pub(crate) const REFUSED: usize = 6;

pub(crate) fn count(what: usize) {
    COUNTS[what].fetch_add(1, Relaxed);
}

/// A mask the title set (diagnostics: the first distinct values are logged).
pub(crate) fn seen(mask: u64) {
    count(SET);
    if pixels(mask) != 0xf {
        count(SET_MASKING);
    }
    static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 32 && !seen.contains(&mask) {
        seen.push(mask);
        tracing::info!(
            "vulkan: quad sample mask first set: {mask:#018x} (pixels drawn {:#x}; x even y even, x odd y even, x even y odd, x odd y odd)",
            pixels(mask)
        );
    }
}

/// The empty pixel stage a variant of a pipeline without one starts from.
fn base() -> Vec<u32> {
    words(include_bytes!("shaders/quad_base.spv"))
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The pixel stage of a quad mask variant: `pixel` (a fragment module, or
/// the empty one) with, at the start of its entry point, the mask's field
/// for the pixel's quad position stored to `SampleMask`. The mask is read
/// as two words of the push constants at byte `at` (`at` the low half).
/// Its early fragment tests are dropped: depth must not be written for the
/// pixels the mask leaves out.
pub(crate) fn variant(pixel: Option<&[u32]>, at: u32) -> Result<Vec<u32>> {
    let r = match pixel {
        Some(w) => patch(w, at),
        None => patch(&base(), at),
    };
    count(if r.is_ok() { MADE } else { REFUSED });
    r
}

// SPIR-V opcodes, storage classes and decorations used here.
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_CONVERT_F_TO_U: u32 = 109;
const OP_SELECT: u32 = 169;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_AND: u32 = 199;
const OP_LABEL: u32 = 248;
const OP_LINE: u32 = 8;
const OP_NO_LINE: u32 = 317;
/// Annotations: decorations of every kind.
const ANNOTATIONS: [u32; 8] = [71, 72, 73, 74, 75, 332, 5632, 5633];

const INPUT: u32 = 1;
const OUTPUT: u32 = 3;
const PUSH_CONSTANT: u32 = 9;
const BLOCK: u32 = 2;
const BUILT_IN: u32 = 11;
const OFFSET: u32 = 35;
const FRAG_COORD: u32 = 15;
const SAMPLE_MASK: u32 = 20;
const FRAGMENT: u32 = 4;
const EARLY_FRAGMENT_TESTS: u32 = 9;

fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push((operands.len() as u32 + 1) << 16 | op);
    v.extend_from_slice(operands);
    v
}

/// [`variant`]'s rewrite of a fragment module.
pub(crate) fn patch(module: &[u32], at: u32) -> Result<Vec<u32>> {
    if module.len() < 5 || module[0] != 0x0723_0203 {
        bail!("not a SPIR-V module");
    }
    if !at.is_multiple_of(4) {
        bail!("the mask's offset {at} is not a word's");
    }
    let version = module[1];
    let bound = std::cell::Cell::new(module[3]);
    // Instructions: (start, word count, opcode).
    let mut insts = Vec::new();
    let mut i = 5;
    while i < module.len() {
        let n = (module[i] >> 16) as usize;
        if n == 0 || i + n > module.len() {
            bail!("a torn instruction at word {i}");
        }
        insts.push((i, n, module[i] & 0xffff));
        i += n;
    }
    let ops = |k: usize| &module[insts[k].0 + 1..insts[k].0 + insts[k].1];
    let first_function = insts.iter().position(|x| x.2 == OP_FUNCTION).ok_or_else(|| anyhow::anyhow!("no function"))?;
    let entries: Vec<usize> = (0..insts.len()).filter(|&k| insts[k].2 == OP_ENTRY_POINT && ops(k)[0] == FRAGMENT).collect();
    let [entry] = entries[..] else { bail!("{} fragment entry points", entries.len()) };
    let main = ops(entry)[1];

    // What the module declares.
    let (mut uint, mut float, mut bool_, mut v4) = (None, None, None, None);
    let mut pointers = std::collections::HashMap::new();
    let mut variables = Vec::new();
    let mut builtins = std::collections::HashMap::new();
    let mut offsets: std::collections::HashMap<u32, Vec<(u32, u32)>> = std::collections::HashMap::new();
    let mut defined_at = std::collections::HashMap::new();
    let mut scalars = std::collections::HashMap::new();
    let mut structs = std::collections::HashMap::new();
    for (k, &(_, _, op)) in insts.iter().enumerate().take(first_function) {
        let o = ops(k);
        match op {
            OP_TYPE_INT if o[1..] == [32, 0] => {
                uint.get_or_insert(o[0]);
            }
            OP_TYPE_FLOAT if o[1] == 32 => {
                float.get_or_insert(o[0]);
            }
            OP_TYPE_BOOL => {
                bool_.get_or_insert(o[0]);
            }
            OP_TYPE_POINTER => {
                pointers.insert(o[0], (o[1], o[2]));
            }
            OP_VARIABLE => variables.push((o[0], o[1], o[2])),
            OP_DECORATE if o.len() >= 3 && o[1] == BUILT_IN => {
                builtins.insert(o[0], o[2]);
            }
            OP_MEMBER_DECORATE if o.len() >= 4 && o[2] == OFFSET => offsets.entry(o[0]).or_default().push((o[1], o[3])),
            OP_TYPE_STRUCT => {
                structs.insert(o[0], o[1..].to_vec());
            }
            _ => {}
        }
        if matches!(op, OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_STRUCT) {
            defined_at.insert(o[0], k);
        }
        match op {
            OP_TYPE_INT | OP_TYPE_FLOAT => {
                scalars.insert(o[0], (o[1] / 8, 1));
            }
            OP_TYPE_VECTOR => {
                if let Some(&(bytes, _)) = scalars.get(&o[1]) {
                    scalars.insert(o[0], (bytes, o[2]));
                }
                if Some(o[1]) == float && o[2] == 4 {
                    v4.get_or_insert(o[0]);
                }
            }
            _ => {}
        }
    }
    let pointers = &pointers;
    let input_of = |storage: u32| variables.iter().filter(move |v| pointers.get(&v.0).is_some_and(|p| p.0 == storage) && v.2 == storage);
    if input_of(OUTPUT).any(|v| builtins.get(&v.1) == Some(&SAMPLE_MASK)) {
        bail!("writes a sample mask of its own");
    }
    let frag_coord = input_of(INPUT).find(|v| builtins.get(&v.1) == Some(&FRAG_COORD)).map(|v| (v.1, pointers[&v.0].1));
    let pushes: Vec<_> = input_of(PUSH_CONSTANT).collect();
    let push = match pushes[..] {
        [] => None,
        [v] => Some((v.1, pointers[&v.0].1)),
        _ => bail!("several push constant blocks"),
    };
    let fresh = || {
        bound.set(bound.get() + 1);
        bound.get() - 1
    };

    // New declarations, in order: scalar and vector types, constants,
    // arrays and pointers, a block, variables.
    let mut types = Vec::new();
    let uint = match uint {
        Some(u) => u,
        None => {
            if push.is_some() {
                bail!("a push constant block but no 32-bit unsigned type");
            }
            let u = fresh();
            types.extend(inst(OP_TYPE_INT, &[u, 32, 0]));
            u
        }
    };
    let bool_ = bool_.unwrap_or_else(|| {
        let b = fresh();
        types.extend(inst(OP_TYPE_BOOL, &[b]));
        b
    });
    let (frag_coord, v4, float) = match frag_coord {
        Some((var, ty)) => {
            if Some(ty) != v4 {
                bail!("its position is not a vector of four floats");
            }
            (Some(var), ty, float.expect("v4 is of floats"))
        }
        None => {
            let float = float.unwrap_or_else(|| {
                let f = fresh();
                types.extend(inst(OP_TYPE_FLOAT, &[f, 32]));
                f
            });
            let v4 = v4.unwrap_or_else(|| {
                let v = fresh();
                types.extend(inst(OP_TYPE_VECTOR, &[v, float, 4]));
                v
            });
            (None, v4, float)
        }
    };
    let constant = |types: &mut Vec<u32>, value: u32| {
        let c = fresh();
        types.extend(inst(OP_CONSTANT, &[uint, c, value]));
        c
    };
    let c0 = constant(&mut types, 0);
    let c1 = constant(&mut types, 1);
    let c4 = constant(&mut types, 4);
    let cffff = constant(&mut types, 0xffff);
    // The block's two new members.
    let (block, members) = match push {
        Some((_, s)) => {
            let Some(m) = structs.get(&s) else { bail!("its push constants are not a block") };
            if defined_at.get(&uint) > defined_at.get(&s) {
                bail!("its block comes before the unsigned type");
            }
            // The mask goes after every member.
            for &(member, offset) in offsets.get(&s).map_or(&[][..], |v| &v[..]) {
                let ty = m.get(member as usize).copied().unwrap_or(0);
                let Some(&(bytes, n)) = scalars.get(&ty) else { bail!("push constant member {member} is not a scalar or vector") };
                if offset + bytes * n > at {
                    bail!("push constant member {member} reaches past {at}");
                }
            }
            (s, m.len() as u32)
        }
        None => (fresh(), 0),
    };
    let lo_member = constant(&mut types, members);
    let hi_member = constant(&mut types, members + 1);
    let arr = fresh();
    types.extend(inst(OP_TYPE_ARRAY, &[arr, uint, c1]));
    let out_arr = fresh();
    types.extend(inst(OP_TYPE_POINTER, &[out_arr, OUTPUT, arr]));
    let out_uint = fresh();
    types.extend(inst(OP_TYPE_POINTER, &[out_uint, OUTPUT, uint]));
    let push_uint = fresh();
    types.extend(inst(OP_TYPE_POINTER, &[push_uint, PUSH_CONSTANT, uint]));
    let mut interface = Vec::new();
    let mut annotations = Vec::new();
    let push_var = match push {
        Some((v, _)) => v,
        None => {
            types.extend(inst(OP_TYPE_STRUCT, &[block, uint, uint]));
            let ptr = fresh();
            types.extend(inst(OP_TYPE_POINTER, &[ptr, PUSH_CONSTANT, block]));
            let v = fresh();
            types.extend(inst(OP_VARIABLE, &[ptr, v, PUSH_CONSTANT]));
            annotations.extend(inst(OP_DECORATE, &[block, BLOCK]));
            // Before 1.4 the interface lists inputs and outputs only.
            if version >= 0x0001_0400 {
                interface.push(v);
            }
            v
        }
    };
    annotations.extend(inst(OP_MEMBER_DECORATE, &[block, members, OFFSET, at]));
    annotations.extend(inst(OP_MEMBER_DECORATE, &[block, members + 1, OFFSET, at + 4]));
    let frag_coord = frag_coord.unwrap_or_else(|| {
        let ptr = fresh();
        types.extend(inst(OP_TYPE_POINTER, &[ptr, INPUT, v4]));
        let v = fresh();
        types.extend(inst(OP_VARIABLE, &[ptr, v, INPUT]));
        annotations.extend(inst(OP_DECORATE, &[v, BUILT_IN, FRAG_COORD]));
        interface.push(v);
        v
    });
    let sample_mask = fresh();
    types.extend(inst(OP_VARIABLE, &[out_arr, sample_mask, OUTPUT]));
    annotations.extend(inst(OP_DECORATE, &[sample_mask, BUILT_IN, SAMPLE_MASK]));
    interface.push(sample_mask);

    // The code: SampleMask[0] = field (x & 1 | (y & 1) << 1) of the mask.
    let mut code = Vec::new();
    let op = |code: &mut Vec<u32>, opcode: u32, ty: u32, operands: &[u32]| {
        let id = fresh();
        let mut o = vec![ty, id];
        o.extend_from_slice(operands);
        code.extend(inst(opcode, &o));
        id
    };
    let position = op(&mut code, OP_LOAD, v4, &[frag_coord]);
    let fx = op(&mut code, OP_COMPOSITE_EXTRACT, float, &[position, 0]);
    let fy = op(&mut code, OP_COMPOSITE_EXTRACT, float, &[position, 1]);
    let ux = op(&mut code, OP_CONVERT_F_TO_U, uint, &[fx]);
    let uy = op(&mut code, OP_CONVERT_F_TO_U, uint, &[fy]);
    let x = op(&mut code, OP_BITWISE_AND, uint, &[ux, c1]);
    let y = op(&mut code, OP_BITWISE_AND, uint, &[uy, c1]);
    let lo_at = op(&mut code, OP_ACCESS_CHAIN, push_uint, &[push_var, lo_member]);
    let hi_at = op(&mut code, OP_ACCESS_CHAIN, push_uint, &[push_var, hi_member]);
    let lo = op(&mut code, OP_LOAD, uint, &[lo_at]);
    let hi = op(&mut code, OP_LOAD, uint, &[hi_at]);
    let odd_row = op(&mut code, OP_I_NOT_EQUAL, bool_, &[y, c0]);
    let word = op(&mut code, OP_SELECT, uint, &[odd_row, hi, lo]);
    let shift = op(&mut code, OP_SHIFT_LEFT_LOGICAL, uint, &[x, c4]);
    let shifted = op(&mut code, OP_SHIFT_RIGHT_LOGICAL, uint, &[word, shift]);
    let samples = op(&mut code, OP_BITWISE_AND, uint, &[shifted, cffff]);
    let dst = op(&mut code, OP_ACCESS_CHAIN, out_uint, &[sample_mask, c0]);
    code.extend(inst(OP_STORE, &[dst, samples]));

    // Where the code goes: after the variables of the entry's first block.
    let function = (first_function..insts.len())
        .find(|&k| insts[k].2 == OP_FUNCTION && ops(k)[1] == main)
        .ok_or_else(|| anyhow::anyhow!("no entry function"))?;
    let label = (function..insts.len()).find(|&k| insts[k].2 == OP_LABEL).ok_or_else(|| anyhow::anyhow!("no first block"))?;
    let mut code_at = label + 1;
    while code_at < insts.len() && matches!(insts[code_at].2, OP_VARIABLE | OP_LINE | OP_NO_LINE) {
        code_at += 1;
    }
    let last_annotation = insts[..first_function].iter().rposition(|x| ANNOTATIONS.contains(&x.2));
    let annotations_at = match last_annotation {
        Some(k) => k + 1,
        // None: before the first type or global.
        None => insts[..first_function]
            .iter()
            .position(|x| (19..=39).contains(&x.2) || x.2 == OP_VARIABLE)
            .unwrap_or(first_function),
    };

    let mut out = module[..5].to_vec();
    for (k, &(start, n, opcode)) in insts.iter().enumerate() {
        if k == annotations_at {
            out.extend_from_slice(&annotations);
        }
        if k == first_function {
            out.extend_from_slice(&types);
        }
        if k == code_at {
            out.extend_from_slice(&code);
        }
        let words = &module[start..start + n];
        match opcode {
            OP_ENTRY_POINT if k == entry => {
                let mut w = words.to_vec();
                w.extend_from_slice(&interface);
                w[0] = (w.len() as u32) << 16 | OP_ENTRY_POINT;
                out.extend(w);
            }
            OP_EXECUTION_MODE if words[1] == main && words[2] == EARLY_FRAGMENT_TESTS => {}
            OP_TYPE_STRUCT if push.is_some() && words[1] == block => {
                let mut w = words.to_vec();
                w.extend_from_slice(&[uint, uint]);
                w[0] = (w.len() as u32) << 16 | OP_TYPE_STRUCT;
                out.extend(w);
            }
            _ => out.extend_from_slice(words),
        }
    }
    out[3] = bound.get();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_unless_zero() {
        assert!(parse_switch(None));
        assert!(parse_switch(Some("1")));
        assert!(!parse_switch(Some("0")));
        assert!(!parse_switch(Some(" 0 ")));
    }

    /// The four 16-bit fields, low first: (x even, y even), (x odd, y
    /// even), (x even, y odd), (x odd, y odd).
    #[test]
    fn the_mask_is_four_fields_by_quad_position() {
        let mask = 0x4444_3333_2222_1111u64;
        assert_eq!(field(mask, pixel_of(0, 0)), 0x1111);
        assert_eq!(field(mask, pixel_of(1, 0)), 0x2222);
        assert_eq!(field(mask, pixel_of(0, 1)), 0x3333);
        assert_eq!(field(mask, pixel_of(1, 1)), 0x4444);
        assert_eq!(field(mask, pixel_of(6, 9)), 0x3333, "by position in the quad only");
        // One sample: bit 0 of each field.
        assert_eq!(pixels(0x0001_0000_0001_0000), 0b1010);
        assert_eq!(pixels(0xfffe_fffe_fffe_fffe), 0, "sample 0 off everywhere");
        assert_eq!(pixels(u64::MAX), 0xf);
    }

    #[test]
    fn only_a_mask_leaving_pixels_out_takes_the_variant() {
        assert_eq!(masked(None), None, "no mask: the pipeline's own");
        assert_eq!(masked(Some(u64::MAX)), None);
        assert_eq!(masked(Some(0x0001_0001_0001_0001)), None, "every pixel's one sample");
        assert_eq!(masked(Some(0)), Some(0));
        assert_eq!(masked(Some(0xffff)), Some(0b0001));
        assert_eq!(masked(Some(0xffff_0000_0000_ffff)), Some(0b1001), "a checkerboard");
    }

    /// The list method is slot 142 of newer titles' lists, `0x470`.
    #[test]
    fn the_method_is_at_0x470() {
        assert_eq!(142 * 8, 0x470);
    }

    /// A variant is its pipeline's for other targets: made and kept apart
    /// from the pipeline drawn whole, noted once in `used-pipelines.txt`,
    /// and made at the next start with the rest (and kept for the title).
    #[test]
    fn a_variant_drawn_is_kept_apart_and_made_at_the_next_start() {
        use crate::pipeline::{created, used};
        use crate::vk::pipes::Targets;
        use xl_vk::ash::vk::Format;
        let key = 0x51a7_9a0d_0000_0001;
        let plain = Targets { colors: vec![Format::R8G8B8A8_UNORM], depth: Format::D32_SFLOAT, rects: false, quad: false };
        let variant = Targets { quad: true, ..plain.clone() };
        assert_ne!(plain, variant, "a pipeline's Vulkan pipelines are found by their targets");
        assert!(used::of(key).is_empty());
        used::note(key, Some(&plain));
        used::note(key, Some(&variant));
        used::note(key, Some(&variant));
        assert_eq!(used::of(key), vec![Some(plain.clone()), Some(variant.clone())], "each once");
        let console = created::Record { key, shaders: vec![], state: created::State::Console([0; 20]), inputs: vec![] };
        assert_eq!(created::targets_of(&console), vec![(Some(plain), true), (Some(variant), true)], "both made at startup and kept");
    }

    fn validate(words: &[u32], what: &str) {
        let opts = xl_spirv::Options::default();
        match xl_spirv::validate(words, &opts) {
            Ok(Some(Err(e))) => panic!("{what}: spirv-val: {e}"),
            Ok(Some(Ok(()))) => {}
            Ok(None) | Err(_) => eprintln!("{what}: spirv-val not installed, not validated"),
        }
    }

    #[test]
    fn a_pixel_stage_with_push_constants_reads_the_mask_after_them() {
        let module = words(include_bytes!("debug/quad_test.spv"));
        assert!(patch(&module, 4).is_err(), "inside its block");
        let out = patch(&module, 8).expect("patched");
        validate(&out, "quad_test");
        assert!(module.windows(3).any(|w| w[0] == (3 << 16 | OP_EXECUTION_MODE) && w[2] == EARLY_FRAGMENT_TESTS));
        assert!(!out.windows(3).any(|w| w[0] == (3 << 16 | OP_EXECUTION_MODE) && w[2] == EARLY_FRAGMENT_TESTS), "no early tests");
        // The block's new members at 8 and 12.
        assert!(out.windows(5).any(|w| w[0] == (5 << 16 | OP_MEMBER_DECORATE) && w[2] == 2 && w[3] == OFFSET && w[4] == 8));
        assert!(out.windows(5).any(|w| w[0] == (5 << 16 | OP_MEMBER_DECORATE) && w[2] == 3 && w[3] == OFFSET && w[4] == 12));
        assert!(out.windows(4).any(|w| w[0] == (4 << 16 | OP_DECORATE) && w[2] == BUILT_IN && w[3] == SAMPLE_MASK));
        assert!(patch(&out, 16).is_err(), "a sample mask of its own: not patched twice");
        // Its own block takes the mask: a second block (the GPU test's
        // driver crashed on one) is not made.
        let blocks = |w: &[u32]| w.windows(4).filter(|x| x[0] == (4 << 16 | OP_VARIABLE) && x[3] == PUSH_CONSTANT).count();
        assert_eq!((blocks(&module), blocks(&out)), (1, 1));
        let frag_coords = |w: &[u32]| w.windows(4).filter(|x| x[0] == (4 << 16 | OP_DECORATE) && x[2] == BUILT_IN && x[3] == FRAG_COORD).count();
        assert_eq!(frag_coords(&out), 1);
        assert_eq!(frag_coords(&patch(&base(), 0).unwrap()), 1, "made where there was none");
    }

    #[test]
    fn a_pipeline_without_a_pixel_stage_gets_one_that_only_masks() {
        let out = variant(None, 40).expect("made");
        validate(&out, "quad_base");
        assert!(out.windows(4).any(|w| w[0] == (4 << 16 | OP_DECORATE) && w[2] == BUILT_IN && w[3] == FRAG_COORD));
        assert!(out.windows(3).any(|w| w[0] == (3 << 16 | OP_DECORATE) && w[2] == BLOCK));
    }

    #[test]
    fn what_is_not_a_fragment_module_is_refused() {
        assert!(patch(&[], 0).is_err());
        assert!(patch(&words(include_bytes!("debug/fullscreen.spv")), 0).is_err(), "a vertex stage");
        let mut torn = base();
        // Its first instruction runs past the end.
        torn[5] |= 0xfff0 << 16;
        assert!(patch(&torn, 0).is_err());
    }

    /// On the GPU: a 4 x 4 target drawn whole by a pixel stage and its
    /// variant, with masks; the pixels left are those whose field has its
    /// sample. Then a depth-only draw (the variant's own pixel stage): depth
    /// is written only where the mask leaves the pixel.
    #[test]
    fn a_masked_draw_leaves_the_pixels_the_mask_enables() {
        let name = "a_masked_draw_leaves_the_pixels_the_mask_enables";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let pixel = words(include_bytes!("debug/quad_test.spv"));
        let masked = patch(&pixel, 8).expect("patched");
        let color = 0xff20_40ffu32;
        for mask in [u64::MAX, 0, 0xffff, 0x0000_ffff_0000_ffff, 0xffff_0000_0000_ffff, 0x0001_fffe_0001_fffe, 0x0000_0001_0000_0000] {
            let got = gpu_test::draw_color(gpu, &masked, color, mask);
            for y in 0..4u32 {
                for x in 0..4u32 {
                    let on = field(mask, pixel_of(x, y)) & 1 != 0;
                    let want = if on { color } else { 0 };
                    assert_eq!(got[(y * 4 + x) as usize], want, "mask {mask:#x} pixel ({x}, {y})");
                }
            }
        }
        let empty = variant(None, 0).expect("made");
        for mask in [0x0000_ffff_ffff_0000u64, u64::MAX, 0] {
            let got = gpu_test::draw_depth(gpu, &empty, mask);
            for y in 0..4u32 {
                for x in 0..4u32 {
                    let on = field(mask, pixel_of(x, y)) & 1 != 0;
                    assert_eq!(got[(y * 4 + x) as usize], if on { 0.5 } else { 1.0 }, "depth, mask {mask:#x} pixel ({x}, {y})");
                }
            }
        }
    }

    /// Plain Vulkan for the GPU test: a pipeline of the fullscreen
    /// triangle and a pixel stage, drawn into a 4 x 4 target.
    mod gpu_test {
        use super::words;
        use xl_vk::Gpu;
        use xl_vk::ash::vk;

        const SIZE: u32 = 4;

        struct Target {
            image: vk::Image,
            memory: vk::DeviceMemory,
            view: vk::ImageView,
        }

        fn target(gpu: &Gpu, format: vk::Format, usage: vk::ImageUsageFlags, aspect: vk::ImageAspectFlags) -> Target {
            let d = &gpu.device;
            // SAFETY: plain creation of our own objects.
            unsafe {
                let image = d
                    .create_image(
                        &vk::ImageCreateInfo::default()
                            .image_type(vk::ImageType::TYPE_2D)
                            .format(format)
                            .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
                            .mip_levels(1)
                            .array_layers(1)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC),
                        None,
                    )
                    .unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
                let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).unwrap();
                d.bind_image_memory(image, memory, 0).unwrap();
                let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
                let view = d
                    .create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range), None)
                    .unwrap();
                Target { image, memory, view }
            }
        }

        /// Draws with `pixel` into a color target, or a depth one: the
        /// readback, 16 words.
        fn draw(gpu: &Gpu, pixel: &[u32], push: &[u32], depth: bool) -> Vec<u32> {
            let d = &gpu.device;
            let (format, usage, aspect) = if depth {
                (vk::Format::D32_SFLOAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageAspectFlags::DEPTH)
            } else {
                (vk::Format::R8G8B8A8_UNORM, vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::ImageAspectFlags::COLOR)
            };
            let t = target(gpu, format, usage, aspect);
            let out = gpu.host_buffer(u64::from(SIZE * SIZE * 4), vk::BufferUsageFlags::TRANSFER_DST).unwrap();
            // SAFETY: plain creation, use and destruction of our own objects.
            unsafe {
                let module = |w: &[u32]| d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(w), None).unwrap();
                let vm = module(&words(include_bytes!("debug/fullscreen.spv")));
                let pm = module(pixel);
                let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(4 * push.len() as u32)];
                let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).unwrap();
                let main = c"main";
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(main),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(pm).name(main),
                ];
                let colors = if depth { vec![] } else { vec![format] };
                let attachments: Vec<_> = colors.iter().map(|_| vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)).collect();
                let mut rendering = vk::PipelineRenderingCreateInfo::default()
                    .color_attachment_formats(&colors)
                    .depth_attachment_format(if depth { format } else { vk::Format::UNDEFINED });
                let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 }];
                let scissors = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIZE, height: SIZE } }];
                let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
                let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
                let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
                let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let depth_state =
                    vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(depth).depth_write_enable(depth).depth_compare_op(vk::CompareOp::LESS);
                let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&multisample)
                    .depth_stencil_state(&depth_state)
                    .color_blend_state(&blend)
                    .layout(layout)
                    .push_next(&mut rendering);
                let pipeline = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e).unwrap()[0];
                let push_bytes: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
                gpu.run_once(|cb| {
                    let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
                    let layout_to = |cb, old, new| {
                        let b = [vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                            .old_layout(old)
                            .new_layout(new)
                            .image(t.image)
                            .subresource_range(range)];
                        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b));
                    };
                    layout_to(cb, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                    let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIZE, height: SIZE } };
                    let attachment = vk::RenderingAttachmentInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(if depth {
                            vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } }
                        } else {
                            vk::ClearValue { color: vk::ClearColorValue { uint32: [0; 4] } }
                        });
                    let one = [attachment];
                    let mut rendering = vk::RenderingInfo::default().render_area(area).layer_count(1);
                    rendering = if depth { rendering.depth_attachment(&one[0]) } else { rendering.color_attachments(&one) };
                    d.cmd_begin_rendering(cb, &rendering);
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, &push_bytes);
                    d.cmd_draw(cb, 3, 1, 0, 0);
                    d.cmd_end_rendering(cb);
                    layout_to(cb, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL);
                    let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
                    let region = vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 });
                    d.cmd_copy_image_to_buffer(cb, t.image, vk::ImageLayout::GENERAL, out.buffer, &[region]);
                })
                .unwrap();
                d.destroy_pipeline(pipeline, None);
                d.destroy_pipeline_layout(layout, None);
                d.destroy_shader_module(vm, None);
                d.destroy_shader_module(pm, None);
                d.destroy_image_view(t.view, None);
                d.destroy_image(t.image, None);
                d.free_memory(t.memory, None);
            }
            let got = out.bytes()[..(SIZE * SIZE * 4) as usize].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            out.destroy(gpu);
            got
        }

        /// The color drawn by the test stage under `mask` (its block: the
        /// color, a word unused, then the mask).
        pub(super) fn draw_color(gpu: &Gpu, pixel: &[u32], color: u32, mask: u64) -> Vec<u32> {
            draw(gpu, pixel, &[color, 0, mask as u32, (mask >> 32) as u32], false)
        }

        /// The depth drawn (0.5) or left (1.0) by the depth-only variant.
        pub(super) fn draw_depth(gpu: &Gpu, pixel: &[u32], mask: u64) -> Vec<f32> {
            draw(gpu, pixel, &[mask as u32, (mask >> 32) as u32], true).into_iter().map(f32::from_bits).collect()
        }
    }
}

