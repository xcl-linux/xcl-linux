use super::{
    GraphicsPieces, GraphicsStage, HwStage, ShaderError, graphics_code, graphics_fspx,
    primitive_header, refused, u32_at, wave_free,
};

/// Fixed-size procedural triangle. The GS allocation declares three vertices
/// and one primitive. Its only connectivity export is the literal (0,1,2);
/// the host IA supplies that triangle. Callers must enforce the direct,
/// non-indexed, three-vertex draw contract. Other merged stages stay refused.
pub(super) fn triangle_primitive(
    header: &[u8],
    piece: GraphicsPieces,
) -> Result<GraphicsStage, ShaderError> {
    use crate::gfx10::{Encoding, Fields, Operand};
    let unsupported = || refused("a 0x1c8 primitive shader outside the fixed triangle family");
    let (code, meta) = graphics_code(piece)?;
    let instructions = crate::gfx10::decode(code).map_err(|_| unsupported())?;
    if !wave_free(&instructions) {
        return Err(unsupported());
    }
    let mut body = Vec::new();
    // Vertex ID is v5 in the GFX10 merged stage and v0 in a hardware VS.
    body.extend(0x7e0a_0300u32.to_le_bytes());
    let mut defined = [false; 256];
    defined[5] = true;
    let mut constant = [None; 256];
    let (mut allocated, mut prim, mut pos) = (false, false, false);
    let mut parameter_mask = 0u32;
    let mut it = instructions.iter();
    while let Some(i) = it.next() {
        let fields = i.fields(true);
        match (i.name(), fields) {
            (Some("s_mov_b32"), _) if i.words == [0xbefc_03ff, 0x1003] && !allocated => {
                if !it.next().is_some_and(|msg| msg.words == [0xbf90_0009]) {
                    return Err(unsupported());
                }
                allocated = true;
                continue;
            }
            (Some("s_endpgm"), _) if it.len() == 0 => {}
            (Some("s_nop"), _) => {}
            (
                Some("exp"),
                Fields::Exp {
                    target: 20,
                    src: [Some(Operand::Vector { reg, dwords: 1 }), None, None, None],
                    compr: false,
                    vm: false,
                    ..
                },
            ) if allocated && !prim && constant[usize::from(reg)] == Some(1 << 10 | 2 << 20) => {
                prim = true;
                continue;
            }
            (
                Some("exp"),
                Fields::Exp {
                    target,
                    src,
                    compr: false,
                    vm: false,
                    done,
                },
            ) => {
                if !src.iter().flatten().all(
                    |v| matches!(*v, Operand::Vector {reg,dwords:1} if defined[usize::from(reg)]),
                ) {
                    return Err(unsupported());
                }
                match target {
                    12 if !pos && done && allocated && src.iter().all(Option::is_some) => {
                        pos = true
                    }
                    32..=63 if parameter_mask & (1 << (target - 32)) == 0 && !done => {
                        parameter_mask |= 1 << (target - 32)
                    }
                    _ => return Err(unsupported()),
                }
            }
            (
                Some(
                    "v_mov_b32" | "v_and_b32" | "v_or_b32" | "v_lshlrev_b32" | "v_cvt_f32_u32"
                    | "v_add_f32" | "v_sub_f32" | "v_mul_f32",
                ),
                Fields::Valu(v),
            ) if matches!(i.encoding, Encoding::Vop1 | Encoding::Vop2) && v.carry.is_none() => {
                let Some(Operand::Vector { reg, dwords: 1 }) = v.dst else {
                    return Err(unsupported());
                };
                if !v.src.iter().all(|s| match *s {
                    Operand::Vector { reg, dwords: 1 } => defined[usize::from(reg)],
                    Operand::Const(128..=208 | 240..=248) | Operand::Literal(_) => true,
                    _ => false,
                }) {
                    return Err(unsupported());
                }
                constant[usize::from(reg)] = match (i.name(), v.src.as_slice()) {
                    (Some("v_mov_b32"), [Operand::Literal(k)]) => Some(*k),
                    _ => None,
                };
                defined[usize::from(reg)] = true;
            }
            _ => return Err(unsupported()),
        }
        for word in &i.words {
            body.extend(word.to_le_bytes());
        }
    }
    let h = |at| u32_at(header, at);
    let config = h(primitive_header::VS_OUT_CONFIG)?;
    let params = if config & 0x80 != 0 {
        0
    } else {
        1 + ((config >> 1) & 31)
    };
    let expected = ((1u64 << params) - 1) as u32;
    if !(allocated && prim && pos)
        || parameter_mask != expected
        || instructions.last().and_then(|i| i.name()) != Some("s_endpgm")
        || h(primitive_header::POS_FORMAT)? != 4
        || h(primitive_header::CLIP_CNTL)? != 0
    {
        return Err(unsupported());
    }
    // This family has no memory or user-SGPR operands. Its VS only needs
    // local VGPRs and the synthetic input move above.
    let mut meta = meta.to_vec();
    meta[8..12].copy_from_slice(&((body.len() / 4) as u32).to_le_bytes());
    let last_vgpr = defined
        .iter()
        .rposition(|&used| used)
        .expect("vertex ID in v5");
    let regs = [0, 64, (last_vgpr / 4) as u32, config, 4, 0, 0];
    Ok(GraphicsStage {
        stage: HwStage::Vs,
        fspx: graphics_fspx(&body, &meta, &regs, None),
    })
}
