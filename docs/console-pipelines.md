# Console precompiled pipelines (device methods 0x1c8 and 0x218)

What xcl-linux knows about the precompiled pipelines the title offers through
two console device methods, and how the optional native path turns them into
Vulkan pipelines. Every claim cites the code. The docs those comments cite
(`docs/royale/p4-1c8-format.md`, `p4-shortcuts.md`, `p4-native-compute.md`,
`p4-1c8-code.md`, `p4-house-bug.md`) are not in this repository, so the code
comments and the `examples/p4_*.rs` harnesses are the only record.

Levels of evidence used below:

- **proven (code)**: a harness checked the field against what the GFX10
  machine code does, over every pipeline of a dump, and the count is in the
  code.
- **proven (derivation)**: two header blocks agree under a public driver's
  derivation of one from the other.
- **decoded**: read with AMD's public register field layouts and found
  plausible. It is not checked against code or a run.
- **assumed / shortcut**: the code says so.
- **unknown**: no meaning is recorded.

## 1. Entry points and what the title passes

The title's device vtable slots 57 and 67 are methods 0x1c8 and 0x218. Both
go to `unknown_pipeline::<SLOT>` (`crates/xl-gpu/src/device.rs:881`, `:884`,
`:359`). The call is `(this, description, iid, out)`. The title asks for
`ID3D12PipelineState`. If the call fails it goes without that pipeline, with
no error (`device.rs:349-356`). `out` is set to null first
(`device.rs:368-371`).

By default the Linux build logs the call and returns `E_NOTIMPL`
(`device.rs:388-391`). The title then uses its standard D3D12 PSOs
(`docs/STAGE5.md:45-47`).

Switches on Linux:

- `XCL_NATIVE_GRAPHICS` turns on the 0x1c8 native path. It only checks that
  the variable is set, so any value turns it on, even `0`
  (`device.rs:375-380`).
- `XCL_NATIVE_COMPUTE` turns on the 0x218 native path, with the same any-value
  check (`device.rs:381-387`).
- `XCL_VK_HEADER_DUMP=<file>` writes one line per pipeline: its key, whether
  it is primitive, then the header dwords (`device.rs:577-596`).

The Windows build has more switches: `VICTORY_NATIVE_GRAPHICS=1|probe`, a
key list (`*_ONLY`) and the dump (`VICTORY_NATIVE_PSO_DUMP`). They are
`#[cfg(windows)]` (`device.rs:420-439`, `:664-702`, `:772-829`). On Linux the
key list (`native_graphics_listed`) is not applied, so every 0x1c8 pipeline
is attempted.

### 1.1 The 0x1c8 description (graphics)

The layer reads 0x88 bytes, which is 17 u64 words (`device.rs:610-619`). The
dump tool reads 0x100 bytes and writes the pairs (1,2), (3,4) … (15,16)
(`device.rs:781`, `:808-821`).

| word | meaning | evidence |
|---|---|---|
| w0 | the title's root signature object. Its flags come from `root::blob` + `blob_flags`, read from RTS0 at byte +20 | `device.rs:629-631`, `crates/xl-gpu/src/root.rs:146-153` |
| w1, w2 | pointer and size of the **pipeline header** (register values) | `device.rs:615`; `native.rs:1121` ("description words 1, 2") |
| w3, w4 | **unknown**. The dump writes them as a pointer/size pair; no code reads them | `device.rs:811-819` |
| w5, w6 / w7, w8 | pixel shader code pointer and size / its metadata pointer and size | `device.rs:618-619`; `examples/p4_1c8_census.rs:37` |
| w9-w12 | vertex shader: code, size, metadata, size | as above |
| w13-w16 | primitive shader (NGG): code, size, metadata, size | as above |
| w17+ | unknown, never read | — |

Each stage is a pair: (code, metadata). The code piece can be longer than the
program. It is cut to the dword count in the metadata (`native.rs:1476-1490`).
If any word of a stage is non-zero, both of its pieces must be readable, or
the pipeline is refused (`device.rs:620-625`).

The pipeline key is `w5 ^ (w9 << 1)`, or `w13` when there is neither a PS nor
a VS (`device.rs:669-680`). The key is built from code addresses, not
content.

### 1.2 The 0x218 description (compute)

The layer reads 0x48 bytes, which is words 0-8 (`device.rs:715-721`).

| word | meaning | evidence |
|---|---|---|
| w0 | root signature object, read as in 0x1c8 | `device.rs:725-727` |
| w1, w2 | "packet" of pipeline registers. It must be exactly 0x1c bytes | `device.rs:718`, `:722` |
| w3, w4 | 16-byte hash (FSPX kind 1). `*_ONLY` matches its first u32 | `device.rs:719`, `:557-563`; `native.rs:794` |
| w5, w6 | GFX10 code. w5 is the program's identity in logs and in skip lists | `device.rs:720`, `:546`, `:785-786` |
| w7, w8 | metadata. Its first u32 must be 0x403 | `device.rs:721-722` |
| w9, w10 | **unknown pointers**. The Windows dump saves 0x100 bytes from each (`p9.bin`, `p10.bin`) | `device.rs:822-827` |

## 2. The pipeline header (0x1c8 w1)

These offsets come from two dumps: 3,051 vertex+pixel pipelines
(`native.rs:1121-1122`) and 7,132 primitive+pixel pipelines
(`native.rs:1170-1171`). They were located with `p4_gfx --fields`, which
tries every header dword for each field. A field counts as located only at a
position that agrees with the code's facts in every pipeline; positions
whose value never varies are ignored (`examples/p4_gfx.rs:336-412`).

The code facts are the export targets, `compr`, interpolated attributes,
lane-mask width and highest VGPR. They come from the translator's own
decoder (`p4_gfx.rs:20-25`, `:65-101`).

**Important.** Usually only one field of a register was checked against
code. The rest of the register is decoded at best.

### 2.1 Vertex-shader layout (`mod header`, `native.rs:1123-1168`)

| offset | register | what was checked | evidence | used by |
|---|---|---|---|---|
| 0x038 | `SPI_SHADER_PGM_RSRC1` (VS) | VGPRS (bits 0-5) against the code's highest VGPR | proven (code), `p4_gfx.rs:519-567` | VGPR bound, `native.rs:1290`, `:1698` |
| 0x03c | `SPI_SHADER_PGM_RSRC2` (VS) | USER_SGPR (bits 1-5) is one past the last heap SGPR the code loads | proven (code), `--heaps`, `native.rs:1136-1138` | heap placement, `native.rs:1703-1706` |
| 0x04c | `SPI_SHADER_PGM_RSRC1` (PS) | VGPRS | proven (code), `rsrc1()` | `native.rs:1345` |
| 0x050 | `SPI_SHADER_PGM_RSRC2` (PS) | USER_SGPR | proven (code), `--heaps` | `native.rs:1351` |
| 0x058 | `SPI_PS_INPUT_ADDR` | only "some barycentric (bits 0-6) set ⇔ PS interpolates" | proven (code) for that bit group, `p4_gfx.rs:321-327` | system inputs, `emit/mod.rs:484-493`; VGPR layout |
| 0x05c | `SPI_PS_IN_CONTROL` | NUM_INTERP (0-5); PS_W32_EN (bit 15) against lane-mask width | proven (code), `p4_gfx.rs:297-302`, `:479-517`; `native.rs:1518-1519` | input count, PS wave, `native.rs:1335-1341` |
| 0x060 | `SPI_SHADER_Z_FORMAT` | no check for it in `FIELDS` | claimed by the module doc only | `SV_Depth` output, `emit/mod.rs:506-508` |
| 0x068 | `DB_SHADER_CONTROL` | Z_EXPORT_ENABLE (bit 0) only | proven (code), `p4_gfx.rs:328-333` | early depth for one shader hash only, `emit/mod.rs:961-974` |
| 0x070 | `SPI_SHADER_COL_FORMAT` | targets exported; 16-bit formats (4-8) ⇔ `compr` | proven (code), `p4_gfx.rs:270-296` | targets and their types, `emit/mod.rs:494-505`; export check, `lower.rs:532-575` |
| 0x078 | `CB_SHADER_MASK` | exports map to slots; 0xf when there is no colour | proven (derivation), `p4_gfx.rs:1314-1341` | compacted exports are refused, `native.rs:1354-1369` |
| 0x07c | `CB_COLOR_CONTROL` | — | decoded | read (`native.rs:1417`) but **never used** |
| 0x084 | `SPI_VS_OUT_CONFIG` | VS_EXPORT_COUNT / NO_PC_EXPORT against `exp param` | proven (code), `p4_gfx.rs:303-320` | VS parameter count, `native.rs:1709-1715` |
| 0x090 | `SPI_SHADER_POS_FORMAT` | positions exported | proven (code), `p4_gfx.rs:252-262` | `clip_distances`, `native.rs:1440-1474` |
| 0x098 | `PA_CL_VS_OUT_CNTL` | CLIP/CULL_DIST_ENA ⇔ pos1/pos2 channels | proven (code), `native.rs:1133-1135` | clip and cull rows, `emit/mod.rs:463-479` |
| 0x09c | `PA_CL_CLIP_CNTL` | ZCLIP_NEAR == ZCLIP_FAR (consistency check only) | decoded | `depth_clamp`, `pipes.rs:661` |
| 0x0a0 | `PA_SU_SC_MODE_CNTL` | POLY_MODE == 0 (consistency check only) | decoded | cull, front face, bias enable, `pipes.rs:624-660` |
| 0x0ac / 0x0b0 / 0x0b4 | `PA_SU_POLY_OFFSET_CLAMP` / `_SCALE` / `_OFFSET` | — | decoded | `bias`, `pipes.rs:660` |
| 0x0b8 | `DB_DEPTH_CONTROL` | Z_WRITE only with Z_ENABLE; Z_ENABLE if PS exports depth | decoded | `pipes.rs:633-668` |
| 0x0bc | `DB_STENCIL_CONTROL` | — | decoded | stencil ops, `pipes.rs:641-642` |
| 0x0c0 / 0x0c4 | `DB_STENCILREFMASK` / `_BF` | the two are compared (check only) | decoded | compare/write mask from the front one only, `pipes.rs:669` |
| 0x0cc | `CB_TARGET_MASK` | — | decoded | colour write masks, `pipes.rs:653` |
| 0x0d0 + 4t | `CB_BLEND0..7_CONTROL` | against `SX_MRT_BLEND_OPT` as radeonsi derives it | proven (derivation), `native.rs:1150-1154`, `p4_gfx.rs:1215-1275`, `:1309-1313` | blend, `pipes.rs:643-655` |
| 0x100 + 4t | `SX_MRT0..7_BLEND_OPT` | (the other half of that proof) | proven (derivation) | not used |
| 0x170 + 4k | `SPI_PS_INPUT_CNTL_0..` | FLAT_SHADE (bit 10) against `v_interp_mov`; OFFSET == k in every pipeline | proven (code), `p4_gfx.rs:414-445`; `native.rs:1761-1766` | flat inputs, `native.rs:1772` |

### 2.2 Primitive-shader (NGG) layout (`mod primitive_header`, `native.rs:1174-1196`)

The PS's `RSRC1` (0x04c) and `RSRC2` (0x050) stay where they are. Every other
PS register and the whole render state move **+0x54**
(`STATE_SHIFT`, `native.rs:1195`; applied at `:1308-1318` and `:1404-1410`).
`p4_gfx --state` reads both layouts this way (`p4_gfx.rs:1303-1308`).

The primitive shader's own registers sit where the VS block's were:

| offset | register | evidence |
|---|---|---|
| 0x060 | primitive shader `SPI_SHADER_PGM_RSRC1` | proven (code): VGPRS is never fewer than the code uses (`native.rs:1175-1176`) |
| 0x0ac | `SPI_PS_INPUT_ADDR` (0x058 + 0x54) | proven (code); 98 PSs interpolate nothing (`native.rs:1178-1180`) |
| 0x0b0 / 0x0b4 / 0x0bc | `PS_IN_CONTROL` / `Z_FORMAT` / `DB_SHADER_CONTROL` | as the VS layout + 0x54 |
| 0x0c4 | `SPI_SHADER_COL_FORMAT` | proven (code); 505 export no colour but carry target 0's format (`native.rs:1184-1187`) |
| 0x0d8 / 0x0e4 / 0x0ec | `SPI_VS_OUT_CONFIG` / `POS_FORMAT` / `PA_CL_VS_OUT_CNTL` | as the VS layout + 0x54 |
| 0x1c4 | `SPI_PS_INPUT_CNTL_0` | as the VS layout + 0x54 |

Hypothesis: the 0x54 bytes inserted after 0x054 hold the NGG stage's
registers. Only its RSRC1 (0x060) has been located. Its RSRC2 and all the
GE/VGT NGG registers are **unknown**. The procedural-triangle path writes
`RSRC2 = 0` (`triangle.rs:133`).

### 2.3 Header words with no known meaning

Vertex layout (the primitive layout shifts what comes after 0x054):

- 0x000-0x034
- 0x040-0x048
- 0x054, 0x064, 0x06c, 0x074, 0x080, 0x088, 0x08c, 0x094, 0x0a4, 0x0a8, 0x0c8
- 0x0f0-0x0fc
- 0x120-0x16c. 0x128 is printed as a candidate "?" (`p4_gfx.rs:1382`)
- everything after the input table (0x1f0 onward)

The header's length is whatever w2 says. Nothing records it as fixed.

The VS wave size bit is also unknown. The VS wave is inferred from the code
instead (`native.rs:1225-1226`, `:1255-1283`). A VS that shows wave32 is
refused (`native.rs:1280-1283`).

## 3. Stages and metadata

### 3.1 Vertex shader (`vertex_stage`, `native.rs:1249-1300`)

- **Wave size.** It comes from lane-mask instructions (`*saveexec_b32/_b64`,
  or SOP1/SOP2 on EXEC; `native.rs:1520-1540`). If the code has none, wave64
  is used only when nothing in the code depends on the wave: no cross-lane
  op, DPP/SDWA, LDS, EXEC/VCC read as data, or operands that differ by wave
  (`native.rs:1497-1626`).
- **Refused:** the misc vector (point size, layer, viewport), `pos3`, and
  distances not ordered clip 0..c-1 then cull c..m-1. Also refused when
  `VS_OUT_CCDIST*_VEC_ENA` disagree, or bits above 24 are set
  (`native.rs:1440-1474`).
- **Outputs.** Parameter k becomes `TEXCOORD<k>` in row k+1. Position is row 0
  (`native.rs:1709-1724`, `emit/mod.rs:452-480`). No fp16 or packed outputs
  are modelled (`native.rs:1721-1722`).
- **User data.** Our code adds two parameters that no record lists. s[0:1] is
  the **vertex buffer table**: 32 entries of 16 bytes, each a buffer
  descriptor. s2 is the **vertex offset**, which the code adds to v0
  (`native.rs:401-424`, `:1725-1747`). The VS is refused if a record already
  uses s0-s2 (`native.rs:1727-1731`). On the host, entry k is a raw view
  `t<k>` in space 2, with stride and size constants at `b0`
  (`native.rs:428-440`). At draw time the recorder fills both
  (`crates/xl-gpu/src/vk/record.rs:1158-1166`, `:1185`).
- **Assumed:** out-of-range vertex fetches return zeros. That is D3D's rule,
  "what the console runtime writes in its own descriptors is not established"
  (`native.rs:411-414`).

### 3.2 Pixel shader (`pixel_stage`, `native.rs:1302-1380`; `fspx_graphics`, `:1756-1791`)

- **Wave size** comes from `PS_IN_CONTROL.PS_W32_EN`.
- **Inputs.** Input k is `TEXCOORD<k>`, row k+1, all four channels. It is flat
  if `SPI_PS_INPUT_CNTL_k` bit 10 is set. Inputs are never fp16 or packed
  (`native.rs:1757-1778`). `SV_Position` is added if bits 8-11 of
  `INPUT_ADDR` are set, and `SV_IsFrontFace` if bit 12 is
  (`emit/mod.rs:484-493`).
- **Outputs.** `SV_Target<n>` for each non-zero `COL_FORMAT` nibble, typed u32
  for 7 and i32 for 8. `SV_Depth` if `Z_FORMAT != 0` (`emit/mod.rs:494-508`).
- **Refused:** 16-bit interpolation, because the fp16 mode of
  `SPI_PS_INPUT_CNTL` is not located (`native.rs:1323-1334`). Also refused:
  compacted exports, which 221 pipelines use (`native.rs:1354-1369`), and an
  input `OFFSET != k` (`native.rs:1761-1766`).
- **Translator refusals:**
  - Compressed exports other than FP16, because UNORM16/SNORM16/UINT16/SINT16
    depend on the target's format (`lower.rs:528-575`).
  - The front face read as a float, unless `VICTORY_FRONT_FACE_FLOAT=1`.
    `SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS` is not in the stage data, and that
    switch is a marked shortcut (`lower.rs:3798-3826`, `:19288-19297`).
  - Line stipple and the ancillary word (`lower.rs:3704-3709`).

### 3.3 Primitive shader (`triangle.rs:6-138`)

Only one fixed family is accepted. The code must be:

- `s_mov m0, 0x1003` and `s_sendmsg 9`, which allocates 3 vertices and 1
  primitive;
- `exp prim` of the literal (0,1,2);
- one `exp pos0`;
- parameter exports;
- only a few VALU ops, with no memory access and no user SGPRs
  (`triangle.rs:30-124`).

It is rewritten as a hardware VS: `v_mov v5, v0` is prepended, because the
vertex id is v5 in the merged stage and v0 in a VS (`triangle.rs:22-23`). The
caller "must enforce the direct, non-indexed, three-vertex draw" contract
(`triangle.rs:6-9`). On Linux that flag is dropped as `_fixed_triangle`
(`pipeline.rs:1139`). Any other primitive shader is refused, and so is
VS+PS+primitive (`native.rs:1236-1244`, `:2779-2782`).

### 3.4 Compute (0x218; `fspx_program`, `native.rs:779-963`)

- **Packet** (0x1c bytes):
  - +0x0c: u16 ×3, the thread-group size;
  - +0x12: flags; bit 4 means wave32;
  - +0x14: `COMPUTE_PGM_RSRC1`, of which only VGPRS is used;
  - +0x18: `COMPUTE_PGM_RSRC2`
  (`native.rs:791-793`, `:835-839`, `:131-136`).
  Packet bytes 0x00-0x0b and 0x10-0x11 are **unknown**.
- **RSRC2.** The code uses USER_SGPR (bits 1-5); TGID_X/Y/Z_EN (7-9) and
  TG_SIZE_EN (10), which place system SGPRs; TIDIG_COMP_CNT (11-12); LDS_SIZE
  (15-23, in 512-byte units); and SCRATCH_EN (bit 0) (`native.rs:348-386`).
- **Heaps** have two ways to be placed:
  - With the root flags, taken from the title's root signature: real data,
    "checked against the code over all 2,680 programs" (`native.rs:867-896`).
  - Without them, a code-pattern scan (`view_heap_sgpr`, `native.rs:544-777`)
    plus a fixed rule for the last user SGPRs (`native.rs:929-950`). The
    comments record that this rule was wrong for some programs
    (`native.rs:852-861`).

### 3.5 Metadata records (shared by 0x1c8 stages and 0x218)

- **0x1c8 stage metadata header** (`native.rs:1115-1119`): u32 2, u32
  size-0xc, u32 code dwords, u8 0x40, u8 first user-data dword, u8 count of
  0x41 records, u8 unknown. Checked over 20,387 stage pieces. Records start
  at +0x10.
- **0x218 metadata header** (`native.rs:795-797`): u32 0x403, u32 size-0x14,
  u32 code dwords, u64 0, u8 0x40, u8 first user-data dword, u8 count, u8 0.
  Records start at +0x18.
- **Records** are 32 bytes each, with a tag in the first byte
  (`native.rs:798-806`; parser at `:1022-1089`):
  - **0x41**, a resource the code reads:
    - e[4] resource type: 0 SRV, 1 sampler, 2 CBV, 3 UAV;
    - e[5] root type;
    - e[8..12] table offset (dwords);
    - e[12..16] register;
    - e[16..20] stride for a buffer (1 for raw) or view dimension for a
      texture;
    - e[20] descriptor dwords;
    - e[21] user-data dword;
    - e[22] root slot.

    e[1..4], e[23] and e[24..32] (seen as -1, 0) are **unknown**.
  - **0x42**, a view declaration: skipped.
  - **0x43**, the hash: ends the list.
- **Root types** (`native.rs:443-453`): 0 constants, 1 root descriptor
  (2 SGPRs), 3 table (1 SGPR), 4 immediate sampler (no user data), 5 resource
  heap, 6 sampler heap. **Type 2 is unknown.** A record of type 2, 5 or 6 is
  refused in `fspx_records` (`native.rs:1065-1075`). `p4_gfx --heaps` counts
  type 5/6 records in 0x1c8 metadata (`p4_gfx.rs:836-870`). How many stages
  this refusal hits is not recorded. Root constants take as
  many SGPRs as their descriptor dwords. Where that runs into a heap SGPR it
  is trimmed (`native.rs:1002-1009`).
- **User SGPRs.** Dword i is SGPR i for VS, PS and CS, and SGPR i+8 for merged
  stages and mesh (`native.rs:157-164`). Heaps follow the root flags: with
  0x400 (views) and 0x800 (samplers) both set, views go in s[n-2] and
  samplers in s[n-1]. With only one set, it goes in s[n-1]. n is
  `RSRC2.USER_SGPR`. A table already listed there is refused
  (`native.rs:965-1020`). Without root flags, a 0x1c8 stage that reads a heap
  is refused (`native.rs:1221-1223`).

(The FSSM/XDAT layout at `native.rs:1-70` is for the console containers of
ordinary D3D12 shaders, not for these two methods.)

## 4. How the native path builds a Vulkan pipeline today

### 4.1 Graphics (0x1c8)

1. `unknown_pipeline::<0x1c8>` checks `XCL_NATIVE_GRAPHICS` and the key, then
   calls `native_graphics` (`device.rs:375-380`).
2. `native_graphics` reads the description, the header and the stage pieces,
   and gets the root flags from w0 (`device.rs:598-631`). Any failure returns
   `E_NOTIMPL`, so the title falls back (`device.rs:601-604`).
3. `graphics_stages` builds one FSPX "version 2" (ours) per stage. Each holds
   the code, the metadata, the register vector and, if known, the root flags
   (`native.rs:1229-1247`, `:1630-1662`). For a VS the registers are
   `[0, wave, RSRC1, VS_OUT_CONFIG, POS_FORMAT, RSRC2, VS_OUT_CNTL]`. For a PS
   they are `[1, wave, RSRC1, INPUT_ADDR, DB_SHADER_CONTROL, COL_FORMAT,
   Z_FORMAT, IN_CONTROL, RSRC2, SHADER_MASK, INPUT_CNTL_0..]`
   (`native.rs:1106-1113`).
4. `render_state` reads blend, colour control, target mask, clip, mode, poly
   offset, depth, stencil and the stencil masks (`native.rs:1404-1431`;
   called at `device.rs:637`).
5. `graphics_container` wraps each stage as DXBC with synthetic `ISG1`/`OSG1`
   signatures and an `ACCC` part (`emit/mod.rs:429-528`; called at
   `device.rs:641-648`).
6. `create_native_graphics` (Linux) dedups the containers by BLAKE3
   (`pipeline.rs:115-150`). It sets
   `vk_state = Fixed::from_console(&state)`, sets `vk_inputs` empty, hands
   the object out, and pre-builds the targets that earlier runs used
   (`pipeline.rs:1134-1161`). **It never translates the stages first.**
   Windows does, and returns `E_NOTIMPL` on failure (`pipeline.rs:870-877`).
7. On the first draw with those targets, `record.rs:1367-1379` calls
   `vk_pipe`, which queues a builder thread. Draws are skipped until it is
   built (`pipeline.rs:194-237`). `build` translates each stage
   (`pipeline.rs:424-452`, `:155-172`): `emit::translate` →
   `native_programs` → `fspx_program` → `fspx_graphics`
   (`emit/mod.rs:530-559`; `native.rs:807-810`, `:1669-1803`).
8. `pipes::graphics` (`crates/xl-gpu/src/vk/pipes.rs:869-1079`) builds:
   - one push-constant layout for root views and user data;
   - static samplers in set 9;
   - no vertex attributes (`vk_inputs` is empty) and a TRIANGLE_LIST
     topology, made dynamic;
   - `rasterization_samples = 1` always, and alpha-to-coverage false
     (`pipes.rs:1045-1047`, `:666-667`);
   - dynamic viewport, scissor, topology, blend constants, stencil reference,
     depth bounds and stride (`pipes.rs:998-1007`).
9. `Fixed::from_console` (`pipes.rs:623-673`) decodes the state:
   - `MODE_CNTL` bits 0, 1, 2: cull front, cull back, CW front face;
   - bits 11-12 enable the bias as (OFFSET, CLAMP, SCALE), passed raw;
   - `CLIP_CNTL` bits 26 and 27 both set: depth clamp;
   - `DEPTH_CONTROL`: stencil enable, Z enable, Z write, bounds,
     ZFUNC 4-6, BACKFACE 7, STENCILFUNC 8-10 and 20-22;
   - `STENCIL_CONTROL`: ops in nibbles;
   - `CB_BLEND_CONTROL`: factors 0-4, 16-20 / 8-12, 24-28; functions 5-7 and
     21-23; separate alpha 29; enable 30.

   Attachment t uses `blend[t]` and target-mask nibble t.
10. At draw time (`record.rs:1564-1610`, `:1138-1194`), user data goes into
    push constants. `VertexOffset` gets the draw's base vertex. Indexed draws
    pass `vertexOffset = 0` to Vulkan (`record.rs:1936-1943`).

### 4.2 Compute (0x218)

1. `XCL_NATIVE_COMPUTE` is set and the program is not skipped, so
   `native_compute` reassembles the pieces. The result is FSPX v1 (packet,
   hash, code, meta, root flags) inside a DXBC with an `ACCC` part
   (`device.rs:381-387`, `:709-770`).
2. `create_compute_from` hands it out and pre-builds (`pipeline.rs:1235-1249`).
   **There is no translation check on Linux.** Windows checks with
   `emit::translate` (`device.rs:474-480`).
3. At dispatch, `vk_pipe` waits `XCL_VK_PIPE_WAIT_MS`, 0 by default, then
   `pipes::compute` builds the pipeline (`record.rs:1374-1377`,
   `pipes.rs:488`).

## 5. Unknowns and gaps (hypotheses, not conclusions)

### 5.1 Registers the hardware uses that we never read

These are either not located in the header, or located and ignored:

- **`DB_ALPHA_TO_MASK`.** Not located. Alpha-to-coverage is forced off
  (`pipes.rs:666-667`).
- **`DB_SHADER_CONTROL`.** Only Z_EXPORT (bit 0) is proven. Nothing else is
  applied: KILL_ENABLE, Z_ORDER, CONSERVATIVE_Z_EXPORT, MASK_EXPORT,
  ALPHA_TO_MASK_DISABLE, PRIMITIVE_ORDERED, PRE_SHADER_DEPTH_COVERAGE.
  DEPTH_BEFORE_SHADER is honoured only for one hard-coded shader hash
  (`emit/mod.rs:961-974`).
- **`CB_COLOR_CONTROL`.** Read but unused (`native.rs:1417`; no consumer in
  `pipes.rs:623-673`). MODE (normal, disable, resolve, decompress), ROP3 and
  DEGAMMA are all ignored.
- **Sample state.** `PA_SC_AA_CONFIG`, `PA_SC_AA_MASK` (sample mask) and MSAA
  sample counts are not located. Vulkan always uses 1 sample
  (`pipes.rs:1047`). The probe log records `samples` (`p4_gfx.rs:1440`), but
  the pipeline does not use it.
- **Conservative raster** (`PA_SC_CONSERVATIVE_RASTERIZATION_CNTL`). Not
  located.
- **`PA_CL_CLIP_CNTL`.** Only bits 26-27 are read. Ignored: UCP_ENA,
  DX_CLIP_SPACE_DEF, DX_RASTERIZATION_KILL, CLIP_DISABLE and
  DX_LINEAR_ATTR_CLIP_ENA.
- **`PA_SU_SC_MODE_CNTL`.** POLY_MODE is assumed 0, which the census
  checked. Provoking vertex and the other bits are ignored.
- **Polygon offset.**
  - Only one SCALE/OFFSET pair is located. The back-face pair and
    `PA_SU_POLY_OFFSET_DB_FMT_CNTL` are not.
  - The values go to Vulkan raw. Hypothesis: AMD's SCALE is in 1/16 units
    (radeonsi multiplies by 16), and OFFSET depends on the depth format. If
    so, slope and constant bias are off by those factors. Not checked.
- **`DB_STENCILREFMASK_BF`.** Read but unused. Both faces get the front
  masks (`pipes.rs:669`).
- **`SPI_SHADER_PGM_RSRC1`.** Only VGPRS is read. FLOAT_MODE (denorms),
  IEEE_MODE, DX10_CLAMP and FP16_OVFL are never passed on to SPIR-V float
  controls.
- **`SPI_PS_INPUT_ENA`.** Not located. ADDR is used as the VGPR layout.
- **`SPI_BARYC_CNTL`.** Not located (`lower.rs:3798-3807`).
- **`SPI_PS_INPUT_CNTL_k`.** Only OFFSET and FLAT_SHADE are read.
  DEFAULT_VAL, the fp16 mode and PT_SPRITE_TEX are not
  (`native.rs:1323-1324`; `p4_gfx.rs:446-476` searches for the fp16 bit).
- **NGG and VGT registers** (`GE_*`, `VGT_*`, `PA_CL_VTE_CNTL`,
  `SPI_SHADER_IDX_FORMAT`). Not located for 0x1c8. Those names appear only
  in the FSSM mesh stage data (`native.rs:54-56`).
- **`SX_MRT_BLEND_OPT`.** Located, unused. It is an optimisation hint only.

### 5.2 Description and record fields of unknown meaning

- 0x1c8: w3/w4, w17+.
- 0x218: w9/w10, and packet bytes 0x00-0x0b and 0x10-0x11.
- Metadata: the last header byte; record bytes e[1..4], e[23] and e[24..32];
  the content of the 0x42 records; root type 2.
- Header words: see §2.3.

### 5.3 Marked shortcuts and "not established"

- `unknown_pipeline` is itself a marked shortcut (`device.rs:357-358`).
- The descriptor contents and fetch bounds of the vertex buffer table are
  not established (`native.rs:411-414`).
- The VS wave is taken from code; the header bit is unknown
  (`native.rs:1225-1226`).
- The front face as a float is a shortcut (`lower.rs:3807`).
- Heap placement for 0x218 without root flags is a heuristic. The view heap
  is in s[n-1] in 187 of 2,680 programs and in s[n-2] in 59. The fixed rule
  got the first kind wrong, which is why the code scan exists
  (`native.rs:852-861`).
- The procedural triangle's draw contract is not enforced on Linux
  (`triangle.rs:8-9`, `pipeline.rs:1139`).
- Linux does not apply the `*_ONLY` key list (`device.rs:682-702` is
  `cfg(windows)`).
- Mesh, tessellation and geometry pipelines, and the plain graphics
  description, get no host pipeline (`pipeline.rs:12-16`).

### 5.4 Black-frame suspects (ordered by how much they could explain)

1. **The pipeline is accepted, then its draws are dropped with no error.**
   On Linux, `create_native_graphics` and the 0x218 branch hand out a
   pipeline without translating it (`pipeline.rs:1134-1161`;
   `device.rs:381-387`). If a stage later fails, `build` logs "pipeline … not
   made" once and returns `None` (`pipeline.rs:442-450`). Every draw is then
   skipped as "draw: pipeline not made" (`record.rs:1579-1582`). The title
   was told `S_OK`, so it never falls back to its D3D12 PSO. Windows checks
   first and returns `E_NOTIMPL` (`pipeline.rs:870-877`,
   `device.rs:474-480`).
2. **The translator does not know the vertex buffer table.**
   `RootType::VertexBufferTable` appears only in `native.rs`,
   `shader_cache.rs` and `record.rs`, not in `xl-shader/src/emit` or
   `resource.rs`. Address tracking accepts only Table, heap and Descriptor
   roots, and returns "an address from a root parameter that is no address"
   for anything else (`crates/xl-shader/src/resource.rs:1199-1211`).
   `docs/STAGE5.md:99-101` records that such vertex shaders do not translate.
   Every 0x1c8 VS that fetches vertices (all 785 of the second dump,
   `native.rs:414-415`) would then fail in step 7. Through suspect 1, the
   draw disappears.
3. **Compute output is missing or zero.** With `XCL_NATIVE_COMPUTE`, the
   same accept-then-drop applies to dispatches. Dispatches are also left out
   while a pipeline is still being built, because the default wait is 0
   (`record.rs:1374-1377`). Hypothesis: a missing exposure, luminance or
   lighting dispatch leaves a buffer at zero, and the tone-mapped frame
   becomes black.
4. **Root flags unavailable.** If `root::blob(w0)` fails, no flags are
   passed. Every 0x1c8 stage that reads a heap is then refused at
   translation (`device.rs:629-631`, `native.rs:1221-1223`), which again goes
   through suspect 1.
5. **Less likely to blacken the whole frame:**
   - `CB_COLOR_CONTROL` ignored, so a CB_DISABLE or resolve pass writes
     colour;
   - poly-offset units;
   - FLOAT_MODE / IEEE ignored, which could create NaN that propagates;
   - one sample;
   - back-face stencil masks.

**How to test suspects 1-4 without code changes.** Count "does not
translate", "pipeline … not made" and "draw: pipeline not made" in a native
run's log. A count near the number of native pipelines confirms 1 and 2.
(This document did not run the game.)

## 6. Glossary

| name | meaning |
|---|---|
| SPI_SHADER_PGM_RSRC1/2 | per-stage resource words. RSRC1: VGPR/SGPR granules and float mode. RSRC2: user SGPR count, scratch, LDS, system SGPR enables |
| COMPUTE_PGM_RSRC1/2 | the same for compute |
| SPI_PS_INPUT_ADDR / _ENA | PS VGPR layout / which PS system inputs are loaded (barycentrics, position, front face, …) |
| SPI_PS_IN_CONTROL | NUM_INTERP (PS attributes), PS_W32_EN (PS wave32) |
| SPI_PS_INPUT_CNTL_k | per PS input: OFFSET (VS parameter), DEFAULT_VAL, FLAT_SHADE, fp16 mode |
| SPI_BARYC_CNTL | barycentric and front-face encodings |
| SPI_VS_OUT_CONFIG | VS_EXPORT_COUNT (parameters - 1), NO_PC_EXPORT |
| SPI_SHADER_POS_FORMAT | which `exp pos0..3` the VS writes |
| SPI_SHADER_COL_FORMAT / _Z_FORMAT | per-MRT export format (4 bits) / depth export format |
| CB_SHADER_MASK | channels each target slot receives from the PS |
| CB_TARGET_MASK | colour write mask per target |
| CB_COLOR_CONTROL | colour block mode and ROP3 |
| CB_BLENDn_CONTROL | per-target blend factors, functions, enable |
| SX_MRTn_BLEND_OPT | blend-optimisation hint derived from CB_BLENDn_CONTROL |
| DB_SHADER_CONTROL | PS depth/stencil/mask export, kill, Z order, early/late Z |
| DB_DEPTH_CONTROL | depth/stencil enable, write, compare functions, back-face enable, depth bounds |
| DB_STENCIL_CONTROL | stencil fail/pass/zfail ops, both faces |
| DB_STENCILREFMASK(_BF) | stencil reference, compare mask, write mask (front/back) |
| DB_ALPHA_TO_MASK | alpha-to-coverage enable and dither offsets |
| PA_CL_VS_OUT_CNTL | clip/cull distance enables, misc-vector enables |
| PA_CL_CLIP_CNTL | user clip planes, depth clip near/far disable, clip-space convention, rasterization kill |
| PA_SU_SC_MODE_CNTL | cull front/back, front face, poly mode, poly-offset enables, provoking vertex |
| PA_SU_POLY_OFFSET_* | depth bias clamp, slope scale, constant offset |
| PA_SC_AA_CONFIG / _AA_MASK | MSAA sample count / sample mask |
| NGG | GFX10 "next generation geometry": the primitive shader, a merged ES/GS stage that exports primitives (`exp prim`) |
| FSPX (ours, v1/v2) | the container this project builds around console pieces: entries 0 packet, 1 hash, 6 code, 7 metadata, 0x10 registers (v2), 0x7F root flags (`native.rs:782`, `:1103-1114`) |

## 7. Measured at runtime (2026-12-07)

Runs with `local/runs/skiptest.sh` (2 minutes, a shot every 25 frames). "Work"
is draws plus dispatches replayed; "dropped" is work skipped, with the reason the
replay gives (`record.rs` `drop_why`).

**Before any fix** (one run each):

| | Default (console pipelines declined) | Native (`XCL_NATIVE_GRAPHICS=1 XCL_NATIVE_COMPUTE=1`) |
|---|---|---|
| Picture | renders, with rectangular blocks on characters | fully black |
| Work dropped | 221,077 of 2,038,539 (11%) | 837,966 of 2,142,554 (39%) |
| Dispatch: ray-tracing structure builder off | 208,866 | 295,488 |
| Dispatch: pipeline not made | 0 | 130,695 + 286,341 indirect |
| Draw: pipeline not made | 10,697 (mostly while pipelines build at start) | 123,467 |

The native path accepted every pipeline before translating it
(`create_native_graphics` returned S_OK first), so the 355 stages that did not
translate lost their work and the title never fell back to D3D12.

**What turned out to be what:**

1. **Accept only what translates** (`pipeline.rs` `all_translate`): a console
   pipeline whose stages do not all translate gets E_NOTIMPL and the title makes
   it through D3D12. Native graphics alone then renders correctly, 1 draw dropped.
2. **The black frame was a stall, not bad output.** The check above ran about
   750 failing compute translations on the title's loading thread in every run
   (failures were not cached), so the start screen came after the run script's
   5-65 s Enter window. Failures are now cached (`shader_cache.rs` `FAILED`,
   `local/shader-cache/failed/`); with a warm cache native compute loads at
   normal speed.
3. **Green sparkle noise on native compute**: shader `4beb4ca9dec947a0` (a
   temporal anti-aliasing neighbourhood pass, 10x10 tile in LDS filled by 64
   threads) reads its wave index from the thread-group SGPR at bits 20-24
   (`s_bfe_u32 s8, 0x50014`, then `<< 5` into `v_mbcnt_lo`). The translator
   set it only at bits 6-11 (ACO's layout), so every wave was wave 0. Fixed in
   `lower.rs` `group_info` (index at both), translator version 22. Found by
   halving shaders with `XCL_NATIVE_COMPUTE_BITS`; confirmed twice alone.
4. **The blocks, the dark room and the blown-out window: not ray tracing
   (corrected 2026-12-07).** VIctoria's benchmark with the builder off
   (`VICTORY_BENCH=nort`, `VICTORY_BVH_BUILDER=0`) renders the jail window scene
   clean; xcl-linux shows the blocks with the builder on or off. What is known:
   - They are there from the scene's first frame (run `cut`, a shot every
     frame), so they do not come from temporal accumulation. The room darkens
     over the next ~100 frames: auto-exposure reacting to the bright tiles.
   - They are skin: the screen-space subsurface-scattering blur
     `03c01507703d7449` (indirect, over a tile list) samples an 853x480
     `R16G16B16A16_SFLOAT` skin buffer (diffuse light in RGB, linear depth in
     A) ten times a pixel, gated per 24-px tile on a 36x20 `B10G11R11` tile
     image (`XCL_VK_DESC_LOG`). That skin buffer is already blocky: near skin
     cut along rectangles, some tiles brighter (`XCL_VK_WRITER` +
     `XCL_VK_RAW` dump, run `rawT`).
   - The 40x23 `R32_SFLOAT` image of `022eb4531da1421b` is the per-tile
     **maximum** linear depth in metres (the woman 0.6, the window 44 to the
     sky), as designed.
   - The tile-lighting variants dispatched indirectly before it (about 60 in
     a row) read records `(0, 0, 1)` in every 32-byte slot, the title's own
     memory too (`XCL_VK_INDIRECT_LOG` now logs `title=` and `around=`): no
     classifier wrote them. Legitimately empty this frame, or their writer
     never ran: open.
   - Ruled out: the RDNA float forms (both ways), wave size (`XCL_VK_WAVE=64`),
     the indirect clamp, the code tables of `022e` and `03c0`, host words.
5. **The builder crashes the title.** With `XCL_BVH_BUILDER=1` the title dies
   in the builder's first frame (about 1 s after it first runs) on its own
   objects holding bounding-box patterns: `ff800000ff800000` (two `-inf`) in
   runs bvh2 and bvh3, `fbff000000000000` (half-float -65504) in bvh4.
   All-or-none was added on Linux (`pipeline.rs` `builder_runs`, made from
   creation, the first build waits rather than skips, a dropped stage rests it
   two frames); bvh4 ran all 53 stages from their first build and still
   crashed, so the stray stores do not come from skipped stages. Open: a
   translation bug in a builder stage, or stale inputs. Title memory is on the
   GPU at its own addresses (`vk_memory.rs`), so a stray store reaches the
   title's objects; VIctoria's page copies contain such stores.

Other: a run sometimes hangs at loading (black for the whole run, no GPU work
after the textures load). Seen twice: once with native compute (run
`pr-01001011111`), once on the default path with `XCL_VK_SKIP_PIPE` (run
`norays`; the same settings loaded fine the next time). Cause unknown.

### 7.x Builder dispatches counted in threads (2026-12-07)

`DispatchX(x, y, z, flags)` with flag `0x20` (the dispatch initiator's "use thread dimensions") gives **threads**, not groups. The structure builder dispatches this way. The Linux path dropped the flags, so every builder dispatch ran group-size times too many threads, and the program was told (host word `USER_DISPATCH_THREADS_X`) that all of every group runs. The surplus threads store past the structures they build. That fits the bounds data (`ff800000…`, `fbff0000…`) found on the title's objects in runs bvh2–bvh4. Now `Cmd::DispatchThreads` dispatches `ceil(threads / numthreads)` groups and passes the thread count along X. 41 of the 52 builder programs read it. Confirmed: runs bvh5-bvh7 ran the builder without the crash (bvh6 at about the baseline frame rate). One later run with the builder on (wc4) hit a GPU VM fault at 0x8000001f8000 (SQC read) and a reset: not seen again, open.
