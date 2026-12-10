# Third-party code

Code from other projects that is vendored in this repository. Every licence
here is compatible with GPL-3.0-or-later.

## dxil-spirv

- Where: `third_party/dxil-spirv`, built by `crates/xl-spirv/build.rs` (CMake + Ninja).
- Upstream: https://github.com/HansKristian-Work/dxil-spirv, commit
  `b540c8a2484eecc7c2155994c806bbd8a8706f41` (API 2.79.0), the copy vkd3d-proton carries as a
  subproject (taken from VIctory's `deps/vkd3d/subprojects/dxil-spirv`).
- Licence: MIT (`third_party/dxil-spirv/LICENSE.MIT`).
- Changed: VIctoria's `patches/vkd3d.dxil-spirv.patch` is applied (a copy is in
  `third_party/patches/dxil-spirv-radv-bvh64.patch`): DXIL operation `0x56424836` becomes the
  `RADV.bvh64` extended instruction, the BVH node test `xl-shader` emits when the host runs it
  (`lower::set_host_bvh`).
- Left out: its test shaders and references (`shaders/`, `reference/`, `reference-dxbc/`),
  `.github/`, and the submodules only its command-line tools need (SPIRV-Tools, SPIRV-Cross,
  dxbc-spirv's own copy of SPIRV-Headers, SPIRV-Headers' tests). The CMake build turns those tools
  off (`DXIL_SPIRV_CLI=OFF`).

Bundled inside it, with their own licences:

| Path under `third_party/dxil-spirv` | Project | Licence |
|---|---|---|
| `subprojects/dxbc-spirv` | dxbc-spirv (https://github.com/doitsujin/dxbc-spirv), commit `d82d9eaa6cab5c7277a6839f328e1b4d2f146894` | MIT |
| `third_party/spirv-headers` | SPIRV-Headers (https://github.com/KhronosGroup/SPIRV-Headers), commit `c63848ecf2200425511319fd8bf2c17b751e501e` | MIT (Khronos) |
| `third_party/glslang-spirv` | glslang's SPIR-V builder | BSD-3-Clause |
| `third_party/bc-decoder` | LLVM bitcode reader by Baldur Karlsson | MIT |
| `third_party/cli_parser` | Hans-Kristian Arntzen's CLI parser (not built) | MIT |
