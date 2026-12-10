# Stage 5: D3D12.X on Vulkan

Status and decisions for the Vulkan backend. The portable console layer
(`crates/xl-gpu`: objects, lists, queues, descriptors, root signatures,
pipelines) records what the title does; this backend runs it on Vulkan
(`crates/xl-vk` holds the device; the glue lives in `crates/xl-gpu/src/vk`).

**Where it stands (5 Dec 2026):** the title boots on Vulkan alone and draws
its menus: start screen, the sponsor video, the legal notices, the next
screens after pressing A. No draws or dispatches are dropped in those
screens. Checked headless (`SDL_VIDEO_DRIVER=offscreen`, `XEL_VK_SHOT`),
not yet on a monitor.

## Done

- **Device** (`xl-vk`): Vulkan 1.3 on the first discrete GPU (`XEL_GPU=<n>`
  picks one), one queue family with graphics + compute + sparse binding,
  every core feature the device has (robustness off), mesh shaders when
  present, external memory fd + dma-buf, descriptor buffers. The instance
  gets every window-system surface extension the loader has (Wayland, X11,
  headless). `xl_vk::gpu()` is the process's device; tests call
  `xl_vk::skip_test` without one.
- **Unified memory** (`xl-vk/src/space.rs`, `xl-gpu/src/vk_memory.rs`): the
  title's space `[4 MiB, 128 GiB)` is one sparse buffer; GPU address of `va`
  = `space.address + (va - 4 MiB)`. Pool chunks (1 GiB sealed memfds) are
  made dma-bufs by `/dev/udmabuf`, imported, and bound page by page from
  `um`'s Bind/Unbind events. No driver patch. Released pages are zeroed.
- **Root signatures** (`xl-gpu/src/rootsig.rs`): serialized natively and
  parsed back.
- **Shaders** (stage 4): `xl-shader` → DXIL → `xl-spirv` → SPIR-V.
- **Descriptor heaps** (`vk/heaps.rs`): each shader-visible title heap is
  mirrored in a descriptor buffer, one array per descriptor type (sets
  0–8, `HeapMapper`'s), slot for slot. Slots are rewritten when their
  12-byte record changes (checked at each submission against a shadow).
  The arrays hold 4M slots: the title's resource heap has 1,245,184, and
  with the earlier 1M the last ones fell outside the buffer (the GPUVM
  fault of compute pipeline `b3e8e2587c8f701c`).
- **Pipelines** (`vk/pipes.rs`, `pipeline.rs`): compute (0x218 and PC),
  graphics (0x1c8 with the console's registers, PC with the description or
  stream: blend, rasterizer, depth-stencil, **input layout**). One layout
  for all: heaps, static samplers in set 9, root descriptors then user data
  in push constants. PC input layouts become Vulkan vertex input (attribute
  locations from the vertex shader's DXIL input signature, strides dynamic).
  **Rectangle lists** (topology 17) get the translator's geometry stage
  (`rect_list_gs`). Without `XEL_NATIVE_GRAPHICS` / `XEL_NATIVE_COMPUTE`
  the console pipelines (0x1c8 / 0x218) are refused as on VIctoria, and the
  title uses its PC pipelines.
- **Replay** (`vk/record.rs`): list calls are recorded, then replayed into
  one command buffer per submission: state, dynamic rendering, clears,
  draws (vertex and index buffers bound from the space buffer), dispatches,
  memory copies, **texture copies** (texture↔texture, buffer→texture,
  texture→buffer), value writes, a full barrier per title barrier.
- **Textures** (`vk/images.rs`): an image per texture resource (and per
  placed view). Contents come from title memory, detiled with
  `xl-formats`' addrlib port (checked by eye on BC4/BC7/R8 game textures),
  when the image is made, when a view of it is written to a heap, and when
  its fingerprint changes (32 images and at most 48 MB per submission,
  textures up to 32 MB hashed whole). Images the GPU writes (targets,
  UAVs, clears, copies) are the GPU's from then on.
- **Presentation** (`vk/present.rs`): a swapchain on the SDL window
  (MAILBOX, else IMMEDIATE; `XEL_VSYNC=1`: FIFO), the presented plane
  blitted into it, remade on resize or out-of-date.

## Diagnostics (environment)

| Variable | What |
|---|---|
| `XEL_VK_SHOT=<dir>` | the presented image of frames 64, 256, 1024, 2048, 4096, 8192 as PPM |
| `XEL_VK_SHOT_EVERY=<n>` | ... and of every n-th frame |
| `XEL_VK_SHOT_ALL=<frame>` | every 2D color image at that frame (it must be a shot frame) |
| `XEL_VK_EACH=1` | each draw/dispatch submitted and waited alone; exits 3 on device loss naming it |
| `XEL_VK_PIPES=1` | logs pipelines (roots, user data, vertex inputs); with `XEL_VK_SPIRV=<dir>` writes their SPIR-V |
| `XEL_VK_LISTS=1` | the commands of the first five lists that draw |
| `XEL_VK_DRAWS=1` | draws into 4K targets: pipeline, viewport, blend |
| `XEL_VK_MAGENTA=1` / `=2` | pixel shaders (and with `2`, vertex shaders too) replaced by constant ones |
| `XEL_PRESS=<s>:<button>,...` | presses pad buttons on a stand-in pad (no real pad), e.g. `20:A,25:A` |
| `XEL_SKIP_INTRO=1` | skips the intro movie (`XEL_SKIP_BINK=1`/`all`: every non-looping / every movie); ported from VIctoria |
| `XEL_VK_SKIP_PIPE=<hash>,...` | draws with these pipelines (vertex shader hash prefix) are left out |
| (window title) | fps, average and worst frame time of the last second; also logged as `fps:` lines |
| `SDL_VIDEO_DRIVER=offscreen` | no screen needed (headless surface) |

The "lists run" line (every power-of-two frame) gives work run and work
dropped, with the reasons.

## Open issues

- ~~UI glyphs as blocks~~ (fixed 5 Dec): the small-letter glyph atlas is
  `A8_UNORM`, made as `R8`; sampled views of it now read (0, 0, 0, r).
  Render targets of `A8_UNORM` would still write red, not alpha.
- Texture contents are reloaded by fingerprint, not write tracking: costly
  for big textures, and a change between samples of a texture over 32 MB
  is missed. Write tracking (mprotect or userfaultfd) belongs to stage 6.
- Synchronous: each submission is waited for (10 s cap), and so is each
  present; fences are written by the replay. Asynchronous submission with
  timeline semaphores is next.
- Not done: indirect execution (`ExecuteIndirect`); mesh-shader draws are
  untested; depth/stencil texture contents from title memory; MSAA;
  queries.
- Vertex shaders that read the 0x1c8 vertex table through user data
  ("an address from a root parameter that is no address") do not translate
  (only matters with `XEL_NATIVE_GRAPHICS`).
- Intermittent: the title's watchdog thread exited the game twice in 16
  runs right after rebuilds. `XEL_CRASH_MEM=0x146844a20:0x1200` dumps the
  task slots when it happens again. Not seen since.
- Memory binds wait for a fence inside `VirtualAlloc`/`VirtualFree`.

## Performance design (2026-12-05, code only: not yet measured in a game run)

- **Timing line:** every second the log has `vulkan time per frame (ms): textures, descriptors,
  record, gpu wait, present, total, submissions` (target `fps`). `XEL_VK_TIMING=0` turns it off.
- **Kernel write tracking** (`crates/xl-gpu/src/dirty.rs`):
  - How it works: userfaultfd in async write-protect mode, plus `PAGEMAP_SCAN`.
  - Descriptor heaps re-read only the slots on written pages, plus a whole read once a second
    that logs any change the kernel did not see (GPU writes).
  - Textures compare a write generation instead of a fingerprint. A texture aliasing another's
    pages keeps fingerprinting.
  - `XEL_DIRTY=0` turns tracking off.
- **Asynchronous submission:**
  - Up to 3 submissions in flight on one timeline semaphore.
  - Queue `Signal`s are set by the `xel-signals` thread once the GPU has run the work before them.
  - Blocking fence waits (null event) now wait.
  - `XEL_VK_SYNC=1` waits for each submission, as before.
- **Barriers:**
  - Dispatch after dispatch and draw after draw rely on the title's barriers (`ResourceBarrier`
    and barrier groups are both replayed).
  - Every change of kind, and every copy, write or clear, gets one.
  - Barriers with nothing between them collapse into one.
  - `XEL_VK_BARRIERS=full` restores a barrier before everything.
  - `XEL_VK_BARRIERS=narrow` (off by default until compared in game) narrows each barrier to
    the kinds of work run since the last one (dispatches and indirect arguments, graphics,
    copies; host ray-tracing structures and anything unknown: everything), and drops the
    barrier between two lists when the first ended with one. Unset keeps full barriers at
    every change of kind and between every two lists. On corruption or flicker with `narrow`,
    compare with it unset.
- **Also new:**
  - `ExecuteIndirect` (draw, indexed, dispatch, mesh): records are bounded by a GPU clamp
    (`vk/shaders/clamp.comp`).
  - Memory by address (`SLOT_MEMORY` directory + windows).
  - Heap indices clamped to a null slot.
  - Value waits honoured in the replay.
  - Texture write-back of the water maps and phone photo target (`XEL_VK_TEXBACK`).
- **If a run shows corruption or a hang,** first try `XEL_VK_BARRIERS=full`, then `XEL_VK_SYNC=1`,
  then `XEL_DIRTY=0`, one at a time: each brings back one old behaviour.
- **The space as pieces** (`crates/xl-vk/src/space.rs`):
  - Title memory on the GPU is now 64 sparse buffers of 2 GiB placed back to back (buffer device
    address capture and replay), instead of one 128 GiB buffer that broke `maxBufferSize`
    (4 GiB − 4 on RADV).
  - RADV hands those addresses out from the top of the address space down, so the space now sits
    near 0xffffffdf_ffa00000. GPU address = base + offset still holds.
  - Copies and fills are cut at piece ends. Index and vertex buffers and texture copies that cross
    one are logged once (`crosses the end of a 2 GiB piece`).
  - A driver that cannot place the pieces gets the one buffer, with a warning.
  - The validation layer now reports nothing on the GPU tests. Its synchronization checker
    reported nothing even with a barrier deliberately removed, so the readback tests are what
    guard the barriers.
