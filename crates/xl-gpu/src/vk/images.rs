//! Textures as Vulkan images.
//!
//! A texture resource of the title gets a `VkImage` of its own memory on
//! first use, kept in `GENERAL` layout. Render targets and what shaders
//! write live only there. What the title wrote into the texture's console
//! memory (tiled the console's way) is not brought in yet: such a texture
//! reads as zero until the detiling pass exists.
//!
//! Textures are found by resource object, and textures placed in title
//! memory with no object (views of placed memory) by address and shape.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, bail};
use xl_vk::Gpu;
use xl_vk::ash::vk;

use crate::object::This;
use crate::resource::ResourceDesc;

pub(crate) struct Image {
    pub image: vk::Image,
    /// Where its memory is ([`image_memory`]); given back with it.
    place: Place,
    pub format: vk::Format,
    /// What the image may be used for (a view asks only what its own
    /// format can: [`view_usage`]).
    usage: vk::ImageUsageFlags,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub kind: vk::ImageType,
    /// Views made of it, by (format, first mip, mips, first layer, layers, 2D-array-ness, aspect).
    views: Mutex<HashMap<(i32, u32, u32, u32, u32, bool, u32), vk::ImageView>>,
    /// What it was made from (its twins are made like it).
    desc: ResourceDesc,
    /// A depth image's colour twins, of its depth and its stencil plane
    /// ([`Image::twins`]).
    twins: std::sync::OnceLock<[Option<Arc<Image>>; 2]>,
    /// Of a twin: a shader has had a storage view of it (it may hold what
    /// its depth image has not).
    stored: AtomicBool,
    /// Whether it has been put in `GENERAL` layout.
    pub ready: std::sync::atomic::AtomicBool,
    /// Where its contents are in title memory (tiled the console's way),
    /// with its description.
    source: Option<(u64, ResourceDesc)>,
    /// Whether the GPU has written it (render target, unordered access,
    /// clear or copy): from then on it is the GPU's, never reloaded.
    pub written: AtomicBool,
    /// Written by the GPU since [`write_back`] last looked: only those are
    /// copied back (an image is kept after its resource is released, and
    /// its memory may be the title's other data by then).
    unsent: AtomicBool,
    /// A fingerprint of the title memory last loaded (0: never).
    print: AtomicU64,
    /// The title memory its first plane is loaded from (`None`: no console
    /// layout), worked out once.
    range: std::sync::OnceLock<Option<(u64, u64)>>,
    /// The kernel tracks writes to it (checked for nothing but a scan).
    tracked: AtomicBool,
    /// The fingerprint of its memory last taken (0: none since a load).
    fp: AtomicU64,
    /// Its memory changed with no write the kernel saw (the GPU writes it,
    /// as a video's frames): fingerprinted from then on, at [`Self::due`].
    gpu_fed: AtomicBool,
    /// Of an image the GPU writes: fingerprints in a row that found it
    /// unchanged, and the frame its next one is due. A video's frames
    /// change at every check; a texture streamed in by the GPU changes a
    /// few times and never again (613 such were fingerprinted whole every
    /// frame in the world scene: 26 ms a frame).
    quiet: std::sync::atomic::AtomicU32,
    due: AtomicU64,
    /// Its pages are mapped at another address too ([`aliased`]).
    aliased: std::sync::OnceLock<bool>,
    /// The frame it was first checked in (`u64::MAX`: not yet): young
    /// images are fingerprinted every frame, as a video's textures are
    /// made when it starts.
    born: AtomicU64,
    /// The frame it was last looked up in (made, found by resource or
    /// address): images not used for a while go when memory is short
    /// ([`evict`]).
    used: AtomicU64,
    /// An image made later stands for some of its memory and it was not
    /// looked up since ([`supersede_under`]): not loaded again in the
    /// background, and it may go as soon as only our maps hold it.
    superseded: AtomicBool,
    /// Of a superseded image: the later one begins where it begins (within
    /// [`HEAD`]), so it took this image's place, not only some of its
    /// larger levels' memory; not looked up since. Slots showing it may be
    /// given the null descriptor ([`stale_shown`]).
    replaced: AtomicBool,
    /// Descriptor slots showing it now (`heaps`): a superseded image a
    /// slot shows is loaded as any other ([`left_alone`]).
    slots: std::sync::atomic::AtomicU32,
    /// The frame it was last fingerprinted in at a use ([`load`]), plus
    /// one (0: never).
    printed: AtomicU64,
    /// The generation of the final ranges its memory lay in when last
    /// looked at (`crate::streamed`; 0: not final): left out of the
    /// background checks while set.
    final_gen: AtomicU64,
    /// The title gave its memory back (`crate::mips`): out of our maps,
    /// and slots showing it let go of it once it is not looked up
    /// ([`stale_shown`]).
    released: AtomicBool,
}

/// Frames an image counts as young.
const YOUNG: u64 = 120;

// SAFETY: plain handles; the view map is behind its lock.
unsafe impl Send for Image {}
unsafe impl Sync for Image {}

impl Image {
    /// The title memory this image stands for, the GPU's writes to it, and
    /// whether it is fingerprinted as GPU-fed (diagnostics).
    /// Looked up (made, found by resource or address, shown by a slot):
    /// used now, and no longer superseded ([`supersede_under`]).
    fn touch(&self) {
        self.used.store(crate::queue::frames_now(), Ordering::Relaxed);
        if self.superseded.load(Ordering::Relaxed) {
            self.superseded.store(false, Ordering::Relaxed);
        }
        if self.replaced.load(Ordering::Relaxed) {
            self.replaced.store(false, Ordering::Relaxed);
        }
    }

    pub(crate) fn where_from(&self) -> (Option<u64>, bool, bool) {
        (self.source.map(|(va, _)| va), self.written.load(Ordering::Relaxed), self.gpu_fed.load(Ordering::Relaxed))
    }

    /// The GPU writes it (render target, unordered access, clear or copy).
    pub(crate) fn mark_written(&self) {
        self.written.store(true, Ordering::Relaxed);
        self.unsent.store(true, Ordering::Relaxed);
    }

    pub(crate) fn aspect(&self) -> vk::ImageAspectFlags {
        aspect(self.format)
    }

    /// A depth image's colour twins (its depth plane, its stencil plane),
    /// made at the first shader view of it. Vulkan has no storage view of
    /// a depth image and no colour view of one, where the console's
    /// shaders read and write depth and stencil through views of any
    /// format of the same size (a shadow map cleared and copied by compute,
    /// a stencil mask the lighting writes): shaders see the twins, depth
    /// passes the image, and each is copied into the other between them
    /// ([`twin_copy`]). None for colour images (or `XEL_VK_TWINS=0`).
    pub(crate) fn twins(&self, gpu: &Gpu) -> &[Option<Arc<Image>>; 2] {
        self.twins.get_or_init(|| make_twins(gpu, self))
    }

    /// Its twins, if made.
    pub(crate) fn made_twins(&self) -> Option<&[Option<Arc<Image>>; 2]> {
        self.twins.get().filter(|t| t[0].is_some())
    }

    /// Of a twin: a storage view of it was given to a shader.
    pub(crate) fn note_stored(&self) {
        self.stored.store(true, Ordering::Relaxed);
    }

    /// Of a depth image: shaders may have written its twins (its own
    /// contents are then copied from them before it is drawn to or copied).
    pub(crate) fn twins_stored(&self) -> bool {
        self.made_twins().is_some_and(|t| t.iter().flatten().any(|i| i.stored.load(Ordering::Relaxed)))
    }

    pub(crate) fn range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default().aspect_mask(self.aspect()).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS)
    }

    /// A view of mips `[mip, mip + mips)` and layers `[layer, layer + layers)`.
    pub(crate) fn view(
        &self,
        gpu: &Gpu,
        format: vk::Format,
        view_type: Option<vk::ImageViewType>,
        mip: u32,
        mips: u32,
        layer: u32,
        layers: u32,
        depth_only: bool,
    ) -> Option<vk::ImageView> {
        self.view_as(gpu, format, view_type, mip, mips, layer, layers, depth_only, IDENTITY)
    }

    /// The title's format of this image (DXGI), if it came from a description.
    pub(crate) fn dxgi(&self) -> Option<u32> {
        self.source.as_ref().map(|(_, d)| d.format())
    }

    /// [`Image::view`], its channels read as `mapping` says (D3D12's
    /// `Shader4ComponentMapping`: [`IDENTITY`], or see [`swizzle`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn view_as(
        &self,
        gpu: &Gpu,
        format: vk::Format,
        view_type: Option<vk::ImageViewType>,
        mip: u32,
        mips: u32,
        layer: u32,
        layers: u32,
        depth_only: bool,
        mapping: u32,
    ) -> Option<vk::ImageView> {
        let mut mapping = mapping & 0xfff;
        let mut format = if format == vk::Format::UNDEFINED { self.format } else { format };
        // A depth image read through a color format (R32_FLOAT of a D32
        // shadow map, R8_UINT/R32_UINT for its stencil): Vulkan views a
        // depth image (not made mutable) only in its own format, by aspect.
        // D3D returns stencil in G.
        let mut stencil = false;
        if super::formats::is_depth(self.format) && !super::formats::is_depth(format) {
            stencil = super::formats::has_stencil(self.format) && super::formats::integer(format).is_some();
            format = self.format;
            if stencil {
                // (r, r, 0, 1): stencil in R and G.
                mapping = 4 << 6 | 5 << 9;
            }
        }
        let mip = mip.min(self.mips - 1);
        let mips = mips.clamp(1, self.mips - mip);
        // A 2D view of a 3D image (a render target's depth slices, the image
        // made 2D-array compatible): its layers are that mip's slices.
        let slices = if self.kind == vk::ImageType::TYPE_3D && matches!(view_type, Some(vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY)) {
            (self.extent.depth >> mip).max(1)
        } else {
            self.layers
        };
        let layer = layer.min(slices - 1);
        let layers = layers.clamp(1, slices - layer);
        let array = view_type.map_or(self.layers > 1, |t| {
            matches!(t, vk::ImageViewType::TYPE_2D_ARRAY | vk::ImageViewType::TYPE_1D_ARRAY | vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY)
        });
        let mut asp = aspect(format);
        if stencil {
            asp = vk::ImageAspectFlags::STENCIL;
        } else if depth_only && asp.contains(vk::ImageAspectFlags::DEPTH) {
            asp = vk::ImageAspectFlags::DEPTH;
        }
        let key = (format.as_raw(), mip, mips, layer, layers, array, asp.as_raw() | view_type.map_or(0, |t| (t.as_raw() as u32 + 1) << 8) | mapping << 16);
        let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&v) = views.get(&key) {
            return Some(v);
        }
        let view_type = view_type.unwrap_or(match self.kind {
            vk::ImageType::TYPE_3D => vk::ImageViewType::TYPE_3D,
            vk::ImageType::TYPE_1D => if array { vk::ImageViewType::TYPE_1D_ARRAY } else { vk::ImageViewType::TYPE_1D },
            _ => if array { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D },
        });
        let layers = match view_type {
            vk::ImageViewType::CUBE => 6.min(self.layers - layer),
            vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_3D => 1,
            _ => layers,
        };
        // Only what the view's format can do: an image made for storage or
        // as a target (its format, or [`extended`]) is viewed as well in
        // formats that cannot (sRGB), and such a view was refused.
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(view_usage(gpu, self.usage, format));
        let info = vk::ImageViewCreateInfo::default()
            .push_next(&mut usage)
            .image(self.image)
            .view_type(view_type)
            .format(format)
            .components(components(mapping))
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(asp).base_mip_level(mip).level_count(mips).base_array_layer(layer).layer_count(layers));
        // SAFETY: a view of our image.
        let v = match unsafe { gpu.device.create_image_view(&info, None) } {
            Ok(v) => v,
            Err(e) => {
                super::once(&format!("view {:?} as {format:?}", self.format), format_args!("vulkan: no {format:?} view of a {:?} image ({:?}): {e}", self.format, self.usage));
                return None;
            }
        };
        views.insert(key, v);
        Some(v)
    }
}

/// D3D12's default `Shader4ComponentMapping`: each channel its own.
pub(crate) const IDENTITY: u32 = 0x1688;

/// The mapping a shader view reads with: the title's `mapping` (3 bits a
/// channel: 0-3 that channel of the texture, 4 zero, 5 one; bit 12 set),
/// over an `A8_UNORM` texture's (`alpha`: stored as R8, read (0, 0, 0, r)).
pub(crate) fn swizzle(mapping: u32, alpha: bool) -> u32 {
    // Bit 12 is always set in a mapping; without it, none was given.
    let title = if mapping & 0x1000 == 0 { IDENTITY & 0xfff } else { mapping & 0xfff };
    // What each channel of the texture reads as before the title's mapping.
    let base: [u32; 4] = if alpha { [4, 4, 4, 0] } else { [0, 1, 2, 3] };
    (0..4).fold(0, |m, c| {
        let pick = (title >> (3 * c)) & 7;
        let v = if pick < 4 { base[pick as usize] } else { pick };
        m | v << (3 * c)
    })
}

/// The Vulkan form of a [`swizzle`] mapping (identity: the default).
fn components(mapping: u32) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as S;
    let one = |c: u32| match (mapping >> (3 * c)) & 7 {
        0 => S::R,
        1 => S::G,
        2 => S::B,
        3 => S::A,
        4 => S::ZERO,
        5 => S::ONE,
        _ => S::IDENTITY,
    };
    if mapping & 0xfff == IDENTITY & 0xfff {
        return vk::ComponentMapping::default();
    }
    vk::ComponentMapping { r: one(0), g: one(1), b: one(2), a: one(3) }
}

/// The optimal-tiling features of `format` (asked once each).
fn features(gpu: &Gpu, format: vk::Format) -> vk::FormatFeatureFlags {
    static ALL: Mutex<Option<HashMap<i32, vk::FormatFeatureFlags>>> = Mutex::new(None);
    *ALL.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).entry(format.as_raw()).or_insert_with(|| {
        // SAFETY: a format query.
        unsafe { gpu.instance.get_physical_device_format_properties(gpu.physical, format) }.optimal_tiling_features
    })
}

/// Whether an image of `format` may be used as `usage` through views of
/// other formats of its size: one of them can, and `format` cannot alone.
fn extended(format: vk::Format, usage: vk::ImageUsageFlags) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XEL_VK_EXTENDED").map_or(true, |v| v.trim() != "0")) {
        return false;
    }
    let Ok(gpu) = xl_vk::gpu() else { return false };
    let need = if usage == vk::ImageUsageFlags::STORAGE { vk::FormatFeatureFlags::STORAGE_IMAGE } else { vk::FormatFeatureFlags::COLOR_ATTACHMENT };
    !features(gpu, format).contains(need) && super::formats::same_size(format).iter().any(|&f| features(gpu, f).contains(need))
}

/// What a view in `format` of an image made for `usage` may ask.
fn view_usage(gpu: &Gpu, usage: vk::ImageUsageFlags, format: vk::Format) -> vk::ImageUsageFlags {
    let f = features(gpu, format);
    let mut u = usage;
    if !f.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
        u &= !vk::ImageUsageFlags::STORAGE;
    }
    if !f.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
        u &= !vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if !f.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
        u &= !vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if !f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        u &= !vk::ImageUsageFlags::SAMPLED;
    }
    if u.is_empty() { vk::ImageUsageFlags::TRANSFER_SRC } else { u }
}

pub(crate) fn aspect(f: vk::Format) -> vk::ImageAspectFlags {
    if super::formats::has_stencil(f) {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else if super::formats::is_depth(f) {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// The format a texture is made in: typeless formats as their usual typed
/// one, with views allowed in any compatible format (`MUTABLE_FORMAT`).
/// The format an image of a resource is made in: a typeless resource made
/// to be a depth target (`D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`) holds
/// depth, whatever its shader views read it as (a shadow map is
/// `R16_TYPELESS`, drawn as `D16_UNORM`, sampled as `R16_UNORM`): made in
/// a colour format its depth draws wrote nothing (every shadow map read 0).
fn image_format(dxgi: u32, flags: u32) -> vk::Format {
    const ALLOW_DEPTH_STENCIL: u32 = 0x2;
    if flags & ALLOW_DEPTH_STENCIL != 0 {
        match dxgi {
            // R32_TYPELESS, R16_TYPELESS.
            39 => return vk::Format::D32_SFLOAT,
            53 => return vk::Format::D16_UNORM,
            _ => {}
        }
    }
    super::formats::vk(dxgi)
}

/// Images' memory is handed out of blocks this big (one bigger than a
/// quarter of it gets its own): an allocation per image (thousands) made
/// the driver's address allocator the cost of every new image (4 ms) and
/// of every other allocation. A block no image uses is given back
/// ([`free_memory`]), but for one of each memory type.
const BLOCK: u64 = 256 << 20;

/// An image's memory: a range of a block, or an allocation of its own.
#[derive(Clone, Copy)]
struct Place {
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
    /// Index into [`BLOCKS`] (`usize::MAX`: its own allocation).
    block: usize,
}

/// A block of image memory: its free ranges (offset, size), sorted and
/// merged, first fit. Images given back return their range (they used to
/// stay for the run: 127,000 images while the world streamed in, until the
/// driver had no memory left for a submission, run 42).
struct Block {
    ty: u32,
    memory: vk::DeviceMemory,
    free: Vec<(u64, u64)>,
}

static BLOCKS: Mutex<Vec<Block>> = Mutex::new(Vec::new());
/// Bytes of images live, and of blocks and own allocations made.
static LIVE: AtomicU64 = AtomicU64::new(0);
static ALLOCATED: AtomicU64 = AtomicU64::new(0);

/// The first fit for `size` bytes aligned to `align` in `free`: the offset,
/// with the ranges left.
fn fit(free: &mut Vec<(u64, u64)>, size: u64, align: u64) -> Option<u64> {
    let align = align.max(1);
    for i in 0..free.len() {
        let (at, len) = free[i];
        let start = at.next_multiple_of(align);
        if start + size > at + len {
            continue;
        }
        let mut rest = Vec::with_capacity(2);
        if start > at {
            rest.push((at, start - at));
        }
        if start + size < at + len {
            rest.push((start + size, at + len - start - size));
        }
        free.splice(i..=i, rest);
        return Some(start);
    }
    None
}

/// Gives `(at, size)` back to `free`, merged with its neighbours.
fn unfit(free: &mut Vec<(u64, u64)>, at: u64, size: u64) {
    let i = free.partition_point(|&(a, _)| a < at);
    free.insert(i, (at, size));
    if i + 1 < free.len() && free[i].0 + free[i].1 == free[i + 1].0 {
        free[i].1 += free[i + 1].1;
        free.remove(i + 1);
    }
    if i > 0 && free[i - 1].0 + free[i - 1].1 == free[i].0 {
        free[i - 1].1 += free[i].1;
        free.remove(i);
    }
}

/// Memory for `size` bytes aligned to `align`, of memory type `ty`.
fn image_memory(gpu: &Gpu, ty: u32, size: u64, align: u64) -> Result<Place> {
    let allocate = |bytes: u64| {
        ALLOCATED.fetch_add(bytes, Ordering::Relaxed);
        // SAFETY: an allocation on our device.
        unsafe { gpu.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(ty), None) }
    };
    LIVE.fetch_add(size, Ordering::Relaxed);
    if size > BLOCK / 4 {
        return Ok(Place { memory: allocate(size)?, offset: 0, size, block: usize::MAX });
    }
    let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    for (i, b) in blocks.iter_mut().enumerate() {
        if b.ty == ty
            && let Some(at) = fit(&mut b.free, size, align)
        {
            return Ok(Place { memory: b.memory, offset: at, size, block: i });
        }
    }
    let memory = allocate(BLOCK)?;
    let mut free = vec![(0, BLOCK)];
    let at = fit(&mut free, size, align).expect("a fresh block fits");
    // In the place of one given back, if any (a place's index stays its block's).
    let block = Block { ty, memory, free };
    let i = match blocks.iter().position(|b| b.ty == GIVEN_BACK) {
        Some(i) => {
            blocks[i] = block;
            i
        }
        None => {
            blocks.push(block);
            blocks.len() - 1
        }
    };
    Ok(Place { memory, offset: at, size, block: i })
}

/// The memory type of a block whose memory was given back to the driver.
const GIVEN_BACK: u32 = u32::MAX;

/// `XEL_VK_FREE_BLOCKS=0`: a block no image uses any more is kept, as
/// before (image memory then only grew: 21.7 GB of blocks on a 24 GB card
/// with 10 GB of images live in run play4, the card's memory full and
/// 18 GB in GTT).
fn free_blocks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_FREE_BLOCKS").map_or(true, |v| v.trim() != "0"))
}

/// Whether a block with these free ranges holds no image.
fn block_empty(free: &[(u64, u64)]) -> bool {
    free == [(0, BLOCK)]
}

fn free_memory(gpu: &Gpu, p: Place) {
    LIVE.fetch_sub(p.size, Ordering::Relaxed);
    if p.block == usize::MAX {
        ALLOCATED.fetch_sub(p.size, Ordering::Relaxed);
        // SAFETY: an allocation of its own, no longer used.
        unsafe { gpu.device.free_memory(p.memory, None) };
        return;
    }
    let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let b = &mut blocks[p.block];
    unfit(&mut b.free, p.offset, p.size);
    // Empty: back to the driver, unless it is the only empty block of its
    // type (kept for the next images, so a block is not allocated and
    // freed over and over at the edge).
    if free_blocks() && block_empty(&b.free) {
        let ty = b.ty;
        let empty = blocks.iter().filter(|o| o.ty == ty && block_empty(&o.free)).count();
        if empty > 1 {
            let b = &mut blocks[p.block];
            ALLOCATED.fetch_sub(BLOCK, Ordering::Relaxed);
            // SAFETY: no image is in it (all their places were given back,
            // each once the GPU had run what used it: `collect`).
            unsafe { gpu.device.free_memory(b.memory, None) };
            b.memory = vk::DeviceMemory::null();
            b.ty = GIVEN_BACK;
            b.free.clear();
        }
    }
}

/// Images let go of, waiting for the GPU: (frame let go, timeline value
/// once fixed, image, views, memory).
type Gone = (u64, Option<u64>, vk::Image, Vec<vk::ImageView>, Place);
static GONE: Mutex<Vec<Gone>> = Mutex::new(Vec::new());
/// Bytes of the images in [`GONE`] (counted live until destroyed).
static GONE_BYTES: AtomicU64 = AtomicU64::new(0);

impl Drop for Image {
    /// Not destroyed now: work recorded with it may not have been
    /// submitted yet, nor run ([`collect`]).
    fn drop(&mut self) {
        let views: Vec<vk::ImageView> = self.views.get_mut().unwrap_or_else(|e| e.into_inner()).drain().map(|(_, v)| v).collect();
        GONE_BYTES.fetch_add(self.place.size, Ordering::Relaxed);
        GONE.lock().unwrap_or_else(|e| e.into_inner()).push((crate::queue::frames_now(), None, self.image, views, self.place));
    }
}

/// The timeline value after which nothing recorded so far uses an image let
/// go of: the last submission's, one more for work recorded ahead of the
/// next, and one more for a submission being recorded right now (the lane
/// records while the title's thread presents and collects: its command
/// buffer may name the image and is in no submission yet. Destroyed before
/// it ran, the GPU read memory that was gone: the device was lost).
fn gone_after(submitted: u64, ahead: bool, recording: bool) -> u64 {
    submitted + u64::from(ahead) + u64::from(recording)
}

/// Destroys images let go of: two frames after (whatever was recorded with
/// them by then has been submitted), once the GPU has run what was
/// submitted by then.
pub(crate) fn collect(gpu: &Gpu) {
    collect_at(gpu, crate::queue::frames_now());
}

/// [`collect`] at frame `now`.
fn collect_at(gpu: &Gpu, now: u64) {
    // Uploads and clears recorded ahead of the next submission
    // ([`super::ahead`]) are not submitted yet, however many frames ago
    // they were asked for (frames go by with no submission while the title
    // only presents): an image they write goes once that submission has
    // run. (Asked before the lock: a batch's closures may drop images.)
    // (`None`: a batch taken and not yet submitted may use any of them,
    // and will run after submissions not yet made: none is given its
    // timeline value at this look.)
    let ahead = super::ahead::pending();
    // Read before `submitted`: a recording that ends between the two is
    // counted twice (one submission more to wait for), never missed.
    let recording = super::record::recording();
    let done = super::record::completed(gpu);
    let submitted = super::record::submitted();
    let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut keep = Vec::with_capacity(gone.len());
    for mut g in gone.drain(..) {
        // (Not while a part recorded ahead by then is held: it may use it
        // and be submitted after the submissions counted now.)
        if g.1.is_none()
            && now >= g.0 + 2
            && super::record::oldest_held_frame().is_none_or(|f| f > g.0)
            && let Some(ahead) = ahead
        {
            g.1 = Some(gone_after(submitted, ahead, recording));
        }
        match g.1 {
            Some(v) if done >= v => {
                // SAFETY: no work that uses them is left (above).
                unsafe {
                    for v in &g.3 {
                        gpu.device.destroy_image_view(*v, None);
                    }
                    gpu.device.destroy_image(g.2, None);
                }
                GONE_BYTES.fetch_sub(g.4.size, Ordering::Relaxed);
                free_memory(gpu, g.4);
            }
            _ => keep.push(g),
        }
    }
    *gone = keep;
}

/// What images may hold of device memory before old ones go
/// (`XEL_VK_IMAGE_MB`; else [`budget_for`] of the largest device-local
/// heap and what the driver says is free of it at the first present).
fn budget(gpu: &Gpu) -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        if let Some(mb) = std::env::var("XEL_VK_IMAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            return mb << 20;
        }
        // SAFETY: a query.
        let props = unsafe { gpu.instance.get_physical_device_memory_properties(gpu.physical) };
        let (index, heap) = props
            .memory_heaps_as_slice()
            .iter()
            .enumerate()
            .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|(i, h)| (i, h.size))
            .max_by_key(|&(_, s)| s)
            .unwrap_or((usize::MAX, 8 << 30));
        let plan = crate::lowmem::current();
        let by_heap = std::env::var("XEL_VK_IMAGE_BUDGET").is_ok_and(|v| v.trim() == "heap");
        let free = if by_heap || plan.low { None } else { heap_free(gpu, index) };
        let b = budget_for(heap, plan.image_percent, free);
        tracing::info!(heap_mb = heap >> 20, free_mb = free.map(|f| f >> 20), budget_mb = b >> 20, "vulkan: images may hold this much before old ones go (XEL_VK_IMAGE_MB=<mb> sets it; XEL_VK_IMAGE_BUDGET=heap: a share of the heap alone, as before)");
        b
    })
}

/// The image budget for a device-local heap of `heap` bytes, `percent`
/// of it the least (40 %, 25 % in the low-memory mode), and `free` of it
/// the driver says this process may still take (`VK_EXT_memory_budget`).
/// Images in the 2026-12-10 intro held 9.8-13.8 GB against a 9.8 GB budget
/// (40 % of 24 GB): every present over it looked at ~30,000 images under
/// the maps' locks and let go of a few, which came back as uploads. With
/// what is free known, images may take 75 % of it, up to 70 % of the heap
/// (the rest for the heaps, rings, buffers and other processes).
fn budget_for(heap: u64, percent: u64, free: Option<u64>) -> u64 {
    let share = heap / 100 * percent;
    match free {
        Some(f) => (f / 4 * 3).min(heap / 10 * 7).max(share),
        None => share,
    }
}

/// What the driver says this process may still take of memory heap
/// `index` (budget less usage, `VK_EXT_memory_budget`), if it says.
pub(crate) fn heap_free(gpu: &Gpu, index: usize) -> Option<u64> {
    if index >= vk::MAX_MEMORY_HEAPS {
        return None;
    }
    // SAFETY: a query.
    let exts = unsafe { gpu.instance.enumerate_device_extension_properties(gpu.physical) }.ok()?;
    if !exts.iter().any(|e| e.extension_name_as_c_str() == Ok(xl_vk::ash::ext::memory_budget::NAME)) {
        return None;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: a query into our own structures.
    unsafe { gpu.instance.get_physical_device_memory_properties2(gpu.physical, &mut props) };
    let (b, used) = (budget.heap_budget[index], budget.heap_usage[index]);
    (b > 0).then(|| b.saturating_sub(used))
}

/// Frames an image goes unused before it may go.
const IDLE: u64 = 120;

/// Frames a superseded image (another placed over its memory) goes unused
/// before it may go: `XEL_VK_EVICT_SUPERSEDED_IDLE` (default 30; 0: at
/// once, as before). The title views some memory in two shapes in turn
/// ("viewed with another texel size": two images); let go of at once, the
/// other shape was made and loaded again a frame later.
fn superseded_idle() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_VK_EVICT_SUPERSEDED_IDLE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30))
}

/// Frames without a pass over the images after one over the budget found
/// none that could go: `XEL_VK_EVICT_BACKOFF` (default 30; 0: a pass at
/// every present, as before). At the edge of the budget each pass looked
/// at ~30,000 images under the maps' locks (0.6-3.5 ms, the lane's
/// texture look-ups waiting) to let go of a few megabytes, or none.
fn evict_backoff() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_VK_EVICT_BACKOFF").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30))
}

/// The frame before which [`evict_timed`] makes no pass ([`evict_backoff`]).
static EVICT_NEXT: AtomicU64 = AtomicU64::new(0);

/// Frames an image goes unused before it may go, now: [`IDLE`] at first
/// (`XEL_VK_EVICT_IDLE`), doubled (up to [`IDLE_MOST`]) each time a placed
/// texture let go of is made again within [`REGRET`] frames, halved back
/// after [`REGRET_CALM`] frames without that. `XEL_VK_EVICT_ADAPT=0`: fixed.
/// So at the edge of the budget, what the scene comes back to stays
/// instead of going and being loaded again from title memory (play11,
/// 16:08: 678 texture loads and 5,800 views a frame).
static IDLE_NOW: AtomicU64 = AtomicU64::new(0);
const IDLE_MOST: u64 = 3600;
const REGRET: u64 = 600;
const REGRET_CALM: u64 = 1800;
/// The last frame a texture let go of came back, and how many did.
static REGRET_AT: AtomicU64 = AtomicU64::new(0);
static REGRETS: AtomicU64 = AtomicU64::new(0);
/// Placed textures let go of (address and shape), with the frame.
static EVICTED: Mutex<Option<HashMap<(u64, [u32; 6]), u64>>> = Mutex::new(None);

fn idle_base() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_VK_EVICT_IDLE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(IDLE).max(1))
}

fn evict_adapt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_EVICT_ADAPT").map_or(true, |v| v.trim() != "0"))
}

/// [`IDLE_NOW`] at frame `now` (calmed down if nothing came back lately).
fn idle_frames(now: u64) -> u64 {
    let base = idle_base();
    let cur = IDLE_NOW.load(Ordering::Relaxed).max(base);
    if !evict_adapt() {
        return base;
    }
    let at = REGRET_AT.load(Ordering::Relaxed);
    if cur > base && now.saturating_sub(at) >= REGRET_CALM {
        let less = (cur / 2).max(base);
        IDLE_NOW.store(less, Ordering::Relaxed);
        REGRET_AT.store(now, Ordering::Relaxed);
        return less;
    }
    cur
}

/// A placed texture of `key` is made: if it was let go of lately, the
/// images' idle time grows ([`IDLE_NOW`]).
fn note_made_again(key: &(u64, [u32; 6])) {
    if !evict_adapt() {
        return;
    }
    let mut e = EVICTED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(at) = e.as_mut().and_then(|m| m.remove(key)) else { return };
    drop(e);
    let now = crate::queue::frames_now();
    if now.saturating_sub(at) >= REGRET {
        return;
    }
    REGRETS.fetch_add(1, Ordering::Relaxed);
    let last = REGRET_AT.swap(now, Ordering::Relaxed);
    // Once a frame at most: a scene coming back brings many at once.
    if last == now {
        return;
    }
    let cur = IDLE_NOW.load(Ordering::Relaxed).max(idle_base());
    let more = (cur * 2).min(IDLE_MOST);
    if more != cur {
        IDLE_NOW.store(more, Ordering::Relaxed);
        tracing::info!(idle_frames = more, came_back = REGRETS.load(Ordering::Relaxed), frame = now, "vulkan: textures let go of came back soon: images now stay longer unused before they go (XEL_VK_EVICT_ADAPT=0: fixed)");
    }
}

/// Once a frame: when images hold more than [`budget`], lets go of those
/// only our maps hold (no descriptor slot, no work being recorded), that
/// the GPU never wrote (they are made again from title memory when used
/// again) and that were not used for [`IDLE`] frames, oldest first, down
/// to 80 % of it.
/// Whether a present's [`evict`] runs on a thread of ours
/// ([`evict_later`]): `XEL_VK_EVICT_BEHIND=1`. Off by default (in the
/// present, as before): no frame rate gained in the runs fps-r3-*.
fn evict_behind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_EVICT_BEHIND").is_ok_and(|v| v.trim() == "1"))
}

/// An [`evict`] asked for and not begun, and how many have run.
static EVICT_ASKED: Mutex<(bool, u64)> = Mutex::new((false, 0));
static EVICT_CHANGED: std::sync::Condvar = std::sync::Condvar::new();

/// [`evict`] on a thread of ours, so the title's present returns at once:
/// while images hold more than their budget it looks at every image (tens
/// of thousands) at each present, 3-4 ms of the title's thread in the
/// cutscenes, with the GPU idle until the title's next lists (run
/// fps-tl5). The maps are locked while it looks, as before; which images
/// go is the same (those nothing holds, unused for a while), a little
/// later in the frame. Asked for again before it began: once.
pub(crate) fn evict_later(gpu: &'static Gpu) {
    if !evict_behind() {
        return evict(gpu);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let serve = move || loop {
            {
                let mut a = EVICT_ASKED.lock().unwrap_or_else(|e| e.into_inner());
                while !a.0 {
                    a = EVICT_CHANGED.wait(a).unwrap_or_else(|e| e.into_inner());
                }
                a.0 = false;
            }
            evict(gpu);
            EVICT_ASKED.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
            EVICT_CHANGED.notify_all();
        };
        if let Err(e) = std::thread::Builder::new().name("xel-evict".into()).spawn(serve) {
            tracing::warn!("vulkan: no thread to let go of images: {e}");
        }
    });
    EVICT_ASKED.lock().unwrap_or_else(|e| e.into_inner()).0 = true;
    EVICT_CHANGED.notify_all();
}

/// Time spent in [`evict`] (with its slot passes) since the last line
/// that says it, and the calls.
static EVICT_NANOS: AtomicU64 = AtomicU64::new(0);
static EVICT_CALLS: AtomicU64 = AtomicU64::new(0);

/// [`EVICT_NANOS`] per call in ms since the last call of this, and the calls.
fn evict_cost() -> (f64, u64) {
    let calls = EVICT_CALLS.swap(0, Ordering::Relaxed);
    let ns = EVICT_NANOS.swap(0, Ordering::Relaxed);
    (ns as f64 / 1e6 / calls.max(1) as f64, calls)
}

pub(crate) fn evict(gpu: &Gpu) {
    let began = std::time::Instant::now();
    evict_timed(gpu);
    EVICT_NANOS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    EVICT_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// Frames between passes over the slots ([`super::heaps::let_go_stale_slots`])
/// while images hold more than their budget.
fn slot_pass_every() -> u64 {
    if slot_stale_on() { 8 } else { 32 }
}

fn evict_timed(gpu: &Gpu) {
    collect(gpu);
    let_go_released(gpu);
    let live = LIVE.load(Ordering::Relaxed);
    let budget = budget(gpu);
    if live <= budget {
        return;
    }
    let now = crate::queue::frames_now();
    if now < EVICT_NEXT.load(Ordering::Relaxed) {
        return;
    }
    let idle_for = idle_frames(now);
    // Over the budget: now and then, the slots showing stale images let go
    // of them (before the maps are locked: a slot write looks images up
    // with its heap's slots locked).
    static SLOTS_AT: AtomicU64 = AtomicU64::new(0);
    if now >= SLOTS_AT.load(Ordering::Relaxed) {
        SLOTS_AT.store(now + slot_pass_every(), Ordering::Relaxed);
        let g = super::heaps::let_go_stale_slots(now);
        if g.slots() > 0 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed);
            if n < 4 || n.is_power_of_two() {
                let (evict_ms, calls) = evict_cost();
                tracing::info!(
                    replaced_slots = g.replaced.0,
                    replaced_mb = g.replaced.1 >> 20,
                    dead_slots = g.dead.0,
                    dead_mb = g.dead.1 >> 20,
                    looked = g.looked,
                    held_slots = g.held,
                    pass_ms = g.ms,
                    evict_ms,
                    calls,
                    times = n + 1,
                    "vulkan: slots showing images replaced in their memory or of resources released given the null descriptor (XEL_VK_SLOT_STALE=0, XEL_VK_SLOT_LETGO=0: as before)"
                );
            }
        }
    }
    let mut by_resource = BY_RESOURCE.lock().unwrap_or_else(|e| e.into_inner());
    let mut by_address = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner());
    // How many map entries hold each image (and one of them).
    let mut held: HashMap<*const Image, (usize, &Arc<Image>)> = HashMap::new();
    for i in by_resource.iter().flat_map(|m| m.values().map(|(_, i)| i)).chain(by_address.iter().flat_map(|m| m.values())) {
        held.entry(Arc::as_ptr(i)).or_insert((0, i)).0 += 1;
    }
    // Why the others stay (MB each): held besides our maps (descriptor
    // slots, work recorded), used within IDLE frames, written by the GPU;
    // and how many of them are superseded; all in our maps.
    let mut why = [0u64; 5];
    let mut old: Vec<(u64, *const Image, u64)> = held
        .iter()
        .filter_map(|(&p, &(n, i))| {
            let used = i.used.load(Ordering::Relaxed);
            // Our maps' references are all there is: no descriptor slot
            // and no work being recorded holds it.
            let only_ours = Arc::strong_count(i) == n;
            let size = i.place.size;
            why[4] += size;
            if !only_ours {
                why[0] += size;
            } else if i.written.load(Ordering::Relaxed) {
                why[2] += size;
            } else if now.saturating_sub(used) < if superseded(i) { superseded_idle() } else { idle_for } {
                why[1] += size;
            }
            if superseded(i) {
                why[3] += size;
            }
            // A superseded image need not wait as long (`supersede_under`).
            let idle = now.saturating_sub(used) >= idle_for || (superseded(i) && now.saturating_sub(used) >= superseded_idle());
            // (Those first: oldest first after them.)
            let order = if superseded(i) { 0 } else { used };
            (only_ours && idle && !i.written.load(Ordering::Relaxed)).then_some((order, p, i.place.size))
        })
        .collect();
    let images = held.len();
    drop(held);
    old.sort_unstable_by_key(|o| o.0);
    let target = budget / 5 * 4;
    let mut freed = 0u64;
    let mut going: std::collections::HashSet<*const Image> = std::collections::HashSet::new();
    for (_, p, size) in old {
        if live - freed <= target {
            break;
        }
        going.insert(p);
        freed += size;
    }
    if going.is_empty() {
        EVICT_NEXT.store(now + evict_backoff(), Ordering::Relaxed);
        static SAID: std::sync::atomic::AtomicU64 = AtomicU64::new(0);
        if now >= SAID.load(Ordering::Relaxed) {
            SAID.store(now + 600, Ordering::Relaxed);
            let (evict_ms, calls) = evict_cost();
            tracing::warn!(evict_ms, calls, live_mb = live >> 20, budget_mb = budget >> 20, images, mapped_mb = why[4] >> 20, held_mb = why[0] >> 20, recent_mb = why[1] >> 20, written_mb = why[2] >> 20, superseded_mb = why[3] >> 20, gone_mb = GONE_BYTES.load(Ordering::Relaxed) >> 20, "vulkan: images hold more than their budget and none can go");
        }
        return;
    }
    // Still over the budget after these go: the rest is in use; look again
    // only after a while (those going now were the only ones idle).
    if live - freed > budget {
        EVICT_NEXT.store(now + evict_backoff(), Ordering::Relaxed);
    }
    if let Some(m) = by_resource.as_mut() {
        m.retain(|_, (_, i)| !going.contains(&Arc::as_ptr(i)));
    }
    if let Some(m) = by_address.as_mut() {
        let adapt = evict_adapt();
        let mut gone_keys = Vec::new();
        m.retain(|k, i| {
            let go = going.contains(&Arc::as_ptr(i));
            if go && adapt {
                gone_keys.push(*k);
            }
            !go
        });
        if !gone_keys.is_empty() {
            let mut e = EVICTED.lock().unwrap_or_else(|e| e.into_inner());
            let e = e.get_or_insert_with(HashMap::new);
            // Kept small: only the recent ones matter.
            if e.len() > 1 << 17 {
                e.retain(|_, &mut at| now.saturating_sub(at) < REGRET);
            }
            e.extend(gone_keys.into_iter().map(|k| (k, now)));
        }
    }
    static TIMES: AtomicU64 = AtomicU64::new(0);
    let n = TIMES.fetch_add(1, Ordering::Relaxed);
    if n < 8 || n.is_power_of_two() {
        tracing::info!(times = n + 1, idle_frames = idle_for, came_back = REGRETS.load(Ordering::Relaxed), images = going.len(), freed_mb = freed >> 20, live_mb = live >> 20, budget_mb = budget >> 20, allocated_mb = ALLOCATED.load(Ordering::Relaxed) >> 20, mapped_mb = why[4] >> 20, held_mb = why[0] >> 20, recent_mb = why[1] >> 20, written_mb = why[2] >> 20, superseded_mb = why[3] >> 20, gone_mb = GONE_BYTES.load(Ordering::Relaxed) >> 20, "vulkan: images not used for a while let go of");
    }
}

/// [`make`], for other modules' tests.
#[cfg(test)]
pub(crate) fn make_for_test(gpu: &Gpu, desc: &ResourceDesc) -> Result<Image> {
    make(gpu, desc, 0)
}

fn make(gpu: &Gpu, desc: &ResourceDesc, source: u64) -> Result<Image> {
    super::timing::part(super::timing::Part::Make, || make_timed(gpu, desc, source))
}

fn make_timed(gpu: &Gpu, desc: &ResourceDesc, source: u64) -> Result<Image> {
    let i = make_unready(gpu, desc, source)?;
    super::ahead::record(gpu, |cb| ready(gpu, cb, &i), None)?;
    Ok(i)
}

/// [`make_timed`] but the image's first clear, which the caller records
/// ahead ([`ready`]) before anything uses it.
fn make_unready(gpu: &Gpu, desc: &ResourceDesc, source: u64) -> Result<Image> {
    let format = image_format(desc.format(), desc.flags());
    if format == vk::Format::UNDEFINED {
        bail!("format {} has no Vulkan format", desc.format());
    }
    let (width, height, depth_or_array, _) = desc.size();
    // 0: the full chain (D3D12), as the title's layout of it has.
    let mips = crate::resource::mip_count(desc);
    let (kind, extent, layers) = match desc.dimension() {
        2 => (vk::ImageType::TYPE_1D, vk::Extent3D { width: width as u32, height: 1, depth: 1 }, u32::from(depth_or_array.max(1))),
        4 => (vk::ImageType::TYPE_3D, vk::Extent3D { width: width as u32, height, depth: u32::from(depth_or_array.max(1)) }, 1),
        _ => (vk::ImageType::TYPE_2D, vk::Extent3D { width: width as u32, height: height.max(1), depth: 1 }, u32::from(depth_or_array.max(1))),
    };
    let max_mips = 32 - (extent.width.max(extent.height).max(extent.depth)).leading_zeros();
    let mips = mips.clamp(1, max_mips.max(1));
    let depth = super::formats::is_depth(format);
    // A depth image is only ever viewed in its own format, and a driver
    // keeps one that may be viewed in others uncompressed in the GENERAL
    // layout we use everywhere: no hierarchical depth test (RADV: a
    // texture-compatible HTILE needs an image of one format; run 83,
    // `RADV_DEBUG=nohiz` changed nothing). `XEL_VK_DEPTH_MUTABLE=1`: as
    // before.
    static DEPTH_MUTABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mutable = if depth && !*DEPTH_MUTABLE.get_or_init(|| std::env::var("XEL_VK_DEPTH_MUTABLE").is_ok_and(|v| v == "1")) {
        vk::ImageCreateFlags::empty()
    } else {
        vk::ImageCreateFlags::MUTABLE_FORMAT
    };
    let props = |usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags| {
        // SAFETY: a format query.
        unsafe { gpu.instance.get_physical_device_image_format_properties(gpu.physical, format, kind, vk::ImageTiling::OPTIMAL, usage, flags) }.is_ok()
    };
    let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    // The shape's flags first: the queries below are of the image as made.
    let mut flags = mutable;
    if kind == vk::ImageType::TYPE_2D && layers >= 6 && extent.width == extent.height {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if kind == vk::ImageType::TYPE_3D {
        flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }
    for extra in [
        if depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT },
        vk::ImageUsageFlags::STORAGE,
    ] {
        if props(usage | extra, flags) {
            usage |= extra;
        } else if extended(format, extra) && !mutable.is_empty() {
            // The image's own format cannot be so used, but a view of it in
            // another can: D3D12 writes an sRGB image through a UNORM or
            // R32_UINT view (on RADV only sRGB formats cannot be stored to
            // themselves: test `images_are_written_and_viewed_through_other_formats`).
            // `EXTENDED_USAGE` lets the image be created so, each view then
            // asking only what its format can ([`view_usage`]); as
            // vkd3d-proton. `XEL_VK_EXTENDED=0`: as before.
            let with = flags | vk::ImageCreateFlags::EXTENDED_USAGE;
            if props(usage | extra, with) {
                usage |= extra;
                flags = with;
                super::once(&format!("extended {format:?} {extra:?}"), format_args!("vulkan: {format:?} images are made for {extra:?} through views of other formats"));
            }
        }
    }
    let info = vk::ImageCreateInfo::default()
        .image_type(kind)
        .format(format)
        .extent(extent)
        .mip_levels(mips)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .flags(flags)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let d = &gpu.device;
    // SAFETY: valid create info; memory bound once.
    unsafe {
        let image = d.create_image(&info, None).map_err(|e| anyhow!("vkCreateImage {format:?} {extent:?}: {e}"))?;
        let req = d.get_image_memory_requirements(image);
        let ty = gpu
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .ok_or_else(|| anyhow!("no device memory for an image"))?;
        let place = image_memory(gpu, ty, req.size, req.alignment)?;
        if let Err(e) = d.bind_image_memory(image, place.memory, place.offset) {
            d.destroy_image(image, None);
            free_memory(gpu, place);
            return Err(e.into());
        }
        let source = (source != 0).then_some((source, *desc));
        let i = Image {
            image,
            place,
            format,
            usage,
            extent,
            mips,
            layers,
            kind,
            views: Mutex::new(HashMap::new()),
            desc: *desc,
            twins: std::sync::OnceLock::new(),
            stored: false.into(),
            ready: false.into(),
            source,
            written: false.into(),
            unsent: AtomicBool::new(false),
            print: 0.into(),
            range: std::sync::OnceLock::new(),
            tracked: false.into(),
            fp: 0.into(),
            gpu_fed: false.into(),
            quiet: 0.into(),
            aliased: std::sync::OnceLock::new(),
            due: 0.into(),
            born: u64::MAX.into(),
            used: crate::queue::frames_now().into(),
            superseded: false.into(),
            replaced: false.into(),
            slots: 0.into(),
            printed: 0.into(),
            final_gen: 0.into(),
            released: AtomicBool::new(false),
        };
        Ok(i)
    }
}

fn twins_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_TWINS").map_or(true, |v| v != "0"))
}

/// Makes [`Image::twins`]: the depth plane as `R16_UNORM` (16-bit depth) or
/// `R32_FLOAT`, the stencil plane as `R8_UINT`, of the same shape; holding
/// the image's contents.
fn make_twins(gpu: &Gpu, image: &Image) -> [Option<Arc<Image>>; 2] {
    use vk::Format as F;
    if !twins_on() {
        return [None, None];
    }
    let plane = match image.format {
        F::D16_UNORM | F::D16_UNORM_S8_UINT => 56,
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => 41,
        _ => return [None, None],
    };
    const ALLOW_DEPTH_STENCIL: u32 = 0x2;
    let flags = image.desc.flags() & !ALLOW_DEPTH_STENCIL;
    let one = |dxgi: u32| match make(gpu, &image.desc.with_format(dxgi, flags), 0) {
        Ok(i) => Some(Arc::new(i)),
        Err(e) => {
            tracing::warn!(format = ?image.format, extent = ?image.extent, "vulkan: no twin of a depth image: {e:#}");
            None
        }
    };
    let depth = one(plane);
    let stencil = if depth.is_some() && super::formats::has_stencil(image.format) { one(62) } else { None };
    let twins = [depth, stencil];
    if twins[0].is_some() {
        let _ = super::ahead::record(gpu, |cb| twin_copy(gpu, cb, image, &twins, true, None), None);
    }
    super::once("depth twins", format_args!("vulkan: depth images are read and written by shaders through colour twins"));
    twins
}

/// A buffer the twin copies pass through, of at least `size` bytes (one
/// outgrown stays alive: work in flight may use it).
fn scratch(gpu: &Gpu, size: u64) -> Option<vk::Buffer> {
    static SCRATCH: Mutex<Option<(vk::Buffer, u64)>> = Mutex::new(None);
    let mut s = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((b, have)) = *s
        && have >= size
    {
        return Some(b);
    }
    let want = size.max(64 << 20).next_power_of_two();
    let b = gpu.host_buffer_in(want, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, true).ok()?;
    let buffer = b.buffer;
    *s = Some((buffer, want));
    std::mem::forget(b);
    Some(buffer)
}

/// Copies a depth image's planes into its twins (`to_twins`) or the twins
/// into it, through a buffer (a copy between a depth and a colour image
/// needs `VK_KHR_maintenance8`): of `(mip, first layer, layers)`, or all.
pub(crate) fn twin_copy(gpu: &Gpu, cb: vk::CommandBuffer, image: &Image, twins: &[Option<Arc<Image>>; 2], to_twins: bool, part: Option<(u32, u32, u32)>) {
    use vk::Format as F;
    let depth_bytes = if matches!(image.format, F::D16_UNORM | F::D16_UNORM_S8_UINT) { 2 } else { 4 };
    let planes: Vec<(vk::ImageAspectFlags, &Arc<Image>, u64)> = [(vk::ImageAspectFlags::DEPTH, &twins[0], depth_bytes), (vk::ImageAspectFlags::STENCIL, &twins[1], 1)]
        .into_iter()
        .filter_map(|(a, t, b)| t.as_ref().map(|t| (a, t, b)))
        .collect();
    if planes.is_empty() {
        return;
    }
    let (mips, first, count) = match part {
        Some((m, f, c)) => {
            let m = m.min(image.mips - 1);
            let f = f.min(image.layers - 1);
            (m..m + 1, f, c.clamp(1, image.layers - f))
        }
        None => (0..image.mips, 0, image.layers),
    };
    let mut at = 0u64;
    let mut regions: Vec<(vk::ImageAspectFlags, &Arc<Image>, vk::BufferImageCopy)> = Vec::new();
    for &(aspect, twin, bytes) in &planes {
        for m in mips.clone() {
            let extent = vk::Extent3D { width: (image.extent.width >> m).max(1), height: (image.extent.height >> m).max(1), depth: 1 };
            let r = vk::BufferImageCopy::default()
                .buffer_offset(at)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(m).base_array_layer(first).layer_count(count))
                .image_extent(extent);
            regions.push((aspect, twin, r));
            at += (u64::from(extent.width) * u64::from(extent.height) * u64::from(count) * bytes).next_multiple_of(256);
        }
    }
    let Some(buffer) = scratch(gpu, at) else { return };
    let d = &gpu.device;
    ready(gpu, cb, image);
    for (_, t, _) in &planes {
        ready(gpu, cb, t);
    }
    let colour = |r: &vk::BufferImageCopy| {
        let mut r = *r;
        r.image_subresource.aspect_mask = vk::ImageAspectFlags::COLOR;
        r
    };
    super::record::full_barrier(gpu, cb);
    // SAFETY: recording copies between our GENERAL images and the scratch
    // buffer, each region inside both.
    unsafe {
        for (_, t, r) in &regions {
            if to_twins {
                d.cmd_copy_image_to_buffer(cb, image.image, vk::ImageLayout::GENERAL, buffer, &[*r]);
            } else {
                d.cmd_copy_image_to_buffer(cb, t.image, vk::ImageLayout::GENERAL, buffer, &[colour(r)]);
            }
        }
        super::record::full_barrier(gpu, cb);
        for (_, t, r) in &regions {
            if to_twins {
                d.cmd_copy_buffer_to_image(cb, buffer, t.image, vk::ImageLayout::GENERAL, &[colour(r)]);
            } else {
                d.cmd_copy_buffer_to_image(cb, buffer, image.image, vk::ImageLayout::GENERAL, &[*r]);
            }
        }
    }
    super::record::full_barrier(gpu, cb);
}

/// Images by resource object.
static BY_RESOURCE: Mutex<Option<HashMap<usize, (u64, Arc<Image>)>>> = Mutex::new(None);
/// Images of placed memory by address and shape.
static BY_ADDRESS: Mutex<Option<HashMap<(u64, [u32; 6]), Arc<Image>, std::hash::BuildHasherDefault<Words>>>> = Mutex::new(None);

/// A hash of [`BY_ADDRESS`]'s keys, a multiply a word: looked up under its
/// lock at each first slot write of a texture record in a heap sync (some
/// 10,000 a frame), where SipHash was a third of the look-up.
#[derive(Default)]
struct Words(u64);

impl std::hash::Hasher for Words {
    fn finish(&self) -> u64 {
        // The high bits of the product are the well mixed ones.
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.write_u64(u64::from_le_bytes(c.try_into().expect("8 bytes")));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.write_u64(u64::from_le_bytes(w));
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// Every image by the title memory it stands for and its shape without the
/// format (address, width, height, depth, mips, dimension), with the
/// format's texel size: a placed view and a resource of the same memory
/// (a glyph cache rendered as a target, then read through a view) are one
/// image, so what the GPU wrote is what is read.
/// The mip count is in the key: the console stores a texture's mips
/// smallest first (mip 0 last), so another count puts every mip elsewhere
/// in the same memory.
static BY_MEMORY: Mutex<Option<HashMap<(u64, [u32; 5]), (u32, std::sync::Weak<Image>)>>> = Mutex::new(None);

fn memory_key(address: u64, desc: &ResourceDesc) -> ((u64, [u32; 5]), u32) {
    let s = shape(desc);
    ((address, [s[0], s[1], s[2], s[3], s[5]]), super::formats::element_bytes(s[4]).unwrap_or(0))
}

/// The image already standing for this memory with this shape and texel
/// size, if any.
/// `XEL_VK_ADDR_LOG=<hex>[,<hex>...]`: each image made for, or looked up
/// at, those addresses, with its shape (diagnostics).
fn addr_log(address: u64, desc: &ResourceDesc, what: &str) {
    static WANT: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let want = WANT.get_or_init(|| {
        std::env::var("XEL_VK_ADDR_LOG")
            .unwrap_or_default()
            .split(',')
            .filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
            .collect()
    });
    // `XEL_VK_ADDR_SHAPE=<W>x<H>`: every address with an image of that
    // size, once per address, format and what.
    static SHAPE: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    static SEEN: Mutex<Option<std::collections::HashSet<(u64, [u32; 6], String)>>> = Mutex::new(None);
    let size = SHAPE.get_or_init(|| {
        let v = std::env::var("XEL_VK_ADDR_SHAPE").ok()?;
        let (w, h) = v.split_once('x')?;
        Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
    });
    let s = shape(desc);
    let by_size = size.is_some_and(|(w, h)| s[0] == w && s[1] == h)
        && SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert((address, s, what.to_string()));
    if by_size || want.iter().any(|&w| w == address) {
        tracing::warn!(address = format_args!("{address:#x}"), shape = ?shape(desc), flags = desc.flags(), frame = crate::queue::frames_now(), "vulkan: address log: {what}");
    }
}

fn same_memory(address: u64, desc: &ResourceDesc) -> Option<Arc<Image>> {
    if address == 0 {
        return None;
    }
    addr_log(address, desc, "looked up");
    let (key, bytes) = memory_key(address, desc);
    let g = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let (b, w) = g.as_ref()?.get(&key)?;
    let i = w.upgrade()?;
    if *b == bytes && bytes != 0 {
        return Some(i);
    }
    // Two images of the same memory: what the GPU writes into one the
    // other does not see.
    super::once(
        &format!("alias {address:#x} {bytes}"),
        format_args!(
            "memory at {address:#x} is viewed with another texel size ({bytes} bytes, dxgi {}, shape {:?}; the image there: {b} bytes, dxgi {:?}, {}x{}, written by the GPU: {}): two images",
            desc.format(),
            shape(desc),
            i.dxgi(),
            i.extent.width,
            i.extent.height,
            i.written.load(Ordering::Relaxed)
        ),
    );
    None
}

fn note_memory(address: u64, desc: &ResourceDesc, i: &Arc<Image>) {
    if address == 0 {
        return;
    }
    addr_log(address, desc, "image made for memory");
    let (key, bytes) = memory_key(address, desc);
    let mut g = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(HashMap::new).insert(key, (bytes, Arc::downgrade(i)));
}

#[cfg(test)]
pub(crate) fn shape_for_test(desc: &ResourceDesc) -> [u32; 6] {
    shape(desc)
}

fn shape(desc: &ResourceDesc) -> [u32; 6] {
    let (w, h, d, _) = desc.size();
    [w as u32, h, u32::from(d), crate::resource::mip_count(desc), desc.format(), desc.dimension()]
}

/// The image of texture resource `resource`, made on first use.
pub(crate) fn of_resource(gpu: &Gpu, resource: This) -> Option<Arc<Image>> {
    let (data, desc) = crate::resource::texture_memory(resource)?;
    // The memory and the whole shape: a resource released and another made
    // at the same object address (transient targets: same memory, same
    // width, another format or height) is another image.
    let key = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (data as u64, shape(&desc)).hash(&mut h);
        h.finish()
    };
    let mut all = BY_RESOURCE.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(HashMap::new);
    if let Some((k, i)) = all.get(&(resource as usize))
        && *k == key
    {
        i.touch();
        return Some(i.clone());
    }
    if let Some(i) = same_memory(data as u64, &desc) {
        i.touch();
        all.insert(resource as usize, (key, i.clone()));
        return Some(i);
    }
    match make(gpu, &desc, data as u64) {
        Ok(i) => {
            let i = Arc::new(i);
            all.insert(resource as usize, (key, i.clone()));
            note_memory(data as u64, &desc, &i);
            remember(&i);
            Some(i)
        }
        Err(e) => {
            super::once(&format!("image {}", desc.format()), format_args!("no image for a texture: {e:#}"));
            None
        }
    }
}

/// Whether an image of a texture placed with `key` is in our maps (tests).
#[cfg(test)]
pub(crate) fn in_maps_for_test(key: &(u64, [u32; 6])) -> bool {
    BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(key))
}

/// Lets go of the images of textures placed at `address`, as [`evict`]
/// does of images not used for a while.
#[cfg(test)]
pub(crate) fn let_go_placed(address: u64) {
    if let Some(m) = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.retain(|k, _| k.0 != address);
    }
}

/// The image of a texture placed at `address` with description `desc`.
pub(crate) fn of_placed(gpu: &Gpu, address: u64, desc: &ResourceDesc) -> Option<Arc<Image>> {
    let key = (address, shape(desc));
    let mut all = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(Default::default);
    if let Some(i) = all.get(&key) {
        i.touch();
        return Some(i.clone());
    }
    if let Some(i) = same_memory(address, desc) {
        i.touch();
        all.insert(key, i.clone());
        return Some(i);
    }
    note_made_again(&key);
    // Prepared ahead (`texahead`): taken as if made here.
    if let Some(p) = super::texahead::take(&key) {
        let began = std::time::Instant::now();
        let i = Arc::new(p.image);
        i.touch();
        if let Some(u) = &p.upload {
            take_upload(&i, u);
        }
        all.insert(key, i.clone());
        note_memory(address, desc, &i);
        remember(&i);
        super::timing::part_add(super::timing::Part::AheadTaken, began.elapsed(), 1);
        return Some(i);
    }
    if super::texahead::on() {
        super::timing::part_add(super::timing::Part::AheadMissed, std::time::Duration::ZERO, 1);
    }
    match make(gpu, desc, address) {
        Ok(i) => {
            let i = Arc::new(i);
            all.insert(key, i.clone());
            note_memory(address, desc, &i);
            remember(&i);
            Some(i)
        }
        Err(e) => {
            super::once(&format!("image {}", desc.format()), format_args!("no image for placed memory: {e:#}"));
            None
        }
    }
}

/// The key of placed memory at `address` with `desc` and the bytes an
/// image of it would take, if it may be prepared ahead (`texahead`): a
/// color texture of a console layout, up to 64 MB, that no image stands
/// for yet (by that shape, or by its memory: [`of_placed`] would take that
/// one).
pub(crate) fn preparable(gpu: &Gpu, address: u64, desc: &ResourceDesc) -> Option<(super::texahead::Key, u64)> {
    let _ = gpu;
    if address == 0 {
        return None;
    }
    let format = image_format(desc.format(), desc.flags());
    if format == vk::Format::UNDEFINED || aspect(format) != vk::ImageAspectFlags::COLOR {
        return None;
    }
    let size = crate::resource::texture_layout(desc)?.planes.first()?.layout.size;
    if size == 0 || size > 64 << 20 {
        return None;
    }
    let key = (address, shape(desc));
    if BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(&key)) || same_memory(address, desc).is_some() {
        return None;
    }
    Some((key, size))
}

/// Bytes of the images live.
pub(crate) fn live_bytes() -> u64 {
    LIVE.load(Ordering::Relaxed)
}

/// What images may hold before old ones go.
pub(crate) fn image_budget(gpu: &Gpu) -> u64 {
    budget(gpu)
}

/// Prepares the image of placed memory at `address` with `desc` on a
/// thread of `texahead`'s, as [`of_placed`] and its first [`load`] would
/// make and load it: made (its clear recorded ahead), its memory watched
/// and its write generation taken (as [`check_kernel`]), the GPU's copies
/// into it waited for, read and detiled into staging of its own. The copy
/// is recorded when the lane takes it ([`take_upload`]). Memory the kernel
/// does not track is not read here: the lane's first look-up fingerprints
/// and loads it, as one it made.
pub(crate) fn prepare(gpu: &Gpu, address: u64, desc: &ResourceDesc) -> Option<super::texahead::Prepared> {
    let image = make_unready(gpu, desc, address).ok()?;
    let mut p = super::texahead::Prepared { image, upload: None };
    let staged = load_ahead(gpu, &mut p, desc);
    // Its clear and its copy recorded now, ahead of the next submission
    // (its bytes all in staging), at one go: the image is used only once
    // the lane takes it, in the recording of that submission or a later
    // one; never taken, it goes once the GPU has run them, as any image
    // let go of.
    let image = &p.image;
    let recorded = match staged {
        Some((staged, copies)) => {
            let (buffer, offset, bytes) = (staged.buffer, staged.offset, staged.bytes);
            super::ahead::record_holding(
                gpu,
                |cb| {
                    // On the transfer queue when it covers the new image
                    // (`super::transfer`), else here.
                    let whole = copies.len() as u32 == image.mips * if image.kind == vk::ImageType::TYPE_3D { 1 } else { image.layers };
                    if !(whole && super::transfer::upload_fresh(gpu, image, buffer, offset, &copies, bytes)) {
                        ready(gpu, cb, image);
                        record_copies(gpu, cb, image.image, buffer, offset, copies);
                    }
                },
                Box::new(staged.hold),
            )
        }
        None => super::ahead::record(gpu, |cb| ready(gpu, cb, image), None),
    };
    if recorded.is_err() {
        return None;
    }
    Some(p)
}

/// [`prepare`]'s load of `p`'s image: its memory watched, read and
/// detiled into staging; the staging and the copies, if there is anything
/// to copy (else the lane loads it, if it is to be loaded).
fn load_ahead(gpu: &Gpu, p: &mut super::texahead::Prepared, desc: &ResourceDesc) -> Option<(super::texahead::Staged, Vec<vk::BufferImageCopy>)> {
    let (at, size, _) = range_of(&p.image)?;
    let (generation, _) = written_generation(at, size)?;
    p.image.tracked.store(true, Ordering::Relaxed);
    let texture = crate::resource::texture_layout(desc)?;
    let layout = &texture.planes.first()?.layout;
    settle_gpu_writes(gpu, at, at + size);
    if let Some(w) = watch_of(&p.image) {
        w.arm();
    }
    // Taken before the read: a write between the two makes the lane load
    // it again (never the reverse: bytes newer than the print are only
    // loaded once more).
    let print = quick_print(at, size);
    let (parts, total) = upload_parts(&p.image, layout);
    p.image.print.store(generation, Ordering::Relaxed);
    if total == 0 {
        return None;
    }
    let Some(staged) = super::texahead::stage(gpu, total as u64) else {
        // No staging: the lane loads it.
        p.image.print.store(0, Ordering::Relaxed);
        return None;
    };
    let copies = with_scratch(layout.size as usize, |tiled| {
        read_title(at, tiled);
        // SAFETY: the staging's share of its mapping, ours alone.
        let out = unsafe { std::slice::from_raw_parts_mut(staged.ptr, staged.bytes as usize) };
        detile_parts(&p.image, layout, tiled, &parts, out)
    });
    if copies.is_empty() {
        return None;
    }
    p.upload = Some(super::texahead::Upload { generation, print, read: layout.size });
    Some((staged, copies))
}

/// A fingerprint of samples of `[va, va + size)` (its first and last 256
/// bytes and 64 bytes at every eighth of it) read in one call: what
/// a prepared texture's bytes are checked against when the lane takes it
/// ([`print_of`]'s 66 samples, a call each, cost the lane 30 us a texture;
/// in one call 17 us, a page looked up each). A write it misses is seen
/// by the kernel's tracking at the next poll, as one after the lane's own
/// read. 0 if any of it could not be read (never equal: not taken).
fn quick_print(va: u64, size: u64) -> u64 {
    const SAMPLES: u64 = 8;
    if size == 0 {
        return 0;
    }
    let mut buf = [0u8; 256 + (SAMPLES as usize - 1) * 64 + 256];
    let mut iov: Vec<(u64, usize)> = Vec::with_capacity(SAMPLES as usize + 1);
    iov.push((0, 256usize.min(size as usize)));
    for k in 1..SAMPLES {
        let at = size * k / SAMPLES & !63;
        iov.push((at, 64usize.min(size.saturating_sub(at) as usize)));
    }
    iov.push((size.saturating_sub(256), 256usize.min(size as usize)));
    let mut local = Vec::with_capacity(iov.len());
    let mut remote = Vec::with_capacity(iov.len());
    let mut used = 0usize;
    for &(off, n) in &iov {
        local.push(libc::iovec { iov_base: buf[used..].as_mut_ptr().cast(), iov_len: n });
        remote.push(libc::iovec { iov_base: (va + off) as *mut _, iov_len: n });
        used += n;
    }
    // SAFETY: a read of our own process that fails instead of faulting.
    let n = unsafe { libc::process_vm_readv(libc::getpid(), local.as_ptr(), local.len() as libc::c_ulong, remote.as_ptr(), remote.len() as libc::c_ulong, 0) };
    if n != used as isize {
        return 0;
    }
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
    mix_into(&mut h, &buf[..used]);
    h | 1
}

/// The upload of a prepared image taken by the lane (its copy recorded
/// when it was prepared): unless its memory was written since it was read
/// (its write generation or sampled fingerprint changed); then its first
/// [`load`] loads it again, as one the lane made (that copy after the
/// first).
fn take_upload(image: &Arc<Image>, u: &super::texahead::Upload) {
    let fresh = range_of(image).is_some_and(|(at, size, _)| match written_generation(at, size) {
        Some((g, _)) if g == u.generation => quick_print(at, size) == u.print,
        // Final since it was read (prepared at its view's creation, which
        // comes before the placement's end, `crate::texevents`): the
        // loader had written it all by then and nothing writes it from
        // the placement on, so its sampled fingerprint tells. Loaded for
        // that generation.
        Some((g, _)) if g & crate::streamed::FINAL == crate::streamed::FINAL && quick_print(at, size) == u.print => {
            image.print.store(g, Ordering::Relaxed);
            image.final_gen.store(g, Ordering::Relaxed);
            true
        }
        _ => false,
    });
    if !fresh {
        super::texahead::stale();
        image.print.store(0, Ordering::Relaxed);
        return;
    }
    super::timing::uploaded(u.read);
}

/// Records the first transition of `image` to `GENERAL` (and clears it
/// to zero) if it has not had one.
pub(crate) fn ready(gpu: &Gpu, cb: vk::CommandBuffer, image: &Image) {
    if image.ready.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::NONE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image.image)
        .subresource_range(image.range());
    let barriers = [barrier];
    // SAFETY: recording into `cb`.
    unsafe {
        gpu.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        let range = [image.range()];
        if image.aspect().contains(vk::ImageAspectFlags::COLOR) {
            gpu.device.cmd_clear_color_image(cb, image.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue::default(), &range);
        } else {
            gpu.device.cmd_clear_depth_stencil_image(cb, image.image, vk::ImageLayout::GENERAL, &vk::ClearDepthStencilValue::default(), &range);
        }
    }
    super::record::full_barrier(gpu, cb);
}

/// Images whose contents come from title memory, checked for new contents
/// a few at a time ([`recheck`]).
static LOADED: Mutex<Vec<std::sync::Weak<Image>>> = Mutex::new(Vec::new());

/// Images remembered since the last [`recheck`] (their tracking starts there).
static NEW: Mutex<Vec<std::sync::Weak<Image>>> = Mutex::new(Vec::new());
/// Images the GPU writes (checked by fingerprint once a frame).
static FED: Mutex<Vec<std::sync::Weak<Image>>> = Mutex::new(Vec::new());
/// The images over each kernel watch, by the watch's id.
#[cfg(not(windows))]
static WATCHERS: Mutex<Option<HashMap<usize, Vec<std::sync::Weak<Image>>>>> = Mutex::new(None);

fn remember(i: &Arc<Image>) {
    if i.source.is_some() && i.aspect() == vk::ImageAspectFlags::COLOR {
        LOADED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(i));
        NEW.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(i));
        supersede_under(i);
    }
}

/// `XEL_VK_SUPERSEDE=0`: images over memory a later image stands for are
/// loaded again on every write to it and stay until unused for [`IDLE`]
/// frames, as before.
fn supersede_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_SUPERSEDE").map_or(true, |v| v.trim() != "0"))
}

/// The title memory of the images loaded from it, by where it begins:
/// (end, image) each. With the longest range in it, so the ranges over a
/// span are found from a bounded start.
struct Spans<T> {
    at: std::collections::BTreeMap<u64, Vec<(u64, std::sync::Weak<T>)>>,
    longest: u64,
}

impl<T> Default for Spans<T> {
    fn default() -> Self {
        Spans { at: std::collections::BTreeMap::new(), longest: 0 }
    }
}

impl<T> Spans<T> {
    /// Adds `[start, end)` of `image`, and returns the other images over
    /// any of it (those gone are forgotten on the way).
    #[cfg(test)]
    fn add(&mut self, start: u64, end: u64, image: &Arc<T>) -> Vec<Arc<T>> {
        self.add_at(start, end, image).into_iter().map(|(_, i)| i).collect()
    }

    /// The images over any of `[a, b)` (those gone left out).
    fn over(&self, a: u64, b: u64) -> Vec<Arc<T>> {
        let from = a.saturating_sub(self.longest);
        self.at.range(from..b).flat_map(|(_, list)| list.iter().filter(|(e, _)| *e > a).filter_map(|(_, w)| w.upgrade())).collect()
    }

    /// [`Spans::add`], with where each of the others begins.
    fn add_at(&mut self, start: u64, end: u64, image: &Arc<T>) -> Vec<(u64, Arc<T>)> {
        let mut over = Vec::new();
        let from = start.saturating_sub(self.longest);
        let mut empty = Vec::new();
        for (&s, list) in self.at.range_mut(from..end) {
            list.retain(|(e, w)| match w.upgrade() {
                None => false,
                Some(i) => {
                    if *e > start && !Arc::ptr_eq(&i, image) {
                        over.push((s, i));
                    }
                    true
                }
            });
            if list.is_empty() {
                empty.push(s);
            }
        }
        for s in empty {
            self.at.remove(&s);
        }
        self.longest = self.longest.max(end - start);
        self.at.entry(start).or_default().push((end, Arc::downgrade(image)));
        over
    }
}

static SPANS: Mutex<Option<Spans<Image>>> = Mutex::new(None);

/// A new image loaded from title memory: the images made before over any
/// of that memory, not written by the GPU, are superseded. The title
/// reuses its streaming pool's memory for other textures (BC7 at an
/// address, then BC1 of the same size there, or smaller ones inside a
/// larger one's pages: "viewed with another texel size" in the play
/// runs), and D3D12 holds one placed resource over memory at a time. Each
/// image left over its memory was loaded again at every write the kernel
/// saw there (the other texture's bytes, read in a format not theirs)
/// and, held by stale slots and our maps, kept images over their budget
/// (run play4: 39,000 images, 1 GB uploaded a frame at 4 fps). A
/// superseded image is not loaded in the background ([`recheck`]) and may
/// go at once when only our maps hold it ([`evict`]); looked up again it
/// is an image like any other ([`Image::touch`]), loaded at that use if
/// its memory changed meanwhile ([`load`]).
fn supersede_under(i: &Arc<Image>) {
    let Some((at, size, _)) = range_of(i) else { return };
    if size == 0 {
        return;
    }
    // (Indexed whether or not superseding is on: the images over memory
    // that stops being final are found here, [`lapse_over`].)
    let over = SPANS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Spans::default).add_at(at, at + size, i);
    if !supersede_on() {
        return;
    }
    let mut n = 0u64;
    for (start, o) in over {
        if o.written.load(Ordering::Relaxed) {
            continue;
        }
        if takes_place_of(at, start) {
            o.replaced.store(true, Ordering::Relaxed);
        }
        if !o.superseded.swap(true, Ordering::Relaxed) {
            n += 1;
        }
    }
    if n > 0 {
        static SUPERSEDED: AtomicU64 = AtomicU64::new(0);
        let total = SUPERSEDED.fetch_add(n, Ordering::Relaxed) + n;
        if (total - n).leading_zeros() != total.leading_zeros() {
            tracing::info!(total, "vulkan: images over memory a later image stands for: superseded (XEL_VK_SUPERSEDE=0: as before)");
        }
    }
}

/// The first bytes of a texture in title memory that are its own: the
/// block its smallest levels share (as VIctoria's `Spans`, run 188 there:
/// textures packed so that one's smallest levels lie where another's
/// larger ones would; both are read in the same frame).
const HEAD: u64 = 4096;

/// Whether a texture beginning at `new` takes the place of one beginning
/// at `old` (both over some of the same memory): they begin within
/// [`HEAD`] of each other. One that reaches only into another's larger
/// levels says nothing of whether that one is still read.
fn takes_place_of(new: u64, old: u64) -> bool {
    new.abs_diff(old) < HEAD
}

/// `XEL_VK_SLOT_STALE=0`: slots let go of only for superseded images not
/// looked up for [`IDLE`] frames, every 32 frames, their records read
/// again by the next pass over the heap (and so shown again), as in
/// f0599d3. Else see `heaps::let_go_stale_slots`.
pub(crate) fn slot_stale_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_SLOT_STALE").map_or(true, |v| v.trim() != "0"))
}

/// Frames a replaced image goes unused before the slots showing it are
/// given the null descriptor ([`slot_stale_on`]).
const SLOT_IDLE: u64 = 30;

/// Whether a descriptor slot showing `image` may be given the null
/// descriptor (`heaps::let_go_stale_slots`): at frame `now`, superseded
/// and not looked up for [`IDLE`] frames; with [`slot_stale_on`],
/// replaced ([`Image::replaced`]) and not looked up for [`SLOT_IDLE`].
pub(crate) fn stale_shown(image: &Image, now: u64) -> bool {
    if image.written.load(Ordering::Relaxed) {
        return false;
    }
    let idle = now.saturating_sub(image.used.load(Ordering::Relaxed));
    // Of memory the title gave back (`crate::mips`).
    if image.released.load(Ordering::Relaxed) && idle >= SLOT_IDLE {
        return true;
    }
    if slot_stale_on() {
        image.replaced.load(Ordering::Relaxed) && idle >= SLOT_IDLE
    } else {
        superseded(image) && idle >= IDLE
    }
}

/// Marks `image` superseded (tests of other modules); returns the first
/// frame it counts as stale in ([`stale_shown`]).
#[cfg(test)]
pub(crate) fn supersede_for_test(image: &Image) -> u64 {
    image.superseded.store(true, Ordering::Relaxed);
    image.replaced.store(true, Ordering::Relaxed);
    image.used.load(Ordering::Relaxed) + if slot_stale_on() { SLOT_IDLE } else { IDLE }
}

/// The bytes of device memory `image` holds.
pub(crate) fn bytes_of(image: &Image) -> u64 {
    image.place.size
}

/// Whether `image` is left to its next use ([`supersede_under`]).
fn superseded(image: &Image) -> bool {
    image.superseded.load(Ordering::Relaxed)
}

/// `XEL_VK_SUPERSEDE_SHOWN=0`: a superseded image is not loaded in the
/// background even while a descriptor slot shows it, as in f0599d3.
fn supersede_shown_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_SUPERSEDE_SHOWN").map_or(true, |v| v.trim() != "0"))
}

/// Whether the background checks ([`recheck`]) leave `image` alone:
/// superseded, and (with [`supersede_shown_on`]) shown by no descriptor
/// slot. A slot the title reads by index and never writes again looks
/// nothing up, so an image it shows was never loaded again once a later
/// image over some of its memory superseded it, which may be a texture
/// packed next to it or the same memory viewed with another shape: the
/// title read what it held when superseded for good.
fn left_alone(image: &Image) -> bool {
    superseded(image) && !(supersede_shown_on() && image.slots.load(Ordering::Relaxed) > 0)
}

/// Slots showing `image` now (tests).
#[cfg(test)]
pub(crate) fn slots_showing(image: &Image) -> u32 {
    image.slots.load(Ordering::Relaxed)
}

/// A descriptor slot shows `image` from now on (`+1`) or no longer (`-1`).
pub(crate) fn slot_shows(image: &Image, delta: i32) {
    if delta > 0 {
        image.slots.fetch_add(1, Ordering::Relaxed);
    } else {
        let _ = image.slots.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    }
}

/// Loads images whose title memory changed since the last call: those
/// the kernel saw written (by the watches written, not by looking at every
/// image: tens of thousands while loading, a hundred submissions a frame),
/// and new ones. Once a frame, those the GPU writes (by fingerprint) and
/// `budget` of all of them in turn (for GPU writes to images not yet known
/// to be GPU-fed).
/// Title memory the GPU's copies wrote, by the timeline value of their
/// submission: the textures over it are loaded again once that has run.
/// The title streams texture pages in with GPU copies; seen only by a
/// sampled fingerprint once a frame, pages of them stayed stale (blocks
/// of the wrong picture all over the jail, run 44).
static GPU_WROTE: Mutex<std::collections::VecDeque<(u64, Vec<(u64, u64)>)>> = Mutex::new(std::collections::VecDeque::new());

/// `XEL_VK_GPU_WROTE=0` turns it off.
pub(crate) fn gpu_wrote_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_GPU_WROTE").map_or(true, |v| v != "0"))
}

pub(crate) fn gpu_wrote(value: u64, ranges: Vec<(u64, u64)>) {
    GPU_WROTE.lock().unwrap_or_else(|e| e.into_inner()).push_back((value, ranges));
}

/// The last submission not yet handed to the watches whose writes reach
/// `[start, end)` of title memory, if any.
fn gpu_write_over(start: u64, end: u64) -> Option<u64> {
    let q = GPU_WROTE.lock().unwrap_or_else(|e| e.into_inner());
    q.iter().filter(|(_, ranges)| ranges.iter().any(|&(a, b)| a < end && start < b)).map(|(v, _)| *v).max()
}

/// `XEL_VK_LOAD_WAIT=0`: a texture is read without waiting for the GPU's
/// writes to its memory (as before: read again once they have run).
fn load_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_LOAD_WAIT").map_or(true, |v| v.trim() != "0"))
}

/// Before the CPU reads `[start, end)` of title memory for a texture: the
/// GPU's writes to it that were submitted have run. The read is the one
/// place our CPU side depends on GPU work, so it alone waits: read
/// before, the texture held what was there before the copy until the
/// next recheck after the copy ran (and whatever sampled it meanwhile saw
/// the old picture, or half of the new one). True if it waited.
fn settle_gpu_writes(gpu: &Gpu, start: u64, end: u64) -> bool {
    if !load_waits() {
        return false;
    }
    let Some(value) = gpu_write_over(start, end) else { return false };
    if value == u64::MAX || super::record::completed(gpu) >= value {
        return false;
    }
    super::timing::counted("load waited for gpu writes", 0);
    super::record::wait_for(gpu, value);
    true
}

/// Hands the GPU's writes that have run to the write watches.
fn gpu_writes_done(gpu: &Gpu) {
    let done = super::record::completed(gpu);
    let mut ranges = Vec::new();
    {
        let mut q = GPU_WROTE.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(v, _)| *v <= done) {
            ranges.extend(q.pop_front().expect("front").1);
        }
    }
    if !ranges.is_empty() {
        #[cfg(not(windows))]
        crate::dirty::written(&ranges);
        // Final memory the GPU wrote is final no more.
        let ended: Vec<(u64, u64)> = ranges.iter().copied().filter(|&(a, b)| crate::streamed::written(a, b.saturating_sub(a)) | crate::mips::written(a, b.saturating_sub(a))).collect();
        if !ended.is_empty() {
            lapse_over(&ended);
        }
    }
}

pub(crate) fn recheck(gpu: &Gpu, budget: usize) {
    // The uploads asked for here are filled by the time it returns.
    let _fills = super::ahead::fills();
    // What the scan begun at the last present found, before it is used.
    #[cfg(not(windows))]
    crate::dirty::settle();
    gpu_writes_done(gpu);
    let kernel = super::timing::part_guard(super::timing::Part::KernelCheck);
    #[cfg(not(windows))]
    drop_final_watches(gpu);
    let check = |i: &Arc<Image>| {
        if i.written.load(Ordering::Relaxed) || left_alone(i) {
            return;
        }
        // (Also those the GPU writes: a write the kernel saw is loaded at
        // once, whenever their next fingerprint is due.)
        check_kernel(gpu, i);
    };
    let new = std::mem::take(&mut *NEW.lock().unwrap_or_else(|e| e.into_inner()));
    for i in new.iter().filter_map(std::sync::Weak::upgrade) {
        check(&i);
        // Pages mapped at another address too: fingerprinted once a frame
        // from the start, as an image the GPU writes, the kernel's tracking
        // of this address seeing none of the writes through the other.
        if let Some((at, size, desc)) = range_of(&i)
            && aliased(&i, at, size, &desc)
            && !i.gpu_fed.swap(true, Ordering::Relaxed)
        {
            fed_checked(&i, crate::queue::frames_now(), true);
            FED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&i));
        }
        // Final (placed, `crate::streamed`): not watched until that ends
        // (and not fingerprinted: [`is_final`] keeps it out of `FED`'s
        // checks, where one mapped twice is listed for after that).
        if is_final(&i) {
            continue;
        }
        // From now on looked at when the kernel sees its memory written.
        #[cfg(not(windows))]
        if let Some((at, size, _)) = range_of(&i)
            && let Some((_, watch)) = written_generation(at, size)
        {
            WATCHERS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().entry(watch).or_default().push(Arc::downgrade(&i));
        }
    }
    #[cfg(not(windows))]
    {
        let changed = crate::dirty::changed();
        if !changed.is_empty() {
            let images: Vec<Arc<Image>> = {
                let watchers = WATCHERS.lock().unwrap_or_else(|e| e.into_inner());
                let Some(map) = watchers.as_ref() else { return };
                changed.iter().filter_map(|w| map.get(&w.id())).flatten().filter_map(std::sync::Weak::upgrade).collect()
            };
            for i in &images {
                check(i);
            }
        }
    }
    drop(kernel);
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::queue::frames_now();
    if FRAME.swap(frame, Ordering::Relaxed) == frame {
        return;
    }
    // Once a frame from here.
    let _prints = super::timing::part_guard(super::timing::Part::Fingerprint);
    let fed: Vec<Arc<Image>> = {
        let mut fed = FED.lock().unwrap_or_else(|e| e.into_inner());
        fed.retain(|w| w.strong_count() > 0);
        fed.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    // The most recently shown first: the budget below ran out on a
    // backlog of thousands of small aliased textures flagged when the intro
    // began, before reaching the video's planes, made last (green at its
    // start, run movie6).
    let mut fed = fed;
    fed.sort_by_key(|i| std::cmp::Reverse(i.used.load(Ordering::Relaxed)));
    let mut bytes = 0u64;
    // Those no slot was given for [`FED_USED_WITHIN`] frames are left to
    // their next look-up ([`load`] fingerprints them then): in the world
    // scene the title's render-size targets of frame 38 (five, 60-76 MB)
    // were read and loaded again every frame, 2,000 frames after anything
    // last showed them (runs 72-74: 110 to 75 ms a frame, the same
    // picture). `XEL_VK_FED_USED=<frames>` (0: all of them, as before).
    static USED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let used_within = *USED.get_or_init(|| match std::env::var("XEL_VK_FED_USED").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(0) => None,
        Some(n) => Some(n),
        None => Some(FED_USED_WITHIN),
    });
    // Chosen first, then fingerprinted at once ([`check_prints`]): which
    // are due does not depend on the others' fingerprints.
    let mut chosen: Vec<Arc<Image>> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for i in &fed {
        if !fed_due(i, frame) || left_alone(i) || is_final(i) {
            continue;
        }
        if used_within.is_some_and(|n| i.used.load(Ordering::Relaxed) + n < frame) {
            continue;
        }
        // (Listed twice, it was no longer due the second time.)
        if !seen.insert(Arc::as_ptr(i) as usize) {
            continue;
        }
        bytes += i.range.get().copied().flatten().map_or(0, |(_, n)| n);
        chosen.push(i.clone());
        if bytes > 64 << 20 {
            break;
        }
    }
    check_prints(gpu, &chosen);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (some, counts) = {
        let mut all = LOADED.lock().unwrap_or_else(|e| e.into_inner());
        // Let go of the images gone, now and then.
        if frame % 64 == 0 {
            all.retain(|w| w.strong_count() > 0);
        }

        let n = all.len();
        let start = NEXT.fetch_add(budget as u64, Ordering::Relaxed) as usize;
        let some: Vec<Arc<Image>> = if n == 0 { Vec::new() } else { (0..budget.min(n)).filter_map(|k| all[(start + k) % n].upgrade()).collect() };
        (some, n)
    };
    let mut bytes = 0u64;
    let mut chosen: Vec<(Arc<Image>, bool)> = Vec::new();
    for i in &some {
        if i.written.load(Ordering::Relaxed) || left_alone(i) || is_final(i) {
            continue;
        }
        bytes += i.range.get().copied().flatten().map_or(0, |(_, n)| n.min(WHOLE));
        chosen.push((i.clone(), i.gpu_fed.load(Ordering::Relaxed)));
        if bytes > 16 << 20 {
            break;
        }
    }
    check_prints(gpu, &chosen.iter().map(|c| c.0.clone()).collect::<Vec<_>>());
    for (i, was) in &chosen {
        if !was && i.gpu_fed.load(Ordering::Relaxed) {
            FED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(i));
        }
    }
    #[cfg(not(windows))]
    if frame % 64 == 32 {
        prune_watches();
    }
    count_tracking(counts, fed.len());
}

/// `XEL_VK_PRUNE_WATCHES=0`: the kernel's watches of texture memory, and
/// what they scan, stay for the run once made, as before.
#[cfg(not(windows))]
fn prune_watches_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_PRUNE_WATCHES").map_or(true, |v| v.trim() != "0"))
}

/// Watches over which no image was listed at the last [`prune_watches`].
#[cfg(not(windows))]
static UNWATCHED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// Lets go of what watched the memory of images gone: their entries in
/// [`WATCHERS`], the watches no image is over any more ([`TRACKED`] held
/// them for the run: 400,000 listed after 15 minutes of play, run play4),
/// and the spans the kernel scanned for them ([`crate::dirty::prune`]).
/// A watch goes at the second call to find no image over it in a row:
/// an image whose watch was just made is listed over it a moment later
/// ([`recheck`]). An image looked up after its watch went gets a new one,
/// of another generation: loaded again ([`check_kernel`]).
#[cfg(not(windows))]
fn prune_watches() {
    if !prune_watches_on() {
        return;
    }
    let mut watchers = WATCHERS.lock().unwrap_or_else(|e| e.into_inner());
    let map = watchers.get_or_insert_default();
    map.retain(|_, images| {
        images.retain(|w| w.strong_count() > 0);
        !images.is_empty()
    });
    let mut unwatched = UNWATCHED.lock().unwrap_or_else(|e| e.into_inner());
    let before = unwatched.take().unwrap_or_default();
    let mut now = std::collections::HashSet::new();
    let mut tracked = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
    let had = tracked.len();
    tracked.retain(|_, w| {
        let id = w.id();
        if map.contains_key(&id) {
            return true;
        }
        if before.contains(&id) {
            return false;
        }
        now.insert(id);
        true
    });
    let gone = had - tracked.len();
    *unwatched = Some(now);
    drop((tracked, unwatched, watchers));
    if gone > 0 {
        let (before, after) = crate::dirty::prune();
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed);
        if n < 4 || n.is_power_of_two() {
            tracing::info!(watches_gone = gone, pages_scanned_before = before, pages_scanned_now = after, "vulkan: watches of texture memory no image is over let go of (XEL_VK_PRUNE_WATCHES=0: as before)");
        }
    }
}

/// Says once a minute how many loaded textures the kernel tracks and how
/// many are fingerprinted.
fn count_tracking(loaded: usize, gpu_fed: usize) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(60)) {
        *last = Some(std::time::Instant::now());
        #[cfg(not(windows))]
        let watched = WATCHERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.values().map(Vec::len).sum::<usize>());
        #[cfg(windows)]
        let watched = 0;
        tracing::info!(loaded, watched, gpu_fed, "textures loaded from title memory: all / tracked by the kernel / written by the GPU");
    }
}

/// Bytes of title memory at `va`, zero where it cannot be read (not
/// committed yet).
fn read_title(va: u64, out: &mut [u8]) {
    const CHUNK: usize = 1 << 16;
    for (k, part) in out.chunks_mut(CHUNK).enumerate() {
        if !crate::host::read_into((va as usize + k * CHUNK) as *const u8, part) {
            part.fill(0);
        }
    }
}

/// Title memory ranges of textures the kernel tracks writes to, by
/// (start, end): images over the same range share the watch, and compare
/// its generation with the one they last loaded. Watches may share pages
/// (textures packed together, aliases of other sizes): [`crate::dirty`]
/// hands each its own writes.
#[cfg(not(windows))]
static TRACKED: Mutex<std::collections::BTreeMap<(u64, u64), std::sync::Arc<crate::dirty::Watch>>> = Mutex::new(std::collections::BTreeMap::new());

/// What [`load`] compares in place of a fingerprint when the kernel tracks
/// the memory: the range's write generation as of the last
/// [`crate::dirty::poll`] (top bit set, so it never equals a fingerprint
/// or the 0 of an image never loaded). `None`: not tracked, fingerprint it.
fn written_generation(va: u64, size: u64) -> Option<(u64, usize)> {
    #[cfg(windows)]
    return None;
    #[cfg(not(windows))]
    {
        // Final from its placement (`crate::streamed`): not watched.
        if let Some(g) = final_over(va, size) {
            return Some((g, 0));
        }
        crate::dirty::available().ok()?;
        let mut all = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = all.get(&(va, va + size)) {
            return Some((w.generation() | 1 << 63, w.id()));
        }
        // Tracked from before the first read of it.
        let w = crate::dirty::watch_lazy(va, size)?;
        let g = w.generation();
        let id = w.id();
        all.insert((va, va + size), w);
        Some((g | 1 << 63, id))
    }
}

/// The kernel's watch of `image`'s memory, if it has one: armed
/// ([`crate::dirty::Watch::arm`]) before its bytes are read for an upload.
fn watch_of(image: &Image) -> Option<std::sync::Arc<crate::dirty::Watch>> {
    #[cfg(windows)]
    return None;
    #[cfg(not(windows))]
    {
        let (at, size, _) = range_of(image)?;
        TRACKED.lock().unwrap_or_else(|e| e.into_inner()).get(&(at, at + size)).cloned()
    }
}

/// Textures up to this size are fingerprinted whole; larger ones by samples.
const WHOLE: u64 = 32 << 20;

/// A fingerprint of `size` bytes at `va`: every byte for textures up to
/// [`WHOLE`] (a title adds glyphs to a font atlas a few at a time), else
/// 64 samples of 64 bytes spread over it and its first and last 256.
fn fingerprint(va: u64, size: u64) -> u64 {
    print_of(va, size, true)
}

/// A fingerprint of `size` bytes at `va`: every byte when `whole` and the
/// texture is at most [`WHOLE`], else samples (64 of 64 bytes, and the
/// first and last 256).
/// Mixes `bytes` into `h`, 8 at a time (the last ones padded with 0s).
fn mix_into(h: &mut u64, bytes: &[u8]) {
    const P: u64 = 0x0100_0000_01b3;
    // Four words at a time, each into a state of its own, while there are
    // 32 bytes: one state's multiply waited for the one before (the
    // fingerprints of a frame, 80 MB, went no faster than that chain).
    // Every step is one-to-one in its word, so a changed byte still
    // changes the result.
    let mut blocks = bytes.chunks_exact(32);
    if blocks.len() > 0 {
        let mut s = [*h, *h ^ 0x9e37_79b9_7f4a_7c15, h.rotate_left(21) ^ 0xc2b2_ae3d_27d4_eb4f, h.rotate_left(42) ^ 0x1656_67b1_9e37_79f9];
        for b in &mut blocks {
            for (k, s) in s.iter_mut().enumerate() {
                let w = u64::from_le_bytes(b[k * 8..k * 8 + 8].try_into().expect("8 bytes"));
                *s = (*s ^ w).wrapping_mul(P).rotate_left(29);
            }
        }
        for s in s {
            *h = (*h ^ s).wrapping_mul(P).rotate_left(29);
        }
    }
    let mut words = blocks.remainder().chunks_exact(8);
    for c in &mut words {
        let w = u64::from_le_bytes(c.try_into().expect("8 bytes"));
        *h = (*h ^ w).wrapping_mul(P).rotate_left(29);
    }
    let rest = words.remainder();
    if !rest.is_empty() {
        let mut w = [0u8; 8];
        w[..rest.len()].copy_from_slice(rest);
        *h = (*h ^ u64::from_le_bytes(w)).wrapping_mul(P).rotate_left(29);
    }
}

/// Bytes from which a whole fingerprint is taken in parts at once.
const PRINT_PARTS_FROM: u64 = 1 << 20;
/// How many parts.
const PRINT_PARTS: u64 = 4;

/// Bytes of fingerprinting a worker thread is handed at once, at least.
const PRINTS_AT_ONCE: u64 = 512 << 10;

/// The fingerprint of the `n` bytes at `at`, read as they are now.
fn part_print(at: u64, n: u64) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
    // (This thread's scratch: a fresh zeroed allocation for each, 80 MB of
    // them a frame, cost as much as the reading.)
    with_scratch(n as usize, |buf| {
        read_title(at, buf);
        mix_into(&mut h, buf);
    });
    h
}

/// The parts (address, bytes) a whole fingerprint of `[va, va + size)` is
/// taken in: one, or [`PRINT_PARTS`] from [`PRINT_PARTS_FROM`] bytes.
fn print_parts(va: u64, size: u64) -> Vec<(u64, u64)> {
    if size < PRINT_PARTS_FROM {
        return vec![(va, size)];
    }
    let each = size.div_ceil(PRINT_PARTS).next_multiple_of(8);
    (0..PRINT_PARTS).map(|k| (k * each, (size.min((k + 1) * each)).saturating_sub(k * each))).filter(|&(_, n)| n > 0).map(|(off, n)| (va + off, n)).collect()
}

/// The whole fingerprint of `size` bytes whose parts ([`print_parts`])
/// have the fingerprints `parts`.
fn print_of_parts(size: u64, parts: &[u64]) -> u64 {
    if size < PRINT_PARTS_FROM {
        return parts[0];
    }
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
    for p in parts {
        h = (h ^ p).wrapping_mul(0x0100_0000_01b3).rotate_left(29);
    }
    h
}

/// The fingerprint of `[va, va + size)` taken whole, in [`PRINT_PARTS`]
/// parts at once when large (each part's own, mixed in order), on the
/// worker threads (it started as many threads of its own each time).
fn whole_print(va: u64, size: u64) -> u64 {
    let parts = print_parts(va, size);
    let prints = if parts.len() == 1 {
        vec![part_print(parts[0].0, parts[0].1)]
    } else {
        super::workers::map(parts.len(), move |k| part_print(parts[k].0, parts[k].1))
    };
    print_of_parts(size, &prints)
}

/// [`print_of`] (whole) of each of `ranges` (address, bytes), their parts
/// taken on the worker threads at once: what [`recheck`] fingerprints once
/// a frame, up to 80 MB, was read and mixed on the submitting thread one
/// texture after the other (15-18 ms of a frame while a scene streams in).
/// Each is the print [`print_of`] gives of the same bytes.
fn prints_of(ranges: &[(u64, u64)]) -> Vec<u64> {
    // (range, first task, tasks); no tasks: by samples, taken here.
    let mut tasks = Vec::new();
    let spans: Vec<(usize, usize)> = ranges
        .iter()
        .map(|&(va, size)| {
            let first = tasks.len();
            if size <= WHOLE {
                tasks.extend(print_parts(va, size));
            }
            (first, tasks.len() - first)
        })
        .collect();
    // Handed out some [`PRINTS_AT_ONCE`] bytes at a time: thousands of
    // 4 KiB textures one by one would cost more in the handing out.
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    let (mut from, mut bytes) = (0, 0u64);
    for (k, t) in tasks.iter().enumerate() {
        bytes += t.1;
        if bytes >= PRINTS_AT_ONCE || k + 1 == tasks.len() {
            jobs.push((from, k + 1));
            (from, bytes) = (k + 1, 0);
        }
    }
    let n = jobs.len();
    let prints: Vec<u64> = super::workers::map(n, move |j| tasks[jobs[j].0..jobs[j].1].iter().map(|t| part_print(t.0, t.1)).collect::<Vec<u64>>()).into_iter().flatten().collect();
    ranges
        .iter()
        .zip(spans)
        .map(|(&(va, size), (first, n))| if n == 0 { print_of(va, size, true) } else { print_of_parts(size, &prints[first..first + n]) | 1 })
        .collect()
}

fn print_of(va: u64, size: u64, whole: bool) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut mix = |bytes: &[u8]| mix_into(&mut h, bytes);
    if whole && size <= WHOLE {
        // Never 0 (that is "not loaded").
        return whole_print(va, size) | 1;
    } else {
        let mut buf = [0u8; 256];
        let mut at = |offset: u64, n: usize| {
            let n = n.min((size.saturating_sub(offset)) as usize);
            read_title(va + offset, &mut buf[..n]);
            mix(&buf[..n]);
        };
        at(0, 256);
        for k in 1..64 {
            at(size * k / 64 & !63, 64);
        }
        at(size.saturating_sub(256), 256);
    }
    // Never 0 (that is "not loaded").
    h | 1
}

/// A descriptor slot shows `image` again through a view made before: what
/// [`super::record::texture_view`] does besides making the view (it counts
/// as used; unordered access is the GPU's writing, else it is loaded if
/// its memory changed).
pub(crate) fn shown(gpu: &Gpu, image: &Image, unordered: bool) {
    image.touch();
    if unordered {
        image.mark_written();
    } else {
        load(gpu, image);
    }
}

/// Loads the image from its title memory when that changed since the last
/// load: every mip of every slice detiled into a staging buffer, copied in.
pub(crate) fn load(gpu: &Gpu, image: &Image) {
    if check_final(gpu, image) {
        return;
    }
    let tracked = check_kernel(gpu, image);
    let frame = crate::queue::frames_now();
    if image.gpu_fed.load(Ordering::Relaxed) {
        if fed_due(image, frame) {
            check_print(gpu, image);
        }
    } else if !tracked && print_due(image, frame) {
        check_print(gpu, image);
    }
}

/// `XEL_VK_PRINT_ONCE=0`: an image the kernel does not track is
/// fingerprinted whole at every use, as before. Else once a frame: such an
/// image (pages mapped at another address too, "fingerprinted, not
/// tracked by the kernel") is shown by the first slot write of its record
/// in each of some 30 heap syncs a frame, and each fingerprint reads all
/// of it (MBs): "~slot shown" 7-8 ms a frame in the gunfights of run
/// play5 (11:13-11:14), against 0.3 elsewhere.
fn print_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_PRINT_ONCE").map_or(true, |v| v.trim() != "0"))
}

/// Whether an untracked image's fingerprint at a use is due in `frame`
/// (and if so, it is taken now: [`print_once`]).
fn print_due(image: &Image, frame: u64) -> bool {
    !print_once() || image.printed.swap(frame + 1, Ordering::Relaxed) != frame + 1
}

/// Frames since its last look-up after which an image the GPU writes is
/// no longer fingerprinted at each frame (but at its next look-up).
const FED_USED_WITHIN: u64 = 60;

/// Frames between the fingerprints of an image the GPU writes, at most.
const FED_EVERY_MOST: u32 = 32;

/// Whether the next fingerprint of `image` (one the GPU writes) is due in
/// `frame`.
fn fed_due(image: &Image, frame: u64) -> bool {
    frame >= image.due.load(Ordering::Relaxed)
}

/// Frames to the next fingerprint after `quiet` in a row found no change.
/// `XEL_VK_FED_BACKOFF=0`: every frame, however long it stayed the same.
fn fed_every(quiet: u32) -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XEL_VK_FED_BACKOFF").map_or(true, |v| v != "0")) {
        return 1;
    }
    1u32.checked_shl(quiet).unwrap_or(FED_EVERY_MOST).min(FED_EVERY_MOST)
}

/// A fingerprint of `image` (one the GPU writes) was taken in `frame`:
/// the next is due the frame after if it had `changed`, else after twice
/// as many frames as the last time, up to [`FED_EVERY_MOST`].
fn fed_checked(image: &Image, frame: u64, changed: bool) {
    let every = if changed {
        image.quiet.store(0, Ordering::Relaxed);
        1
    } else {
        fed_every(image.quiet.fetch_add(1, Ordering::Relaxed).saturating_add(1))
    };
    image.due.store(frame + u64::from(every), Ordering::Relaxed);
}

/// The title memory `image` loads from, worked out once (`None`: none).
fn range_of(image: &Image) -> Option<(u64, u64, ResourceDesc)> {
    let (va, desc) = image.source?;
    if image.written.load(Ordering::Relaxed) || image.aspect() != vk::ImageAspectFlags::COLOR {
        return None;
    }
    let range = *image.range.get_or_init(|| match crate::resource::texture_layout(&desc) {
        Some(t) => t.planes.first().map(|p| (va + p.offset, p.layout.size)),
        None => {
            super::once(&format!("layout {}", desc.format()), format_args!("no console layout for a texture of format {}: it is not loaded", desc.format()));
            None
        }
    });
    range.map(|(at, size)| (at, size, desc))
}

/// With `XEL_VK_COUNTS=1` (diagnostics): how much of what an upload reads
/// differs from what the last upload of the same memory read, counted by
/// the share of 4 KiB pages changed ("upload again, pages changed %").
fn count_same_pages(at: u64, size: u64) {
    if !super::timing::counts_on() || size == 0 || size > 64 << 20 {
        return;
    }
    static PRINTS: Mutex<Option<HashMap<(u64, u64), Vec<u64>>>> = Mutex::new(None);
    let mut bytes = vec![0u8; size as usize];
    read_title(at, &mut bytes);
    let now: Vec<u64> = bytes
        .chunks(4096)
        .map(|c| {
            let mut h = 0x9e37_79b9_7f4a_7c15u64;
            mix_into(&mut h, c);
            h
        })
        .collect();
    let mut all = PRINTS.lock().unwrap_or_else(|e| e.into_inner());
    match all.get_or_insert_default().insert((at, size), now.clone()) {
        None => super::timing::counted("upload first", 0),
        Some(old) => {
            let changed = old.iter().zip(&now).filter(|(a, b)| a != b).count();
            let percent = (changed * 100).div_ceil(now.len().max(1)) as u32;
            let bucket = match percent {
                0 => 0,
                1..=10 => 10,
                11..=50 => 50,
                51..=99 => 99,
                _ => 100,
            };
            super::timing::counted("upload again, pages changed %", bucket);
        }
    }
}

fn upload_now(gpu: &Gpu, image: &Image, desc: &ResourceDesc) {
    let Some((va, _)) = image.source else { return };
    let Some(texture) = crate::resource::texture_layout(desc) else { return };
    let Some(plane) = texture.planes.first() else { return };
    settle_gpu_writes(gpu, va + plane.offset, va + plane.offset + plane.layout.size);
    count_same_pages(va + plane.offset, plane.layout.size);
    if let Err(e) = upload(gpu, image, va + plane.offset, &plane.layout) {
        super::once(&format!("upload {}", desc.format()), format_args!("a texture upload failed: {e:#}"));
    }
}

/// `XEL_VK_UPLOADS=<frame>`: the uploads from that frame on (the first
/// 400), each with its texture and why (diagnostics).
fn say_upload(image: &Image, at: u64, size: u64, desc: &ResourceDesc, why: &str) {
    static FROM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(from) = *FROM.get_or_init(|| std::env::var("XEL_VK_UPLOADS").ok().and_then(|v| v.trim().parse().ok())) else { return };
    let frame = crate::queue::frames_now();
    if frame < from || SAID.fetch_add(1, Ordering::Relaxed) >= 400 {
        return;
    }
    let (w, h, d, mips) = desc.size();
    tracing::info!(frame, format = desc.format(), w, h, d, mips, bytes = size, address = format_args!("{at:#x}"), fed = image.gpu_fed.load(Ordering::Relaxed), used = image.used.load(Ordering::Relaxed), "an upload: {why}");
    if size >= 1 << 20 && SAID.load(Ordering::Relaxed) < 60 {
        // The other images over its memory, and the GPU's copies into it.
        for other in all_of_resources() {
            let Some((va, od)) = other.source else { continue };
            let bytes = crate::resource::texture_layout(&od).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0);
            if std::ptr::eq(&*other, image) || va >= at + size || va + bytes.max(1) <= at {
                continue;
            }
            let (w, h, _, mips) = od.size();
            tracing::info!(format = od.format(), w, h, mips, address = format_args!("{va:#x}"), bytes, written = other.written.load(Ordering::Relaxed), used = other.used.load(Ordering::Relaxed), "  another image over its memory");
        }
        let copies = COPIED.lock().unwrap_or_else(|e| e.into_inner());
        for &(dst, len, f) in copies.iter().filter(|&&(dst, len, _)| dst < at + size && dst + len > at) {
            tracing::info!(dst = format_args!("{dst:#x}"), len, frame = f, "  a GPU memory copy into it");
        }
    }
}

/// The GPU's last memory copies: (destination, bytes, frame), for
/// [`say_upload`].
static COPIED: Mutex<std::collections::VecDeque<(u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());

/// Notes a GPU memory copy (`XEL_VK_UPLOADS`, diagnostics).
pub(crate) fn note_copy(dst: u64, len: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("XEL_VK_UPLOADS").is_some()) {
        return;
    }
    let mut c = COPIED.lock().unwrap_or_else(|e| e.into_inner());
    if c.len() >= 4096 {
        c.pop_front();
    }
    c.push_back((dst, len, crate::queue::frames_now()));
}

/// The generation of the final ranges `[at, at + size)` lies in: a
/// streamed chunk's placement (`crate::streamed`) or a mip level set's
/// swap-in (`crate::mips`).
fn final_over(at: u64, size: u64) -> Option<u64> {
    crate::streamed::final_over(at, size).or_else(|| crate::mips::final_over(at, size))
}

/// Images of memory the title gave back (`crate::mips::released`), still
/// held by slots: those slots are let go of ([`stale_shown`]) at a pass
/// over them every few frames while any is, under the budget too.
static RELEASED: Mutex<Vec<std::sync::Weak<Image>>> = Mutex::new(Vec::new());

/// Lets go of the images over mip memory the title released since the
/// last call (`crate::mips::take_released`): out of our maps (a texture
/// later at that memory is a new image) and of the textures prepared
/// ahead; marked released, so slots showing them give them up once they
/// are not looked up ([`stale_shown`]); their device memory goes with the
/// last of those, after the work that used them ([`collect`]).
fn let_go_released(gpu: &Gpu) {
    let ranges = crate::mips::take_released();
    let mut going: Vec<Arc<Image>> = Vec::new();
    if !ranges.is_empty() {
        {
            let spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(spans) = spans.as_ref() {
                for &(a, b) in &ranges {
                    // Only the images wholly in the released range: the
                    // texture's own.
                    going.extend(spans.over(a, b).into_iter().filter(|i| range_of(i).is_some_and(|(at, size, _)| at >= a && at + size <= b)));
                }
            }
        }
        going.sort_by_key(|i| Arc::as_ptr(i) as usize);
        going.dedup_by(|x, y| Arc::ptr_eq(x, y));
        for &(a, b) in &ranges {
            super::texahead::forget_over(a, b);
        }
    }
    if !going.is_empty() {
        let ptrs: std::collections::HashSet<*const Image> = going.iter().map(Arc::as_ptr).collect();
        {
            let mut by_resource = BY_RESOURCE.lock().unwrap_or_else(|e| e.into_inner());
            let mut by_address = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = by_resource.as_mut() {
                m.retain(|_, (_, i)| !ptrs.contains(&Arc::as_ptr(i)));
            }
            if let Some(m) = by_address.as_mut() {
                m.retain(|_, i| !ptrs.contains(&Arc::as_ptr(i)));
            }
        }
        if let Some(m) = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            m.retain(|_, (_, w)| w.upgrade().is_none_or(|i| !ptrs.contains(&Arc::as_ptr(&i))));
        }
        let bytes: u64 = going.iter().map(|i| i.place.size).sum();
        crate::mips::let_go(going.len() as u64, bytes);
        let mut released = RELEASED.lock().unwrap_or_else(|e| e.into_inner());
        for i in &going {
            i.released.store(true, Ordering::Relaxed);
            released.push(Arc::downgrade(i));
        }
    }
    drop(going);
    // Slots still showing released images: a pass over them now and then.
    let now = crate::queue::frames_now();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if now < NEXT.load(Ordering::Relaxed) {
        return;
    }
    let held = {
        let mut released = RELEASED.lock().unwrap_or_else(|e| e.into_inner());
        released.retain(|w| w.strong_count() > 0);
        !released.is_empty()
    };
    if held {
        NEXT.store(now + slot_pass_every(), Ordering::Relaxed);
        let _ = gpu;
        super::heaps::let_go_stale_slots(now);
    }
}

/// The generation of the final ranges `image`'s memory lies in
/// (`crate::streamed`), noted in the image; `None` if it is not final. An
/// image whose memory stopped being final since it was last looked at
/// (released, or written by us or the GPU) is loaded at this look as one
/// never loaded, then watched or fingerprinted as before.
fn final_now(image: &Image) -> Option<u64> {
    if !crate::streamed::active() && !crate::mips::active() {
        return None;
    }
    let (at, size, _) = range_of(image)?;
    match final_over(at, size) {
        Some(g) => {
            image.final_gen.store(g, Ordering::Relaxed);
            Some(g)
        }
        None => {
            if image.final_gen.swap(0, Ordering::Relaxed) != 0 {
                crate::streamed::lapsed();
                image.print.store(0, Ordering::Relaxed);
                image.fp.store(0, Ordering::Relaxed);
            }
            None
        }
    }
}

/// Whether `image` was final when last looked at: the background checks
/// leave it alone (its bytes do not change before a release, and a look-up
/// after one finds that out, [`final_now`]).
fn is_final(image: &Image) -> bool {
    image.final_gen.load(Ordering::Relaxed) != 0
}

/// Loads `image` once for the generation of the final ranges its memory
/// lies in (`crate::streamed`): true if it is final (nothing else to do).
fn check_final(gpu: &Gpu, image: &Image) -> bool {
    let Some(g) = final_now(image) else { return false };
    if image.print.swap(g, Ordering::Relaxed) != g {
        if let Some((at, size, desc)) = range_of(image) {
            say_upload(image, at, size, &desc, "placed (final from now on)");
            upload_now(gpu, image, &desc);
            crate::streamed::uploaded_once();
        }
        image.fp.store(0, Ordering::Relaxed);
    } else {
        crate::streamed::read_avoided(image.range.get().copied().flatten().map_or(0, |(_, n)| n));
    }
    true
}

/// Drops the kernel's watches of texture memory made final since the last
/// call (`crate::streamed::take_placed`): the images over each are
/// checked once more (loaded for the final generation, as a write the
/// watch saw might not have been looked at yet), and the watch goes with
/// its spans at the next prune.
#[cfg(not(windows))]
fn drop_final_watches(gpu: &Gpu) {
    static DROPPED: AtomicU64 = AtomicU64::new(0);
    // One at a time: a caller returns with the watches of every range
    // made final before its call dropped, whoever took them.
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut placed = crate::streamed::take_placed();
    placed.extend(crate::mips::take_placed());
    let mut images: Vec<Arc<Image>> = Vec::new();
    if !placed.is_empty() {
        let mut ids = Vec::new();
        {
            let mut tracked = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
            for &(a, b) in &placed {
                let inside: Vec<(u64, u64)> = tracked.range((a, a)..(b, b)).filter(|((_, e), _)| *e <= b).map(|(k, _)| *k).collect();
                for k in inside {
                    if let Some(w) = tracked.remove(&k) {
                        ids.push(w.id());
                    }
                }
            }
        }
        if !ids.is_empty() {
            crate::streamed::watches_dropped(ids.len() as u64);
            DROPPED.fetch_add(ids.len() as u64, Ordering::Relaxed);
            let mut watchers = WATCHERS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(map) = watchers.as_mut() {
                for id in ids {
                    images.extend(map.remove(&id).into_iter().flatten().filter_map(|w| w.upgrade()));
                }
            }
        }
    }
    for i in &images {
        if !i.written.load(Ordering::Relaxed) {
            check_final(gpu, i);
        }
    }
    // The spans no watch is over any more, let go of now and then.
    let frame = crate::queue::frames_now();
    if frame % 8 == 0 && DROPPED.load(Ordering::Relaxed) > 0 && prune_watches_on() {
        DROPPED.store(0, Ordering::Relaxed);
        crate::dirty::prune();
    }
}

/// The images over `ranges` of title memory that were final, after a
/// write of ours or of the GPU's there ended that (`crate::streamed::written`):
/// remembered again (watched or fingerprinted as any), loaded at their next
/// check.
fn lapse_over(ranges: &[(u64, u64)]) {
    let mut over: Vec<Arc<Image>> = Vec::new();
    {
        let spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(spans) = spans.as_ref() else { return };
        for &(a, b) in ranges {
            over.extend(spans.over(a, b).into_iter().filter(|i| is_final(i)));
        }
    }
    let mut new = NEW.lock().unwrap_or_else(|e| e.into_inner());
    for i in over {
        if final_now(&i).is_none() {
            new.push(Arc::downgrade(&i));
        }
    }
}

/// Loads `image` again if the kernel saw its memory written since; false
/// if the kernel does not track it (nothing done).
fn check_kernel(gpu: &Gpu, image: &Image) -> bool {
    if check_final(gpu, image) {
        return true;
    }
    let Some((at, size, desc)) = range_of(image) else { return false };
    let Some((generation, watch)) = written_generation(at, size) else { return false };
    let _ = watch;
    image.tracked.store(true, Ordering::Relaxed);
    if image.print.swap(generation, Ordering::Relaxed) != generation {
        say_upload(image, at, size, &desc, "the kernel saw a write");
        upload_now(gpu, image, &desc);
        // Not known until the next fingerprint.
        image.fp.store(0, Ordering::Relaxed);
    }
    true
}

/// Whether `image`'s pages are also mapped at another address (worked out
/// when it is first rechecked): then it is GPU-fed from the start
/// (fingerprinted once a frame while used), the kernel's tracking of its
/// own address seeing none of the writes through the other. The intro's
/// video planes were green until the audit happened on each (runs
/// movie1-4); fingerprinting them at each load instead cost 116 ms a frame
/// while loading the world (run 89). `XEL_VK_ALIASED=track`: as before.
#[cfg(not(windows))]
fn aliased(image: &Image, at: u64, size: u64, desc: &ResourceDesc) -> bool {
    static TRACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACK.get_or_init(|| std::env::var("XEL_VK_ALIASED").is_ok_and(|v| v == "track")) {
        return false;
    }
    *image.aliased.get_or_init(|| {
        let yes = xl_nt::um::shown_elsewhere(at as usize, size as usize);
        // Logged for the big ones (a video's planes); 16,146 small ones in the intro alone.
        if yes && size >= 1 << 20 {
            let (w, h, _, mips) = desc.size();
            tracing::info!(format = desc.format(), w, h, mips, bytes = size, address = format_args!("{at:#x}"), "a texture's pages are mapped at another address too: fingerprinted, not tracked by the kernel");
        }
        yes
    })
}

#[cfg(windows)]
fn aliased(_: &Image, _: u64, _: u64, _: &ResourceDesc) -> bool {
    false
}

/// Loads `image` again if its memory's fingerprint changed (or it was
/// never loaded). A tracked image changed with no write the kernel saw is
/// fed by the GPU from then on.
fn check_print(gpu: &Gpu, image: &Image) {
    let Some((at, size, _)) = range_of(image) else { return };
    // Tracked images are fingerprinted for what the GPU writes (a video's
    // frames change all over): samples are enough. Untracked ones whole (a
    // font atlas gains a few glyphs at a time).
    check_print_is(gpu, image, print_of(at, size, true));
}

/// [`check_print`] of each of `images`, in order, their fingerprints taken
/// at once ([`prints_of`]).
fn check_prints(gpu: &Gpu, images: &[Arc<Image>]) {
    let with: Vec<(usize, (u64, u64))> = images.iter().enumerate().filter_map(|(k, i)| range_of(i).map(|(at, size, _)| (k, (at, size)))).collect();
    let ranges: Vec<(u64, u64)> = with.iter().map(|w| w.1).collect();
    for (&(k, _), print) in with.iter().zip(prints_of(&ranges)) {
        check_print_is(gpu, &images[k], print);
    }
}

/// [`check_print`], the fingerprint of its memory taken: `print`.
fn check_print_is(gpu: &Gpu, image: &Image, print: u64) {
    let Some((at, size, desc)) = range_of(image) else { return };
    let old = image.fp.swap(print, Ordering::Relaxed);
    let never = image.print.load(Ordering::Relaxed) == 0;
    if image.gpu_fed.load(Ordering::Relaxed) {
        // (A load after a write the kernel saw left no fingerprint: that
        // was a change too.)
        fed_checked(image, crate::queue::frames_now(), old != print);
    }
    if old == print && !never {
        return;
    }
    if old != 0 || never {
        if old != 0 && image.tracked.load(Ordering::Relaxed) && !image.gpu_fed.swap(true, Ordering::Relaxed) {
            let (w, h, _, mips) = desc.size();
            tracing::info!(format = desc.format(), w, h, mips, bytes = size, address = format_args!("{at:#x}"), "a texture's memory changed with no write the kernel saw (the GPU writes it): fingerprinted from now on");
            fed_checked(image, crate::queue::frames_now(), true);
        }
        say_upload(image, at, size, &desc, if never { "never loaded" } else { "its fingerprint changed" });
        upload_now(gpu, image, &desc);
        if never {
            image.print.store(1 << 62, Ordering::Relaxed);
        }
    }
}

fn upload(gpu: &Gpu, image: &Image, va: u64, layout: &xl_formats::texture::Layout) -> Result<()> {
    super::timing::uploaded(layout.size);
    super::timing::part(super::timing::Part::Upload, || upload_timed(gpu, image, va, layout))
}

/// When an upload's bytes are read and detiled, `XEL_VK_UPLOAD_LATER`:
/// * `0`: in the call, by the caller, as before;
/// * not set (2 here): by the worker threads when the caller is in a heap
///   sync or a texture recheck, which returns once they are done
///   ([`super::ahead::fills`]): the title's memory is read during the same
///   call as before, by several threads at once;
/// * `1`: by the worker threads always, done by the time the copy is
///   submitted ([`super::ahead::upload_later`]): the title's memory is
///   read up to a submission later than the load that asked. (A write in
///   between is still seen by the next poll or fingerprint, as one during
///   the read was.) Not the default: not yet run in the game.
///
/// -1: not read yet.
static LATER: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

fn later() -> bool {
    let mode = match LATER.load(Ordering::Relaxed) {
        -1 => {
            let mode = match std::env::var("XEL_VK_UPLOAD_LATER").as_deref().map(str::trim) {
                Ok("0") => 0,
                Ok("1") => 1,
                _ => 2,
            };
            LATER.store(mode, Ordering::Relaxed);
            mode
        }
        v => v,
    };
    mode == 1 || (mode == 2 && super::ahead::filling())
}

/// Bytes a thread's scratch buffer keeps between uses, at most.
const SCRATCH_KEPT: usize = 64 << 20;

/// Runs `f` with `size` scratch bytes of this thread's (their contents
/// whatever the last use left: `f` writes before it reads). An upload read
/// the texture into a fresh zeroed allocation each time, 200-600 MB a
/// frame while a scene streams in: the zeroing and the page faults of new
/// memory cost as much as the read itself (`upload_cost`).
fn with_scratch<T>(size: usize, f: impl FnOnce(&mut [u8]) -> T) -> T {
    thread_local! {
        static SCRATCH: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
    }
    // Taken out while in use (a nested use gets its own).
    let mut v = SCRATCH.with(std::cell::Cell::take);
    if v.len() < size {
        // (Cleared first: nothing to carry over if it moves.)
        v.clear();
        v.resize(size, 0);
    }
    let r = f(&mut v[..size]);
    if v.capacity() <= SCRATCH_KEPT {
        SCRATCH.with(|s| s.set(v));
    }
    r
}

/// A (mip, slice) of an upload: where its linear bytes are in staging,
/// and their shape.
#[derive(Clone, Copy)]
struct Part {
    mip: u32,
    slice: u32,
    offset: usize,
    row: usize,
    bytes: usize,
    width: u32,
    height: u32,
    depth: usize,
}

/// The (mip, slice) parts an upload of `image` from `layout` copies, and
/// the staging bytes they take.
fn upload_parts(image: &Image, layout: &xl_formats::texture::Layout) -> (Vec<Part>, usize) {
    let n = layout.desc.element_bytes as usize;
    let is3d = image.kind == vk::ImageType::TYPE_3D;
    let slices = if is3d { 1 } else { image.layers };
    let mips = image.mips.min(layout.mips.len() as u32);
    // Linear sizes of every (mip, slice).
    let mut parts = Vec::new();
    let mut total = 0usize;
    for mip in 0..mips {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * n;
        let depth = if is3d { m.depth.max(1) as usize } else { 1 };
        let bytes = row * m.height as usize * depth;
        for slice in 0..slices {
            parts.push(Part { mip, slice, offset: total, row, bytes, width: m.width, height: m.height, depth });
            total += bytes.next_multiple_of(16);
        }
    }
    (parts, total)
}

/// The copy of part `p` of an upload into `image` (from the start of its
/// staging).
fn part_copy(image: &Image, layout: &xl_formats::texture::Layout, p: &Part) -> vk::BufferImageCopy {
    let block = layout.desc.block.max(1);
    let is3d = image.kind == vk::ImageType::TYPE_3D;
    let extent = image.extent;
    let texels = |e: u32, full: u32| (e * block).min((full >> p.mip).max(1));
    vk::BufferImageCopy::default()
        .buffer_offset(p.offset as u64)
        .buffer_row_length(p.width * block)
        .buffer_image_height(p.height * block)
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(p.mip).base_array_layer(p.slice).layer_count(1))
        .image_extent(vk::Extent3D { width: texels(p.width, extent.width), height: texels(p.height, extent.height), depth: if is3d { p.depth as u32 } else { 1 } })
}

/// Records the copies of an upload into `image` from `buffer` (its
/// staging at `base`), between full barriers.
fn record_copies(gpu: &Gpu, cb: vk::CommandBuffer, image: vk::Image, buffer: vk::Buffer, base: u64, mut copies: Vec<vk::BufferImageCopy>) {
    for c in &mut copies {
        c.buffer_offset += base;
    }
    super::record::full_barrier(gpu, cb);
    // SAFETY: recording a copy into our image, in GENERAL layout.
    unsafe { gpu.device.cmd_copy_buffer_to_image(cb, buffer, image, vk::ImageLayout::GENERAL, &copies) };
    super::record::full_barrier(gpu, cb);
}

/// Detiles `tiled` (a texture's title memory) into `staging` part by part:
/// the copies of the parts that detiled (one that does not is left out).
fn detile_parts(image: &Image, layout: &xl_formats::texture::Layout, tiled: &[u8], parts: &[Part], staging: &mut [u8]) -> Vec<vk::BufferImageCopy> {
    let mut copies = Vec::new();
    for p in parts {
        let out = &mut staging[p.offset..p.offset + p.bytes];
        if layout.detile(tiled, p.mip, p.slice, out, p.row, p.row * p.height as usize).is_err() {
            continue;
        }
        copies.push(part_copy(image, layout, p));
    }
    copies
}

fn upload_timed(gpu: &Gpu, image: &Image, va: u64, layout: &xl_formats::texture::Layout) -> Result<()> {
    let (mut parts, total) = upload_parts(image, layout);
    if total == 0 {
        return Ok(());
    }
    let copy_of = |p: &Part| part_copy(image, layout, p);
    // Its pages protected again before they are read (by whichever
    // thread reads them).
    let watch = watch_of(image);
    let record = |cb: vk::CommandBuffer, buffer: vk::Buffer, base: u64, copies: Vec<vk::BufferImageCopy>| record_copies(gpu, cb, image.image, buffer, base, copies);
    if later() {
        // What detiles is known without the bytes (a detile fails before
        // it copies anything): those are copied, as when detiled here.
        parts.retain(|p| layout.detile_fits(layout.size as usize, p.mip, p.slice, p.bytes, p.row, p.row * p.height as usize).is_ok());
        if parts.is_empty() {
            return Ok(());
        }
        let copies: Vec<vk::BufferImageCopy> = parts.iter().map(copy_of).collect();
        let layout = layout.clone();
        return super::ahead::upload_later(
            gpu,
            total as u64,
            |cb, buffer, base| record(cb, buffer, base, copies),
            move |staging| {
                with_scratch(layout.size as usize, |tiled| {
                    super::timing::part(super::timing::Part::UploadRead, || {
                        if let Some(w) = &watch {
                            w.arm();
                        }
                        read_title(va, tiled);
                    });
                    for p in &parts {
                        let out = &mut staging[p.offset..p.offset + p.bytes];
                        if layout.detile(tiled, p.mip, p.slice, out, p.row, p.row * p.height as usize).is_err() {
                            // (Not reached: it fits.)
                            out.fill(0);
                        }
                    }
                });
            },
        );
    }
    with_scratch(layout.size as usize, |tiled| {
        super::timing::part(super::timing::Part::UploadRead, || {
            if let Some(w) = &watch {
                w.arm();
            }
            read_title(va, tiled);
        });
        let tiled = &*tiled;
        // Detiled straight into staging, ahead of the next submission (the
        // one that reads it, or before it).
        super::ahead::upload(
            gpu,
            total as u64,
            |staging| {
                let copies = detile_parts(image, layout, tiled, &parts, staging);
                (!copies.is_empty()).then_some(copies)
            },
            |cb, buffer, base, copies| record(cb, buffer, base, copies),
        )
    })
}

/// Every image of a resource object (diagnostics).
pub(crate) fn all_of_resources() -> Vec<Arc<Image>> {
    let mut all: Vec<Arc<Image>> = BY_RESOURCE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or_else(Vec::new, |m| m.values().map(|(_, i)| i.clone()).collect());
    all.extend(BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or_else(Vec::new, |m| m.values().cloned().collect::<Vec<_>>()));
    all
}

/// The kinds of texture the GPU writes and the title's CPU reads back, as
/// VIctoria's `texback`: (width, height, format). The water's four
/// compute-written maps (the CPU samples them for what floats; read as
/// zeros, boats sank) and the phone camera's 960x536 RGBA8 photo target
/// (the title encodes its JPEG from title memory). `XEL_VK_TEXBACK` gives
/// another list (`WxHfF,...`; empty: none).
fn texback_kinds() -> &'static [(u32, u32, u32)] {
    static KINDS: std::sync::OnceLock<Vec<(u32, u32, u32)>> = std::sync::OnceLock::new();
    KINDS.get_or_init(|| {
        let list = std::env::var("XEL_VK_TEXBACK").unwrap_or_else(|_| "256x256f41,256x256f16,64x64f16,128x128f36,960x536f28".into());
        list.split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect()
    })
}

/// Where `image` goes back to and its description, if it is of `kinds`
/// or one the title read-locks (`super::copyback`), and the GPU wrote it
/// since the last time (taken: once per write).
fn due(image: &Image, kinds: &[(u32, u32, u32)]) -> Option<(u64, ResourceDesc)> {
    let (va, desc) = image.source?;
    let (w, h, _, _) = desc.size();
    let kind = (w as u32, h, desc.format());
    if image.aspect() != vk::ImageAspectFlags::COLOR
        || !(kinds.contains(&kind) || image.unsent.load(Ordering::Relaxed) && super::copyback::wanted(va, kind))
    {
        return None;
    }
    image.unsent.swap(false, Ordering::Relaxed).then_some((va, desc))
}

/// Copies the textures of [`texback_kinds`] the GPU has written back into
/// their title memory, tiled the console's way (at each present: the CPU
/// sees what the last frame left, as before the console's GPU has run).
pub(crate) fn write_back(gpu: &Gpu) {
    let kinds = texback_kinds();
    if kinds.is_empty() && !super::copyback::any() {
        return;
    }
    static SCAN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let began = std::time::Instant::now();
    let _timed = TexbackTimed(began);
    if TEXBACK_IN_FLIGHT.load(Ordering::Relaxed) > 0 {
        TB[TbStat::LatePresents as usize].fetch_add(1, Ordering::Relaxed);
    }
    if *SCAN.get_or_init(|| std::env::var("XEL_VK_TEXBACK_SCAN").map_or(true, |v| v.trim() != "0")) {
        let due = all_due(kinds);
        TB[TbStat::Scan as usize].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        note_due(&due);
        if texback_async() {
            if !due.is_empty()
                && let Err(e) = write_back_async(gpu, &due)
            {
                super::once("texback async", format_args!("textures were not copied back: {e:#}"));
            }
            return;
        }
        if texback_batch() && due.len() > 1 {
            if let Err(e) = write_back_all(gpu, &due) {
                super::once("texback batch", format_args!("textures were not copied back: {e:#}"));
            }
            return;
        }
        for (image, va, desc) in due {
            if let Err(e) = write_back_one(gpu, &image, va, &desc) {
                super::once(&format!("texback {}", desc.format()), format_args!("a texture was not copied back: {e:#}"));
            }
        }
        return;
    }
    for image in all_of_resources() {
        let Some((va, desc)) = due(&image, kinds) else { continue };
        if let Err(e) = write_back_one(gpu, &image, va, &desc) {
            super::once(&format!("texback {}", desc.format()), format_args!("a texture was not copied back: {e:#}"));
        }
    }
}

/// `XEL_VK_TEXBACK_ASYNC=0`: textures copied back at the present, the
/// title's thread waiting for the GPU to run everything submitted before
/// (its whole frame: 25-37 ms a frame in the world's slow stretches, run
/// play7), as before. Otherwise the copies are submitted on their own
/// with a timeline value and a thread of ours tiles the texels into title
/// memory once the GPU has run them ([`write_back_async`]).
fn texback_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_TEXBACK_ASYNC").map_or(true, |v| v.trim() != "0"))
}

/// What the per-second write-back line adds up (`texback_line`).
#[derive(Clone, Copy)]
enum TbStat {
    /// Textures due, and the bytes of their first mips.
    Count,
    Bytes,
    /// Nanoseconds: the whole write-back at presents; of that the scan for
    /// what is due; the flush of the work ahead (synchronous: waits for the
    /// GPU); the copy (synchronous: its round trip, a wait for everything
    /// submitted before; asynchronous: recorded and submitted); the tiling
    /// into title memory (on the present's thread or ours).
    Present,
    Scan,
    Flush,
    Copy,
    Tile,
    /// Asynchronous: our thread's wait for the GPU to run the copies, and
    /// the time from their submission to their landing.
    LandWait,
    Latency,
    Batches,
    /// Presents that found copies still not landed; landings given up (the
    /// texture's memory another texture's since).
    LatePresents,
    Dropped,
    /// Landings given up because the title memory changed since the copy
    /// was submitted (the title wrote it, or uses it for other data now),
    /// or a later copy of the same texture was in flight behind it.
    Changed,
    Overtaken,
}
const TB_STATS: usize = 14;
static TB: [AtomicU64; TB_STATS] = [const { AtomicU64::new(0) }; TB_STATS];
/// Textures due by kind (width, height, format) since the last line.
static TB_KINDS: Mutex<Vec<((u32, u32, u32), u64)>> = Mutex::new(Vec::new());

/// Charges the whole write-back of a present when dropped.
struct TexbackTimed(std::time::Instant);

impl Drop for TexbackTimed {
    fn drop(&mut self) {
        TB[TbStat::Present as usize].fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

fn tb_add(s: TbStat, since: std::time::Instant) {
    TB[s as usize].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Counts the textures `due` at a present, their bytes and kinds.
fn note_due(due: &[(Arc<Image>, u64, ResourceDesc)]) {
    if due.is_empty() {
        return;
    }
    let mut kinds = TB_KINDS.lock().unwrap_or_else(|e| e.into_inner());
    for (image, _, desc) in due {
        let (w, h, _, _) = desc.size();
        let key = (w as u32, h, desc.format());
        match kinds.iter_mut().find(|k| k.0 == key) {
            Some(k) => k.1 += 1,
            None => kinds.push((key, 1)),
        }
        if let Some((_, _, bytes, _)) = texback_shape(image, desc) {
            TB[TbStat::Bytes as usize].fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }
    TB[TbStat::Count as usize].fetch_add(due.len() as u64, Ordering::Relaxed);
}

/// The write-back line of the last `frames` frames (per frame), once
/// anything was due; the counts start again.
pub(crate) fn texback_line(frames: u64) -> Option<String> {
    let v: [u64; TB_STATS] = std::array::from_fn(|i| TB[i].swap(0, Ordering::Relaxed));
    let mut kinds = std::mem::take(&mut *TB_KINDS.lock().unwrap_or_else(|e| e.into_inner()));
    let f = frames.max(1) as f64;
    let ms = |s: TbStat| v[s as usize] as f64 / 1e6 / f;
    if v[TbStat::Count as usize] == 0 && v[TbStat::Batches as usize] == 0 && ms(TbStat::Present) < 0.5 {
        return None;
    }
    kinds.sort_by(|a, b| b.1.cmp(&a.1));
    let kinds: Vec<String> = kinds.iter().map(|((w, h, fmt), n)| format!("{w}x{h}f{fmt} x{:.1}", *n as f64 / f)).collect();
    let batches = v[TbStat::Batches as usize];
    let latency = if batches == 0 { 0.0 } else { v[TbStat::Latency as usize] as f64 / 1e6 / batches as f64 };
    Some(format!(
        "texture write-back per frame ({}): {:.1} textures, {:.2} MB [{}]; at presents {:.2} ms (scan {:.2}, flush ahead {:.2}, copies {:.2}, tiling {:.2}); landing thread: GPU wait {:.2} ms, {:.0} batches, {latency:.1} ms from submission to title memory; presents with copies in flight {}, landings given up {} (memory changed since {}, a later copy behind {})",
        if texback_async() { "async" } else { "at the present, waiting for the GPU" },
        v[TbStat::Count as usize] as f64 / f,
        v[TbStat::Bytes as usize] as f64 / 1e6 / f,
        kinds.join(", "),
        ms(TbStat::Present),
        ms(TbStat::Scan),
        ms(TbStat::Flush),
        ms(TbStat::Copy),
        ms(TbStat::Tile),
        ms(TbStat::LandWait),
        batches,
        v[TbStat::LatePresents as usize],
        v[TbStat::Dropped as usize],
        v[TbStat::Changed as usize],
        v[TbStat::Overtaken as usize],
    ))
}

/// One texture of a batch copied back asynchronously.
struct Back {
    image: Arc<Image>,
    va: u64,
    texture: xl_formats::texture::Texture,
    row: usize,
    bytes: usize,
    /// Where its texels are in the batch's buffer.
    offset: u64,
    /// Its first mip's title memory as it was when the copy was submitted
    /// (`None`: `XEL_VK_TEXBACK_GUARD=0`): landed only over the same bytes
    /// ([`tile_over`]).
    before: Option<Vec<u8>>,
}

/// The copies of a present, submitted with timeline `value`: landed in
/// title memory by [`landing`] once the GPU has reached it.
struct Batch {
    value: u64,
    pool: vk::CommandPool,
    host: xl_vk::HostBuffer,
    backs: Vec<Back>,
    sent: std::time::Instant,
}

// SAFETY: our objects; the mapping is only read by the thread that lands it.
unsafe impl Send for Batch {}

static LANDING: Mutex<std::collections::VecDeque<Batch>> = Mutex::new(std::collections::VecDeque::new());
static LANDING_MOVED: std::sync::Condvar = std::sync::Condvar::new();
/// Batches submitted and not yet landed.
static TEXBACK_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
/// The most batches in flight: a present beyond it waits for the oldest
/// (the GPU more than that many presents behind).
const MOST_IN_FLIGHT: u64 = 4;

/// The textures `due` copied back without the present waiting for the GPU:
/// the copies are recorded into a command buffer of their own and
/// submitted behind everything submitted so far (the work ahead in front),
/// with a timeline value; [`landing`] tiles the texels into title memory
/// once the GPU has run them. The title sees them as soon as the GPU has
/// run its frame, not at its present: a read in between sees the frame
/// before, as on the console before its GPU has run (VIctoria's
/// `texback` lands them the same way, once the list has run). The water's
/// height maps are sampled for what floats, the phone's photo is encoded
/// after the title waited for the frame that drew it: a frame late at most.
fn write_back_async(gpu: &Gpu, due: &[(Arc<Image>, u64, ResourceDesc)]) -> Result<()> {
    let mut backs = Vec::new();
    let mut copies = Vec::new();
    let mut total = 0u64;
    for (image, va, desc) in due {
        let Some((texture, row, bytes, copy)) = texback_shape(image, desc) else { continue };
        let offset = total.next_multiple_of(256);
        total = offset + bytes as u64;
        copies.push((image.image, copy.buffer_offset(offset)));
        backs.push(Back { image: image.clone(), va: *va, texture, row, bytes, offset, before: None });
    }
    if backs.is_empty() {
        return Ok(());
    }
    // The GPU this many presents behind: wait for the oldest batch.
    if TEXBACK_IN_FLIGHT.load(Ordering::Acquire) >= MOST_IN_FLIGHT {
        let waited = std::time::Instant::now();
        let mut q = LANDING.lock().unwrap_or_else(|e| e.into_inner());
        while TEXBACK_IN_FLIGHT.load(Ordering::Acquire) >= MOST_IN_FLIGHT {
            q = LANDING_MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        drop(q);
        tb_add(TbStat::Flush, waited);
    }
    let recording = std::time::Instant::now();
    let host = gpu.host_buffer(total, vk::BufferUsageFlags::TRANSFER_DST)?;
    // Submitted and queued under the queue's lock: a page move
    // ([`landed_before_moving`]) sees every batch submitted before it.
    let mut q = LANDING.lock().unwrap_or_else(|e| e.into_inner());
    let d = &gpu.device;
    // SAFETY: our own pool and command buffer, recorded here, submitted
    // once, freed by the landing thread after the GPU has run it.
    let made = unsafe {
        (|| -> Result<(vk::CommandPool, u64)> {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            super::record::full_barrier(gpu, cb);
            for (image, copy) in &copies {
                // Our image, in GENERAL layout.
                d.cmd_copy_image_to_buffer(cb, *image, vk::ImageLayout::GENERAL, host.buffer, std::slice::from_ref(copy));
            }
            super::record::full_barrier(gpu, cb);
            d.end_command_buffer(cb)?;
            match super::record::submit_alone(gpu, cb) {
                Ok(value) => Ok((pool, value)),
                Err(e) => {
                    d.destroy_command_pool(pool, None);
                    Err(e)
                }
            }
        })()
    };
    let (pool, value) = match made {
        Ok(m) => m,
        Err(e) => {
            host.destroy(gpu);
            return Err(e);
        }
    };
    tb_add(TbStat::Copy, recording);
    // What the title memory holds now, taken under the queue's lock (which
    // the landing thread holds while it lands): either after an earlier
    // batch of the same texture landed, or with that batch still queued
    // in front of this one, where it is not landed ([`landing`]).
    if texback_guard() {
        for back in &mut backs {
            back.before = Some(title_bytes(&back.texture, back.va));
        }
    }
    TEXBACK_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
    q.push_back(Batch { value, pool, host, backs, sent: std::time::Instant::now() });
    drop(q);
    start_landing();
    LANDING_MOVED.notify_all();
    Ok(())
}

/// Runs `moving` (the title's page moves at `ranges`, `(va, bytes)`, and
/// the queueing of their GPU binds) once every batch copied back before it
/// whose texture lies there has landed: those copies belong to the work
/// before the moves, and land in the pages that were there, not the ones
/// moved in. The lane waits for the GPU only for such batches; the others
/// land later as ever. No batch is submitted meanwhile. True if it waited.
pub(crate) fn landed_before_moving<R>(gpu: &Gpu, ranges: &[(u64, u64)], moving: impl FnOnce() -> R) -> (R, bool) {
    let overlaps = |b: &Back| {
        let len = b.texture.planes.iter().map(|p| p.offset + p.layout.size).max().unwrap_or(0);
        ranges.iter().any(|&(at, n)| b.va < at + n && at < b.va + len)
    };
    let mut waited = false;
    loop {
        let q = LANDING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(upto) = q.iter().filter(|b| b.backs.iter().any(overlaps)).map(|b| b.value).max() else {
            // Under the lock: no batch is submitted until the moves are made.
            let r = moving();
            drop(q);
            return (r, waited);
        };
        drop(q);
        waited = true;
        MOVES_WAITED.fetch_add(1, Ordering::Relaxed);
        super::record::wait_for(gpu, upto);
        let mut q = LANDING.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|b| b.value <= upto) {
            q = LANDING_MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Page moves that waited for a texture copied back to land first.
pub(crate) static MOVES_WAITED: AtomicU64 = AtomicU64::new(0);

fn start_landing() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        std::thread::Builder::new().name("xel-texback".into()).spawn(landing).expect("the write-back thread");
    });
}

/// Our thread: each batch, in order, landed once the GPU has run it.
fn landing() {
    let Ok(gpu) = xl_vk::gpu() else { return };
    loop {
        let value = {
            let mut q = LANDING.lock().unwrap_or_else(|e| e.into_inner());
            while q.is_empty() {
                q = LANDING_MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q[0].value
        };
        let waited = std::time::Instant::now();
        super::record::wait_for(gpu, value);
        tb_add(TbStat::LandWait, waited);
        // Landed under the lock: a present takes its snapshots of title
        // memory either before (this batch then sees the later one queued)
        // or after.
        let mut q = LANDING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(batch) = q.pop_front() else { continue };
        let later: std::collections::HashSet<u64> = q.iter().flat_map(|b| b.backs.iter().map(|x| x.va)).collect();
        land(gpu, batch, &later);
        // Under the lock, so a waiter is either before its check or waiting.
        TEXBACK_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        drop(q);
        LANDING_MOVED.notify_all();
    }
}

/// Tiles the texels of `batch` (run by the GPU) into title memory, and
/// frees what it holds. A texture whose memory a later texture has taken
/// since ([`supersede_under`]) is left alone: that memory is no longer its.
/// So is one whose memory changed since the copy was submitted (the title
/// wrote it, or released the texture and holds other data there: stale
/// texels would land over it), and one a later batch (`later`, by
/// address) copies again.
fn land(gpu: &Gpu, batch: Batch, later: &std::collections::HashSet<u64>) {
    let tiling = std::time::Instant::now();
    for back in &batch.backs {
        if back.image.superseded.load(Ordering::Relaxed) || back.image.replaced.load(Ordering::Relaxed) {
            TB[TbStat::Dropped as usize].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if back.before.is_some() && later.contains(&back.va) {
            TB[TbStat::Overtaken as usize].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        // SAFETY: the mapping holds every back's bytes at its offset; the
        // GPU has run the copies (the batch's value reached).
        let linear = unsafe { std::slice::from_raw_parts(batch.host.ptr.add(back.offset as usize), back.bytes) };
        if !tile_over(&back.texture, back.va, linear, back.row, back.bytes, back.before.as_deref()) {
            TB[TbStat::Changed as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
    tb_add(TbStat::Tile, tiling);
    TB[TbStat::Latency as usize].fetch_add(batch.sent.elapsed().as_nanos() as u64, Ordering::Relaxed);
    TB[TbStat::Batches as usize].fetch_add(1, Ordering::Relaxed);
    // SAFETY: the pool's command buffer has run.
    unsafe { gpu.device.destroy_command_pool(batch.pool, None) };
    batch.host.destroy(gpu);
}

/// The first mip's `linear` texels tiled into the texture's title memory
/// at `va` (the console's layout; the other levels left as they are).
fn tile_into_title(texture: &xl_formats::texture::Texture, va: u64, linear: &[u8], row: usize, bytes: usize) {
    let Some(plane) = texture.planes.first() else { return };
    let layout = &plane.layout;
    let mut tiled = vec![0u8; layout.size as usize];
    let at = va + plane.offset;
    read_title(at, &mut tiled);
    if layout.tile(&mut tiled, 0, 0, linear, row, bytes).is_ok() {
        crate::host::write_from(at as *mut u8, &tiled);
        super::copyback::landed(va, &linear[..bytes.min(linear.len())]);
    }
}

/// `XEL_VK_TEXBACK_GUARD=0`: textures copied back asynchronously land
/// whatever the title did to their memory meanwhile, as before. Otherwise
/// the memory is taken at the present and a texture lands only if it still
/// holds the same bytes ([`tile_over`]).
fn texback_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_TEXBACK_GUARD").map_or(true, |v| v.trim() != "0"))
}

/// The title memory `texture`'s first plane is tiled into at `va`.
fn title_bytes(texture: &xl_formats::texture::Texture, va: u64) -> Vec<u8> {
    let Some(plane) = texture.planes.first() else { return Vec::new() };
    let mut out = vec![0u8; plane.layout.size as usize];
    read_title(va + plane.offset, &mut out);
    out
}

/// [`tile_into_title`] for a texture copied back asynchronously: nothing
/// is written unless the memory still holds `before` (what it held when
/// the copy was submitted), and then only the bytes the texels change.
/// False when the memory changed (not landed).
fn tile_over(texture: &xl_formats::texture::Texture, va: u64, linear: &[u8], row: usize, bytes: usize, before: Option<&[u8]>) -> bool {
    let Some(plane) = texture.planes.first() else { return true };
    let layout = &plane.layout;
    let at = va + plane.offset;
    let mut now = vec![0u8; layout.size as usize];
    read_title(at, &mut now);
    let mut tiled = now.clone();
    if layout.tile(&mut tiled, 0, 0, linear, row, bytes).is_err() {
        return true;
    }
    let Some(runs) = landing_writes(before, &now, &tiled) else { return false };
    for (s, e) in runs {
        crate::host::write_from((at as usize + s) as *mut u8, &tiled[s..e]);
    }
    super::copyback::landed(va, &linear[..bytes.min(linear.len())]);
    true
}

/// The byte ranges to write to turn title memory holding `now` into
/// `tiled`: those that differ, runs closer than 64 bytes joined. `None`
/// when `now` is not `before` (the memory changed since it was taken).
fn landing_writes(before: Option<&[u8]>, now: &[u8], tiled: &[u8]) -> Option<Vec<(usize, usize)>> {
    if before.is_some_and(|b| b != now) {
        return None;
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    let n = now.len().min(tiled.len());
    while i < n {
        if now[i] == tiled[i] {
            i += 1;
            continue;
        }
        let s = i;
        while i < n && now[i] != tiled[i] {
            i += 1;
        }
        match runs.last_mut() {
            Some(last) if s - last.1 < 64 => last.1 = i,
            _ => runs.push((s, i)),
        }
    }
    Some(runs)
}

/// Waits until every batch copied back asynchronously has landed (tests).
#[cfg(test)]
fn texback_settle() {
    let mut q = LANDING.lock().unwrap_or_else(|e| e.into_inner());
    while TEXBACK_IN_FLIGHT.load(Ordering::Acquire) > 0 {
        q = LANDING_MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

/// The images that are [`due`], in the order [`all_of_resources`] lists
/// them, each taken as there: found in the maps without a reference to
/// every image first (tens of thousands at each present, for the few of
/// [`texback_kinds`]: 2 ms of the title's present in the cutscenes, run
/// fps-tl5). `XEL_VK_TEXBACK_SCAN=0`: every image listed first, as before.
fn all_due(kinds: &[(u32, u32, u32)]) -> Vec<(Arc<Image>, u64, ResourceDesc)> {
    let mut out = Vec::new();
    if let Some(m) = BY_RESOURCE.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        out.extend(m.values().filter_map(|(_, i)| due(i, kinds).map(|(va, desc)| (i.clone(), va, desc))));
    }
    if let Some(m) = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        out.extend(m.values().filter_map(|i| due(i, kinds).map(|(va, desc)| (i.clone(), va, desc))));
    }
    out
}

/// `XEL_VK_TEXBACK_BATCH=0`: each texture of a present copied back in a
/// GPU round trip of its own (two waits for everything submitted before:
/// the uploads ahead, then the copy), as before. Otherwise all of them
/// in one.
fn texback_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_TEXBACK_BATCH").map_or(true, |v| v.trim() != "0"))
}

/// What [`write_back_one`] copies of `image`: its layout, the first mip's
/// rows and bytes, and the copy out of the image.
fn texback_shape(image: &Image, desc: &ResourceDesc) -> Option<(xl_formats::texture::Texture, usize, usize, vk::BufferImageCopy)> {
    let texture = crate::resource::texture_layout(desc)?;
    let plane = texture.planes.first()?;
    let layout = &plane.layout;
    let n = layout.desc.element_bytes as usize;
    let m = layout.mips.first()?;
    let row = m.width as usize * n;
    let bytes = row * m.height as usize;
    let block = layout.desc.block.max(1);
    let copy = vk::BufferImageCopy::default()
        .buffer_row_length(m.width * block)
        .buffer_image_height(m.height * block)
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
        .image_extent(vk::Extent3D { width: (m.width * block).min(image.extent.width), height: (m.height * block).min(image.extent.height), depth: 1 });
    Some((texture, row, bytes, copy))
}

/// [`write_back_one`] for each of `due`, in one GPU round trip: the
/// uploads ahead flushed once, every copy in one submission.
fn write_back_all(gpu: &Gpu, due: &[(Arc<Image>, u64, ResourceDesc)]) -> Result<()> {
    let flushing = std::time::Instant::now();
    super::record::flush_ahead(gpu)?;
    tb_add(TbStat::Flush, flushing);
    let mut work = Vec::new();
    for (image, va, desc) in due {
        let Some((texture, row, bytes, copy)) = texback_shape(image, desc) else { continue };
        let host = gpu.host_buffer(bytes as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
        work.push((image, *va, texture, row, bytes, copy, host));
    }
    if work.is_empty() {
        return Ok(());
    }
    let copying = std::time::Instant::now();
    let ran = gpu.run_once(|cb| {
        super::record::full_barrier(gpu, cb);
        for (image, _, _, _, _, copy, host) in &work {
            // SAFETY: recording a copy out of our image, in GENERAL layout.
            unsafe { gpu.device.cmd_copy_image_to_buffer(cb, image.image, vk::ImageLayout::GENERAL, host.buffer, &[*copy]) };
        }
        super::record::full_barrier(gpu, cb);
    });
    tb_add(TbStat::Copy, copying);
    let tiling = std::time::Instant::now();
    for (_, va, texture, row, bytes, _, host) in work {
        if ran.is_ok() {
            // SAFETY: the mapping holds `bytes`.
            let linear = unsafe { std::slice::from_raw_parts(host.ptr, bytes) };
            tile_into_title(&texture, va, linear, row, bytes);
        }
        host.destroy(gpu);
    }
    tb_add(TbStat::Tile, tiling);
    ran
}

fn write_back_one(gpu: &Gpu, image: &Image, va: u64, desc: &ResourceDesc) -> Result<()> {
    let Some(texture) = crate::resource::texture_layout(desc) else { return Ok(()) };
    let Some(plane) = texture.planes.first() else { return Ok(()) };
    let layout = &plane.layout;
    let n = layout.desc.element_bytes as usize;
    let m = layout.mips.first().ok_or_else(|| anyhow::anyhow!("no mip"))?;
    let row = m.width as usize * n;
    let bytes = row * m.height as usize;
    // Uploads to it not yet submitted come first.
    super::record::flush_ahead(gpu)?;
    let host = gpu.host_buffer(bytes as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let block = layout.desc.block.max(1);
    let copy = vk::BufferImageCopy::default()
        .buffer_row_length(m.width * block)
        .buffer_image_height(m.height * block)
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
        .image_extent(vk::Extent3D { width: (m.width * block).min(image.extent.width), height: (m.height * block).min(image.extent.height), depth: 1 });
    let ran = gpu.run_once(|cb| {
        super::record::full_barrier(gpu, cb);
        // SAFETY: recording a copy out of our image, in GENERAL layout.
        unsafe { gpu.device.cmd_copy_image_to_buffer(cb, image.image, vk::ImageLayout::GENERAL, host.buffer, &[copy]) };
        super::record::full_barrier(gpu, cb);
    });
    if ran.is_ok() {
        let mut tiled = vec![0u8; layout.size as usize];
        let at = va + plane.offset;
        read_title(at, &mut tiled);
        // SAFETY: the mapping holds `bytes`.
        let linear = unsafe { std::slice::from_raw_parts(host.ptr, bytes) };
        if layout.tile(&mut tiled, 0, 0, linear, row, bytes).is_ok() {
            crate::host::write_from(at as *mut u8, &tiled);
            super::copyback::landed(va, linear);
        }
    }
    host.destroy(gpu);
    ran
}

#[cfg(test)]
#[path = "mip_tests.rs"]
mod mip_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The lane records a submission while the title's thread presents and
    /// collects: an image let go of meanwhile is named by a command buffer
    /// no submission counts yet, and stays until that one has run too.
    #[test]
    fn an_image_let_go_of_outlives_the_submission_being_recorded() {
        assert_eq!(gone_after(40, false, false), 40);
        assert_eq!(gone_after(40, true, false), 41);
        assert_eq!(gone_after(40, false, true), 41);
        // Work ahead may be flushed alone before the recording is submitted.
        assert_eq!(gone_after(40, true, true), 42);
    }

    /// The images over a span of title memory are found whatever their
    /// start (inside, before, the same), not those beside it nor gone ones.
    #[test]
    fn images_over_the_same_memory_are_found() {
        let mut spans: Spans<u32> = Spans::default();
        let big = Arc::new(1);
        assert!(spans.add(0x10_0000, 0x18_0000, &big).is_empty(), "the first");
        let inside = Arc::new(2);
        {
            let over = spans.add(0x10_8000, 0x10_a000, &inside);
            assert!(over.len() == 1 && Arc::ptr_eq(&over[0], &big), "inside the big one");
        }
        let beside = Arc::new(3);
        assert!(spans.add(0x18_0000, 0x18_1000, &beside).is_empty(), "begins where it ends");
        let same = Arc::new(4);
        let mut over: Vec<u32> = spans.add(0x10_0000, 0x18_0000, &same).iter().map(|i| **i).collect();
        over.sort();
        assert_eq!(over, [1, 2], "the same memory: both before it");
        drop(big);
        let again = Arc::new(5);
        let mut over: Vec<u32> = spans.add(0x10_9000, 0x10_9100, &again).iter().map(|i| **i).collect();
        over.sort();
        assert_eq!(over, [2, 4], "the one gone is forgotten");
        assert_eq!(spans.at.values().flatten().count(), 4, "and no longer listed");
        let early = Arc::new(6);
        assert!(spans.add(0x0f_0000, 0x10_0000, &early).is_empty(), "ends where they begin");
    }

    /// A texture placed over memory an earlier one stands for (the title's
    /// streaming pool: BC7 there, then BC1 of the same size) supersedes it:
    /// it is no longer loaded in the background and may go at once; looked
    /// up again it is not superseded.
    #[test]
    fn a_later_texture_over_the_same_memory_supersedes_an_earlier_one() {
        let name = "a_later_texture_over_the_same_memory_supersedes_an_earlier_one";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if !supersede_on() {
            return;
        }
        let desc_of = |format: u32| {
            let mut w = [0u32; 14];
            w[0] = 3;
            w[4] = 256;
            w[6] = 256;
            w[7] = 1 | 1 << 16;
            w[8] = format;
            w[9] = 1;
            crate::resource::ResourceDesc::from_words(&w)
        };
        let at = 0x7_4560_0000u64;
        // BC7 (16 bytes a block), then BC1 (8) at the same address.
        let first = of_placed(gpu, at, &desc_of(98)).expect("the BC7 image");
        if range_of(&first).is_none() {
            let_go_placed(at);
            return xl_vk::skip_test(name, "no console layout for BC7");
        }
        assert!(!superseded(&first), "alone over its memory");
        let second = of_placed(gpu, at, &desc_of(71)).expect("the BC1 image");
        assert!(!Arc::ptr_eq(&first, &second), "another texel size: another image");
        assert!(superseded(&first), "the later one stands for the memory");
        assert!(first.replaced.load(Ordering::Relaxed), "and begins where it begins: replaced");
        assert!(!superseded(&second));
        // A texture of another address is left alone.
        let elsewhere = of_placed(gpu, at + (16 << 20), &desc_of(98)).expect("another image");
        assert!(!superseded(&elsewhere) && !superseded(&second));
        // Looked up again: used, and loaded like any other.
        let again = of_placed(gpu, at, &desc_of(98)).expect("the BC7 image again");
        assert!(Arc::ptr_eq(&again, &first), "still in the map");
        assert!(!superseded(&first), "looked up: no longer superseded");
        assert!(!first.replaced.load(Ordering::Relaxed), "nor replaced");
        // One that reaches only into its larger levels supersedes it, but
        // does not replace it (textures packed so are read together).
        let inside = of_placed(gpu, at + (32 << 10), &desc_of(71)).expect("one inside");
        assert!(superseded(&first), "over some of its memory");
        assert!(!first.replaced.load(Ordering::Relaxed), "not where it begins");
        if slot_stale_on() {
            let late = crate::queue::frames_now() + SLOT_IDLE + IDLE;
            assert!(!stale_shown(&first, late), "slots keep showing it");
        }
        drop(inside);
        let_go_placed(at + (32 << 10));
        // A GPU-written image is never superseded (it is not loaded).
        let third = of_placed(gpu, at + (32 << 20), &desc_of(98)).expect("a third");
        third.mark_written();
        let _fourth = of_placed(gpu, at + (32 << 20), &desc_of(71)).expect("a fourth");
        assert!(!superseded(&third), "the GPU's own");
        let_go_placed(at);
        let_go_placed(at + (16 << 20));
        let_go_placed(at + (32 << 20));
    }

    /// An untracked image is fingerprinted at its first use in a frame
    /// only; a superseded image a slot shows is still checked in the
    /// background.
    #[test]
    fn untracked_prints_once_a_frame_and_shown_images_are_checked() {
        let name = "untracked_prints_once_a_frame_and_shown_images_are_checked";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let image = make_for_test(gpu, &texture_desc(16, 16, 1, 1, 28)).expect("an image");
        if print_once() {
            assert!(print_due(&image, 7), "first use in frame 7");
            assert!(!print_due(&image, 7), "again in frame 7");
            assert!(print_due(&image, 8), "frame 8");
        }
        image.superseded.store(true, Ordering::Relaxed);
        assert!(left_alone(&image), "superseded, no slot shows it");
        slot_shows(&image, 1);
        assert_eq!(left_alone(&image), !supersede_shown_on(), "a slot shows it: checked");
        slot_shows(&image, -1);
        slot_shows(&image, -1);
        assert!(left_alone(&image), "none again (never below zero)");
        assert_eq!(image.slots.load(Ordering::Relaxed), 0);
    }

    /// A texture takes another's place when it begins within the other's
    /// first [`HEAD`] bytes; spans say where the others begin.
    #[test]
    fn a_texture_takes_the_place_of_one_beginning_where_it_begins() {
        assert!(takes_place_of(0x10_0000, 0x10_0000));
        assert!(takes_place_of(0x10_0fff, 0x10_0000) && takes_place_of(0x10_0000, 0x10_0fff));
        assert!(!takes_place_of(0x10_1000, 0x10_0000), "a block on: a neighbour");
        assert!(!takes_place_of(0x10_8000, 0x10_0000), "inside its larger levels");
        let mut spans: Spans<u32> = Spans::default();
        let (a, b) = (Arc::new(1u32), Arc::new(2u32));
        assert!(spans.add_at(0x10_0000, 0x18_0000, &a).is_empty());
        let over = spans.add_at(0x10_8000, 0x10_a000, &b);
        assert_eq!(over.len(), 1);
        assert_eq!((over[0].0, *over[0].1), (0x10_0000, 1), "where the other begins");
    }

    fn shared(pages: u64) -> u64 {
        // On its own 64 KiB pieces with a free one each side, so tests at
        // once never share the pieces write tracking splits by.
        const PIECE: u64 = 64 << 10;
        let len = (pages * 4096).next_multiple_of(PIECE);
        // SAFETY: fresh mappings, ours alone; the reserve is never unmapped.
        unsafe {
            let reserve = libc::mmap(std::ptr::null_mut(), (len + 4 * PIECE) as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert_ne!(reserve, libc::MAP_FAILED);
            let at = (reserve as u64 + PIECE).next_multiple_of(PIECE) + PIECE;
            let fd = libc::memfd_create(c"images-test".as_ptr(), libc::MFD_CLOEXEC);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let p = libc::mmap(at as *mut _, len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0);
            libc::close(fd);
            assert_eq!(p as u64, at);
            at
        }
    }

    /// A texture's generation stays while its memory is not written and
    /// grows when a poll finds it written; textures sharing its pages
    /// (an alias of another size, a neighbour in the same page) are tracked
    /// too, and each sees the writes to its own bytes.
    /// Only what the GPU wrote since the last write-back goes back, once:
    /// an image is kept after the title releases its resource, and its
    /// memory may hold the title's other data by then (copying every image
    /// ever written, each frame, put stale pixels over live pointers).
    /// What the GPU's copies wrote reaches the textures' write watches once
    /// the GPU has run the copy, not before, and only the watches over it.
    #[test]
    fn a_gpu_copy_into_texture_memory_counts_as_a_write_once_it_ran() {
        let name = "a_gpu_copy_into_texture_memory_counts_as_a_write_once_it_ran";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if let Err(why) = crate::dirty::available() {
            return xl_vk::skip_test(name, why);
        }
        // Title-like memory: a memfd mapped shared, 64 KiB aligned.
        let len = 256u64 << 10;
        // SAFETY: fresh mappings of our own.
        let at = unsafe {
            let reserve = libc::mmap(std::ptr::null_mut(), (len * 2) as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert_ne!(reserve, libc::MAP_FAILED);
            let at = (reserve as u64).next_multiple_of(64 << 10);
            let fd = libc::memfd_create(c"gpu-wrote-test".as_ptr(), libc::MFD_CLOEXEC);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let p = libc::mmap(at as *mut _, len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0);
            libc::close(fd);
            assert_eq!(p as u64, at);
            at
        };
        let texture = crate::dirty::watch(at, 64 << 10).expect("watched");
        let other = crate::dirty::watch(at + (128 << 10), 64 << 10).expect("watched");
        let (t0, o0) = (texture.generation(), other.generation());
        // Not run yet: a value the GPU has not reached.
        gpu_wrote(u64::MAX, vec![(at + 0x100, at + 0x200)]);
        gpu_writes_done(gpu);
        assert_eq!(texture.generation(), t0, "the copy has not run");
        // A read of that memory has it to wait for; one elsewhere has not.
        assert_eq!(gpu_write_over(at, at + 0x180), Some(u64::MAX));
        assert_eq!(gpu_write_over(at + 0x200, at + 0x1000), None, "ranges end before their end");
        assert_eq!(gpu_write_over(at + (128 << 10), at + (192 << 10)), None);
        GPU_WROTE.lock().unwrap().retain(|(v, _)| *v != u64::MAX);
        assert_eq!(gpu_write_over(at, at + 0x180), None);
        // Run (a value already reached).
        gpu_wrote(0, vec![(at + 0x100, at + 0x200)]);
        gpu_writes_done(gpu);
        assert!(texture.generation() > t0, "the texture under the copy is due again");
        assert_eq!(other.generation(), o0, "a texture elsewhere is not");
        // Run: nothing left to wait for.
        assert!(!settle_gpu_writes(gpu, at, at + 0x1000));
    }

    /// Image memory given back is handed out again: first fit, aligned,
    /// ranges merged with their neighbours.
    /// A block is empty only when its whole range is free again.
    #[test]
    fn a_block_is_empty_when_all_of_it_is_free() {
        let mut free = vec![(0u64, BLOCK)];
        assert!(block_empty(&free));
        let a = fit(&mut free, 1 << 20, 256).expect("room");
        let b = fit(&mut free, 4 << 20, 256).expect("room");
        assert!(!block_empty(&free));
        unfit(&mut free, a, 1 << 20);
        assert!(!block_empty(&free), "one image still in it");
        unfit(&mut free, b, 4 << 20);
        assert!(block_empty(&free), "all of it back");
        assert!(!block_empty(&[]), "a block given back is not an empty one");
    }

    #[test]
    fn image_memory_given_back_is_used_again() {
        let mut free = vec![(0u64, 1000u64)];
        assert_eq!(fit(&mut free, 100, 64), Some(0));
        assert_eq!(fit(&mut free, 100, 64), Some(128));
        assert_eq!(free, vec![(100, 28), (228, 772)]);
        assert_eq!(fit(&mut free, 50, 1), Some(228), "28 bytes is too small");
        unfit(&mut free, 0, 100);
        assert_eq!(free, vec![(0, 128), (278, 722)]);
        unfit(&mut free, 128, 100);
        unfit(&mut free, 228, 50);
        assert_eq!(free, vec![(0, 1000)], "all of it back as one range");
        assert_eq!(fit(&mut free, 1001, 1), None);
    }

    #[test]
    fn a_texture_is_written_back_once_per_gpu_write() {
        let name = "a_texture_is_written_back_once_per_gpu_write";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let mut w = [0u32; 14];
        // dimension 3 (2D), 64x64, depth 1, mips 1, format 16 (R32G32_FLOAT).
        w[0] = 3;
        w[4] = 64;
        w[6] = 64;
        w[7] = 1 | 1 << 16;
        w[8] = 16;
        w[9] = 1;
        let desc = crate::resource::ResourceDesc::from_words(&w);
        let image = make(gpu, &desc, 0x7_0000).expect("an image");
        let kinds = [(64, 64, 16)];
        assert!(due(&image, &kinds).is_none(), "never written by the GPU");
        image.mark_written();
        assert_eq!(due(&image, &kinds).map(|d| d.0), Some(0x7_0000));
        assert!(due(&image, &kinds).is_none(), "nothing written since");
        assert!(image.written.load(Ordering::Relaxed), "still the GPU's");
        image.mark_written();
        assert!(due(&image, &[(64, 64, 41)]).is_none(), "not of the kinds");
        // Found among the images of the maps the same way ([`all_due`]):
        // once per write, and only of the kinds.
        let at = 0x7_3000_0000u64;
        let placed = of_placed(gpu, at, &desc).expect("a placed image");
        let mine = |all: Vec<(Arc<Image>, u64, ResourceDesc)>| all.iter().filter(|d| Arc::ptr_eq(&d.0, &placed)).map(|d| d.1).collect::<Vec<_>>();
        // (Kinds of its own, so no other test's images are taken.)
        assert_eq!(mine(all_due(&[(64, 64, 41)])), [0u64; 0], "not of the kinds");
        placed.mark_written();
        assert_eq!(mine(all_due(&[(64, 64, 41)])), [0u64; 0], "not of the kinds, and not taken");
        let listed = all_of_resources().iter().filter(|i| Arc::ptr_eq(i, &placed)).count();
        assert_eq!(listed, 1, "listed as before");
        let found = mine(all_due(&[(7, 7, 7)]));
        assert!(found.is_empty());
        assert_eq!(placed.unsent.load(Ordering::Relaxed), true, "still due");
        assert_eq!(due(&placed, &kinds).map(|d| d.0), placed.source.map(|s| s.0), "as one by one");
        placed.mark_written();
        // (Other tests' images of 64x64 format 16 may be taken with it:
        // none of them is written back in a test.)
        assert_eq!(mine(all_due(&kinds)), [placed.source.expect("its memory").0]);
        assert!(mine(all_due(&kinds)).is_empty(), "nothing written since");
        let_go_placed(at);
    }

    /// A texture the title read-locks (`super::super::copyback`), of no
    /// kind of `XEL_VK_TEXBACK`, is copied back once per GPU write and
    /// lands in its title memory; with copy-back off it is not.
    #[test]
    fn a_read_locked_texture_is_copied_back_after_each_gpu_write() {
        let name = "a_read_locked_texture_is_copied_back_after_each_gpu_write";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if !crate::vk_memory::install() {
            return xl_vk::skip_test(name, "no space");
        }
        use super::super::copyback;
        use xl_nt::um::{self, GRANULE, SPACE};
        let mut w = [0u32; 14];
        // 2D, 4x4, one mip, R16G16B16A16_FLOAT (an exposure target's form).
        w[0] = 3;
        w[4] = 4;
        w[6] = 4;
        w[7] = 1 | 1 << 16;
        w[8] = 10;
        w[9] = 1;
        let desc = crate::resource::ResourceDesc::from_words(&w);
        let size = crate::resource::texture_layout(&desc).expect("a layout").planes[0].layout.size as usize;
        let room = size.next_multiple_of(4096);
        let bytes = (2 * room).next_multiple_of(GRANULE);
        let va = um::reserve(0, bytes, GRANULE, um::HIGH, SPACE.1, 0x04, um::Kind::Private).unwrap() as u64;
        assert!(um::commit(va as usize, bytes, 0x04));
        let image = Arc::new(make(gpu, &desc, va).expect("an image"));
        let kind = (4, 4, 10);
        copyback::set_on_here(Some(true));
        image.mark_written();
        assert!(due(&image, &[]).is_none(), "not read-locked yet");
        assert!(copyback::register(va, kind, 0));
        copyback::set_on_here(Some(false));
        assert!(due(&image, &[]).is_none(), "XEL_VK_COPYBACK=0: as before");
        copyback::set_on_here(Some(true));
        let dv = &gpu.device;
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        super::super::record::flush_ahead(gpu).expect("ahead");
        gpu.run_once(|cb| unsafe {
            dv.cmd_clear_color_image(cb, image.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [2.0, 0.5, 0.25, 1.0] }, &[range]);
            super::super::record::full_barrier(gpu, cb);
        })
        .expect("a run");
        let (at, d) = due(&image, &[]).expect("read-locked and written: due");
        assert_eq!(at, va);
        assert!(due(&image, &[]).is_none(), "nothing written since");
        write_back_async(gpu, &[(image.clone(), at, d)]).expect("submitted");
        texback_settle();
        // As copied back waiting, into the second room.
        write_back_one(gpu, &image, va + room as u64, &desc).expect("copied back");
        // SAFETY: committed title memory.
        let mem = |i: usize| unsafe { std::slice::from_raw_parts((va as usize + i * room) as *const u8, size).to_vec() };
        let landed = mem(0);
        assert_eq!(landed, mem(1), "landed as copied back waiting");
        // The values are in title memory: 2.0 (f16 0x4000) and 0.5 (0x3800).
        let halves: Vec<u16> = landed.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert!(halves.windows(4).any(|q| q == [0x4000, 0x3800, 0x3400, 0x3c00]), "the cleared texels landed");
        image.mark_written();
        assert!(due(&image, &[]).is_some(), "due again after the next write");
        copyback::set_on_here(None);
    }

    /// Textures copied back in one round trip ([`write_back_all`]) leave
    /// title memory as copied back one at a time ([`write_back_one`]).
    #[test]
    fn textures_copied_back_together_are_as_copied_back_alone() {
        let name = "textures_copied_back_together_are_as_copied_back_alone";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if !crate::vk_memory::install() {
            return xl_vk::skip_test(name, "no space");
        }
        use xl_nt::um::{self, GRANULE, SPACE};
        let mut w = [0u32; 14];
        // 2D, 64x64, one mip, R32G32_FLOAT (as texback's 64x64f16).
        w[0] = 3;
        w[4] = 64;
        w[6] = 64;
        w[7] = 1 | 1 << 16;
        w[8] = 16;
        w[9] = 1;
        let desc = crate::resource::ResourceDesc::from_words(&w);
        let size = crate::resource::texture_layout(&desc).expect("a layout").planes[0].layout.size as usize;
        let room = size.next_multiple_of(4096);
        let bytes = (6 * room).next_multiple_of(GRANULE);
        let va = um::reserve(0, bytes, GRANULE, um::HIGH, SPACE.1, 0x04, um::Kind::Private).unwrap() as u64;
        assert!(um::commit(va as usize, bytes, 0x04));
        let images: Vec<Arc<Image>> = (0..3).map(|i| Arc::new(make(gpu, &desc, va + (i * room) as u64).expect("an image"))).collect();
        let dv = &gpu.device;
        let range = |a| vk::ImageSubresourceRange::default().aspect_mask(a).level_count(1).layer_count(1);
        // Their layouts set first (`make` records that ahead).
        super::super::record::flush_ahead(gpu).expect("ahead");
        gpu.run_once(|cb| unsafe {
            for (i, x) in images.iter().enumerate() {
                let v = 0.5 + i as f32;
                dv.cmd_clear_color_image(cb, x.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [v, -v, 0.0, 0.0] }, &[range(vk::ImageAspectFlags::COLOR)]);
            }
            super::super::record::full_barrier(gpu, cb);
        })
        .expect("a run");
        // One at a time into the first three rooms, together into the others.
        for (i, x) in images.iter().enumerate() {
            write_back_one(gpu, x, va + (i * room) as u64, &desc).expect("copied back");
        }
        let due: Vec<(Arc<Image>, u64, ResourceDesc)> = images.iter().enumerate().map(|(i, x)| (x.clone(), va + ((3 + i) * room) as u64, desc)).collect();
        write_back_all(gpu, &due).expect("copied back together");
        // SAFETY: committed title memory.
        let mem = |i: usize| unsafe { std::slice::from_raw_parts((va as usize + i * room) as *const u8, size).to_vec() };
        for i in 0..3 {
            let one = mem(i);
            assert!(one.iter().any(|&b| b != 0), "image {i} was copied back");
            assert_eq!(one, mem(3 + i), "image {i}: together as alone");
        }
        assert_ne!(mem(0), mem(1), "each image its own");
    }

    /// Textures copied back asynchronously ([`write_back_async`]) land in
    /// title memory as copied back waiting ([`write_back_one`]), once our
    /// thread has seen the GPU run them; the present does not wait.
    #[test]
    fn textures_copied_back_async_land_as_copied_back_waiting() {
        let name = "textures_copied_back_async_land_as_copied_back_waiting";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if !crate::vk_memory::install() {
            return xl_vk::skip_test(name, "no space");
        }
        use xl_nt::um::{self, GRANULE, SPACE};
        let mut w = [0u32; 14];
        // 2D, 64x64, one mip, R32G32_FLOAT (as texback's 64x64f16).
        w[0] = 3;
        w[4] = 64;
        w[6] = 64;
        w[7] = 1 | 1 << 16;
        w[8] = 16;
        w[9] = 1;
        let desc = crate::resource::ResourceDesc::from_words(&w);
        let size = crate::resource::texture_layout(&desc).expect("a layout").planes[0].layout.size as usize;
        let room = size.next_multiple_of(4096);
        let bytes = (6 * room).next_multiple_of(GRANULE);
        let va = um::reserve(0, bytes, GRANULE, um::HIGH, SPACE.1, 0x04, um::Kind::Private).unwrap() as u64;
        assert!(um::commit(va as usize, bytes, 0x04));
        let images: Vec<Arc<Image>> = (0..3).map(|i| Arc::new(make(gpu, &desc, va + (i * room) as u64).expect("an image"))).collect();
        let dv = &gpu.device;
        let range = |a| vk::ImageSubresourceRange::default().aspect_mask(a).level_count(1).layer_count(1);
        super::super::record::flush_ahead(gpu).expect("ahead");
        gpu.run_once(|cb| unsafe {
            for (i, x) in images.iter().enumerate() {
                let v = 1.25 + i as f32;
                dv.cmd_clear_color_image(cb, x.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [v, -v, 0.0, 0.0] }, &[range(vk::ImageAspectFlags::COLOR)]);
            }
            super::super::record::full_barrier(gpu, cb);
        })
        .expect("a run");
        for (i, x) in images.iter().enumerate() {
            write_back_one(gpu, x, va + (i * room) as u64, &desc).expect("copied back");
        }
        let due: Vec<(Arc<Image>, u64, ResourceDesc)> = images.iter().enumerate().map(|(i, x)| (x.clone(), va + ((3 + i) * room) as u64, desc)).collect();
        write_back_async(gpu, &due).expect("submitted");
        texback_settle();
        // SAFETY: committed title memory.
        let mem = |i: usize| unsafe { std::slice::from_raw_parts((va as usize + i * room) as *const u8, size).to_vec() };
        for i in 0..3 {
            let one = mem(i);
            assert!(one.iter().any(|&b| b != 0), "image {i} was copied back");
            assert_eq!(one, mem(3 + i), "image {i}: landed as copied back waiting");
        }
        // A texture whose memory another took meanwhile is not landed.
        let room5 = va + (5 * room) as u64;
        // SAFETY: committed title memory.
        unsafe { std::ptr::write_bytes(room5 as *mut u8, 0, size) };
        images[2].superseded.store(true, Ordering::Relaxed);
        write_back_async(gpu, &[(images[2].clone(), room5, desc)]).expect("submitted");
        texback_settle();
        assert!(mem(5).iter().all(|&b| b == 0), "superseded: left alone");
        // Memory the title changed since the copy was submitted (released
        // and used for other data) is left alone: no stale texels over it.
        let texture = crate::resource::texture_layout(&desc).expect("a layout");
        let room4 = va + (4 * room) as u64;
        let before = title_bytes(&texture, room4);
        let mut linear = vec![0u8; 64 * 64 * 8];
        linear.iter_mut().enumerate().for_each(|(i, b)| *b = i as u8 | 1);
        // SAFETY: committed title memory; the title's "pointers" now.
        unsafe { std::ptr::write_bytes(room4 as *mut u8, 0x5a, size) };
        assert!(!tile_over(&texture, room4, &linear, 64 * 8, linear.len(), Some(&before)), "changed: not landed");
        assert!(mem(4).iter().all(|&b| b == 0x5a), "the title's data kept");
        let before = title_bytes(&texture, room4);
        assert!(tile_over(&texture, room4, &linear, 64 * 8, linear.len(), Some(&before)), "unchanged: landed");
        assert!(mem(4).iter().any(|&b| b != 0x5a), "landed");
    }

    /// A texture copied back asynchronously before a page move of the
    /// title's (`lane::remap`) belongs to the work before it: it lands in
    /// the page that was there when the copy was submitted, though the GPU
    /// runs the copy only after the CPU's pages would have moved, and the
    /// page moved in is left alone.
    #[test]
    fn a_texture_copied_back_before_a_page_move_lands_in_the_old_page() {
        let name = "a_texture_copied_back_before_a_page_move_lands_in_the_old_page";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if !crate::vk_memory::install() {
            return xl_vk::skip_test(name, "no space");
        }
        use super::super::record::{Cmd, Recording};
        use xl_nt::um::{self, GRANULE, SPACE};
        let mut w = [0u32; 14];
        // 2D, 64x64, one mip, R32G32_FLOAT: 32 KiB, inside one page.
        w[0] = 3;
        w[4] = 64;
        w[6] = 64;
        w[7] = 1 | 1 << 16;
        w[8] = 16;
        w[9] = 1;
        let desc = crate::resource::ResourceDesc::from_words(&w);
        let size = crate::resource::texture_layout(&desc).expect("a layout").planes[0].layout.size as usize;
        assert!(size <= GRANULE);
        // GPU work that takes a while, so that the copy runs late.
        const BIG: u64 = 64 << 20;
        let work = um::reserve(0, 2 * BIG as usize, GRANULE, um::HIGH, SPACE.1, 0x04, um::Kind::Private).unwrap() as u64;
        assert!(um::commit(work as usize, 2 * BIG as usize, 0x04));
        let slow = Recording {
            cmds: (0..8).flat_map(|_| [Cmd::CopyMemory { dst: work + BIG, src: work, len: BIG }, Cmd::Barrier]).collect(),
            pipeline: 0,
        };
        let page = |p: u32| um::page_ptr(p).expect("our view of the page");
        for round in 0..2u32 {
            // A window over two pages, the first (all 0x11) there, the
            // second (all 0x22) to be moved in.
            let pages = um::alloc_physical(2).expect("two pages");
            for (k, &p) in pages.iter().enumerate() {
                // SAFETY: our view of a whole page.
                unsafe { std::ptr::write_bytes(page(p), 0x11 * (k as u8 + 1), GRANULE) };
            }
            let win = um::reserve(0, GRANULE, GRANULE, um::HIGH, SPACE.1, 0x04, um::Kind::Physical).expect("a window") as u64;
            assert!(um::map_physical(win as usize, &[Some(pages[0])], 4));
            let image = Arc::new(make(gpu, &desc, win).expect("an image"));
            let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
            super::super::record::flush_ahead(gpu).expect("ahead");
            gpu.run_once(|cb| unsafe {
                let v = 3.0 + round as f32;
                gpu.device.cmd_clear_color_image(cb, image.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [v, -v, 0.0, 0.0] }, &[range]);
                super::super::record::full_barrier(gpu, cb);
            })
            .expect("a run");
            let queue = 0xb1 + round as usize;
            super::super::lane::submit(gpu, queue, &[&slow]);
            write_back_async(gpu, &[(image.clone(), win, desc)]).expect("submitted");
            let new = pages[1];
            super::super::lane::remap(
                gpu,
                queue,
                vec![(win, GRANULE as u64)],
                Box::new(move || {
                    let (done, runs) = crate::vk_memory::binds_of(|| um::map_physical(win as usize, &[Some(new)], 4));
                    assert!(done);
                    runs
                }),
            );
            super::super::lane::drain();
            texback_settle();
            // SAFETY: our views of whole pages.
            let (old, moved) = unsafe { (std::slice::from_raw_parts(page(pages[0]), size), std::slice::from_raw_parts(page(pages[1]), GRANULE)) };
            assert!(moved.iter().all(|&b| b == 0x22), "round {round}: the page moved in is left alone");
            assert!(old.iter().any(|&b| b != 0x11), "round {round}: the texture landed in the page that was there");
            um::free_physical(&pages);
        }
    }

    /// A placed texture let go of and made again soon doubles the idle
    /// time; one made again long after does not.
    #[test]
    fn textures_coming_back_soon_keep_images_longer() {
        if !super::evict_adapt() {
            return;
        }
        let now = crate::queue::frames_now();
        let key = (0xdead_0000u64, [7u32, 7, 1, 1, 1, 3]);
        // Never let go of: made for the first time.
        let old = (0xdead_1000u64, [7u32, 7, 1, 1, 1, 3]);
        super::EVICTED.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, now);
        let before = super::IDLE_NOW.load(Ordering::Relaxed).max(super::idle_base());
        super::REGRET_AT.store(u64::MAX, Ordering::Relaxed);
        super::note_made_again(&old);
        assert_eq!(super::IDLE_NOW.load(Ordering::Relaxed).max(super::idle_base()), before, "never let go of: no change");
        super::note_made_again(&key);
        assert_eq!(super::IDLE_NOW.load(Ordering::Relaxed), (before * 2).min(super::IDLE_MOST), "came back soon: doubled");
        assert!(super::EVICTED.lock().unwrap().as_ref().is_some_and(|e| !e.contains_key(&key)));
    }

    /// The image budget: 75 % of what is free, at most 70 % of the heap,
    /// at least the heap share; the heap share alone when free is unknown.
    #[test]
    fn the_image_budget_follows_free_device_memory() {
        const G: u64 = 1 << 30;
        assert_eq!(super::budget_for(24 * G, 40, None), 24 * G / 100 * 40);
        assert_eq!(super::budget_for(24 * G, 40, Some(23 * G)), 24 * G / 10 * 7, "capped at 70 % of the heap");
        assert_eq!(super::budget_for(24 * G, 40, Some(20 * G)), 15 * G, "75 % of what is free");
        assert_eq!(super::budget_for(8 * G, 40, Some(2 * G)), 8 * G / 100 * 40, "never under the heap share");
    }

    /// Only the bytes the texels change are written, and nothing when the
    /// memory is not what it was when the copy was submitted.
    #[test]
    fn a_landing_writes_only_changed_bytes_of_unchanged_memory() {
        let now = vec![0u8; 512];
        let mut tiled = now.clone();
        tiled[10] = 1;
        tiled[40] = 1;
        tiled[300..310].fill(7);
        assert_eq!(landing_writes(Some(&now), &now, &tiled), Some(vec![(10, 41), (300, 310)]));
        assert_eq!(landing_writes(None, &now, &tiled), Some(vec![(10, 41), (300, 310)]));
        assert_eq!(landing_writes(Some(&now), &now, &now), Some(vec![]));
        let mut changed = now.clone();
        changed[200] = 9;
        assert_eq!(landing_writes(Some(&changed), &now, &tiled), None, "the title wrote it since");
    }

    /// The per-second line tells textures, megabytes and kinds per frame,
    /// and says nothing when nothing was due.
    #[test]
    fn the_write_back_line_tells_count_bytes_and_kinds() {
        let _ = texback_line(1);
        TB[TbStat::Count as usize].fetch_add(4, Ordering::Relaxed);
        TB[TbStat::Bytes as usize].fetch_add(2_000_000, Ordering::Relaxed);
        TB_KINDS.lock().unwrap().push(((256, 256, 41), 4));
        let line = texback_line(2).expect("a line");
        assert!(line.contains("2.0 textures"), "{line}");
        assert!(line.contains("256x256f41 x2.0"), "{line}");
        // (Other tests may copy back meanwhile; this one alone has bytes.)
        assert!(line.contains("MB"), "{line}");
    }

    /// A present's eviction asked for on our thread runs, once for those
    /// asked before it began.
    #[test]
    fn evictions_asked_for_run_behind() {
        let name = "evictions_asked_for_run_behind";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let before = EVICT_ASKED.lock().unwrap().1;
        for _ in 0..3 {
            evict_later(gpu);
        }
        if !evict_behind() {
            // (`XEL_VK_EVICT_BEHIND=0`: each ran in its call.)
            return;
        }
        let began = std::time::Instant::now();
        let mut a = EVICT_ASKED.lock().unwrap();
        while (a.0 || a.1 == before) && began.elapsed() < std::time::Duration::from_secs(20) {
            a = EVICT_CHANGED.wait_timeout(a, std::time::Duration::from_millis(50)).unwrap().0;
        }
        assert!(!a.0 && a.1 > before, "it ran");
        assert!(a.1 - before <= 3, "no more often than asked");
    }

    /// Integer targets are cleared to the clear color made integers.
    #[test]
    fn integer_targets_clear_to_integers() {
        // SAFETY: reading the union the format chose.
        unsafe {
            assert_eq!(super::super::formats::clear_color(vk::Format::R32_UINT, [3.0, 7.9, -1.0, 0.0]).uint32, [3, 7, 0, 0]);
            assert_eq!(super::super::formats::clear_color(vk::Format::R16G16_SINT, [-2.0, 5.0, 0.0, 0.0]).int32, [-2, 5, 0, 0]);
            assert_eq!(super::super::formats::clear_color(vk::Format::R8G8B8A8_UNORM, [0.5, 1.0, 0.0, 1.0]).float32, [0.5, 1.0, 0.0, 1.0]);
        }
    }

    /// A texture described with 0 mips has the full chain, and is the image
    /// of a description naming that chain; one of fewer mips is not; a 3D
    /// image is viewed one depth slice at a time as a 2D target.
    #[test]
    fn mips_aliases_and_3d_slices() {
        let name = "mips_aliases_and_3d_slices";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let desc_of = |dim: u32, depth: u32, mips: u32, format: u32| {
            let mut w = [0u32; 14];
            w[0] = dim;
            w[4] = 64;
            w[6] = 64;
            w[7] = depth | mips << 16;
            w[8] = format;
            w[9] = 1;
            crate::resource::ResourceDesc::from_words(&w)
        };
        let desc = |dim, depth, mips| desc_of(dim, depth, mips, 28);
        let full = desc(3, 1, 0);
        let i = std::sync::Arc::new(make(gpu, &full, 0).expect("an image"));
        assert_eq!(i.mips, 7, "64x64 with 0 mips: the full chain");
        let at = 0x7_1230_0000;
        note_memory(at, &full, &i);
        let same = same_memory(at, &desc(3, 1, 7)).expect("the full chain spelled out: the same image");
        assert!(std::sync::Arc::ptr_eq(&same, &i));
        // Mip 0 of a 3-mip texture is elsewhere (smallest mips first).
        assert!(same_memory(at, &desc(3, 1, 3)).is_none(), "fewer mips: not that image");
        // R16G16B16A16_FLOAT: 8 bytes a texel.
        assert!(same_memory(at, &desc_of(3, 1, 1, 10)).is_none(), "another texel size: not that image");
        // 3D, 8 deep: slice 5 of mip 0, slice 1 of mip 2 (2 deep there).
        let v = make(gpu, &desc(4, 8, 3), 0).expect("a 3D image");
        let five = v.view(gpu, vk::Format::UNDEFINED, Some(vk::ImageViewType::TYPE_2D), 0, 1, 5, 1, false).expect("slice 5");
        let zero = v.view(gpu, vk::Format::UNDEFINED, Some(vk::ImageViewType::TYPE_2D), 0, 1, 0, 1, false).expect("slice 0");
        assert_ne!(five, zero, "slice 5 is its own view, not clamped to slice 0");
        assert!(v.view(gpu, vk::Format::UNDEFINED, Some(vk::ImageViewType::TYPE_2D), 2, 1, 1, 1, false).is_some());
        // Slices 2..6 at once (a clear of a 3D target's W slices).
        assert!(v.view(gpu, vk::Format::UNDEFINED, Some(vk::ImageViewType::TYPE_2D_ARRAY), 0, 1, 2, 4, false).is_some());
    }

    /// A depth image read through a color format (a shadow map as
    /// R32_FLOAT, its stencil as R8_UINT) is viewed by aspect in its own
    /// format: each a view, and distinct ones.
    #[test]
    fn depth_images_are_read_by_aspect() {
        let name = "depth_images_are_read_by_aspect";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let mut w = [0u32; 14];
        // 2D 64x64, 1 mip, D32_FLOAT_S8X24_UINT (20), depth-stencil allowed.
        (w[0], w[4], w[6], w[7], w[8], w[9], w[12]) = (3, 64, 64, 1 | 1 << 16, 20, 1, 2);
        let i = make(gpu, &crate::resource::ResourceDesc::from_words(&w), 0).expect("a depth image");
        assert!(super::super::formats::has_stencil(i.format), "{:?}", i.format);
        let depth = i.view(gpu, vk::Format::R32_SFLOAT, None, 0, 1, 0, 1, true).expect("depth through R32_FLOAT");
        let stencil = i.view(gpu, vk::Format::R8_UINT, None, 0, 1, 0, 1, true).expect("stencil through R8_UINT");
        let own = i.view(gpu, vk::Format::UNDEFINED, None, 0, 1, 0, 1, true).expect("its own view");
        assert_eq!(depth, own, "a depth read is the image's own depth view");
        assert_ne!(depth, stencil);
    }

    /// A depth image's twins take its depth and stencil, and give them back.
    #[test]
    fn depth_twins_hold_what_the_image_holds() {
        let name = "depth_twins_hold_what_the_image_holds";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let mut w = [0u32; 14];
        // 2D 64x64, 1 mip, D32_FLOAT_S8X24_UINT (20), depth-stencil allowed.
        (w[0], w[4], w[6], w[7], w[8], w[9], w[12]) = (3, 64, 64, 1 | 1 << 16, 20, 1, 2);
        let i = Arc::new(make(gpu, &crate::resource::ResourceDesc::from_words(&w), 0).expect("a depth image"));
        let twins = i.twins(gpu).clone();
        let (d, s) = (twins[0].clone().expect("a depth twin"), twins[1].clone().expect("a stencil twin"));
        assert_eq!((d.format, s.format), (vk::Format::R32_SFLOAT, vk::Format::R8_UINT));
        // Made ready here, on this test's own command buffers (the work
        // queued ahead of a submission is not submitted in a test).
        for x in [&i, &d, &s] {
            x.ready.store(false, Ordering::Relaxed);
        }
        let texels = 64 * 64;
        let out = gpu.host_buffer(texels * 5, vk::BufferUsageFlags::TRANSFER_DST).expect("a buffer");
        let region = |aspect, offset| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                .image_extent(vk::Extent3D { width: 64, height: 64, depth: 1 })
        };
        let range = |aspect| vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
        let read = |out: &xl_vk::HostBuffer| -> (f32, u8) {
            let b = out.bytes();
            let f = f32::from_le_bytes(b[4 * 100..4 * 101].try_into().expect("4 bytes"));
            (f, b[texels as usize * 4 + 100])
        };
        let dv = &gpu.device;
        // Into the twins.
        gpu.run_once(|cb| unsafe {
            for x in [&i, &d, &s] {
                ready(gpu, cb, x);
            }
            let ds = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            dv.cmd_clear_depth_stencil_image(cb, i.image, vk::ImageLayout::GENERAL, &vk::ClearDepthStencilValue { depth: 0.25, stencil: 7 }, &[range(ds)]);
            super::super::record::full_barrier(gpu, cb);
            twin_copy(gpu, cb, &i, &twins, true, None);
            dv.cmd_copy_image_to_buffer(cb, d.image, vk::ImageLayout::GENERAL, out.buffer, &[region(vk::ImageAspectFlags::COLOR, 0)]);
            dv.cmd_copy_image_to_buffer(cb, s.image, vk::ImageLayout::GENERAL, out.buffer, &[region(vk::ImageAspectFlags::COLOR, texels * 4)]);
        })
        .expect("a run");
        assert_eq!(read(&out), (0.25, 7), "the twins hold the image's depth and stencil");
        // And back.
        gpu.run_once(|cb| unsafe {
            dv.cmd_clear_color_image(cb, d.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.75; 4] }, &[range(vk::ImageAspectFlags::COLOR)]);
            dv.cmd_clear_color_image(cb, s.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { uint32: [3; 4] }, &[range(vk::ImageAspectFlags::COLOR)]);
            super::super::record::full_barrier(gpu, cb);
            twin_copy(gpu, cb, &i, &twins, false, Some((0, 0, 1)));
            dv.cmd_copy_image_to_buffer(cb, i.image, vk::ImageLayout::GENERAL, out.buffer, &[region(vk::ImageAspectFlags::DEPTH, 0)]);
            dv.cmd_copy_image_to_buffer(cb, i.image, vk::ImageLayout::GENERAL, out.buffer, &[region(vk::ImageAspectFlags::STENCIL, texels * 4)]);
        })
        .expect("a run");
        assert_eq!(read(&out), (0.75, 3), "the image takes back what shaders wrote to its twins");
        out.destroy(gpu);
    }

    /// A view reads channels as the title's mapping says, over A8's own.
    #[test]
    fn views_read_channels_as_mapped() {
        use vk::ComponentSwizzle as S;
        assert_eq!(swizzle(IDENTITY, false) & 0xfff, IDENTITY & 0xfff);
        assert_eq!(swizzle(0, false) & 0xfff, IDENTITY & 0xfff, "no mapping given: identity");
        // 0x1000: red everywhere (a grayscale read), not identity.
        let c = components(swizzle(0x1000, false));
        assert_eq!((c.r, c.g, c.b, c.a), (S::R, S::R, S::R, S::R));
        let id = components(swizzle(IDENTITY, false));
        assert_eq!((id.r, id.g, id.b, id.a), (S::IDENTITY, S::IDENTITY, S::IDENTITY, S::IDENTITY));
        // A8: (0, 0, 0, r).
        let a8 = components(swizzle(IDENTITY, true));
        assert_eq!((a8.r, a8.g, a8.b, a8.a), (S::ZERO, S::ZERO, S::ZERO, S::R));
        // (b, g, r, 1): a BGRX read.
        let m = 0x1000 | 2 | 1 << 3 | 0 << 6 | 5 << 9;
        let c = components(swizzle(m, false));
        assert_eq!((c.r, c.g, c.b, c.a), (S::B, S::G, S::R, S::ONE));
        // (a, a, a, a) over A8: r of the image everywhere.
        let c = components(swizzle(0x1000 | 3 | 3 << 3 | 3 << 6 | 3 << 9, true));
        assert_eq!((c.r, c.g, c.b, c.a), (S::R, S::R, S::R, S::R));
    }

    /// Images of formats the GPU cannot store to are still written through
    /// views of others of their size (the title's lighting writes its
    /// R11G11B10 target through R32_UINT views), and an image made for
    /// storage is still viewed in formats that cannot be (sRGB).
    #[test]
    fn images_are_written_and_viewed_through_other_formats() {
        let name = "images_are_written_and_viewed_through_other_formats";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let image = |dxgi: u32| {
            let mut w = [0u32; 14];
            w[0] = 3;
            w[4] = 64;
            w[6] = 64;
            w[7] = 1 | 1 << 16;
            w[8] = dxgi;
            w[9] = 1;
            make(gpu, &crate::resource::ResourceDesc::from_words(&w), 0).expect("an image")
        };
        // R11G11B10_FLOAT, R10G10B10A2_UNORM, R8G8B8A8_UNORM_SRGB, B8G8R8A8_UNORM, R9G9B9E5.
        for dxgi in [26, 24, 29, 87, 67, 28, 10] {
            let i = image(dxgi);
            let own = features(gpu, i.format).contains(vk::FormatFeatureFlags::STORAGE_IMAGE);
            eprintln!("{name}: dxgi {dxgi} as {:?}: storage by itself {own}, made for {:?}", i.format, i.usage);
            assert!(i.usage.contains(vk::ImageUsageFlags::STORAGE), "dxgi {dxgi} ({:?}) can be written", i.format);
            let same = super::super::formats::same_size(i.format);
            assert!(i.view_as(gpu, same[0], None, 0, 1, 0, 1, false, IDENTITY).is_some(), "a {:?} view of dxgi {dxgi}", same[0]);
            assert!(i.view_as(gpu, vk::Format::UNDEFINED, None, 0, 1, 0, 1, false, IDENTITY).is_some(), "its own view of dxgi {dxgi}");
        }
        // An R8G8B8A8_UNORM image (storage) viewed as sRGB (no storage).
        let i = image(28);
        assert!(i.view_as(gpu, vk::Format::R8G8B8A8_SRGB, None, 0, 1, 0, 1, false, IDENTITY).is_some(), "an sRGB view of a storage image");
    }

    /// Tests that choose how uploads run, one at a time.
    pub(crate) static UPLOAD_MODE: Mutex<()> = Mutex::new(());

    pub(crate) fn texture_desc(width: u32, height: u32, slices: u32, mips: u32, dxgi: u32) -> ResourceDesc {
        let mut w = [0u32; 14];
        (w[0], w[4], w[6], w[7], w[8], w[9]) = (3, width, height, slices | mips << 16, dxgi, 1);
        ResourceDesc::from_words(&w)
    }

    /// Bytes that differ everywhere (a texture's stand-in).
    pub(crate) fn noise(bytes: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        let mut v = Vec::with_capacity(bytes + 8);
        while v.len() < bytes {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.extend_from_slice(&x.to_le_bytes());
        }
        v.truncate(bytes);
        v
    }

    /// The upload as it was: the texture read into a fresh zeroed
    /// allocation, detiled under the staging lock (`upload_cost` compares).
    fn upload_as_before(gpu: &Gpu, image: &Image, va: u64, layout: &xl_formats::texture::Layout) {
        let mut tiled = vec![0u8; layout.size as usize];
        read_title(va, &mut tiled);
        let n = layout.desc.element_bytes as usize;
        let block = layout.desc.block.max(1);
        let mut parts = Vec::new();
        let mut total = 0usize;
        for mip in 0..image.mips.min(layout.mips.len() as u32) {
            let m = &layout.mips[mip as usize];
            let row = m.width as usize * n;
            let bytes = row * m.height as usize;
            for slice in 0..image.layers {
                parts.push((mip, slice, total, row, bytes, m.width, m.height));
                total += bytes.next_multiple_of(16);
            }
        }
        super::super::ahead::upload(
            gpu,
            total as u64,
            |staging| {
                let mut copies = Vec::new();
                for &(mip, slice, offset, row, bytes, w, h) in &parts {
                    if layout.detile(&tiled, mip, slice, &mut staging[offset..offset + bytes], row, row * h as usize).is_err() {
                        continue;
                    }
                    let texels = |e: u32, full: u32| (e * block).min((full >> mip).max(1));
                    copies.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(offset as u64)
                            .buffer_row_length(w * block)
                            .buffer_image_height(h * block)
                            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(mip).base_array_layer(slice).layer_count(1))
                            .image_extent(vk::Extent3D { width: texels(w, image.extent.width), height: texels(h, image.extent.height), depth: 1 }),
                    );
                }
                (!copies.is_empty()).then_some(copies)
            },
            |cb, buffer, base, mut copies| {
                for c in &mut copies {
                    c.buffer_offset += base;
                }
                super::super::record::full_barrier(gpu, cb);
                // SAFETY: recording a copy into our image, in GENERAL layout.
                unsafe { gpu.device.cmd_copy_buffer_to_image(cb, buffer, image.image, vk::ImageLayout::GENERAL, &copies) };
                super::super::record::full_barrier(gpu, cb);
            },
        )
        .expect("an upload");
    }

    /// Every mip of every slice of `image`, read back from the GPU.
    pub(crate) fn texels_of(gpu: &Gpu, image: &Image, layout: &xl_formats::texture::Layout) -> Vec<u8> {
        let n = layout.desc.element_bytes as usize;
        let block = layout.desc.block.max(1);
        let mut copies = Vec::new();
        let mut total = 0u64;
        for mip in 0..image.mips.min(layout.mips.len() as u32) {
            let m = &layout.mips[mip as usize];
            let bytes = (m.width as usize * n * m.height as usize) as u64;
            let texels = |e: u32, full: u32| (e * block).min((full >> mip).max(1));
            for slice in 0..image.layers {
                copies.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(total)
                        .buffer_row_length(m.width * block)
                        .buffer_image_height(m.height * block)
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(mip).base_array_layer(slice).layer_count(1))
                        .image_extent(vk::Extent3D { width: texels(m.width, image.extent.width), height: texels(m.height, image.extent.height), depth: 1 }),
                );
                total += bytes.next_multiple_of(16);
            }
        }
        let out = gpu.host_buffer(total, vk::BufferUsageFlags::TRANSFER_DST).expect("a buffer");
        gpu.run_once(|cb| {
            super::super::record::full_barrier(gpu, cb);
            // SAFETY: recording a copy out of our image, in GENERAL layout.
            unsafe { gpu.device.cmd_copy_image_to_buffer(cb, image.image, vk::ImageLayout::GENERAL, out.buffer, &copies) };
        })
        .expect("a run");
        let v = out.bytes().to_vec();
        out.destroy(gpu);
        v
    }

    /// An upload whose bytes the worker threads read and detile
    /// (`XEL_VK_UPLOAD_LATER=1`) puts the same texels in the image as one
    /// done at once, and as the upload did before: block-compressed with
    /// mips, an array, plain texels; many at once in one batch.
    #[test]
    fn uploads_put_the_same_texels_however_they_run() {
        let name = "uploads_put_the_same_texels_however_they_run";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let _one = UPLOAD_MODE.lock().unwrap_or_else(|e| e.into_inner());
        // BC7 2048x256 with 7 mips (the streamed kind), BC1 with a full
        // chain, RGBA8 array of 3 with mips, R8 single.
        let kinds = [(2048, 256, 1, 7, 98), (512, 512, 1, 10, 71), (64, 64, 3, 4, 28), (1024, 1024, 1, 1, 61), (256, 256, 1, 7, 98)];
        let mut made = Vec::new();
        for (k, &(w, h, slices, mips, dxgi)) in kinds.iter().enumerate() {
            let desc = texture_desc(w, h, slices, mips, dxgi);
            let texture = crate::resource::texture_layout(&desc).expect("a console layout");
            let layout = texture.planes[0].layout.clone();
            let memory = noise(layout.size as usize, 0x9e37_79b9 + k as u64);
            // Four images of the same memory: as before, at once, later, during the call.
            let images: Vec<Image> = (0..4).map(|_| make(gpu, &desc, 0).expect("an image")).collect();
            made.push((layout, memory, images));
        }
        for (layout, memory, images) in &made {
            let va = memory.as_ptr() as u64;
            upload_as_before(gpu, &images[0], va, layout);
            LATER.store(0, Ordering::Relaxed);
            upload(gpu, &images[1], va, layout).expect("an upload");
            LATER.store(1, Ordering::Relaxed);
            upload(gpu, &images[2], va, layout).expect("an upload later");
            LATER.store(2, Ordering::Relaxed);
            assert!(!later(), "by default not later outside a sync or recheck");
            let fills = super::super::ahead::fills();
            assert!(later(), "by the worker threads inside one");
            upload(gpu, &images[3], va, layout).expect("an upload filled meanwhile");
            drop(fills);
        }
        LATER.store(-1, Ordering::Relaxed);
        // The submission waits for the bytes.
        super::super::record::flush_ahead(gpu).expect("submitted");
        for (k, (layout, _, images)) in made.iter().enumerate() {
            let before = texels_of(gpu, &images[0], layout);
            assert!(before.iter().any(|&b| b != 0), "kind {k}: something was uploaded");
            assert!(before == texels_of(gpu, &images[1], layout), "kind {k}: read into this thread's scratch, the same texels");
            assert!(before == texels_of(gpu, &images[2], layout), "kind {k}: read and detiled by a worker thread, the same texels");
            assert!(before == texels_of(gpu, &images[3], layout), "kind {k}: by a worker thread during the call, the same texels");
        }
    }

    /// An image let go of while work recorded ahead of the next submission
    /// still writes it stays until that submission has run, however many
    /// frames go by first.
    #[test]
    fn an_image_outlives_the_upload_recorded_ahead() {
        let name = "an_image_outlives_the_upload_recorded_ahead";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let _one = UPLOAD_MODE.lock().unwrap_or_else(|e| e.into_inner());
        let desc = texture_desc(64, 64, 1, 1, 28);
        let layout = crate::resource::texture_layout(&desc).expect("a console layout").planes[0].layout.clone();
        let memory = noise(layout.size as usize, 77);
        let image = make(gpu, &desc, 0).expect("an image");
        let handle = image.image;
        let before = super::super::record::submitted();
        LATER.store(0, Ordering::Relaxed);
        upload(gpu, &image, memory.as_ptr() as u64, &layout).expect("an upload");
        LATER.store(-1, Ordering::Relaxed);
        drop(image);
        let waiting = || GONE.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|g| g.2 == handle);
        assert!(waiting());
        let now = crate::queue::frames_now();
        for frame in 2..6 {
            collect_at(gpu, now + frame);
            // (Another test's submission may have carried the upload.)
            assert!(waiting() || super::super::record::submitted() > before, "destroyed with its upload not yet submitted");
        }
        // Gone once what was submitted by then has run (other tests'
        // submissions, recorded meanwhile, may count: they run too).
        for frame in 6..30 {
            super::super::record::flush_ahead(gpu).expect("submitted");
            super::super::record::wait_for(gpu, super::super::record::submitted());
            collect_at(gpu, now + frame);
            if !waiting() {
                break;
            }
        }
        assert!(!waiting(), "gone once the upload has run");
    }

    /// Uploads asked for by several threads at once, their bytes read and
    /// detiled by the worker threads, most images let go of right after;
    /// meanwhile frames go by, the batches are submitted and the images
    /// let go of are destroyed. The device survives, and the images kept
    /// hold their texels.
    #[test]
    fn uploads_evictions_and_submissions_at_once() {
        let name = "uploads_evictions_and_submissions_at_once";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let _one = UPLOAD_MODE.lock().unwrap_or_else(|e| e.into_inner());
        const THREADS: usize = 4;
        const ROUNDS: usize = 60;
        let kinds = [(256, 256, 1, 7, 98), (64, 64, 3, 4, 28), (512, 512, 1, 10, 71), (1024, 512, 1, 1, 61)];
        // (desc, layout, memory, what the upload as it was puts in an image)
        let made: Vec<_> = kinds
            .iter()
            .enumerate()
            .map(|(k, &(w, h, slices, mips, dxgi))| {
                let desc = texture_desc(w, h, slices, mips, dxgi);
                let layout = crate::resource::texture_layout(&desc).expect("a console layout").planes[0].layout.clone();
                let memory = noise(layout.size as usize, 0x51ed_270b + k as u64);
                let image = make(gpu, &desc, 0).expect("an image");
                upload_as_before(gpu, &image, memory.as_ptr() as u64, &layout);
                (desc, layout, memory, image)
            })
            .collect();
        super::super::record::flush_ahead(gpu).expect("submitted");
        let expected: Vec<Vec<u8>> = made.iter().map(|(_, layout, _, image)| texels_of(gpu, image, layout)).collect();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let kept: Mutex<Vec<(usize, Image)>> = Mutex::new(Vec::new());
        let now = crate::queue::frames_now();
        LATER.store(1, Ordering::Relaxed);
        std::thread::scope(|s| {
            let submitter = s.spawn(|| {
                let (mut frame, mut submissions) = (now + 2, 0u32);
                while !stop.load(Ordering::Relaxed) {
                    super::super::record::flush_ahead(gpu).expect("submitted");
                    frame += 1;
                    submissions += 1;
                    collect_at(gpu, frame);
                }
                submissions
            });
            let uploaders: Vec<_> = (0..THREADS)
                .map(|t| {
                    let (made, kept) = (&made, &kept);
                    s.spawn(move || {
                        for round in 0..ROUNDS {
                            let k = (t + round) % made.len();
                            let (desc, layout, memory, _) = &made[k];
                            let image = make(gpu, desc, 0).expect("an image");
                            if round % 2 == 0 {
                                // As a heap sync does: filled by the time it returns.
                                let _fills = super::super::ahead::fills();
                                upload(gpu, &image, memory.as_ptr() as u64, layout).expect("an upload");
                            } else {
                                upload(gpu, &image, memory.as_ptr() as u64, layout).expect("an upload");
                            }
                            if round % 5 == 4 {
                                kept.lock().unwrap_or_else(|e| e.into_inner()).push((k, image));
                            }
                            // (Else let go of here, its upload perhaps not submitted yet.)
                        }
                    })
                })
                .collect();
            for u in uploaders {
                u.join().expect("an uploader");
            }
            stop.store(true, Ordering::Relaxed);
            assert!(submitter.join().expect("the submitter") > 0);
        });
        LATER.store(-1, Ordering::Relaxed);
        super::super::record::flush_ahead(gpu).expect("submitted");
        let kept = kept.into_inner().unwrap_or_else(|e| e.into_inner());
        assert_eq!(kept.len(), THREADS * (ROUNDS / 5));
        for (k, image) in &kept {
            assert!(texels_of(gpu, image, &made[*k].1) == expected[*k], "kind {k}: the texels of an image uploaded meanwhile");
        }
        drop(kept);
        for frame in 0..4 {
            collect_at(gpu, now + 1000 + frame);
        }
    }

    /// What a frame's uploads cost the submitting thread while a scene
    /// streams in (`--nocapture` prints it): some 215 MB in ~560 uploads,
    /// most of them a few hundred KiB, as in the slow frames of the run of
    /// 2026-12-09 (33 ms of uploads a frame).
    #[test]
    fn upload_cost() {
        let name = "upload_cost";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let _one = UPLOAD_MODE.lock().unwrap_or_else(|e| e.into_inner());
        // (count, width, height, mips, dxgi)
        let kinds = [(250, 2048, 256, 7, 98), (280, 256, 256, 7, 98), (20, 1024, 1024, 11, 98), (8, 2048, 2048, 12, 98)];
        let mut textures = Vec::new();
        let mut bytes = 0u64;
        for &(count, w, h, mips, dxgi) in &kinds {
            let desc = texture_desc(w, h, 1, mips, dxgi);
            let layout = crate::resource::texture_layout(&desc).expect("a console layout").planes[0].layout.clone();
            for k in 0..count {
                let memory = noise(layout.size as usize, 77 + k);
                bytes += layout.size;
                textures.push((make(gpu, &desc, 0).expect("an image"), memory, layout.clone()));
            }
        }
        let mb = bytes as f64 / 1e6;
        let mut best = [f64::MAX; 5];
        // The scratch reused against as before, in this thread's CPU time
        // (both do all their work on it, in the calls), each round
        // measured back to back: the best round's ratio. The wall time of
        // each, best over all rounds, is what is printed; compared, it
        // told the load of the other tests running alongside (a third
        // either way at a load of 30), not the two ways.
        let cpu = || {
            let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            // SAFETY: a clock read into our value.
            unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
            t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 / 1e6
        };
        let mut reused = f64::MAX;
        // The first round makes the staging chunks.
        for round in 0..8 {
            let mut this = [0f64; 2];
            // As before; in the call (`=0`); during a sync (the default);
            // later (`=1`).
            for mode in 0..4 {
                LATER.store([0, 0, 2, 1][mode], Ordering::Relaxed);
                let t = std::time::Instant::now();
                let on_cpu = cpu();
                let fills = (mode == 2).then(super::super::ahead::fills);
                for (image, memory, layout) in &textures {
                    let va = memory.as_ptr() as u64;
                    if mode == 0 {
                        upload_as_before(gpu, image, va, layout);
                    } else {
                        upload(gpu, image, va, layout).expect("an upload");
                    }
                }
                drop(fills);
                let calls = t.elapsed().as_secs_f64() * 1e3;
                let on_cpu = cpu() - on_cpu;
                super::super::ahead::wait_fills();
                let all = t.elapsed().as_secs_f64() * 1e3;
                best[mode] = best[mode].min(calls);
                if mode < 2 {
                    this[mode] = on_cpu;
                }
                if mode == 3 {
                    best[4] = best[4].min(all);
                }
                super::super::record::flush_ahead(gpu).expect("submitted");
            }
            if round > 0 {
                reused = reused.min(this[1] / this[0]);
            }
        }
        LATER.store(-1, Ordering::Relaxed);
        eprintln!(
            "{name}: {} uploads, {mb:.0} MB, on the calling thread: as before {:.1} ms; XEL_VK_UPLOAD_LATER=0 (scratch reused) {:.1} ms; default (filled by {} worker threads during the sync, waited for at its end) {:.1} ms; XEL_VK_UPLOAD_LATER=1 {:.1} ms in the calls, the bytes in staging after {:.1} ms",
            textures.len(),
            best[0],
            best[1],
            super::super::workers::threads(),
            best[2],
            best[3],
            best[4]
        );
        assert!(reused < 1.15, "reusing the scratch is no slower ({reused:.2} of as before's CPU time at best)");
    }

    /// An image the GPU writes is fingerprinted less and less often while
    /// it does not change, never less than once in [`FED_EVERY_MOST`].
    #[test]
    fn quiet_fed_images_are_checked_less_often() {
        assert_eq!((1..=7).map(fed_every).collect::<Vec<_>>(), [2, 4, 8, 16, 32, 32, 32]);
        assert_eq!(fed_every(40), FED_EVERY_MOST);
        assert_eq!(fed_every(u32::MAX), FED_EVERY_MOST);
    }

    /// Fingerprints taken together on the worker threads are those taken
    /// one by one: small textures, one of several parts, one over
    /// [`WHOLE`] (by samples), and none at all.
    #[test]
    fn prints_taken_together_are_those_taken_alone() {
        let sizes = [0usize, 1, 100, 4096, 65536 + 3, (1 << 20) - 1, 1 << 20, (3 << 20) + 5, 700_000, 12, (WHOLE as usize) + 4096, 90_112];
        let buffers: Vec<Vec<u8>> = sizes.iter().enumerate().map(|(k, &n)| noise(n, 5 + k as u64)).collect();
        let ranges: Vec<(u64, u64)> = buffers.iter().map(|b| (b.as_ptr() as u64, b.len() as u64)).collect();
        let alone: Vec<u64> = ranges.iter().map(|&(va, size)| print_of(va, size, true)).collect();
        assert_eq!(prints_of(&ranges), alone);
        assert_eq!(prints_of(&ranges[3..4]), alone[3..4]);
        assert!(prints_of(&[]).is_empty());
        // Many small ones (handed out in groups).
        let many: Vec<(u64, u64)> = (0..3000).map(|k| ranges[3 + k % 3]).collect();
        let prints = prints_of(&many);
        assert!(prints.iter().enumerate().all(|(k, &p)| p == alone[3 + k % 3]));
    }

    /// What a frame's fingerprints cost the submitting thread
    /// (`--nocapture` prints it): 80 MB, the most [`recheck`] takes in a
    /// frame, in textures of the streamed sizes, one by one as before and
    /// together.
    #[test]
    fn fingerprint_cost() {
        let sizes: Vec<usize> = (0..80).map(|k| [720_896, 90_112, 24_576, 3 << 20][k % 4]).collect();
        let total: usize = sizes.iter().sum();
        let memory = noise(total, 99);
        let mut at = memory.as_ptr() as u64;
        let ranges: Vec<(u64, u64)> = sizes
            .iter()
            .map(|&n| {
                at += n as u64;
                (at - n as u64, n as u64)
            })
            .collect();
        // As before: a fresh zeroed buffer for each, four threads started
        // for each of 1 MiB and more.
        let before = |va: u64, size: u64| {
            let part = |at: u64, n: u64| {
                let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
                let mut buf = vec![0u8; n as usize];
                read_title(at, &mut buf);
                // One word at a time into one state.
                let mut words = buf.chunks_exact(8);
                for c in &mut words {
                    h = (h ^ u64::from_le_bytes(c.try_into().expect("8 bytes"))).wrapping_mul(0x0100_0000_01b3).rotate_left(29);
                }
                let mut w = [0u8; 8];
                w[..words.remainder().len()].copy_from_slice(words.remainder());
                h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0100_0000_01b3).rotate_left(29);
                h
            };
            let parts = print_parts(va, size);
            let prints: Vec<u64> = if parts.len() == 1 {
                vec![part(va, size)]
            } else {
                std::thread::scope(|s| {
                    let threads: Vec<_> = parts.iter().map(|&(a, n)| s.spawn(move || part(a, n))).collect();
                    threads.into_iter().map(|t| t.join().expect("a part")).collect()
                })
            };
            print_of_parts(size, &prints) | 1
        };
        let mut best = [f64::MAX; 3];
        let mut prints = [Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..5 {
            let t = std::time::Instant::now();
            prints[0] = ranges.iter().map(|&(va, size)| before(va, size)).collect();
            best[0] = best[0].min(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            prints[1] = ranges.iter().map(|&(va, size)| print_of(va, size, true)).collect();
            best[1] = best[1].min(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            prints[2] = prints_of(&ranges);
            best[2] = best[2].min(t.elapsed().as_secs_f64() * 1e3);
        }
        assert!(prints[1] == prints[2], "the same fingerprints one by one and together");
        assert_eq!(prints[0].len(), prints[1].len());
        eprintln!("fingerprint_cost: {} textures, {:.0} MB: as before {:.1} ms, one by one now {:.1} ms, together {:.1} ms ({} worker threads)", ranges.len(), total as f64 / 1e6, best[0], best[1], best[2], super::super::workers::threads());
    }

    /// A whole fingerprint taken in parts sees a byte changed in any part,
    /// and is the same when nothing changed.
    #[test]
    fn whole_prints_in_parts_see_every_byte() {
        let mut buf = vec![7u8; (2 << 20) + 13];
        let (va, size) = (buf.as_ptr() as u64, buf.len() as u64);
        assert!(size >= PRINT_PARTS_FROM, "taken in parts");
        let p = print_of(va, size, true);
        assert_eq!(print_of(va, size, true), p, "the same bytes, the same print");
        for at in [0, (1 << 20) + 5, buf.len() - 1] {
            buf[at] ^= 1;
            assert_ne!(print_of(va, size, true), p, "byte {at} changed");
            buf[at] ^= 1;
        }
        assert_eq!(print_of(va, size, true), p);
    }

    /// A texture whose memory the title placed (`crate::streamed`) is
    /// loaded once for that placement, its kernel watch dropped, and left
    /// alone by later looks; written by the GPU or released, it is final no
    /// more and is loaded and watched as before.
    #[test]
    fn a_placed_texture_is_loaded_once_and_left_alone_until_released() {
        let name = "a_placed_texture_is_loaded_once_and_left_alone_until_released";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if let Err(why) = crate::dirty::available() {
            return xl_vk::skip_test(name, why);
        }
        let _serial = crate::streamed::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        crate::streamed::tests::reset();
        crate::streamed::tests::set_active(true);
        let base = shared(64);
        let image = of_placed(gpu, base, &texture_desc(64, 64, 1, 1, 28)).expect("an image");
        let Some((at, size, _)) = range_of(&image) else {
            crate::streamed::tests::set_active(false);
            let_go_placed(base);
            return xl_vk::skip_test(name, "no console layout for RGBA8");
        };
        let tracked = |at: u64, size: u64| TRACKED.lock().unwrap().contains_key(&(at, at + size));
        // Before its placement: watched, as any.
        load(gpu, &image);
        assert!(tracked(at, size) && !is_final(&image));
        // Listed over its watch, as [`recheck`] lists a new image.
        let id = TRACKED.lock().unwrap().get(&(at, at + size)).expect("watched").id();
        WATCHERS.lock().unwrap().get_or_insert_default().entry(id).or_default().push(Arc::downgrade(&image));
        let uploads = crate::streamed::tests::uploads();
        // Placed (one window: addresses as they are).
        let one = crate::streamed::Windows { cpu: 0, size: 0, gpu: 0 };
        crate::streamed::placed(one, &[(base, 64 * 4096)]);
        drop_final_watches(gpu);
        assert!(!tracked(at, size), "its watch dropped");
        assert!(is_final(&image));
        assert_eq!(crate::streamed::tests::uploads(), uploads + 1, "loaded once for the placement");
        let g = image.print.load(Ordering::Relaxed);
        assert_eq!(g & crate::streamed::FINAL, crate::streamed::FINAL);
        // Looked at again, written by the title meanwhile: nothing read.
        // SAFETY: our mapping.
        unsafe { *((base + 4096) as *mut u8) = 7 };
        crate::dirty::poll();
        load(gpu, &image);
        assert!(check_kernel(gpu, &image), "final counts as tracked");
        assert_eq!(crate::streamed::tests::uploads(), uploads + 1, "not loaded again");
        assert!(!tracked(at, size), "and not watched again");
        assert_eq!(written_generation(at, size), Some((g, 0)));
        // The GPU writes some of it: final no more, loaded at its next check.
        gpu_wrote(0, vec![(base + 0x100, base + 0x200)]);
        // (The writes are handed over in order: other tests' queued ahead
        // of this one are done first.)
        super::super::record::wait_for(gpu, super::super::record::submitted());
        gpu_writes_done(gpu);
        assert_eq!(crate::streamed::final_over(at, size), None);
        load(gpu, &image);
        assert!(!is_final(&image) && tracked(at, size), "watched again");
        assert_ne!(image.print.load(Ordering::Relaxed), g, "loaded again");
        // Placed again (looked up at its new view), then released: final
        // until the release only.
        crate::streamed::placed(one, &[(base, 64 * 4096)]);
        drop_final_watches(gpu);
        load(gpu, &image);
        assert!(is_final(&image) && !tracked(at, size));
        assert_eq!(crate::streamed::tests::uploads(), uploads + 2, "once for the new placement");
        crate::streamed::released(one, base, 64 * 4096);
        load(gpu, &image);
        assert!(!is_final(&image) && tracked(at, size), "released: watched again");
        assert_eq!(crate::streamed::tests::uploads(), uploads + 2);
        crate::streamed::tests::reset();
        crate::streamed::tests::set_active(false);
        drop(image);
        let_go_placed(base);
    }

    /// A texture prepared ahead before its memory was placed (its view is
    /// made in the place, `crate::texevents`) is taken as loaded for the
    /// placement when its sampled bytes are unchanged, and loaded once
    /// more when they changed.
    #[test]
    fn a_texture_prepared_before_its_placement_is_taken_as_final() {
        let name = "a_texture_prepared_before_its_placement_is_taken_as_final";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if let Err(why) = crate::dirty::available() {
            return xl_vk::skip_test(name, why);
        }
        // Alone on the textures prepared ahead, which are on for it (another
        // test drops what is not taken). Locks in one order everywhere
        // (streamed SERIAL, then the textures-ahead lock, as `mip_tests`),
        // each taken once.
        let _serial = crate::streamed::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _one = super::super::heaps::tests::hold_ahead();
        crate::streamed::tests::reset();
        crate::streamed::tests::set_active(true);
        let one = crate::streamed::Windows { cpu: 0, size: 0, gpu: 0 };
        let desc = texture_desc(64, 64, 1, 1, 28);
        for changed in [false, true] {
            let base = shared(16);
            // SAFETY: our mapping.
            unsafe { std::ptr::write_bytes(base as *mut u8, 0x5a, 64 << 10) };
            super::super::texahead::offer(gpu, base, &desc);
            super::super::texahead::settle();
            if changed {
                // SAFETY: our mapping (the first bytes are sampled).
                unsafe { *(base as *mut u8) = 1 };
            }
            crate::streamed::placed(one, &[(base, 64 << 10)]);
            let uploads = crate::streamed::tests::uploads();
            let image = of_placed(gpu, base, &desc).expect("an image");
            load(gpu, &image);
            assert!(is_final(&image));
            let g = crate::streamed::final_over(base, 64 * 64 * 4).expect("final");
            assert_eq!(image.print.load(Ordering::Relaxed), g);
            assert_eq!(crate::streamed::tests::uploads(), uploads + u64::from(changed), "loaded again only if changed");
            drop(image);
            let_go_placed(base);
        }
        crate::streamed::tests::reset();
        crate::streamed::tests::set_active(false);
    }

    /// What a frame of texture checks costs the lane while a scene is shown
    /// (`--nocapture` prints it): 1,024 textures of 256x256 RGBA8 (256 MiB)
    /// loaded from title memory and looked up every frame, as the slot
    /// syncs do, after a poll and a recheck. As before
    /// (`XEL_STREAMED_EVENTS=0`): each watched, and fingerprinted as one
    /// whose pages are mapped twice (the pager's windows: 27,000 of 28,000
    /// textures in the play runs); with chunk events: each in a placed
    /// chunk, final.
    #[test]
    #[ignore = "a benchmark: cargo test --release -p xl-gpu --lib -- --ignored placed_texture_frame_cost --nocapture"]
    fn placed_texture_frame_cost() {
        let name = "placed_texture_frame_cost";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if let Err(why) = crate::dirty::available() {
            return xl_vk::skip_test(name, why);
        }
        let _serial = crate::streamed::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (count, bytes) = (1024u64, 256u64 << 10);
        let one = crate::streamed::Windows { cpu: 0, size: 0, gpu: 0 };
        let mut results = Vec::new();
        for events in [false, true] {
            crate::streamed::tests::reset();
            crate::streamed::tests::set_active(events);
            let base = shared(count * bytes / 4096);
            for k in 0..count {
                // SAFETY: our mapping.
                unsafe { std::ptr::write_bytes((base + k * bytes) as *mut u8, k as u8, bytes as usize) };
            }
            if events {
                crate::streamed::placed(one, &(0..count).map(|k| (base + k * bytes, bytes)).collect::<Vec<_>>());
            }
            let images: Vec<Arc<Image>> = (0..count).map(|k| of_placed(gpu, base + k * bytes, &texture_desc(256, 256, 1, 1, 28)).expect("an image")).collect();
            recheck(gpu, 64);
            if !events {
                // Mapped twice: fingerprinted once a frame while used.
                for i in &images {
                    if !i.gpu_fed.swap(true, Ordering::Relaxed) {
                        FED.lock().unwrap().push(Arc::downgrade(i));
                    }
                }
            }
            for i in &images {
                load(gpu, i);
            }
            super::super::ahead::wait_fills();
            super::super::record::flush_ahead(gpu).expect("submitted");
            let _ = super::super::timing::parts_for_test(1);
            let frames = 8u64;
            let mut ms = 0.0f64;
            for _ in 0..frames {
                crate::queue::next_frame_for_test();
                let t = std::time::Instant::now();
                crate::dirty::poll();
                recheck(gpu, 64);
                for i in &images {
                    i.touch();
                    load(gpu, i);
                }
                super::super::ahead::wait_fills();
                ms += t.elapsed().as_secs_f64() * 1e3;
                super::super::record::flush_ahead(gpu).expect("submitted");
            }
            super::super::record::wait_for(gpu, super::super::record::submitted());
            let label = if events { "placed chunks final (events)" } else { "watched and fingerprinted (XEL_STREAMED_EVENTS=0)" };
            eprintln!("{name}: {label}: lane {:.2} ms a frame", ms / frames as f64);
            eprintln!("{name}:   parts: {}", super::super::timing::parts_for_test(frames));
            eprintln!("{name}:   {}", crate::streamed::line(frames));
            results.push(ms / frames as f64);
            for k in 0..count {
                let_go_placed(base + k * bytes);
            }
            drop(images);
            FED.lock().unwrap().retain(|w| w.strong_count() > 0);
        }
        crate::streamed::tests::reset();
        crate::streamed::tests::set_active(false);
        assert!(results[1] < results[0], "final textures cost the lane less");
    }

    #[test]
    fn texture_generations_follow_writes() {
        if let Err(why) = crate::dirty::available() {
            return eprintln!("SKIPPED texture_generations_follow_writes: {why}");
        }
        let base = shared(64);
        let size = 16 * 4096;
        let g1 = written_generation(base, size).map(|g| g.0).expect("tracked");
        crate::dirty::poll();
        assert_eq!(written_generation(base, size).map(|g| g.0), Some(g1), "unchanged");
        // SAFETY: our mapping.
        unsafe { *((base + 5 * 4096 + 3) as *mut u8) = 9 };
        crate::dirty::poll();
        let g2 = written_generation(base, size).map(|g| g.0).expect("tracked");
        assert_ne!(g2, g1, "a write is seen");
        crate::dirty::poll();
        assert_eq!(written_generation(base, size).map(|g| g.0), Some(g2), "once");
        assert_ne!(g2 & 1 << 63, 0, "never a fingerprint's or 0");
        // An alias of another size over the same pages, and a neighbour
        // sharing the last page.
        let alias = written_generation(base + 4096, 4096).map(|g| g.0).expect("alias tracked");
        let next = written_generation(base + size - 100, 4096).map(|g| g.0).expect("neighbour tracked");
        // SAFETY: our mapping.
        unsafe { *((base + 4096) as *mut u8) = 1 };
        crate::dirty::poll();
        assert_ne!(written_generation(base + 4096, 4096).map(|g| g.0), Some(alias), "the alias sees it");
        assert_ne!(written_generation(base, size).map(|g| g.0), Some(g2), "the first sees it too");
        assert_eq!(written_generation(base + size - 100, 4096).map(|g| g.0), Some(next), "not the neighbour's bytes");
    }
}
