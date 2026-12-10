//! Tests of textures over streamed mip memory (`crate::mips`,
//! `XEL_MIP_EVENTS`): uploaded once from the swap-in, let go of at the
//! release, never stale after the memory is used again, and the same
//! texels as the old path.

use super::*;
use crate::mips::tests::ONE;
use crate::mips::{released, swapped_in};

/// Fresh memory of ours, `pages` 4 KiB pages on 64 KiB pieces with a free
/// piece each side (the write watches split by such pieces).
fn shared(pages: u64) -> u64 {
    const PIECE: u64 = 64 << 10;
    let len = (pages * 4096).next_multiple_of(PIECE);
    // SAFETY: fresh mappings, ours alone; never unmapped.
    unsafe {
        let reserve = libc::mmap(std::ptr::null_mut(), (len + 4 * PIECE) as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
        assert_ne!(reserve, libc::MAP_FAILED);
        let at = (reserve as u64 + PIECE).next_multiple_of(PIECE) + PIECE;
        let fd = libc::memfd_create(c"mip-test".as_ptr(), libc::MFD_CLOEXEC);
        assert_eq!(libc::ftruncate(fd, len as i64), 0);
        let p = libc::mmap(at as *mut _, len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0);
        libc::close(fd);
        assert_eq!(p as u64, at);
        at
    }
}

fn fill(at: u64, bytes: &[u8]) {
    // SAFETY: our mapping, as long as the bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
}

/// Mip events heard (or not) for the test's time; the final ranges
/// cleared before and after.
struct Events(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>, #[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl Events {
    fn on(on: bool) -> Events {
        let g = crate::mips::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // Images are made: not while textures prepared ahead are counted.
        let a = super::super::texahead::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::mips::tests::reset();
        crate::streamed::tests::reset();
        crate::mips::tests::set_active(on);
        Events(g, a)
    }
    fn set(&self, on: bool) {
        crate::mips::tests::set_active(on);
    }
}

impl Drop for Events {
    fn drop(&mut self) {
        crate::mips::tests::reset();
        crate::mips::tests::set_active(false);
    }
}

/// What the uploads and copies asked so far have put in the images.
fn settle(gpu: &Gpu) {
    super::super::ahead::wait_fills();
    super::super::record::flush_ahead(gpu).expect("submitted");
    super::super::record::wait_for(gpu, super::super::record::submitted());
}

fn layout_of(desc: &ResourceDesc) -> xl_formats::texture::Layout {
    crate::resource::texture_layout(desc).expect("a console layout").planes[0].layout.clone()
}

/// Texels of `bytes` read the old way: an image at memory of its own,
/// watched, loaded at its first look.
fn texels_the_old_way(gpu: &Gpu, desc: &ResourceDesc, bytes: &[u8]) -> Vec<u8> {
    let at = shared((bytes.len() as u64).div_ceil(4096));
    fill(at, bytes);
    let image = of_placed(gpu, at, desc).expect("an image");
    load(gpu, &image);
    settle(gpu);
    let t = super::tests::texels_of(gpu, &image, &layout_of(desc));
    drop(image);
    let_go_placed(at);
    t
}

const STREAMED: (u32, u32, u32, u32, u32) = (256, 256, 1, 7, 98);

fn desc_of(k: (u32, u32, u32, u32, u32)) -> ResourceDesc {
    super::tests::texture_desc(k.0, k.1, k.2, k.3, k.4)
}

/// A mip texture's levels are uploaded once from their swap-in: looks
/// after it read nothing, a write of the title's into it meanwhile (its
/// next levels' reads landing) is not loaded, and the next swap-in loads
/// it once more.
#[test]
fn mip_levels_are_uploaded_once_from_their_swap_in() {
    let name = "mip_levels_are_uploaded_once_from_their_swap_in";
    let gpu = match xl_vk::gpu() {
        Ok(g) => g,
        Err(e) => return xl_vk::skip_test(name, e),
    };
    if let Err(why) = crate::dirty::available() {
        return xl_vk::skip_test(name, why);
    }
    let _e = Events::on(true);
    let desc = desc_of(STREAMED);
    let size = layout_of(&desc).size;
    let base = shared(size.div_ceil(4096));
    fill(base, &super::tests::noise(size as usize, 1));
    swapped_in(ONE, base, size);
    let uploads = crate::streamed::tests::uploads();
    let image = of_placed(gpu, base, &desc).expect("an image");
    load(gpu, &image);
    assert!(is_final(&image));
    assert_eq!(crate::streamed::tests::uploads(), uploads + 1, "loaded once at its first look");
    let g = image.print.load(Ordering::Relaxed);
    assert_eq!(g & crate::mips::MIP, crate::mips::MIP);
    for _ in 0..4 {
        fill(base + 4096, &[9; 64]);
        crate::dirty::poll();
        recheck(gpu, 64);
        load(gpu, &image);
    }
    assert_eq!(crate::streamed::tests::uploads(), uploads + 1, "not loaded again before the next swap-in");
    assert!(!TRACKED.lock().unwrap().contains_key(&(base, base + size)), "not watched");
    swapped_in(ONE, base, size);
    load(gpu, &image);
    assert_eq!(crate::streamed::tests::uploads(), uploads + 2, "once more for the new level set");
    assert_ne!(image.print.load(Ordering::Relaxed), g);
    settle(gpu);
    let mut now = super::tests::noise(size as usize, 1);
    now[4096..4096 + 64].fill(9);
    assert_eq!(super::tests::texels_of(gpu, &image, &layout_of(&desc)), texels_the_old_way(gpu, &desc, &now), "what the memory holds at the swap-in");
    drop(image);
    let_go_placed(base);
}

/// At the release of its memory a mip texture's image leaves our maps at
/// once, slots showing it may let it go once it is not looked up, and its
/// device memory goes with the last of them. The old way it stays in our
/// maps until the budget runs short (the texture-budget thrash). Prints
/// the bytes held after the release each way (`--nocapture`).
#[test]
fn released_mip_memory_lets_its_images_go() {
    let name = "released_mip_memory_lets_its_images_go";
    let gpu = match xl_vk::gpu() {
        Ok(g) => g,
        Err(e) => return xl_vk::skip_test(name, e),
    };
    let desc = desc_of(STREAMED);
    let size = layout_of(&desc).size;
    let count = 16u64;
    let mut held_after = Vec::new();
    for events in [false, true] {
        let e = Events::on(events);
        let base = shared(count * size.div_ceil(4096));
        let mut weak = Vec::new();
        let mut shown = Vec::new();
        for k in 0..count {
            let at = base + k * size.div_ceil(4096) * 4096;
            fill(at, &super::tests::noise(size as usize, k + 2));
            // (The old way hears no mip event.)
            if events {
                swapped_in(ONE, at, size);
            }
            let image = of_placed(gpu, at, &desc).expect("an image");
            load(gpu, &image);
            weak.push(Arc::downgrade(&image));
            // Half are still shown by a slot.
            if k % 2 == 0 {
                shown.push(image);
            }
        }
        settle(gpu);
        if events {
            for k in 0..count {
                released(ONE, base + k * size.div_ceil(4096) * 4096, 1);
            }
        }
        let_go_released(gpu);
        let in_maps = |at: u64| BY_ADDRESS.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&(at, shape(&desc))));
        if events {
            assert!((0..count).all(|k| !in_maps(base + k * size.div_ceil(4096) * 4096)), "out of our maps at once");
            for i in &shown {
                assert!(i.released.load(Ordering::Relaxed));
                let used = i.used.load(Ordering::Relaxed);
                assert!(!stale_shown(i, used + 1), "kept while still looked up");
                assert!(stale_shown(i, used + SLOT_IDLE), "a slot lets it go once it is not");
            }
        } else {
            let missing: Vec<u64> = (0..count).filter(|&k| !in_maps(base + k * size.div_ceil(4096) * 4096)).collect();
            assert!(missing.is_empty(), "the old way: kept ({missing:?} not)");
        }
        // The slots let go.
        drop(shown);
        let held: u64 = weak.iter().filter_map(|w| w.upgrade()).map(|i| bytes_of(&i)).sum();
        let alive = weak.iter().filter(|w| w.strong_count() > 0).count();
        if events {
            assert_eq!(alive, 0, "every image gone");
        } else {
            assert_eq!(alive, count as usize);
        }
        eprintln!("{name}: {}: {alive} of {count} images, {} KiB of device memory held after the release", if events { "mip events" } else { "old path" }, held >> 10);
        held_after.push(held);
        for k in 0..count {
            let_go_placed(base + k * size.div_ceil(4096) * 4096);
        }
        drop(e);
    }
    assert!(held_after[1] < held_after[0]);
}

/// Memory released and used again for another level set is never shown
/// with the old one: the release heard, a release unheard but the fresh
/// read heard (the commit), or neither (only the new swap-in).
#[test]
fn no_stale_level_after_the_memory_is_used_again() {
    let name = "no_stale_level_after_the_memory_is_used_again";
    let gpu = match xl_vk::gpu() {
        Ok(g) => g,
        Err(e) => return xl_vk::skip_test(name, e),
    };
    if let Err(why) = crate::dirty::available() {
        return xl_vk::skip_test(name, why);
    }
    let desc = desc_of(STREAMED);
    let layout = layout_of(&desc);
    let size = layout.size;
    let (a, b) = (super::tests::noise(size as usize, 11), super::tests::noise(size as usize, 12));
    let want_b = texels_the_old_way(gpu, &desc, &b);
    assert_ne!(texels_the_old_way(gpu, &desc, &a), want_b);
    for heard in ["release", "fresh read", "swap-in only"] {
        let _e = Events::on(true);
        let base = shared(size.div_ceil(4096));
        fill(base, &a);
        swapped_in(ONE, base, size);
        let first = of_placed(gpu, base, &desc).expect("an image");
        load(gpu, &first);
        settle(gpu);
        match heard {
            "release" => released(ONE, base, 1),
            "fresh read" => crate::mips::fresh(ONE, base, size),
            _ => {}
        }
        let_go_released(gpu);
        fill(base, &b);
        swapped_in(ONE, base, size);
        let again = of_placed(gpu, base, &desc).expect("an image");
        if heard != "swap-in only" {
            assert!(!Arc::ptr_eq(&first, &again), "{heard}: a new image");
        }
        load(gpu, &again);
        settle(gpu);
        assert_eq!(super::tests::texels_of(gpu, &again, &layout), want_b, "{heard}: the new level set");
        drop((first, again));
        let_go_placed(base);
    }
}

/// The texels a mip texture shows are those the old path shows for the
/// same memory: block-compressed with its mips, an array with mips, a
/// plain single level.
#[test]
fn mip_events_show_the_texels_the_old_path_shows() {
    let name = "mip_events_show_the_texels_the_old_path_shows";
    let gpu = match xl_vk::gpu() {
        Ok(g) => g,
        Err(e) => return xl_vk::skip_test(name, e),
    };
    let kinds = [STREAMED, (2048, 256, 1, 7, 98), (512, 512, 1, 10, 71), (64, 64, 3, 4, 28), (128, 128, 1, 1, 61)];
    for (k, &kind) in kinds.iter().enumerate() {
        let desc = desc_of(kind);
        let layout = layout_of(&desc);
        let bytes = super::tests::noise(layout.size as usize, 100 + k as u64);
        let old = texels_the_old_way(gpu, &desc, &bytes);
        let _e = Events::on(true);
        let base = shared(layout.size.div_ceil(4096));
        fill(base, &bytes);
        swapped_in(ONE, base, layout.size);
        let image = of_placed(gpu, base, &desc).expect("an image");
        load(gpu, &image);
        assert!(is_final(&image), "{kind:?}: final");
        settle(gpu);
        assert_eq!(super::tests::texels_of(gpu, &image, &layout), old, "{kind:?}: the same texels");
        drop(image);
        let_go_placed(base);
    }
}

/// What streamed mips cost the lane (`--nocapture` prints it): 512
/// textures of 256x256 BC7 with 7 levels, looked up every frame; each
/// frame 1 in 8 gets a new level set, its reads landing over two frames
/// before its swap-in, and 1 in 64 of those left is streamed out (its
/// memory released, no longer looked up). The old way: each watched,
/// loaded at every write the kernel saw, kept in our maps after it is
/// streamed out; with mip events: loaded once at its swap-in, let go of at
/// its release. Also the images and device memory held after the
/// releases.
#[test]
#[ignore = "a benchmark: cargo test --release -p xl-gpu --lib -- --ignored streamed_mip_frame_cost --nocapture"]
fn streamed_mip_frame_cost() {
    let name = "streamed_mip_frame_cost";
    let gpu = match xl_vk::gpu() {
        Ok(g) => g,
        Err(e) => return xl_vk::skip_test(name, e),
    };
    if let Err(why) = crate::dirty::available() {
        return xl_vk::skip_test(name, why);
    }
    let desc = desc_of(STREAMED);
    let size = layout_of(&desc).size;
    let stride = size.div_ceil(4096) * 4096;
    let count = 512u64;
    let frames = 32u64;
    let mut results = Vec::new();
    for events in [false, true] {
        let e = Events::on(events);
        let base = shared(count * stride / 4096);
        let at = |k: u64| base + k * stride;
        let mut images: Vec<Option<Arc<Image>>> = Vec::new();
        for k in 0..count {
            fill(at(k), &super::tests::noise(size as usize, k + 1));
            if events {
                swapped_in(ONE, at(k), size);
            }
            images.push(Some(of_placed(gpu, at(k), &desc).expect("an image")));
        }
        recheck(gpu, 64);
        for i in images.iter().flatten() {
            load(gpu, i);
        }
        settle(gpu);
        let _ = super::super::timing::parts_for_test(1);
        let uploads = crate::streamed::tests::uploads();
        let mut out: Vec<std::sync::Weak<Image>> = Vec::new();
        let mut ms = 0.0f64;
        let mut seed = 1000u64;
        let mut swaps = 0u64;
        for f in 0..frames {
            crate::queue::next_frame_for_test();
            // The title's side: reads landing in halves, swap-ins, releases.
            for k in 0..count {
                if images[k as usize].is_none() {
                    continue;
                }
                let phase = (k + f) % 8;
                if phase == 0 || phase == 1 {
                    seed += 1;
                    let half = size / 2;
                    fill(at(k) + if phase == 0 { 0 } else { half }, &super::tests::noise(half as usize, seed));
                    if phase == 1 {
                        swaps += 1;
                        if events {
                            swapped_in(ONE, at(k), size);
                        }
                    }
                }
                if (k * 7 + f) % 64 == 63 {
                    out.push(Arc::downgrade(images[k as usize].as_ref().expect("shown")));
                    images[k as usize] = None;
                    if events {
                        released(ONE, at(k), 1);
                    }
                }
            }
            let t = std::time::Instant::now();
            crate::dirty::poll();
            recheck(gpu, 64);
            evict(gpu);
            for i in images.iter().flatten() {
                i.touch();
                load(gpu, i);
            }
            super::super::ahead::wait_fills();
            ms += t.elapsed().as_secs_f64() * 1e3;
            super::super::record::flush_ahead(gpu).expect("submitted");
        }
        settle(gpu);
        let up = crate::streamed::tests::uploads() - uploads;
        let parts = super::super::timing::parts_for_test(frames);
        let alive: Vec<Arc<Image>> = out.iter().filter_map(|w| w.upgrade()).collect();
        let held: u64 = alive.iter().map(|i| bytes_of(i)).sum();
        let label = if events { "mip events (XEL_MIP_EVENTS=1)" } else { "watched (old path)" };
        eprintln!("{name}: {label}: lane {:.2} ms a frame; level sets swapped in {:.1} a frame, uploads once {:.1} a frame", ms / frames as f64, swaps as f64 / frames as f64, up as f64 / frames as f64);
        eprintln!("{name}:   parts: {parts}");
        eprintln!("{name}:   streamed out {}: images still held {} ({:.1} MB of device memory)", out.len(), alive.len(), held as f64 / 1e6);
        eprintln!("{name}:   {}", crate::mips::line(frames));
        results.push(ms / frames as f64);
        drop(alive);
        for k in 0..count {
            let_go_placed(at(k));
        }
        drop(images);
        drop(e);
    }
    assert!(results[1] < results[0], "mip events cost the lane less");
}
