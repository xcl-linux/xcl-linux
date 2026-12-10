//! Translates one shader container file (a console compiler's output, say)
//! and prints whether it translates and what it binds.
//!
//!   cargo run --release -p xl-shader --example translate_file -- FILE

fn main() {
    // The host the game runs on, as `p4_fspx` sets it (an AMD RDNA card, waves of 32 and
    // 64); `K_HOST=generic`: no host-specific forms.
    if std::env::var("K_HOST").map_or(true, |v| v != "generic") {
        xl_shader::emit::set_host_max_wave(64);
        xl_shader::emit::set_host_rdna(true);
    }
    if std::env::var_os("K_RECORDS").is_some() {
        let views = 1u32 << 21;
        xl_shader::emit::set_view_heap_limit(views - 1);
        xl_shader::emit::set_records(views - 1 - (2 * xl_shader::emit::RECORDS_CHUNKS + 2));
        xl_shader::emit::set_record_twins(xl_shader::emit::RECORD_TWINS);
    }
    let path = std::env::args().nth(1).expect("FILE");
    let bytes = std::fs::read(&path).expect("read");
    // `K_LAYOUT=1`: each native program's root-parameter layout (as the
    // console's metadata gives it) on stderr.
    if std::env::var_os("K_LAYOUT").is_some()
        && let Ok(c) = xl_shader::Container::parse(&bytes)
        && let Some(part) = c
            .part(xl_shader::FourCC::DXIL)
            .or_else(|| c.part(xl_shader::FourCC::ACCC))
        && let Ok(ps) = xl_shader::native_programs(part.data)
    {
        for (n, p) in ps.iter().enumerate() {
            eprintln!("PROGRAM {n} wave64={} spilled={} io={:?}", p.wave64, xl_shader::spill::is_spilled(p), p.io);
            for e in &p.layout {
                eprintln!("  {e:?}");
            }
        }
    }
    // `K_DIS=1`: the native programs' instructions (offset, name, operands) on stderr, from
    // the part `translate` reads (the `DXIL` part's, else `ACCC`).
    if std::env::var_os("K_DIS").is_some()
        && let Ok(c) = xl_shader::Container::parse(&bytes)
        && let Some(part) = c
            .part(xl_shader::FourCC::DXIL)
            .or_else(|| c.part(xl_shader::FourCC::ACCC))
        && let Ok(ps) = xl_shader::native_programs(part.data)
    {
        for (n, p) in ps.iter().enumerate() {
            eprintln!("PROGRAM {n}");
            for i in xl_shader::gfx10::decode(&p.code).unwrap_or_default() {
                eprintln!(
                    "{:#07x} {:<24} {:?}",
                    i.offset,
                    i.name().unwrap_or("?"),
                    i.fields(p.wave64)
                );
            }
        }
    }
    match xl_shader::Container::parse(&bytes) {
        Ok(c) => {
            let parts: Vec<String> = c
                .parts
                .iter()
                .map(|p| format!("{:?} ({} bytes)", p.fourcc, p.data.len()))
                .collect();
            println!("parts: {}", parts.join(", "));
            // `--code OUT`: the console's native code, for a disassembler.
            // Compute: the `ACCC` part; graphics: the `DXIL` part, whose `XDAT`
            // index holds the stages' native code. Written whether or not the
            // shader then translates.
            // `--code-dxil OUT`: the `DXIL` part's code even when an `ACCC` part is there too.
            // A console-compiled compute container carries both, and `translate` reads the
            // `DXIL` part's; the title's 0x218 programs are in the `ACCC` (FSPX) form.
            let dxil_first = std::env::args().any(|a| a == "--code-dxil");
            if let Some(out) = std::env::args()
                .skip_while(|a| a != "--code" && a != "--code-dxil")
                .nth(1)
                && let Some(part) = if dxil_first {
                    c.part(xl_shader::FourCC::DXIL)
                } else {
                    c.part(xl_shader::FourCC::ACCC)
                        .or_else(|| c.part(xl_shader::FourCC::DXIL))
                }
            {
                match xl_shader::native_programs(part.data) {
                    Ok(ps) => {
                        for (n, p) in ps.iter().enumerate() {
                            let file = if ps.len() == 1 {
                                out.clone()
                            } else {
                                format!("{out}.{n}")
                            };
                            std::fs::write(&file, &p.code).expect("write code");
                            println!("native code: {} bytes -> {file}", p.code.len());
                        }
                    }
                    Err(e) => println!("native programs: {e}"),
                }
            }
        }
        Err(e) => {
            println!("not a container: {e}");
            return;
        }
    }
    match xl_shader::emit::translate(&bytes) {
        Ok(s) => {
            println!(
                "translates: {} bytes of DXIL, {} user-data dwords",
                s.dxil.len(),
                s.user_data.len()
            );
            if std::env::var_os("K_HASH").is_some() {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                format!("{s:?}").hash(&mut h);
                println!("HASH {:016x}", h.finish());
            }
            // `K_OUT=<file>`: the host DXIL written there.
            if let Some(out) = std::env::var_os("K_OUT") {
                std::fs::write(out, &s.dxil).expect("write");
            }
            for u in &s.user_data {
                println!("  user data {u:?}");
            }
        }
        Err(e) => println!("does not translate: {e}"),
    }
}
