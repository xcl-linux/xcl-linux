//! The trace programs with host ray queries (`xl_shader::emit::sites`,
//! `XEL_HOST_RT=1`) through dxil-spirv and spirv-val.

use super::*;
use super::tests::mapper_of;

/// `XEL_RT_CORPUS=<folder of <hash>.cdxil>`: every listed trace program there
/// translates with its sites as host ray queries, to SPIR-V that spirv-val
/// takes and that holds `OpRayQueryProceedKHR`; the programs not listed
/// translate as before. Game-derived input: without the variable it checks
/// nothing.
#[test]
fn listed_trace_programs_translate_to_valid_ray_queries() {
    let Some(folder) = std::env::var_os("XEL_RT_CORPUS") else {
        println!("XEL_RT_CORPUS not set: no trace programs to check");
        return;
    };
    let mut files: Vec<_> = std::fs::read_dir(&folder).expect("corpus").flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "cdxil")).collect();
    files.sort();
    let mut failed = Vec::new();
    let mut queried = 0;
    for path in &files {
        let bytes = std::fs::read(path).expect("container");
        let hash = xl_shader::emit::sites::hash(&bytes);
        let listed = xl_shader::emit::sites::listed(hash);
        let _ = xl_shader::emit::sites::last_note();
        let shader = xl_shader::emit::sites::with_host_rt(true, || xl_shader::emit::translate(&bytes));
        let note = xl_shader::emit::sites::last_note().unwrap_or_default();
        let shader = match shader {
            Ok(s) => s,
            Err(e) => {
                failed.push(format!("{hash:016x}: translation: {e}"));
                continue;
            }
        };
        let (m, opts) = mapper_of(&shader);
        let s = match translate(&shader.dxil, &opts, &m) {
            Ok(s) => s,
            Err(e) => {
                failed.push(format!("{hash:016x}: dxil-spirv: {e}"));
                continue;
            }
        };
        if let Some(Err(text)) = validate(&s.words, &opts).expect("running spirv-val") {
            failed.push(format!("{hash:016x}: spirv-val: {}", text.lines().next().unwrap_or("")));
            continue;
        }
        if let Some(out) = std::env::var_os("XEL_RT_DUMP") {
            let bytes: Vec<u8> = s.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&out).join(format!("{hash:016x}.spv")), bytes).expect("dump");
        }
        // OpRayQueryProceedKHR
        let proceeds = s.words.iter().filter(|&&w| w == (4 << 16 | 4477)).count();
        println!("{hash:016x} listed={listed} proceeds={proceeds} {note}");
        if listed {
            if !note.contains("host ray queries") || proceeds == 0 {
                failed.push(format!("{hash:016x}: walks kept: {note}"));
            } else {
                queried += 1;
            }
        }
    }
    println!("{queried} programs with host ray queries of {} files", files.len());
    assert!(failed.is_empty(), "{failed:#?}");
}
