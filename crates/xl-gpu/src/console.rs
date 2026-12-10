//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::atomic::{AtomicBool, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration; Series S has one range, counted as standard
    /// (7,776 MiB, the published console-mode figure).
    // shortcut: later system updates gave Series S titles more (amount not
    // published here); the title sizes nothing from this figure
    // (it goes by the device type), so update it if a title does.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    /// The GPU's pipe configuration, which the addresses of the XOR swizzle
    /// modes follow (textures the title's CPU reads or writes in one).
    pub const fn pipes(self) -> xl_formats::texture::Pipes {
        match self {
            Console::SeriesX => xl_formats::texture::Pipes::SERIES_X,
            Console::SeriesS => xl_formats::texture::Pipes::SERIES_S,
        }
    }

    /// `XEL_CONSOLE`'s value: `series-x` or `series-s` (also `x`, `s`,
    /// `seriesx`, `series_s`, any case); `None` for anything else.
    pub fn parse(text: &str) -> Option<Console> {
        let t: String = text.trim().to_ascii_lowercase().chars().filter(|c| !matches!(c, '-' | '_' | ' ')).collect();
        match t.as_str() {
            "seriesx" | "x" | "xboxseriesx" => Some(Console::SeriesX),
            "seriess" | "s" | "xboxseriess" => Some(Console::SeriesS),
            _ => None,
        }
    }

    /// The output size the console's own settings have: 4K on Series X,
    /// 1080p on Series S (its user-interface pool is sized for that).
    pub const fn native_output(self) -> (u32, u32) {
        match self {
            Console::SeriesX => (3840, 2160),
            Console::SeriesS => (1920, 1080),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }
}

static SERIES_S: AtomicBool = AtomicBool::new(false);

/// Set before the title starts.
pub fn set(console: Console) {
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
}

pub fn current() -> Console {
    if SERIES_S.load(Ordering::Relaxed) {
        Console::SeriesS
    } else {
        Console::SeriesX
    }
}

/// The console `XEL_CONSOLE` asks for (`env` reads a variable): Series X
/// unset; for a value not understood, Series X and what to say about it.
pub fn chosen(env: &dyn Fn(&str) -> Option<String>) -> (Console, Option<String>) {
    match env("XEL_CONSOLE") {
        None => (Console::SeriesX, None),
        Some(v) if v.trim().is_empty() => (Console::SeriesX, None),
        Some(v) => match Console::parse(&v) {
            Some(c) => (c, None),
            None => (Console::SeriesX, Some(format!("XEL_CONSOLE={v}: expected series-x or series-s; Series X is used"))),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(v: Option<&str>) -> impl Fn(&str) -> Option<String> {
        let v = v.map(str::to_owned);
        move |name: &str| if name == "XEL_CONSOLE" { v.clone() } else { None }
    }

    #[test]
    fn xel_console_picks_the_model_and_defaults_to_series_x() {
        assert_eq!(chosen(&env(None)), (Console::SeriesX, None));
        assert_eq!(chosen(&env(Some(""))), (Console::SeriesX, None));
        for s in ["series-s", "Series-S", "series_s", "seriess", "s", " S "] {
            assert_eq!(chosen(&env(Some(s))), (Console::SeriesS, None), "{s}");
        }
        for x in ["series-x", "SERIES-X", "x"] {
            assert_eq!(chosen(&env(Some(x))), (Console::SeriesX, None), "{x}");
        }
        let (c, warning) = chosen(&env(Some("one-x")));
        assert_eq!(c, Console::SeriesX);
        assert!(warning.unwrap().contains("one-x"));
    }

    /// What Series S changes, in one place: memory, tiling, output.
    #[test]
    fn series_s_has_less_memory_its_own_pipes_and_a_1080p_output() {
        let (xg, xs) = Console::SeriesX.title_memory();
        let (sg, ss) = Console::SeriesS.title_memory();
        assert_eq!((xg + xs) >> 20, 13824);
        assert_eq!((sg + ss) >> 20, 7776);
        assert_eq!(sg, 0);
        assert_ne!(Console::SeriesX.pipes(), Console::SeriesS.pipes());
        assert_eq!(Console::SeriesS.pipes(), xl_formats::texture::Pipes::SERIES_S);
        assert_eq!(Console::SeriesX.native_output(), (3840, 2160));
        assert_eq!(Console::SeriesS.native_output(), (1920, 1080));
    }
}
