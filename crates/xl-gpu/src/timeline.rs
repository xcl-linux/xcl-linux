//! Spans of the title's GPU calls (for a frame timeline; off here).

pub struct Span;

pub fn span(_what: &'static str) -> Span {
    Span
}

impl Span {
    pub fn end(self) {}
}
