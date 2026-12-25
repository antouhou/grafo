use super::{colr, MathRect};
use lyon::path::PathEvent;
use std::hash::Hash;

/// A glyph placed in logical, y-down text coordinates, including shaping offsets
#[derive(Debug, Clone, Copy)]
pub struct PositionedGlyph<Key> {
    pub key: Key,
    pub position: (f32, f32),
}

/// Pixel representation of an embedded glyph bitmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlyphBitmapFormat {
    /// One linear coverage byte per pixel, to be painted with the text fill.
    Alpha8,
    /// RGBA8, premultiplied in linear space and then encoded as sRGB.
    Rgba8,
    /// BGRA8 with sRGB channels premultiplied in encoded space.
    Bgra8,
}

pub struct GlyphBitmap<'a> {
    /// Tightly packed rows in `format`, starting at the top-left pixel.
    pub pixels: &'a [u8],
    pub format: GlyphBitmapFormat,
    pub pixel_size: (u32, u32),
    /// Logical bounds relative to the glyph origin, independent of pixel dimensions.
    pub bounds: [(f32, f32); 2],
}

/// Borrowed glyph data in logical, y-down coordinates relative to the glyph origin.
/// Font size and variations have already been applied
pub enum GlyphContent<'a> {
    /// Complete contours
    Outline(&'a [PathEvent]),
    /// A color glyph described by COLR paint commands.
    Colr(colr::Glyph<'a>),
    /// A raster glyph.
    Bitmap(GlyphBitmap<'a>),
}

/// A cursor over already positioned glyphs. Grafo never does anything related to layout; That's
/// responsibility of the caller.
pub trait TextSource {
    /// Identifies glyph content, including font, size, variations, and palette.
    /// Placement is excluded. Equal keys must identify identical glyph content
    /// across all text sources sharing a [`SceneContext`](crate::SceneContext).
    type GlyphKey: Eq + Hash;

    /// Full text rectangle in logical text coordinates, before the scene transform.
    /// Must be independent of glyph iteration and visibility hints. `None` means unspecified.
    fn bounds(&self) -> Option<MathRect> {
        None
    }

    /// Called before iteration with bounds of a parent shape, if any. `None` means no bounds - all
    /// glyphs. An empty rectangle has no visible glyphs.
    /// Sources may omit glyphs wholly outside the bounds, or ignore this hint. This is purely for
    /// optimization purposes, so we can skip processing for glyphs that are not visible anyway.
    fn set_visible_bounds(&mut self, _bounds: Option<MathRect>) {}

    fn next_glyph(&mut self) -> Option<PositionedGlyph<Self::GlyphKey>>;

    /// Should return the actual draw data for the glyph. `None` draws nothing.
    /// Callers must not depend on this being called for every positioned glyph - once the glyph
    /// is cached, this method won't be called for the same glyph again
    fn glyph_content(&mut self, key: &Self::GlyphKey) -> Option<GlyphContent<'_>>;
}

impl<Source: TextSource + ?Sized> TextSource for &mut Source {
    type GlyphKey = Source::GlyphKey;

    fn bounds(&self) -> Option<MathRect> {
        (**self).bounds()
    }

    fn set_visible_bounds(&mut self, bounds: Option<MathRect>) {
        (**self).set_visible_bounds(bounds);
    }

    fn next_glyph(&mut self) -> Option<PositionedGlyph<Self::GlyphKey>> {
        (**self).next_glyph()
    }

    fn glyph_content(&mut self, key: &Self::GlyphKey) -> Option<GlyphContent<'_>> {
        (**self).glyph_content(key)
    }
}
