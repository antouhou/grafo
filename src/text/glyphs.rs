use super::{bitmap, colr::ColrGlyph, outline};
use crate::core::GlyphContent;
use cosmic_text::{CacheKey, CacheKeyFlags, Font};
use lyon::path::PathEvent;
use swash::{
    scale::{outline::Outline, ScaleContext},
    zeno::{Angle, Transform, Verb},
    Tag,
};

/// Reusable storage for extracting glyphs from resolved cosmic-text fonts.
/// Can be owned by a rendering thread independently of the shaping font system.
#[derive(Default)]
pub struct CosmicGlyphExtractor {
    scale_context: ScaleContext,
    outline: Outline,
    events: Vec<PathEvent>,
    color_glyph: ColrGlyph,
    bitmap_pixels: Vec<u8>,
}

impl CosmicGlyphExtractor {
    /// Extracts a glyph using the font and weight that produced its cache key.
    /// Prefers COLR glyphs, then outlines, then embedded bitmaps.
    /// The returned content is borrowed until the next extraction.
    pub fn glyph_content(&mut self, font: &Font, key: &CacheKey) -> Option<GlyphContent<'_>> {
        if self
            .color_glyph
            .extract(font, key, &mut self.scale_context, &mut self.outline)
        {
            return Some(GlyphContent::Colr(self.color_glyph.borrow()));
        }
        let swash_font = font.as_swash();
        let mut scaler = self
            .scale_context
            .builder(swash_font)
            .size(f32::from_bits(key.font_size_bits))
            .hint(false);
        let weight_tag = Tag::from_be_bytes(*b"wght");
        if let Some(variation) = swash_font.variations().find_by_tag(weight_tag) {
            let weight =
                f32::from(key.font_weight.0).clamp(variation.min_value(), variation.max_value());
            scaler = scaler.normalized_coords(
                swash_font
                    .variations()
                    .normalized_coords([(weight_tag, weight)]),
            );
        }
        let mut scaler = scaler.build();
        let has_outline = scaler.scale_outline_into(key.glyph_id, &mut self.outline);
        let has_outline_segments = has_outline
            && self
                .outline
                .verbs()
                .iter()
                .any(|verb| matches!(verb, Verb::LineTo | Verb::QuadTo | Verb::CurveTo));
        if !has_outline_segments {
            if let Some(bitmap) = bitmap::extract(font, key, &mut self.bitmap_pixels) {
                return Some(GlyphContent::Bitmap(bitmap));
            }
        }
        if !has_outline {
            return None;
        }
        if key.flags.contains(CacheKeyFlags::FAKE_ITALIC) {
            self.outline.transform(&Transform::skew(
                Angle::from_degrees(14.0),
                Angle::from_degrees(0.0),
            ));
        }
        outline::collect_events(&self.outline, &mut self.events);
        Some(GlyphContent::Outline(&self.events))
    }
}
