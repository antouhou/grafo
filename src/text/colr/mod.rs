use super::outline;
use crate::core::{colr, BlendMode, TransformInstance};
use ahash::HashMap;
use cosmic_text::{CacheKey, CacheKeyFlags, Font};
use lyon::{math::point, path::FillRule, path::PathEvent};
use skrifa::{
    color::{Brush, Color, ColorPainter, CompositeMode, Transform},
    raw::types::BoundingBox,
    FontRef, GlyphId, MetadataProvider, Tag,
};
use std::ops::Range;
use std::ptr;
use swash::scale::{outline::Outline, ScaleContext, Scaler};
use swash::Tag as SwashTag;

mod paint;

pub(super) fn font_face(font: &Font) -> Option<FontRef<'_>> {
    let offset = font.as_swash().offset as usize;
    let directory = font.data().get(offset..)?.as_ptr();
    FontRef::fonts(font.data())
        .filter_map(Result::ok)
        .find(|face| {
            ptr::eq(
                face.table_directory().offset_data().as_bytes().as_ptr(),
                directory,
            )
        })
}

fn blend_mode(mode: CompositeMode) -> BlendMode {
    match mode {
        CompositeMode::Clear => BlendMode::Clear,
        CompositeMode::Src => BlendMode::Source,
        CompositeMode::Dest => BlendMode::Destination,
        CompositeMode::SrcOver => BlendMode::SourceOver,
        CompositeMode::DestOver => BlendMode::DestinationOver,
        CompositeMode::SrcIn => BlendMode::SourceIn,
        CompositeMode::DestIn => BlendMode::DestinationIn,
        CompositeMode::SrcOut => BlendMode::SourceOut,
        CompositeMode::DestOut => BlendMode::DestinationOut,
        CompositeMode::SrcAtop => BlendMode::SourceAtop,
        CompositeMode::DestAtop => BlendMode::DestinationAtop,
        CompositeMode::Xor => BlendMode::Xor,
        CompositeMode::Plus => BlendMode::Plus,
        CompositeMode::Screen => BlendMode::Screen,
        CompositeMode::Overlay => BlendMode::Overlay,
        CompositeMode::Darken => BlendMode::Darken,
        CompositeMode::Lighten => BlendMode::Lighten,
        CompositeMode::ColorDodge => BlendMode::ColorDodge,
        CompositeMode::ColorBurn => BlendMode::ColorBurn,
        CompositeMode::HardLight => BlendMode::HardLight,
        CompositeMode::SoftLight => BlendMode::SoftLight,
        CompositeMode::Difference => BlendMode::Difference,
        CompositeMode::Exclusion => BlendMode::Exclusion,
        CompositeMode::Multiply => BlendMode::Multiply,
        CompositeMode::HslHue => BlendMode::Hue,
        CompositeMode::HslSaturation => BlendMode::Saturation,
        CompositeMode::HslColor => BlendMode::Color,
        CompositeMode::HslLuminosity => BlendMode::Luminosity,
        CompositeMode::Unknown => BlendMode::Clear,
    }
}

#[derive(Default)]
pub(super) struct ColrGlyph {
    events: Vec<PathEvent>,
    commands: Vec<colr::PaintCommand>,
    outlines: HashMap<GlyphId, Range<usize>>,
}

impl ColrGlyph {
    pub(super) fn borrow(&self) -> colr::Glyph<'_> {
        colr::Glyph {
            path_events: &self.events,
            commands: &self.commands,
        }
    }

    pub(super) fn extract(
        &mut self,
        font: &Font,
        key: &CacheKey,
        scale_context: &mut ScaleContext,
        outline: &mut Outline,
    ) -> bool {
        if font
            .as_swash()
            .table(SwashTag::from_be_bytes(*b"COLR"))
            .is_none()
        {
            return false;
        }
        let Some(face) = font_face(font) else {
            return false;
        };
        let Some(glyph) = face
            .color_glyphs()
            .get(GlyphId::new(u32::from(key.glyph_id)))
        else {
            return false;
        };
        let palettes = face.color_palettes();
        let Some(palette) = palettes.get(0) else {
            return false;
        };
        self.events.clear();
        self.commands.clear();
        self.outlines.clear();
        let scale = f32::from_bits(key.font_size_bits) / f32::from(font.metrics().units_per_em);
        let skew = if key.flags.contains(CacheKeyFlags::FAKE_ITALIC) {
            -14.0_f32.to_radians().tan()
        } else {
            0.0
        };
        self.commands.push(colr::PaintCommand::PushTransform(
            TransformInstance::affine_2d(scale, 0.0, skew * scale, scale, 0.0, 0.0),
        ));
        let location = face
            .axes()
            .location([(Tag::new(b"wght"), f32::from(key.font_weight.0))]);
        let scaler = scale_context
            .builder(font.as_swash())
            .hint(false)
            .normalized_coords(location.coords().iter().map(|coord| coord.to_bits()))
            .build();
        let mut painter = ColrPainter {
            glyph: self,
            scaler,
            outline,
            palette: palette.colors(),
            has_failed: false,
        };
        let result = glyph.paint(&location, &mut painter);
        if let Err(error) = result {
            tracing::warn!(glyph_id = key.glyph_id, %error, "Could not extract COLR glyph");
            return false;
        }
        if painter.has_failed {
            return false;
        }
        self.commands.push(colr::PaintCommand::PopTransform);
        self.borrow().to_bundle().is_ok()
    }
}

struct ColrPainter<'a> {
    glyph: &'a mut ColrGlyph,
    scaler: Scaler<'a>,
    outline: &'a mut Outline,
    palette: &'a [Color],
    has_failed: bool,
}

impl ColorPainter for ColrPainter<'_> {
    fn push_transform(&mut self, transform: Transform) {
        self.glyph.commands.push(colr::PaintCommand::PushTransform(
            TransformInstance::affine_2d(
                transform.xx,
                -transform.yx,
                -transform.xy,
                transform.yy,
                transform.dx,
                -transform.dy,
            ),
        ));
    }

    fn pop_transform(&mut self) {
        self.glyph.commands.push(colr::PaintCommand::PopTransform);
    }

    fn push_clip_glyph(&mut self, glyph_id: GlyphId) {
        let range = self.glyph.outlines.entry(glyph_id).or_insert_with(|| {
            let start = self.glyph.events.len();
            if let Ok(glyph_id) = u16::try_from(glyph_id.to_u32()) {
                if !self.scaler.scale_outline_into(glyph_id, self.outline) {
                    self.has_failed = true;
                } else {
                    outline::append_events(self.outline, &mut self.glyph.events);
                }
            } else {
                self.has_failed = true;
            }
            start..self.glyph.events.len()
        });
        self.glyph.commands.push(colr::PaintCommand::PushClip {
            path_events: range.clone(),
            fill_rule: FillRule::NonZero,
        });
    }

    fn push_clip_box(&mut self, bounds: BoundingBox<f32>) {
        let start = self.glyph.events.len();
        let corners = [
            point(bounds.x_min.floor(), -bounds.y_max.ceil()),
            point(bounds.x_max.ceil(), -bounds.y_max.ceil()),
            point(bounds.x_max.ceil(), -bounds.y_min.floor()),
            point(bounds.x_min.floor(), -bounds.y_min.floor()),
        ];
        self.glyph.events.push(PathEvent::Begin { at: corners[0] });
        for pair in corners.windows(2) {
            self.glyph.events.push(PathEvent::Line {
                from: pair[0],
                to: pair[1],
            });
        }
        self.glyph.events.push(PathEvent::End {
            last: corners[3],
            first: corners[0],
            close: true,
        });
        self.glyph.commands.push(colr::PaintCommand::PushClip {
            path_events: start..self.glyph.events.len(),
            fill_rule: FillRule::NonZero,
        });
    }

    fn pop_clip(&mut self) {
        self.glyph.commands.push(colr::PaintCommand::PopClip);
    }

    fn fill(&mut self, brush: Brush<'_>) {
        if paint::paints_nothing(&brush) {
            return;
        }
        if let Some(paint) = paint::convert(brush, self.palette) {
            self.glyph.commands.push(colr::PaintCommand::Fill(paint));
        } else {
            self.has_failed = true;
        }
    }

    fn push_layer(&mut self, mode: CompositeMode) {
        self.glyph
            .commands
            .push(colr::PaintCommand::PushLayer(blend_mode(mode)));
    }

    fn pop_layer(&mut self) {
        self.glyph.commands.push(colr::PaintCommand::PopLayer);
    }
}

#[cfg(test)]
mod tests;
