//! Color glyph drawing commands based on the [OpenType COLR rendering model].
//!
//! A [`TextSource`](crate::TextSource) supplies outlines and paints in drawing order.
//! Resolve palette colors in the source and use [`Paint::TextFill`] for the text foreground.
//!
//! [OpenType COLR rendering model]: https://learn.microsoft.com/en-us/typography/opentype/spec/colr#colr-version-1-rendering-algorithm

use super::{BlendMode, Fill, TransformInstance};
pub use conversion::BundleConversionError;
use lyon::path::{FillRule, PathEvent};
use std::ops::Range;

mod conversion;

/// The paint applied by [`PaintCommand::Fill`].
// Keep paints inline to avoid a heap allocation per drawing operation.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum Paint {
    /// The text fill with its alpha multiplied by `opacity`.
    TextFill { opacity: f32 },
    /// A solid color or gradient supplied by the glyph.
    Intrinsic(Fill),
}

/// A drawing operation in a [`Glyph`].
// Keep paints inline to avoid a heap allocation per drawing operation.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum PaintCommand {
    PushTransform(TransformInstance),
    PopTransform,
    /// Intersects the current clip with the path under the current transform.
    PushClip {
        /// A range of complete contours in [`Glyph::path_events`].
        /// Several commands can reference the same range.
        path_events: Range<usize>,
        fill_rule: FillRule,
    },
    PopClip,
    /// Paints the current clip using the current transform.
    Fill(Paint),
    /// Starts a transparent layer, composited onto its parent on [`Self::PopLayer`].
    PushLayer(BlendMode),
    PopLayer,
}

/// A color glyph in logical, y-down coordinates relative to the glyph origin.
pub struct Glyph<'a> {
    /// Contiguous paths referenced by [`PaintCommand::PushClip`].
    pub path_events: &'a [PathEvent],
    /// Drawing operations in paint order. Each push must have a matching pop.
    pub commands: &'a [PaintCommand],
}
