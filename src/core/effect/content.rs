use crate::core::effect;
use crate::core::{geometry, MathRect, PhysicalRect, Viewport};
use tracing::warn;

/// Output padding and capture scale for [`Scene::set_subtree_effect`](crate::Scene::set_subtree_effect).
///
/// The input contains the node and its descendants within the node's bounds.
/// Outsets add padding in logical screen pixels. Overflowing content does not expand the bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubtreeEffectConfig {
    pub left_outset: f32,
    pub top_outset: f32,
    pub right_outset: f32,
    pub bottom_outset: f32,
    /// Scale applied to the padded capture before filtering, in the range `(0.0, 1.0]`.
    /// Shaders operate in texels of the reduced texture. The result is upscaled
    /// to the same padded screen bounds when composited.
    pub downsample: f32,
}

impl Default for SubtreeEffectConfig {
    fn default() -> Self {
        Self {
            left_outset: 0.0,
            top_outset: 0.0,
            right_outset: 0.0,
            bottom_outset: 0.0,
            downsample: 1.0,
        }
    }
}

impl SubtreeEffectConfig {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets all output outsets to the same logical screen-space distance.
    pub fn outset(self, outset: f32) -> Self {
        self.outsets(outset, outset, outset, outset)
    }

    /// Sets the left, top, right, and bottom output outsets.
    pub fn outsets(mut self, left: f32, top: f32, right: f32, bottom: f32) -> Self {
        self.left_outset = left;
        self.top_outset = top;
        self.right_outset = right;
        self.bottom_outset = bottom;
        self
    }

    pub fn downsample(mut self, downsample: f32) -> Self {
        self.downsample = downsample;
        self
    }

    pub(crate) fn is_valid(self) -> bool {
        self.downsample > 0.0
            && self.downsample <= 1.0
            && [
                self.left_outset,
                self.top_outset,
                self.right_outset,
                self.bottom_outset,
            ]
            .iter()
            .all(|outset| outset.is_finite() && *outset >= 0.0)
    }
}

fn padded_output_bounds(input_bounds: MathRect, config: SubtreeEffectConfig) -> MathRect {
    MathRect::new(
        (
            input_bounds.min.x - config.left_outset,
            input_bounds.min.y - config.top_outset,
        )
            .into(),
        (
            input_bounds.max.x + config.right_outset,
            input_bounds.max.y + config.bottom_outset,
        )
            .into(),
    )
}

pub(crate) fn content_capture_output_bounds(
    logical_input_bounds: MathRect,
    config: SubtreeEffectConfig,
    viewport: Viewport,
    maximum_texture_dimension: u32,
) -> Option<PhysicalRect> {
    if !config.is_valid() {
        return None;
    }
    geometry::logical_rect_to_physical_rect(logical_input_bounds, viewport.scale_factor)?;
    let padded_bounds = padded_output_bounds(logical_input_bounds, config);
    let output_bounds =
        geometry::logical_rect_to_physical_rect(padded_bounds, viewport.scale_factor)?;
    if effect::validate_texture_size(
        output_bounds.size().to_u32(),
        viewport.physical_size.into(),
        maximum_texture_dimension,
    )
    .is_err()
    {
        warn!("skipping oversized content capture texture");
        return None;
    }
    Some(output_bounds)
}
