use super::{Color, Fill, MathRect, TransformInstance};

/// Default fill and shared paint coordinates for a group's descendants.
/// Explicit child fills override the group fill and use their own coordinates.
#[derive(Clone, Debug, Default)]
pub(crate) struct GroupDrawCommandOptions {
    /// Fill inherited by descendants without an explicit fill.
    pub fill: Option<Fill>,
    /// Texture fitting rectangle in group paint coordinates. `None` leaves it unspecified.
    #[expect(dead_code, reason = "Kept as reference for add_group")]
    pub texture_bounds: Option<MathRect>,
    /// Maps group paint coordinates to logical scene coordinates without moving descendants.
    /// Applies to this group's local gradient. `None` uses the identity transform.
    pub paint_to_scene_transform: Option<TransformInstance>,
}

#[expect(dead_code, reason = "Kept as reference for add_group")]
impl GroupDrawCommandOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fill(mut self, fill: Fill) -> Self {
        self.fill = Some(fill);
        self
    }

    pub fn color(self, color: impl Into<Color>) -> Self {
        self.fill(Fill::Solid(color.into()))
    }

    pub fn texture_bounds(mut self, bounds: MathRect) -> Self {
        self.texture_bounds = Some(bounds);
        self
    }

    pub fn paint_transform(mut self, transform: TransformInstance) -> Self {
        self.paint_to_scene_transform = Some(transform);
        self
    }
}
