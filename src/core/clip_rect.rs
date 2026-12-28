use super::TransformInstance;

/// Placement and child clipping for a clipping rectangle.
#[derive(Clone, Copy, Debug)]
pub struct ClipRectOptions {
    /// Transforms the rectangle without moving its children. Must preserve axis alignment.
    pub transform: Option<TransformInstance>,
    /// Clips descendants to the rectangle. Defaults to `true`.
    pub clips_children: bool,
}

impl Default for ClipRectOptions {
    fn default() -> Self {
        Self {
            transform: None,
            clips_children: true,
        }
    }
}

impl ClipRectOptions {
    /// Clips children to the supplied bounds without a transform.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn transform(mut self, transform: TransformInstance) -> Self {
        self.transform = Some(transform);
        self
    }

    pub fn clips_children(mut self, clips_children: bool) -> Self {
        self.clips_children = clips_children;
        self
    }
}
