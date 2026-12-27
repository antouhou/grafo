use super::types::CachedShapeDrawData;
use super::SceneState;
use crate::core::shape::{CachedShapeHandle, ShapeDrawOptions, ShapeResources};

impl CachedShapeDrawData {
    pub(crate) fn new(shape: CachedShapeHandle, options: ShapeDrawOptions) -> Self {
        Self::prepare(shape, options, 1.0, &mut ShapeResources::new()).unwrap()
    }
}

impl SceneState {
    pub(crate) fn is_text_glyph(&self, node_id: usize) -> bool {
        self.text_glyphs.contains_key(&node_id)
    }
}
