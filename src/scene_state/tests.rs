use super::types::CachedShapeDrawData;
use super::{SceneError, SceneState};
use crate::core::shape::{CachedShapeHandle, ShapeDrawOptions, ShapeResources};
use crate::core::GeometryKey;

impl CachedShapeDrawData {
    pub(crate) fn new(shape: CachedShapeHandle, options: ShapeDrawOptions) -> Self {
        let tessellation = shape
            .select_tessellation(
                options.draw_mode,
                options.compositing.transform,
                1.0,
                &mut ShapeResources::new(),
            )
            .unwrap();
        Self::from_tessellation(shape, options, tessellation)
    }
}

impl SceneState {
    pub(crate) fn loaded_geometry(
        &self,
        key: GeometryKey,
    ) -> Result<CachedShapeHandle, SceneError> {
        self.geometry_cache().read().unwrap().get(key)
    }

    pub(crate) fn glyph_position(&self, node_id: usize) -> (f32, f32) {
        self.text_glyphs[&node_id].position
    }

    pub(crate) fn is_text_glyph(&self, node_id: usize) -> bool {
        self.text_glyphs.contains_key(&node_id)
    }
}
