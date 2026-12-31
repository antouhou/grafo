use super::types::CachedShapeDrawData;
use super::{SceneError, SceneState};
use crate::core::shape::{CachedShapeHandle, ShapeDrawOptions, ShapeResources};
use crate::core::GeometryKey;

impl CachedShapeDrawData {
    pub(crate) fn new(shape: CachedShapeHandle, options: ShapeDrawOptions) -> Self {
        let lod = shape.lod_for_draw(options.draw_mode, options.compositing.transform, 1.0);
        let tessellation = shape
            .tessellation_at_lod(options.draw_mode, lod, &mut ShapeResources::new())
            .unwrap();
        Self::from_tessellation(shape, options, lod, tessellation)
    }
}

impl SceneState {
    pub(crate) fn loaded_geometry(
        &self,
        key: GeometryKey,
    ) -> Result<CachedShapeHandle, SceneError> {
        self.geometry_cache().read().unwrap().get(key)
    }

    pub(crate) fn is_text_glyph(&self, node_id: usize) -> bool {
        self.text_glyphs.contains_key(&node_id)
    }
}
