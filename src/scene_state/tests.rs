use super::types::CachedShapeDrawData;
use crate::core::shape::{CachedShapeHandle, ShapeDrawOptions, ShapeResources};

impl CachedShapeDrawData {
    pub(crate) fn new(shape: CachedShapeHandle, options: ShapeDrawOptions) -> Self {
        Self::prepare(shape, options, 1.0, &mut ShapeResources::new()).unwrap()
    }
}
