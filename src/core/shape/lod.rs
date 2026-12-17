use super::{DrawMode, Shape, ShapeDrawOptions, ShapeGeometry};
use crate::core::cache::CachedTessellationData;
use crate::core::{geometry, MathRect};
use lyon::algorithms::aabb;

// Bound the subdivision cost and keep the tolerance near or above 1e-4 local units.
const MAX_TESSELLATION_LOD: usize = 10;

impl Shape {
    // Include control points even if the base mesh flattened the entire contour away.
    fn projection_bounds(&self, draw_mode: DrawMode) -> MathRect {
        let bounds = match &self.geometry {
            ShapeGeometry::Path(path) => *path
                .control_point_bounds
                .get_or_init(|| aabb::fast_bounding_box(path.path.iter())),
            ShapeGeometry::Rect(rect) => MathRect::new(rect.rect[0].into(), rect.rect[1].into()),
        };
        if let (DrawMode::Stroke, Some(stroke)) = (draw_mode, self.stroke()) {
            let outset = stroke.width * stroke.miter_limit;
            return bounds.inflate(outset, outset);
        }
        bounds
    }

    fn projected_scale(&self, options: &ShapeDrawOptions) -> f64 {
        let Some(transform) = options.compositing.transform else {
            return 1.0;
        };
        let projection = geometry::project_transform(transform);
        if let Some(scale) = geometry::affine_scale(&projection) {
            return scale;
        }
        geometry::perspective_scale(&projection, self.projection_bounds(options.paint.draw_mode))
    }
}

impl CachedTessellationData {
    pub(super) fn lod_for_draw(&self, options: &ShapeDrawOptions, scale_factor: f64) -> usize {
        if self.base_lod_tessellation.is_rect {
            return 0;
        }
        let physical_scale = self.source.projected_scale(options) * scale_factor;
        if physical_scale <= 1.0 {
            return 0;
        }
        (physical_scale.log2().ceil() as usize).min(MAX_TESSELLATION_LOD)
    }
}
