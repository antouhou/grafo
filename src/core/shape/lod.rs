use super::{CachedShapeHandle, DrawMode, Shape, ShapeGeometry};
use crate::core::{geometry, MathRect, TransformInstance};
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

    fn projected_scale(&self, draw_mode: DrawMode, transform: Option<TransformInstance>) -> f64 {
        let Some(transform) = transform else {
            return 1.0;
        };
        let projection = geometry::project_transform(transform);
        if let Some(scale) = geometry::affine_scale(&projection) {
            return scale;
        }
        geometry::perspective_scale(&projection, self.projection_bounds(draw_mode))
    }
}

impl CachedShapeHandle {
    pub(crate) fn lod_for_draw(
        &self,
        draw_mode: DrawMode,
        transform: Option<TransformInstance>,
        scale_factor: f64,
    ) -> usize {
        let Some(tessellations) = self.tessellations(draw_mode) else {
            return 0;
        };
        if tessellations.base_lod_tessellation.is_rect {
            return 0;
        }
        let physical_scale =
            tessellations.source.projected_scale(draw_mode, transform) * scale_factor;
        if physical_scale <= 1.0 {
            return 0;
        }
        (physical_scale.log2().ceil() as usize).min(MAX_TESSELLATION_LOD)
    }
}
