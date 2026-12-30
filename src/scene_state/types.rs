use super::SceneError;
use crate::core::shape::{
    CachedShapeHandle, DrawMode, ShapeDrawOptions, ShapeInstance, ShapeResources,
};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    geometry, BlendMode, ClipRectOptions, Color, CompositingOptions, Fill, GeometryKey, MathRect,
    PaintOptions,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BundleKind {
    Bundle,
    Text,
}

#[derive(Debug)]
pub(crate) struct CachedShapeDrawData {
    pub(crate) geometry_key: Option<GeometryKey>,
    pub(crate) instance: ShapeInstance,
    pub(crate) blend_mode: BlendMode,
    pub(crate) clips_children: bool,
    pub(crate) logical_screen_bounds: MathRect,
    pub(crate) inherits_fill: bool,
    pub(crate) bundle_kind: Option<BundleKind>,
}

impl CachedShapeDrawData {
    pub(crate) fn prepare(
        cached_shape: CachedShapeHandle,
        options: ShapeDrawOptions,
        scale_factor: f64,
        shape_resources: &mut ShapeResources,
    ) -> Result<Self, SceneError> {
        let blend_mode = options.compositing.blend_mode;
        let clips_children = options.compositing.clips_children;
        let inherits_fill = options.paint.fill.is_none();
        let instance = ShapeInstance::new(cached_shape, options, scale_factor, shape_resources)?;
        let bounds = instance.local_bounds();
        let logical_screen_bounds = geometry::transformed_bounds_to_logical_screen_rect(
            MathRect::new(bounds[0].into(), bounds[1].into()),
            instance.transform,
        );
        Ok(Self {
            geometry_key: None,
            instance,
            blend_mode,
            clips_children,
            logical_screen_bounds,
            inherits_fill,
            bundle_kind: None,
        })
    }

    pub(crate) fn compositing_options(&self) -> CompositingOptions {
        CompositingOptions {
            blend_mode: self.blend_mode,
            clips_children: self.clips_children,
            transform: self.instance.transform,
        }
    }

    pub(crate) fn draw_options(&self) -> ShapeDrawOptions {
        ShapeDrawOptions {
            draw_mode: self.instance.draw_mode,
            paint: PaintOptions {
                background_texture: self.instance.textures[0],
                foreground_texture: self.instance.textures[1],
                fill: self.instance.fill.clone(),
            },
            compositing: self.compositing_options(),
        }
    }

    pub(crate) fn has_geometry(&self) -> bool {
        self.instance
            .vertex_buffers()
            .is_some_and(|geometry| !geometry.vertices.is_empty() && !geometry.indices.is_empty())
    }
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub(crate) enum DrawTreeNode {
    Root,
    CachedShape(CachedShapeDrawData),
    ClipRect(ClipRectDrawData),
}

#[derive(Debug)]
pub(crate) struct ClipRectDrawData {
    pub(crate) options: ClipRectOptions,
    pub(crate) logical_screen_bounds: MathRect,
}

impl ClipRectDrawData {
    pub(crate) fn new(
        rect_bounds: [(f32, f32); 2],
        transform: Option<InstanceTransform>,
        clips_children: bool,
    ) -> Self {
        Self {
            options: ClipRectOptions {
                transform,
                clips_children,
            },
            logical_screen_bounds: geometry::transformed_bounds_to_logical_screen_rect(
                MathRect::new(rect_bounds[0].into(), rect_bounds[1].into()),
                transform,
            ),
        }
    }
}

impl DrawTreeNode {
    pub(crate) fn geometry_key(&self) -> Option<GeometryKey> {
        match self {
            Self::CachedShape(shape) => shape.geometry_key,
            _ => None,
        }
    }

    pub(crate) fn is_bundle_root(&self) -> bool {
        matches!(self, Self::CachedShape(shape) if shape.bundle_kind.is_some())
    }

    pub(crate) fn is_stroke_draw(&self) -> bool {
        matches!(self, Self::CachedShape(shape) if shape.instance.draw_mode == DrawMode::Stroke)
    }

    /// Unpadded bounds of the node itself, empty for the scene root.
    pub(crate) fn logical_screen_bounds(&self) -> MathRect {
        match self {
            DrawTreeNode::Root => MathRect::zero(),
            DrawTreeNode::CachedShape(cached_shape) => cached_shape.logical_screen_bounds,
            DrawTreeNode::ClipRect(clip_rect) => clip_rect.logical_screen_bounds,
        }
    }

    pub(crate) fn solid_fill_color(&self) -> Option<Color> {
        match self {
            DrawTreeNode::CachedShape(cached_shape) => match &cached_shape.instance.fill {
                Some(Fill::Solid(color)) => Some(*color),
                _ => None,
            },
            DrawTreeNode::Root | DrawTreeNode::ClipRect(_) => None,
        }
    }

    pub(crate) fn clips_children(&self) -> bool {
        match self {
            DrawTreeNode::Root => false,
            DrawTreeNode::CachedShape(cached_shape) => {
                !self.is_stroke_draw() && cached_shape.clips_children
            }
            DrawTreeNode::ClipRect(clip_rect) => clip_rect.options.clips_children,
        }
    }

    pub(crate) fn is_axis_aligned_rect(&self) -> bool {
        match self {
            DrawTreeNode::Root => false,
            DrawTreeNode::CachedShape(cached_shape) => {
                cached_shape
                    .instance
                    .tessellation()
                    .is_some_and(|geometry| geometry.is_rect)
                    && geometry::is_axis_aligned_rect_transform(cached_shape.instance.transform)
            }
            DrawTreeNode::ClipRect(_) => true,
        }
    }

    pub(crate) fn has_child_clip(&self) -> bool {
        self.clips_children()
            && match self {
                Self::Root => false,
                Self::CachedShape(shape) => shape.has_geometry() || self.is_axis_aligned_rect(),
                Self::ClipRect(_) => true,
            }
    }
}
