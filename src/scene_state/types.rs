use super::effects::{EffectAttachmentKind, EffectAttachments};
use super::paint::GroupFill;
use super::SceneError;
use crate::core::shape::{
    CachedShapeHandle, DrawMode, ShapeDrawOptions, ShapeInstance, ShapeResources,
};
use crate::core::vertex::InstanceTransform;
use crate::core::{geometry, BlendMode, Color, Fill, MathRect};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GroupEffectSources {
    pub(crate) content: Option<usize>,
    pub(crate) backdrop: Option<usize>,
    pub(crate) shape_mask: Option<usize>,
}

impl GroupEffectSources {
    pub(crate) fn get_mut(&mut self, kind: EffectAttachmentKind) -> &mut Option<usize> {
        match kind {
            EffectAttachmentKind::Content => &mut self.content,
            EffectAttachmentKind::Backdrop => &mut self.backdrop,
            EffectAttachmentKind::ShapeMask => &mut self.shape_mask,
        }
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = usize> {
        self.content
            .into_iter()
            .chain(self.backdrop)
            .chain(self.shape_mask)
    }
}

#[derive(Debug)]
pub(crate) struct CachedShapeDrawData {
    pub(crate) instance: ShapeInstance,
    pub(crate) blend_mode: BlendMode,
    pub(crate) clips_children: bool,
    pub(crate) logical_screen_bounds: MathRect,
    pub(crate) inherited_effect_sources: GroupEffectSources,
    pub(crate) inherits_fill: bool,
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
            instance,
            blend_mode,
            clips_children,
            logical_screen_bounds,
            inherited_effect_sources: GroupEffectSources::default(),
            inherits_fill,
        })
    }

    pub(crate) fn has_geometry(&self) -> bool {
        self.instance
            .vertex_buffers()
            .is_some_and(|geometry| !geometry.vertices.is_empty() && !geometry.indices.is_empty())
    }
}

/// A structural group. If you are looking for an effect over the composited result of a subtree,
/// set it on the root of the subtree, not on the group itself. Groups are purely structural for
/// convenience. It doesn't draw or clip anything by itself, but will propagate effects set to it to
/// all its descendants. Individual group members can override effects. Individual member overrides
/// survive changes to or removal of the group's effect.
///
/// The group fill is inherited by descendants without an explicit fill. Its paint transform
/// applies only to that inherited fill. Invalid local-gradient paint transforms are rejected.
#[derive(Debug, Default)]
pub(crate) struct GroupDrawData {
    pub(crate) fill: Option<GroupFill>,
    pub(crate) effects: EffectAttachments,
    pub(crate) effect_sources: GroupEffectSources,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub(crate) enum DrawTreeNode {
    Group(GroupDrawData),
    CachedShape(CachedShapeDrawData),
    ClipRect(ClipRectDrawData),
}

#[derive(Debug)]
pub(crate) struct ClipRectDrawData {
    pub(crate) clips_children: bool,
    pub(crate) logical_screen_bounds: MathRect,
    pub(crate) effect_sources: GroupEffectSources,
}

impl ClipRectDrawData {
    pub(crate) fn new(
        rect_bounds: [(f32, f32); 2],
        transform: Option<InstanceTransform>,
        clips_children: bool,
    ) -> Self {
        Self {
            clips_children,
            effect_sources: GroupEffectSources::default(),
            logical_screen_bounds: geometry::transformed_bounds_to_logical_screen_rect(
                MathRect::new(rect_bounds[0].into(), rect_bounds[1].into()),
                transform,
            ),
        }
    }
}

impl DrawTreeNode {
    pub(crate) fn is_stroke_draw(&self) -> bool {
        matches!(self, Self::CachedShape(shape) if shape.instance.draw_mode == DrawMode::Stroke)
    }

    pub(crate) fn group_effects(&self) -> EffectAttachments {
        match self {
            Self::Group(group) => group.effects,
            Self::CachedShape(_) | Self::ClipRect(_) => EffectAttachments::default(),
        }
    }

    pub(crate) fn group_effect_sources(&self) -> GroupEffectSources {
        match self {
            Self::Group(group) => group.effect_sources,
            Self::ClipRect(clip) => clip.effect_sources,
            Self::CachedShape(_) => GroupEffectSources::default(),
        }
    }

    /// Unpadded bounds of the node itself, empty for structural groups.
    pub(crate) fn logical_screen_bounds(&self) -> MathRect {
        match self {
            DrawTreeNode::Group(_) => MathRect::zero(),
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
            DrawTreeNode::Group(_) | DrawTreeNode::ClipRect(_) => None,
        }
    }

    pub(crate) fn clips_children(&self) -> bool {
        match self {
            DrawTreeNode::Group(_) => false,
            DrawTreeNode::CachedShape(cached_shape) => {
                !self.is_stroke_draw() && cached_shape.clips_children
            }
            DrawTreeNode::ClipRect(clip_rect) => clip_rect.clips_children,
        }
    }

    pub(crate) fn is_axis_aligned_rect(&self) -> bool {
        match self {
            DrawTreeNode::Group(_) => false,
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
                Self::Group(_) => false,
                Self::CachedShape(shape) => shape.has_geometry() || self.is_axis_aligned_rect(),
                Self::ClipRect(_) => true,
            }
    }
}
