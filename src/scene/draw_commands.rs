use super::damage::{mark_dirty, mark_physical_dirty, mark_shape_mask_effect_dirty};
use super::groups::PendingMemberEffectAttachment;
use super::{DrawCommandError, Scene};
use crate::commands::ShapeDrawId;
use crate::core::effect::ShapeMaskEffectBounds;
use crate::core::shape::{CachedShapeHandle, Shape, ShapeDrawOptions};
use crate::core::vertex::InstanceTransform;
use crate::core::{GeometryId, NodeId, ShapeKey};
use crate::render_backend::RenderBackend;
use crate::scene_state::effects::{EffectAttachments, EffectConfig};
use crate::scene_state::types::{CachedShapeDrawData, DrawTreeNode};
use crate::scene_state::{SceneError, SceneState};

#[derive(Debug)]
pub(super) enum DrawCommand<'shape> {
    Shape {
        shape: &'shape Shape,
        geometry_id: Option<GeometryId>,
        options: ShapeDrawOptions,
    },
    CachedShape {
        shape: CachedShapeHandle,
        options: ShapeDrawOptions,
    },
    ClippingRect {
        rect_bounds: [(f32, f32); 2],
        transform: Option<InstanceTransform>,
        clips_children: bool,
    },
}

pub(super) enum NodeTarget {
    Insert { parent: Option<NodeId> },
    Replace { node_id: NodeId },
}

impl<B: RenderBackend> Scene<B> {
    fn prepare_draw_command(
        &mut self,
        command: DrawCommand<'_>,
    ) -> Result<DrawTreeNode, SceneError> {
        let (shape, options) = match command {
            DrawCommand::Shape {
                shape,
                geometry_id,
                options,
            } => {
                if !shape.supports_draw_mode(options.paint.draw_mode) {
                    return Err(SceneError::MissingStrokeGeometry);
                }
                (self.state.tessellate(shape, geometry_id)?, options)
            }
            DrawCommand::CachedShape { shape, options } => {
                if !shape.source().supports_draw_mode(options.paint.draw_mode) {
                    return Err(SceneError::MissingStrokeGeometry);
                }
                (shape, options)
            }
            DrawCommand::ClippingRect {
                rect_bounds,
                transform,
                clips_children,
            } => return SceneState::prepare_clipping_rect(rect_bounds, transform, clips_children),
        };
        self.state.prepare_shape_draw(shape, options)
    }

    fn prepare_replacement_effects(
        &self,
        target: &NodeTarget,
        node: &DrawTreeNode,
    ) -> Result<Option<EffectAttachments>, DrawCommandError<B::Error>> {
        let (NodeTarget::Replace { node_id }, DrawTreeNode::CachedShape(shape)) = (target, node)
        else {
            return Ok(None);
        };
        if matches!(
            self.state.draw_tree.get_unchecked(node_id.0),
            DrawTreeNode::CachedShape(_)
        ) {
            return Ok(None);
        }
        let mut effects = self.state.node_effects(node_id.0);
        effects.inherit_from(self.state.inherited_effects(node_id.0));
        self.validate_shape_effects(*node_id, shape, &effects)?;
        Ok(Some(effects))
    }

    pub(super) fn validate_shape_effects(
        &self,
        node_id: NodeId,
        shape: &CachedShapeDrawData,
        effects: &EffectAttachments,
    ) -> Result<(), DrawCommandError<B::Error>> {
        for effect in effects.iter() {
            self.backend
                .validate_effect_arguments(
                    effect.instance.effect_id,
                    self.effect_parameters(effect),
                    self.effect_texture_ids(effect),
                )
                .map_err(DrawCommandError::Backend)?;
            if let EffectConfig::ShapeMask(config) = effect.config {
                ShapeMaskEffectBounds::new(
                    shape.instance.local_bounds(),
                    config,
                    shape.instance.transform,
                    self.state.viewport().scale_factor,
                )
                .ok_or(SceneError::InvalidShapeMaskEffectBounds(node_id))?;
            }
        }
        Ok(())
    }

    fn validate_replacement_shape_mask(
        &self,
        node_id: usize,
        node: &DrawTreeNode,
    ) -> Result<Option<ShapeMaskEffectBounds>, SceneError> {
        let (DrawTreeNode::CachedShape(shape), Some(effect)) =
            (node, self.state.shape_mask_effects.get(&node_id))
        else {
            return Ok(None);
        };
        let bounds = ShapeMaskEffectBounds::new(
            shape.instance.local_bounds(),
            effect.config,
            shape.instance.transform,
            self.state.viewport().scale_factor,
        )
        .ok_or(SceneError::InvalidShapeMaskEffectBounds(NodeId(node_id)))?;
        Ok(Some(bounds))
    }

    fn prepare_replacement_member_effects(
        &mut self,
        target: &NodeTarget,
        node: &DrawTreeNode,
    ) -> Result<Option<Vec<PendingMemberEffectAttachment>>, DrawCommandError<B::Error>> {
        let (NodeTarget::Replace { node_id }, DrawTreeNode::ClipRect(_)) = (target, node) else {
            return Ok(None);
        };
        if !matches!(
            self.state.draw_tree.get_unchecked(node_id.0),
            DrawTreeNode::CachedShape(_) | DrawTreeNode::Group(_)
        ) {
            return Ok(None);
        }
        self.prepare_inherited_member_effects(node_id.0, self.state.inherited_effects(node_id.0))
            .map(Some)
    }

    pub(super) fn replace_node(
        &mut self,
        node_id: usize,
        node: DrawTreeNode,
        shape_mask_effect_bounds: Option<ShapeMaskEffectBounds>,
    ) {
        let had_capture = self.has_content_capture(node_id);
        let previous_capture_output = self.state.content_capture_output(node_id);
        let old_effect_bounds = self
            .state
            .shape_mask_effects
            .get(&node_id)
            .map(|effect| effect.bounds);
        let new_bounds = node.logical_screen_bounds();
        let has_child_clip = node.has_child_clip();
        let previous = self.state.replace_node(
            node_id,
            node,
            shape_mask_effect_bounds,
            self.backend.maximum_texture_dimension(),
        );
        for bounds in [previous.logical_screen_bounds(), new_bounds] {
            mark_dirty(&mut self.dirty_bounds, bounds, self.state.viewport());
        }
        for bounds in old_effect_bounds
            .into_iter()
            .chain(shape_mask_effect_bounds)
        {
            mark_shape_mask_effect_dirty(&mut self.dirty_bounds, bounds, self.state.viewport());
        }
        mark_physical_dirty(&mut self.dirty_bounds, previous_capture_output);
        mark_physical_dirty(
            &mut self.dirty_bounds,
            self.state.content_capture_output(node_id),
        );
        if previous.has_child_clip() != has_child_clip
            && !self.state.draw_tree.children(node_id).is_empty()
        {
            self.pending_damage.insert(node_id);
        }
        self.mark_content_capture_transition(node_id, had_capture);
    }

    pub(super) fn validate_draw_target(&self, target: &NodeTarget) -> Result<usize, SceneError> {
        match *target {
            NodeTarget::Insert { parent } => {
                self.state.validate_parent(parent.map(|id| id.0))?;
                Ok(self.state.next_node_id())
            }
            NodeTarget::Replace { node_id } => {
                SceneState::validate_user_node_id(node_id.0)?;
                self.state
                    .draw_tree
                    .get(node_id.0)
                    .ok_or(SceneError::NodeNotFound(node_id))?;
                Ok(node_id.0)
            }
        }
    }

    pub(super) fn queue_cached_shape(
        &mut self,
        target: NodeTarget,
        cache_key: ShapeKey,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let node_id = self.validate_draw_target(&target)?;
        options.paint.background_texture.validate()?;
        options.paint.foreground_texture.validate()?;
        let shape = self.state.loaded_shape(cache_key)?;
        self.queue_validated_draw_command(
            target,
            node_id,
            DrawCommand::CachedShape { shape, options },
        )
    }

    pub(super) fn queue_draw_command(
        &mut self,
        target: NodeTarget,
        command: DrawCommand<'_>,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let node_id = self.validate_draw_target(&target)?;
        if let DrawCommand::Shape { options, .. } = &command {
            options.paint.background_texture.validate()?;
            options.paint.foreground_texture.validate()?;
        }
        self.queue_validated_draw_command(target, node_id, command)
    }

    fn queue_validated_draw_command(
        &mut self,
        target: NodeTarget,
        node_id: usize,
        command: DrawCommand<'_>,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let node = self.prepare_draw_command(command)?;
        self.queue_prepared_node(target, node_id, node)
    }

    pub(super) fn insert_draw_node(
        &mut self,
        parent: Option<NodeId>,
        node: DrawTreeNode,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_prepared_node(
            NodeTarget::Insert { parent },
            self.state.next_node_id(),
            node,
        )
    }

    fn queue_prepared_node(
        &mut self,
        target: NodeTarget,
        node_id: usize,
        node: DrawTreeNode,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let previous_dirty = self.dirty_bounds;
        if matches!(target, NodeTarget::Replace { .. })
            && node.is_stroke_draw()
            && self
                .state
                .draw_tree
                .children(node_id)
                .iter()
                .any(|&id| !self.state.is_generated_child(id))
        {
            return Err(SceneError::StrokeDrawMustBeLeaf(NodeId(node_id)).into());
        }
        let replacement_effects = self.prepare_replacement_effects(&target, &node)?;
        let shape_mask_effect_bounds = self.validate_replacement_shape_mask(node_id, &node)?;
        let member_effects = self.prepare_replacement_member_effects(&target, &node)?;
        if let DrawTreeNode::CachedShape(shape) = &node {
            self.backend
                .register_shape(ShapeDrawId(node_id), &shape.instance)
                .map_err(DrawCommandError::Backend)?;
            if shape_mask_effect_bounds.is_some() {
                self.backend
                    .set_shape_mask_effect_geometry(ShapeDrawId(node_id), &shape.instance);
            }
        } else if matches!(target, NodeTarget::Replace { .. }) {
            self.backend.unregister_shapes(&[ShapeDrawId(node_id)]);
        }
        match target {
            NodeTarget::Insert { parent } => {
                let shape_bounds = match &node {
                    DrawTreeNode::CachedShape(shape) => Some(shape.logical_screen_bounds),
                    DrawTreeNode::Group(_) | DrawTreeNode::ClipRect(_) => None,
                };
                let inserted_id = self.state.insert_node(
                    node,
                    parent.map(|id| id.0),
                    self.backend.maximum_texture_dimension(),
                );
                debug_assert_eq!(inserted_id, node_id);
                if let Some(bounds) = shape_bounds {
                    mark_dirty(&mut self.dirty_bounds, bounds, self.state.viewport());
                }
                if shape_bounds.is_some() {
                    let effects = self.state.inherited_effects(node_id);
                    if let Err(error) = self.apply_effects(node_id, effects) {
                        self.remove_queued_subtrees([node_id], |_| {});
                        self.dirty_bounds = previous_dirty;
                        return Err(error);
                    }
                }
            }
            NodeTarget::Replace { .. } => {
                self.remove_generated_children(node_id);
                if matches!(
                    (self.state.draw_tree.get_unchecked(node_id), &node),
                    (DrawTreeNode::Group(_), DrawTreeNode::ClipRect(_))
                ) {
                    self.remove_inherited_member_effects(node_id);
                }
                self.replace_node(node_id, node, shape_mask_effect_bounds);
                if let Some(effects) = replacement_effects {
                    self.remove_inherited_member_effects(node_id);
                    self.apply_effects(node_id, effects)?;
                }
                if let Some(effects) = member_effects {
                    self.apply_member_effects(effects)?;
                }
            }
        }
        Ok(NodeId(node_id))
    }
}
