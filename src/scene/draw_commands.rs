use super::damage::{mark_dirty, mark_physical_dirty, mark_shape_mask_effect_dirty};
use super::{DrawCommandError, Scene};
use crate::commands::ShapeDrawId;
use crate::core::effect::ShapeMaskEffectBounds;
use crate::core::shape::{CachedShapeHandle, ShapeDrawOptions};
use crate::core::{ClipRectOptions, GeometryKey, NodeId};
use crate::render_backend::RenderBackend;
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::{SceneError, SceneState};
use std::sync::Arc;

#[derive(Debug)]
pub(super) enum DrawCommand {
    CachedShape {
        shape: CachedShapeHandle,
        options: ShapeDrawOptions,
    },
    ClippingRect {
        rect_bounds: [(f32, f32); 2],
        options: ClipRectOptions,
    },
}

pub(super) enum NodeTarget {
    Insert { parent: Option<NodeId> },
    Replace { node_id: NodeId },
}

impl<B: RenderBackend> Scene<B> {
    fn prepare_draw_command(&mut self, command: DrawCommand) -> Result<DrawTreeNode, SceneError> {
        let (shape, options) = match command {
            DrawCommand::CachedShape { shape, options } => (shape, options),
            DrawCommand::ClippingRect {
                rect_bounds,
                options,
            } => {
                return SceneState::prepare_clipping_rect(rect_bounds, options);
            }
        };
        self.state
            .prepare_shape_draw(shape, options)
            .map(DrawTreeNode::CachedShape)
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

    pub(super) fn queue_shape(
        &mut self,
        target: NodeTarget,
        geometry_key: GeometryKey,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let node_id = self.validate_draw_target(&target)?;
        options.paint.background_texture.validate()?;
        options.paint.foreground_texture.validate()?;
        // Keep lookup and user registration together with respect to concurrent uploads.
        let cache = self.state.geometry_cache();
        let cache = cache.read().expect("geometry cache lock poisoned");
        let shape = cache.get(geometry_key)?;
        self.queue_geometry(target, node_id, geometry_key, shape, options)
    }

    fn queue_geometry(
        &mut self,
        target: NodeTarget,
        node_id: usize,
        key: GeometryKey,
        shape: CachedShapeHandle,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let mut draw = self.state.prepare_shape_draw(shape, options)?;
        draw.geometry_key = Some(key);
        self.queue_prepared_node(target, node_id, DrawTreeNode::CachedShape(draw))
    }

    pub(super) fn process_geometry_updates(&mut self) -> Result<(), B::Error> {
        self.state
            .drain_geometry_updates(&mut self.geometry_updates);
        while let Some((id, shape)) = self.geometry_updates.pop() {
            let DrawTreeNode::CachedShape(previous) = self.state.draw_tree.get_unchecked(id) else {
                unreachable!("geometry users are shape nodes");
            };
            // A draw queued after the upload already uses the latest mesh.
            if Arc::ptr_eq(
                &previous.instance.cached_shape.fill_tessellation,
                &shape.fill_tessellation,
            ) {
                continue;
            }
            let key = previous.geometry_key.expect("indexed shape");
            let target = NodeTarget::Replace {
                node_id: NodeId(id),
            };
            match self.queue_geometry(target, id, key, shape.clone(), previous.draw_options()) {
                Ok(_) => {}
                Err(DrawCommandError::Backend(error)) => {
                    self.geometry_updates.push((id, shape));
                    self.state
                        .retry_geometry_updates(&mut self.geometry_updates);
                    return Err(error);
                }
                Err(DrawCommandError::Scene(error)) => {
                    tracing::warn!("Keeping previous geometry for node {id}: {error}");
                }
            }
        }
        Ok(())
    }

    pub(super) fn queue_draw_command(
        &mut self,
        target: NodeTarget,
        command: DrawCommand,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let node_id = self.validate_draw_target(&target)?;
        let node = self.prepare_draw_command(command)?;
        self.queue_prepared_node(target, node_id, node)
    }

    pub(super) fn insert_bundle_member(
        &mut self,
        parent: NodeId,
        command: DrawCommand,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let node = self.prepare_draw_command(command)?;
        self.insert_draw_node(Some(parent), node)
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
        let replaces_bundle = matches!(target, NodeTarget::Replace { .. })
            && self.state.draw_tree.get_unchecked(node_id).is_bundle_root();
        if matches!(target, NodeTarget::Replace { .. })
            && node.is_stroke_draw()
            && !replaces_bundle
            && !self.state.draw_tree.children(node_id).is_empty()
        {
            return Err(SceneError::StrokeDrawMustBeLeaf(NodeId(node_id)).into());
        }
        let shape_mask_effect_bounds = self.validate_replacement_shape_mask(node_id, &node)?;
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
                    DrawTreeNode::Root | DrawTreeNode::ClipRect(_) => None,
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
            }
            NodeTarget::Replace { .. } => {
                if replaces_bundle {
                    self.remove_bundle_contents(node_id);
                }
                self.replace_node(node_id, node, shape_mask_effect_bounds);
            }
        }
        Ok(NodeId(node_id))
    }
}
