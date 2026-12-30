use super::damage::{mark_dirty, mark_physical_dirty};
use super::{DrawCommandError, Scene};
use crate::commands::ShapeDrawId;
use crate::core::effect::ShapeMaskEffectBounds;
use crate::core::shape::{CachedShapeHandle, ShapeDrawOptions};
use crate::core::{
    ClipRectOptions, DrawMode, GeometryKey, NodeId, ShapeInstance, TransformInstance,
};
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
    pub(super) fn prepare_draw_command(
        &mut self,
        command: DrawCommand,
    ) -> Result<DrawTreeNode, SceneError> {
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

    pub(super) fn validate_stroke_leaf(
        &self,
        id: NodeId,
        mode: DrawMode,
    ) -> Result<(), SceneError> {
        if mode == DrawMode::Stroke
            && !self.state.draw_tree.get_unchecked(id.0).is_bundle_root()
            && !self.state.draw_tree.children(id.0).is_empty()
        {
            return Err(SceneError::StrokeDrawMustBeLeaf(id));
        }
        Ok(())
    }

    pub(super) fn prepare_shape_mask_bounds(
        &self,
        id: NodeId,
        local_bounds: [(f32, f32); 2],
        transform: Option<TransformInstance>,
    ) -> Result<Option<ShapeMaskEffectBounds>, SceneError> {
        let Some(effect) = self.state.shape_mask_effects.get(&id.0) else {
            return Ok(None);
        };
        let bounds = ShapeMaskEffectBounds::new(
            local_bounds,
            effect.config,
            transform,
            self.state.viewport().scale_factor,
        )
        .ok_or(SceneError::InvalidShapeMaskEffectBounds(id))?;
        Ok(Some(bounds))
    }

    pub(super) fn mark_content_capture_dirty(&mut self, node_id: usize) {
        mark_physical_dirty(
            &mut self.dirty_bounds,
            self.state.content_capture_output(node_id),
        );
    }

    pub(super) fn mark_node_bounds_dirty(&mut self, node_id: usize) {
        let node = self.state.draw_tree.get_unchecked(node_id);
        mark_dirty(
            &mut self.dirty_bounds,
            node.logical_screen_bounds(),
            self.state.viewport(),
        );
    }

    pub(super) fn mark_clip_transition(&mut self, node_id: usize, had_clip: bool) {
        if had_clip != self.state.draw_tree.get_unchecked(node_id).has_child_clip()
            && !self.state.draw_tree.children(node_id).is_empty()
        {
            self.pending_damage.insert(node_id);
        }
    }

    fn mark_node_damage(&mut self, node_id: usize, mask_bounds: Option<ShapeMaskEffectBounds>) {
        self.mark_node_bounds_dirty(node_id);
        if let Some(bounds) = mask_bounds {
            self.mark_shape_mask_effect_dirty(bounds);
        }
        self.mark_content_capture_dirty(node_id);
    }

    pub(super) fn replace_node(
        &mut self,
        node_id: usize,
        node: DrawTreeNode,
        shape_mask_effect_bounds: Option<ShapeMaskEffectBounds>,
    ) {
        let had_capture = self.has_content_capture(node_id);
        let had_clip = self.state.draw_tree.get_unchecked(node_id).has_child_clip();
        let previous_mask = self
            .state
            .shape_mask_effects
            .get(&node_id)
            .map(|effect| effect.bounds);
        self.mark_node_damage(node_id, previous_mask);
        self.state.replace_node(
            node_id,
            node,
            shape_mask_effect_bounds,
            self.backend.maximum_texture_dimension(),
        );
        self.mark_node_damage(node_id, shape_mask_effect_bounds);
        self.mark_clip_transition(node_id, had_clip);
        self.mark_content_capture_transition(node_id, had_capture);
    }

    pub(super) fn validate_draw_target(&self, target: &NodeTarget) -> Result<(), SceneError> {
        match *target {
            NodeTarget::Insert { parent } => self.state.validate_parent(parent.map(|id| id.0)),
            NodeTarget::Replace { node_id } => {
                SceneState::validate_user_node_id(node_id.0)?;
                self.state
                    .draw_tree
                    .get(node_id.0)
                    .ok_or(SceneError::NodeNotFound(node_id))?;
                Ok(())
            }
        }
    }

    pub(super) fn queue_shape(
        &mut self,
        target: NodeTarget,
        geometry_key: GeometryKey,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.validate_draw_target(&target)?;
        options.paint.validate_textures()?;
        // Keep lookup and user registration together with respect to concurrent uploads.
        let cache = self.state.geometry_cache();
        let cache = cache.read().expect("geometry cache lock poisoned");
        let shape = cache.get(geometry_key)?;
        self.queue_geometry(target, geometry_key, shape, options)
    }

    pub(super) fn queue_geometry(
        &mut self,
        target: NodeTarget,
        key: GeometryKey,
        shape: CachedShapeHandle,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let mut draw = self.state.prepare_shape_draw(shape, options)?;
        draw.geometry_key = Some(key);
        self.queue_prepared_node(target, DrawTreeNode::CachedShape(draw))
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
            match self.queue_geometry(target, key, shape.clone(), previous.draw_options()) {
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
        self.validate_draw_target(&target)?;
        let node = self.prepare_draw_command(command)?;
        self.queue_prepared_node(target, node)
    }

    pub(super) fn insert_bundle_member(
        &mut self,
        parent: NodeId,
        command: DrawCommand,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let node = self.prepare_draw_command(command)?;
        self.insert_draw_node(Some(parent), node)
    }

    pub(super) fn register_shape(
        &mut self,
        id: NodeId,
        instance: &ShapeInstance,
    ) -> Result<(), DrawCommandError<B::Error>> {
        self.backend
            .register_shape(ShapeDrawId(id.0), instance)
            .map_err(DrawCommandError::Backend)
    }

    pub(super) fn insert_draw_node(
        &mut self,
        parent: Option<NodeId>,
        node: DrawTreeNode,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let id = NodeId(self.state.next_node_id());
        if let DrawTreeNode::CachedShape(shape) = &node {
            self.register_shape(id, &shape.instance)?;
        }
        let inserted_id = self.state.insert_node(
            node,
            parent.map(|id| id.0),
            self.backend.maximum_texture_dimension(),
        );
        debug_assert_eq!(inserted_id, id.0);
        self.mark_shape_dirty(inserted_id);
        Ok(id)
    }

    fn register_replacement(
        &mut self,
        id: NodeId,
        node: &DrawTreeNode,
    ) -> Result<Option<ShapeMaskEffectBounds>, DrawCommandError<B::Error>> {
        let DrawTreeNode::CachedShape(shape) = node else {
            self.backend.unregister_shapes(&[ShapeDrawId(id.0)]);
            return Ok(None);
        };
        self.validate_stroke_leaf(id, shape.instance.draw_mode)?;
        let mask_bounds = self.prepare_shape_mask_bounds(
            id,
            shape.instance.local_bounds(),
            shape.instance.transform,
        )?;
        self.register_shape(id, &shape.instance)?;
        if mask_bounds.is_some() {
            self.backend
                .set_shape_mask_effect_geometry(ShapeDrawId(id.0), &shape.instance);
        }
        Ok(mask_bounds)
    }

    fn replace_draw_node(
        &mut self,
        id: NodeId,
        node: DrawTreeNode,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let mask_bounds = self.register_replacement(id, &node)?;
        if self.state.draw_tree.get_unchecked(id.0).is_bundle_root() {
            self.remove_bundle_children(id, 0..self.state.draw_tree.children(id.0).len());
        }
        self.replace_node(id.0, node, mask_bounds);
        Ok(())
    }

    fn queue_prepared_node(
        &mut self,
        target: NodeTarget,
        node: DrawTreeNode,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        match target {
            NodeTarget::Insert { parent } => self.insert_draw_node(parent, node),
            NodeTarget::Replace { node_id } => {
                self.replace_draw_node(node_id, node)?;
                Ok(node_id)
            }
        }
    }
}
