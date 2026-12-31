use super::damage::{mark_dirty, mark_node_damage, mark_physical_dirty};
use super::{DrawCommandError, Scene};
use crate::commands::ShapeDrawId;
use crate::core::effect::ShapeMaskEffectBounds;
use crate::core::shape::{CachedShapeHandle, ShapeDrawOptions};
use crate::core::{
    ClipRectOptions, DrawMode, GeometryKey, NodeId, PaintOptions, ShapeInstance, TransformInstance,
    UnsignedPhysicalRect,
};
use crate::render_backend::RenderBackend;
use crate::scene_state::paint;
use crate::scene_state::types::{self, CompositingUpdate, DrawTreeNode};
use crate::scene_state::{SceneError, SceneState};
use std::mem;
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

struct NodeDamage {
    node_id: usize,
    bounds: Option<UnsignedPhysicalRect>,
    had_clip: bool,
    had_capture: bool,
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

    fn capture_node_damage(&self, node_id: usize) -> NodeDamage {
        let mut bounds = None;
        mark_node_damage(&mut bounds, &self.state, node_id);
        NodeDamage {
            node_id,
            bounds,
            had_clip: self.state.draw_tree.get_unchecked(node_id).has_child_clip(),
            had_capture: self.has_content_capture(node_id),
        }
    }

    fn apply_node_damage(&mut self, previous: NodeDamage) {
        mark_physical_dirty(&mut self.dirty_bounds, previous.bounds);
        mark_node_damage(&mut self.dirty_bounds, &self.state, previous.node_id);
        self.mark_clip_transition(previous.node_id, previous.had_clip);
        self.mark_content_capture_transition(previous.node_id, previous.had_capture);
    }

    pub(super) fn replace_node(
        &mut self,
        node_id: usize,
        node: DrawTreeNode,
        shape_mask_effect_bounds: Option<ShapeMaskEffectBounds>,
    ) {
        let damage = self.capture_node_damage(node_id);
        self.state.replace_node(
            node_id,
            node,
            shape_mask_effect_bounds,
            self.backend.maximum_texture_dimension(),
        );
        self.apply_node_damage(damage);
    }

    pub(super) fn update_clipping_rect(
        &mut self,
        id: NodeId,
        bounds: [(f32, f32); 2],
        options: ClipRectOptions,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let Some(DrawTreeNode::ClipRect(clip)) = self.state.draw_tree.get_mut(id.0) else {
            unreachable!("expected a clipping rectangle");
        };
        if clip.local_bounds == bounds
            && types::transforms_match(clip.options.transform, options.transform)
        {
            let had_clip = clip.options.clips_children;
            if had_clip != options.clips_children {
                clip.options.clips_children = options.clips_children;
                self.mark_clip_transition(id.0, had_clip);
            }
            return Ok(());
        }
        let node = SceneState::prepare_clipping_rect(bounds, options)?;
        let damage = self.capture_node_damage(id.0);
        *self.state.draw_tree.get_mut(id.0).expect("existing clip") = node;
        self.apply_node_damage(damage);
        Ok(())
    }

    pub(super) fn update_shape(
        &mut self,
        id: NodeId,
        key: GeometryKey,
        options: ShapeDrawOptions,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let draw = self.state.shape_draw(id.0);
        if draw.geometry_key != Some(key) || draw.instance.draw_mode != options.draw_mode {
            return self.replace_with_shape(id, key, options);
        }

        let update = draw.compositing_update(options.compositing);
        self.update_draw_options(id, update, Some(options.paint))
    }

    pub(super) fn update_draw_options(
        &mut self,
        id: NodeId,
        update: CompositingUpdate,
        mut paint: Option<PaintOptions>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let (fill_changed, textures_changed) = if let Some(paint) = &paint {
            let instance = &self.state.shape_draw(id.0).instance;
            let textures_changed = paint.textures() != instance.textures;
            if textures_changed {
                paint.validate_textures()?;
            }
            (
                !paint::fills_match(instance.fill.as_ref(), paint.fill.as_ref()),
                textures_changed,
            )
        } else {
            (false, false)
        };
        if update.has_changes() {
            self.update_compositing(id, update, &mut paint)?;
        } else if fill_changed || textures_changed {
            self.mark_node_bounds_dirty(id.0);
        }

        // Registering a different mesh consumes the pending paint.
        if let Some(paint) = paint.filter(|_| fill_changed || textures_changed) {
            let draw = self.state.shape_draw_mut(id.0);
            if textures_changed {
                draw.instance.textures = paint.textures();
                self.backend
                    .refresh_textures(ShapeDrawId(id.0), &draw.instance);
            }
            if fill_changed {
                draw.instance.fill = paint.fill;
                self.backend
                    .refresh_paint(ShapeDrawId(id.0), &draw.instance);
            }
        }
        if fill_changed {
            let draw = self.state.shape_draw_mut(id.0);
            draw.inherits_fill = draw.instance.fill.is_none();
        }
        if textures_changed {
            self.state.update_texture_index(id.0);
        }
        Ok(())
    }

    fn update_compositing(
        &mut self,
        id: NodeId,
        update: CompositingUpdate,
        paint: &mut Option<PaintOptions>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let damage = self.capture_node_damage(id.0);
        let mask = if update.transform_changed {
            self.update_transform(id, update.options.transform, paint)?
        } else {
            None
        };
        let draw = self.state.shape_draw_mut(id.0);
        draw.blend_mode = update.options.blend_mode;
        draw.clips_children = update.options.clips_children;
        let maximum_texture_dimension = self.backend.maximum_texture_dimension();
        if update.transform_changed {
            self.state
                .refresh_effect_bounds(id.0, mask, maximum_texture_dimension);
        } else if update.blend_changed {
            self.state
                .refresh_content_capture_bounds(id.0, maximum_texture_dimension);
        }
        self.apply_node_damage(damage);
        Ok(())
    }

    fn update_transform(
        &mut self,
        id: NodeId,
        transform: Option<TransformInstance>,
        paint: &mut Option<PaintOptions>,
    ) -> Result<Option<ShapeMaskEffectBounds>, DrawCommandError<B::Error>> {
        let draw = self.state.shape_draw(id.0);
        let shape = &draw.instance.cached_shape;
        let lod = shape.lod_for_draw(
            draw.instance.draw_mode,
            transform,
            self.state.viewport().scale_factor,
        );
        if lod == draw.lod {
            let mask =
                self.prepare_shape_mask_bounds(id, draw.instance.local_bounds(), transform)?;
            let draw = self.state.shape_draw_mut(id.0);
            let previous = mem::replace(&mut draw.instance.transform, transform);
            if let Err(error) = self
                .backend
                .refresh_transform(ShapeDrawId(id.0), &draw.instance)
            {
                draw.instance.transform = previous;
                return Err(DrawCommandError::Backend(error));
            }
            draw.logical_screen_bounds = types::shape_screen_bounds(&draw.instance);
            return Ok(mask);
        }

        let mut options = draw.draw_options();
        options.compositing.transform = transform;
        if let Some(paint) = paint.take() {
            options.paint = paint;
        }
        let paint_transform = draw.instance.paint_transform;
        let mut replacement = self
            .state
            .prepare_shape_draw_at_lod(shape.clone(), options, lod)?;
        replacement.instance.paint_transform = paint_transform;
        let mask = self.register_shape(id, &replacement.instance, true)?;
        let draw = self.state.shape_draw_mut(id.0);
        draw.lod = replacement.lod;
        draw.instance = replacement.instance;
        draw.logical_screen_bounds = replacement.logical_screen_bounds;
        Ok(mask)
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

    fn register_shape(
        &mut self,
        id: NodeId,
        instance: &ShapeInstance,
        preserve_effects: bool,
    ) -> Result<Option<ShapeMaskEffectBounds>, DrawCommandError<B::Error>> {
        let mask = if preserve_effects {
            self.prepare_shape_mask_bounds(id, instance.local_bounds(), instance.transform)?
        } else {
            None
        };
        let draw_id = ShapeDrawId(id.0);
        self.backend
            .register_shape(draw_id, instance)
            .map_err(DrawCommandError::Backend)?;
        if mask.is_some() {
            self.backend
                .set_shape_mask_effect_geometry(draw_id, instance);
        }
        Ok(mask)
    }

    pub(super) fn insert_draw_node(
        &mut self,
        parent: Option<NodeId>,
        node: DrawTreeNode,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let id = NodeId(self.state.next_node_id());
        if let DrawTreeNode::CachedShape(shape) = &node {
            self.register_shape(id, &shape.instance, false)?;
        }
        let inserted_id = self.state.insert_node(
            node,
            parent.map(|id| id.0),
            self.backend.maximum_texture_dimension(),
        );
        debug_assert_eq!(inserted_id, id.0);
        if matches!(
            self.state.draw_tree.get_unchecked(inserted_id),
            DrawTreeNode::CachedShape(_)
        ) {
            self.mark_node_bounds_dirty(inserted_id);
        }
        Ok(id)
    }

    pub(super) fn register_replacement(
        &mut self,
        id: NodeId,
        node: &DrawTreeNode,
        preserve_effects: bool,
    ) -> Result<Option<ShapeMaskEffectBounds>, DrawCommandError<B::Error>> {
        let DrawTreeNode::CachedShape(shape) = node else {
            self.backend.unregister_shapes(&[ShapeDrawId(id.0)]);
            return Ok(None);
        };
        self.validate_stroke_leaf(id, shape.instance.draw_mode)?;
        self.register_shape(id, &shape.instance, preserve_effects)
    }

    fn replace_draw_node(
        &mut self,
        id: NodeId,
        node: DrawTreeNode,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let mask_bounds = self.register_replacement(id, &node, true)?;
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
