use super::draw_commands::{DrawCommand, NodeTarget};
use super::{DrawCommandError, Scene};
use crate::core::{
    BundleDrawOptions, BundleKey, CachedShapeHandle, Color, CompositingOptions, NodeId,
    ShapeDrawOptions, TransformInstance,
};
use crate::render_backend::RenderBackend;
use crate::scene_state::bundles::{CachedBundleHandle, CachedBundleNode};
use crate::scene_state::paint::BundleFill;
use crate::scene_state::types::{BundleKind, CachedShapeDrawData, DrawTreeNode};
use crate::scene_state::SceneError;
use std::mem;
use std::ops::Range;

pub(super) fn compose_transform(
    local: Option<TransformInstance>,
    placement: Option<TransformInstance>,
) -> Option<TransformInstance> {
    match (local, placement) {
        (Some(local), Some(placement)) => Some(local.then(&placement)),
        _ => local.or(placement),
    }
}

pub(super) struct BundleBranch {
    bundle: CachedBundleHandle,
    bundle_parent: usize,
    scene_parent: NodeId,
    transform: Option<TransformInstance>,
}

fn bundle_root_shape(bundle: &CachedBundleHandle) -> CachedShapeHandle {
    let CachedBundleNode::Root(shape) = bundle.tree.get_unchecked(0) else {
        unreachable!("a cached bundle root contains its rectangle");
    };
    shape.clone()
}

impl<B: RenderBackend> Scene<B> {
    pub(super) fn prepare_bundle_shape(
        &mut self,
        kind: BundleKind,
        shape: CachedShapeHandle,
        compositing: CompositingOptions,
    ) -> Result<CachedShapeDrawData, SceneError> {
        let mut root = self.state.prepare_shape_draw(
            shape,
            ShapeDrawOptions::new()
                .color(Color::TRANSPARENT)
                .compositing(compositing),
        )?;
        root.bundle_kind = Some(kind);
        Ok(root)
    }

    fn prepare_bundle_root(
        &mut self,
        kind: BundleKind,
        shape: CachedShapeHandle,
        options: BundleDrawOptions,
    ) -> Result<(CachedShapeDrawData, Option<BundleFill>), SceneError> {
        let fill = BundleFill::new(options.default_fill, options.compositing.transform)?;
        let root = self.prepare_bundle_shape(kind, shape, options.compositing)?;
        Ok((root, fill))
    }

    pub(super) fn update_bundle(
        &mut self,
        root: NodeId,
        options: BundleDrawOptions,
        move_members: bool,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let transform = options.compositing.transform;
        let draw = self.state.shape_draw(root.0);
        let update = draw.compositing_update(options.compositing);
        let fill = self
            .state
            .bundle_fill_needs_update(
                root.0,
                options.default_fill.as_ref(),
                update.transform_changed,
            )
            .then(|| BundleFill::new(options.default_fill, transform))
            .transpose()?;
        if update.transform_changed && move_members {
            match &draw.bundle_kind {
                Some(BundleKind::Bundle(bundle_handle)) => {
                    self.place_bundle_members(root, bundle_handle.clone(), transform, true)?;
                }
                Some(BundleKind::Text) => self.update_glyph_transforms(root, transform)?,
                None => unreachable!("expected a bundle or text root"),
            }
        }
        self.update_draw_options(root, update, None)?;
        if let Some(fill) = fill {
            self.state.set_bundle_fill(root.0, fill);
            self.state.invalidate_inherited_fills();
        }
        Ok(())
    }

    fn place_cached_member(
        &mut self,
        parent: NodeId,
        existing: Option<NodeId>,
        node: &CachedBundleNode,
        placement: Option<TransformInstance>,
    ) -> Result<(NodeId, Option<TransformInstance>), DrawCommandError<B::Error>> {
        let mut transform = placement;
        let scene_id = match node {
            CachedBundleNode::Root(_) => unreachable!("a bundle root cannot be a child"),
            CachedBundleNode::Shape(shape, options) => {
                let mut compositing = options.compositing.clone();
                compositing.transform = compose_transform(compositing.transform, placement);
                if let Some(id) = existing {
                    let update = self.state.shape_draw(id.0).compositing_update(compositing);
                    self.update_draw_options(id, update, None)?;
                    id
                } else {
                    self.insert_bundle_member(
                        parent,
                        DrawCommand::CachedShape {
                            shape: shape.clone(),
                            options: ShapeDrawOptions {
                                compositing,
                                ..options.clone()
                            },
                        },
                    )?
                }
            }
            CachedBundleNode::ClipRect { bounds, options } => {
                let mut options = *options;
                options.transform = compose_transform(options.transform, placement);
                if let Some(id) = existing {
                    self.update_clipping_rect(id, *bounds, options)?;
                    id
                } else {
                    self.insert_bundle_member(
                        parent,
                        DrawCommand::ClippingRect {
                            rect_bounds: *bounds,
                            options,
                        },
                    )?
                }
            }
            CachedBundleNode::Bundle(bundle_handle, options) => {
                let mut options = options.clone();
                transform = compose_transform(options.compositing.transform, placement);
                options.compositing.transform = transform;
                if let Some(id) = existing {
                    self.update_bundle(id, options, false)?;
                    id
                } else {
                    let (root, fill) = self.prepare_bundle_root(
                        BundleKind::Bundle(bundle_handle.clone()),
                        bundle_root_shape(bundle_handle),
                        options,
                    )?;
                    let bundle_root =
                        self.insert_draw_node(Some(parent), DrawTreeNode::CachedShape(root))?;
                    self.state.set_bundle_fill(bundle_root.0, fill);
                    bundle_root
                }
            }
        };
        Ok((scene_id, transform))
    }

    fn queue_bundle_branch(
        &mut self,
        branch: BundleBranch,
        updating: bool,
        pending: &mut Vec<BundleBranch>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let tree = &branch.bundle.tree;
        let parent = branch.scene_parent;
        // A nested root owns its embedded artwork before the enclosing bundle's children.
        let offset = match tree.get_unchecked(branch.bundle_parent) {
            CachedBundleNode::Bundle(nested, _) => nested.tree.children(0).len(),
            _ => 0,
        };
        for (index, &id) in tree.children(branch.bundle_parent).iter().enumerate() {
            let node = tree.get_unchecked(id);
            let existing =
                updating.then(|| NodeId(self.state.draw_tree.children(parent.0)[offset + index]));
            let (scene_id, transform) =
                self.place_cached_member(parent, existing, node, branch.transform)?;
            if !tree.children(id).is_empty() {
                pending.push(BundleBranch {
                    bundle: branch.bundle.clone(),
                    bundle_parent: id,
                    scene_parent: scene_id,
                    transform,
                });
            }
            // Draw the nested contents before any children attached to the nested root.
            if let CachedBundleNode::Bundle(bundle, _) = node {
                pending.push(BundleBranch {
                    bundle: bundle.clone(),
                    bundle_parent: 0,
                    scene_parent: scene_id,
                    transform,
                });
            }
        }
        Ok(())
    }

    fn place_bundle_members(
        &mut self,
        root: NodeId,
        bundle: CachedBundleHandle,
        transform: Option<TransformInstance>,
        updating: bool,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let mut pending = mem::take(&mut self.bundle_branch_scratch);
        pending.push(BundleBranch {
            bundle,
            bundle_parent: 0,
            scene_parent: root,
            transform,
        });
        let result = loop {
            let Some(branch) = pending.pop() else {
                break Ok(());
            };
            if let Err(error) = self.queue_bundle_branch(branch, updating, &mut pending) {
                pending.clear();
                break Err(error);
            }
        };
        self.bundle_branch_scratch = pending;
        result
    }

    /// The target must be validated.
    pub(super) fn queue_prepared_bundle(
        &mut self,
        target: NodeTarget,
        bundle_handle: CachedBundleHandle,
        options: BundleDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let transform = options.compositing.transform;
        self.queue_bundle_contents(
            target,
            BundleKind::Bundle(bundle_handle.clone()),
            bundle_root_shape(&bundle_handle),
            options,
            false,
            |scene, root| scene.place_bundle_members(root, bundle_handle, transform, false),
        )
    }

    fn insert_bundle_contents(
        &mut self,
        parent: Option<NodeId>,
        node: CachedShapeDrawData,
        populate: impl FnOnce(&mut Self, NodeId) -> Result<(), DrawCommandError<B::Error>>,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let previous_dirty = self.dirty_bounds;
        let root = self.insert_draw_node(parent, DrawTreeNode::CachedShape(node))?;
        if let Err(error) = populate(self, root) {
            self.remove_queued_subtrees([root.0], |_| {});
            self.dirty_bounds = previous_dirty;
            return Err(error);
        }
        Ok(root)
    }

    /// The target must be validated. Population may only append children.
    pub(super) fn queue_bundle_contents(
        &mut self,
        target: NodeTarget,
        kind: BundleKind,
        shape: CachedShapeHandle,
        options: BundleDrawOptions,
        preserve_effects: bool,
        populate: impl FnOnce(&mut Self, NodeId) -> Result<(), DrawCommandError<B::Error>>,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let (node, fill) = self.prepare_bundle_root(kind, shape, options)?;
        let root = match target {
            NodeTarget::Insert { parent } => self.insert_bundle_contents(parent, node, populate),
            NodeTarget::Replace { node_id } => {
                self.replace_bundle_contents(node_id, node, preserve_effects, populate)
            }
        }?;
        self.state.set_bundle_fill(root.0, fill);
        Ok(root)
    }

    pub(super) fn queue_bundle(
        &mut self,
        target: NodeTarget,
        cache_key: BundleKey,
        options: BundleDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.validate_draw_target(&target)?;
        let bundle = self.state.loaded_bundle(cache_key)?;
        self.queue_prepared_bundle(target, bundle, options)
    }

    pub(super) fn remove_bundle_children(&mut self, root: NodeId, range: Range<usize>) {
        let mut removed = mem::take(&mut self.subtree_roots);
        removed.extend_from_slice(&self.state.draw_tree.children(root.0)[range]);
        self.remove_queued_subtrees(removed.drain(..), |_| {});
        self.subtree_roots = removed;
    }

    /// Keep the old children until all new children and their root are ready.
    pub(super) fn replace_bundle_children(
        &mut self,
        root: NodeId,
        populate: impl FnOnce(&mut Self, NodeId) -> Result<(), DrawCommandError<B::Error>>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let previous_dirty = self.dirty_bounds;
        let previous_child_count = self.state.draw_tree.children(root.0).len();
        if let Err(error) = populate(self, root) {
            let child_count = self.state.draw_tree.children(root.0).len();
            self.remove_bundle_children(root, previous_child_count..child_count);
            self.dirty_bounds = previous_dirty;
            return Err(error);
        }
        self.remove_bundle_children(root, 0..previous_child_count);
        Ok(())
    }

    fn replace_bundle_contents(
        &mut self,
        root: NodeId,
        node: CachedShapeDrawData,
        preserve_effects: bool,
        populate: impl FnOnce(&mut Self, NodeId) -> Result<(), DrawCommandError<B::Error>>,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let node = DrawTreeNode::CachedShape(node);
        let mut mask_bounds = None;
        self.replace_bundle_children(root, |scene, root| {
            populate(scene, root)?;
            mask_bounds = scene.register_replacement(root, &node, preserve_effects)?;
            Ok(())
        })?;
        if !preserve_effects {
            self.remove_root_shape_effects(root);
        }
        self.replace_node(root.0, node, mask_bounds);
        Ok(root)
    }

    fn remove_root_shape_effects(&mut self, root: NodeId) {
        if self.state.content_captures.contains_key(&root.0) {
            self.remove_subtree_effect(root);
        }
        if self.state.backdrop_effects.contains_key(&root.0) {
            self.remove_backdrop_effect(root);
        }
        if self.state.shape_mask_effects.contains_key(&root.0) {
            self.remove_shape_mask_effect(root);
        }
    }
}
