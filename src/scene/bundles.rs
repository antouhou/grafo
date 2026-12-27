use super::draw_commands::{DrawCommand, NodeTarget};
use super::{DrawCommandError, Scene};
use crate::commands::ShapeDrawId;
use crate::core::{
    BundleDrawOptions, BundleKey, CachedShapeHandle, Color, NodeId, ShapeDrawOptions,
    TransformInstance,
};
use crate::render_backend::RenderBackend;
use crate::scene_state::bundles::{CachedBundleHandle, CachedBundleNode};
use crate::scene_state::paint::BundleFill;
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::SceneError;
use std::mem;

fn compose_transform(
    local: Option<TransformInstance>,
    placement: Option<TransformInstance>,
) -> Option<TransformInstance> {
    match (local, placement) {
        (Some(local), Some(placement)) => Some(local.then(&placement)),
        _ => local.or(placement),
    }
}

struct BundleBranch {
    bundle: CachedBundleHandle,
    bundle_parent: usize,
    scene_parent: NodeId,
    transform: Option<TransformInstance>,
}

#[derive(Default)]
pub(super) struct BundleScratch {
    branches: Vec<BundleBranch>,
    roots: Vec<NodeId>,
}

fn bundle_root_shape(bundle: &CachedBundleHandle) -> CachedShapeHandle {
    let CachedBundleNode::Root(shape) = bundle.tree.get_unchecked(0) else {
        unreachable!("a cached bundle root contains its rectangle");
    };
    shape.clone()
}

impl<B: RenderBackend> Scene<B> {
    fn prepare_bundle_root(
        &mut self,
        shape: CachedShapeHandle,
        options: BundleDrawOptions,
    ) -> Result<(DrawTreeNode, Option<BundleFill>), SceneError> {
        let fill = BundleFill::new(options.default_fill, options.compositing.transform)?;
        let root = self.state.prepare_shape_draw(
            shape,
            ShapeDrawOptions::new()
                .color(Color::TRANSPARENT)
                .compositing(options.compositing),
        )?;
        Ok((root, fill))
    }

    fn queue_bundle_branch(
        &mut self,
        branch: BundleBranch,
        pending: &mut Vec<BundleBranch>,
        bundle_roots: &mut Vec<NodeId>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let tree = &branch.bundle.tree;
        let parent = Some(branch.scene_parent);
        for &id in tree.children(branch.bundle_parent) {
            let node = tree.get_unchecked(id);
            let mut transform = branch.transform;
            let scene_id = match node {
                CachedBundleNode::Root(_) => unreachable!("a bundle root cannot be a child"),
                CachedBundleNode::Shape(shape, options) => {
                    let mut options = options.clone();
                    let local_transform = options.compositing.transform;
                    options.compositing.transform = compose_transform(local_transform, transform);
                    self.queue_draw_command(
                        NodeTarget::Insert { parent },
                        DrawCommand::CachedShape {
                            shape: shape.clone(),
                            options,
                        },
                    )?
                }
                CachedBundleNode::ClipRect {
                    bounds,
                    transform: local,
                    clips_children,
                } => self.add_clipping_rect(
                    *bounds,
                    parent,
                    compose_transform(*local, transform),
                    *clips_children,
                )?,
                CachedBundleNode::Bundle(bundle, options) => {
                    let mut options = options.clone();
                    transform = compose_transform(options.compositing.transform, transform);
                    options.compositing.transform = transform;
                    let (root, fill) =
                        self.prepare_bundle_root(bundle_root_shape(bundle), options)?;
                    let bundle_root = self.insert_draw_node(parent, root)?;
                    self.state.set_bundle_fill(bundle_root.0, fill);
                    bundle_roots.push(bundle_root);
                    bundle_root
                }
            };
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

    fn expand_bundle(&mut self, root: BundleBranch) -> Result<(), DrawCommandError<B::Error>> {
        let mut pending = mem::take(&mut self.bundle_scratch.branches);
        let mut bundle_roots = mem::take(&mut self.bundle_scratch.roots);
        pending.push(root);
        let result = loop {
            let Some(branch) = pending.pop() else {
                break Ok(());
            };
            if let Err(error) = self.queue_bundle_branch(branch, &mut pending, &mut bundle_roots) {
                pending.clear();
                break Err(error);
            }
        };
        if result.is_ok() {
            for &bundle_root in &bundle_roots {
                self.state.register_bundle_members(bundle_root.0);
            }
        }
        bundle_roots.clear();
        self.bundle_scratch.branches = pending;
        self.bundle_scratch.roots = bundle_roots;
        result
    }

    /// The target must be validated.
    pub(super) fn queue_prepared_bundle(
        &mut self,
        target: NodeTarget,
        bundle: CachedBundleHandle,
        options: BundleDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let transform = options.compositing.transform;
        let root = self.queue_bundle_contents(
            target,
            bundle_root_shape(&bundle),
            options,
            |scene, root| {
                scene.expand_bundle(BundleBranch {
                    bundle,
                    bundle_parent: 0,
                    scene_parent: root,
                    transform,
                })
            },
        )?;
        self.state.register_bundle_members(root.0);
        Ok(root)
    }

    /// The target must be validated. Population may only append children.
    pub(super) fn queue_bundle_contents(
        &mut self,
        target: NodeTarget,
        shape: CachedShapeHandle,
        options: BundleDrawOptions,
        populate: impl FnOnce(&mut Self, NodeId) -> Result<(), DrawCommandError<B::Error>>,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let (node, fill) = self.prepare_bundle_root(shape, options)?;
        let previous_dirty = self.dirty_bounds;
        let result = match target {
            NodeTarget::Insert { parent } => {
                let root = self.insert_draw_node(parent, node)?;
                populate(self, root).map(|()| root).inspect_err(|_| {
                    self.remove_queued_subtrees([root.0], |_| {});
                })
            }
            NodeTarget::Replace { node_id } => {
                self.replace_bundle_contents(node_id, node, populate)
            }
        };
        if result.is_err() {
            self.dirty_bounds = previous_dirty;
        }
        let root = result?;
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

    pub(super) fn remove_generated_children(&mut self, root: usize) {
        let mut removed = mem::take(&mut self.subtree_roots);
        removed.extend(
            self.state
                .draw_tree
                .children(root)
                .iter()
                .copied()
                .filter(|&id| self.state.is_generated_child(id)),
        );
        self.remove_queued_subtrees(removed.drain(..), |_| {});
        self.subtree_roots = removed;
    }

    fn replace_bundle_contents(
        &mut self,
        root: NodeId,
        node: DrawTreeNode,
        populate: impl FnOnce(&mut Self, NodeId) -> Result<(), DrawCommandError<B::Error>>,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let previous = self.state.swap_bundle_root(root.0, node);
        let previous_child_count = self.state.draw_tree.children(root.0).len();
        let result = populate(self, root);
        let staged = self.state.swap_bundle_root(root.0, previous);

        // Keep the old registration until every child is ready. A failed
        // registration leaves the old draw intact.
        let result = result.and_then(|()| {
            let DrawTreeNode::CachedShape(shape) = &staged else {
                unreachable!("a bundle root is a rectangle");
            };
            self.backend
                .register_shape(ShapeDrawId(root.0), &shape.instance)
                .map_err(DrawCommandError::Backend)
        });
        let (old, new) = self
            .state
            .draw_tree
            .children(root.0)
            .split_at(previous_child_count);
        let mut removed = mem::take(&mut self.subtree_roots);
        removed.extend_from_slice(if result.is_ok() { old } else { new });
        self.remove_queued_subtrees(removed.drain(..), |_| {});
        self.subtree_roots = removed;
        result?;

        self.remove_root_shape_effects(root);
        self.replace_node(root.0, staged, None);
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
