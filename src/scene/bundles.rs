use super::draw_commands::{DrawCommand, NodeTarget};
use super::{DrawCommandError, Scene};
use crate::commands::ShapeDrawId;
use crate::core::{BundleDrawOptions, GroupDrawCommandOptions, TransformInstance};
use crate::render_backend::RenderBackend;
use crate::scene_state::bundles::{CachedBundleHandle, CachedBundleNode};
use crate::scene_state::paint::GroupFill;
use crate::scene_state::types::GroupDrawData;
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

fn group_options(options: BundleDrawOptions) -> GroupDrawCommandOptions {
    GroupDrawCommandOptions {
        fill: options.fill,
        paint_to_scene_transform: options.transform,
        ..Default::default()
    }
}

struct BundleBranch {
    bundle: CachedBundleHandle,
    bundle_parent: usize,
    scene_parent: usize,
    transform: Option<TransformInstance>,
}

#[derive(Default)]
pub(super) struct BundleScratch {
    branches: Vec<BundleBranch>,
    children_to_remove: Vec<usize>,
}

impl<B: RenderBackend> Scene<B> {
    pub(super) fn remove_bundle_members(&mut self, root: usize) {
        let mut children = mem::take(&mut self.bundle_scratch.children_to_remove);
        children.extend(
            self.state
                .draw_tree
                .children(root)
                .iter()
                .copied()
                .filter(|&id| self.state.is_bundle_member(id)),
        );
        self.remove_subtrees(children.iter().copied(), |_| {});
        children.clear();
        self.bundle_scratch.children_to_remove = children;
    }

    fn queue_bundle_branch(
        &mut self,
        branch: BundleBranch,
        pending: &mut Vec<BundleBranch>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let tree = &branch.bundle.tree;
        let parent = Some(branch.scene_parent);
        for &id in tree.children(branch.bundle_parent) {
            let node = tree.get_unchecked(id);
            let mut transform = branch.transform;
            let scene_id = match node {
                CachedBundleNode::Root => unreachable!("a bundle root cannot be a child"),
                CachedBundleNode::Shape(shape, options) => {
                    let mut options = options.clone();
                    options.transform = compose_transform(options.transform, transform);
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
                CachedBundleNode::Bundle(_, options) => {
                    let mut options = options.clone();
                    transform = compose_transform(options.transform, transform);
                    options.transform = transform;
                    self.add_group(parent, group_options(options))?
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
        pending.push(root);
        let result = loop {
            let Some(branch) = pending.pop() else {
                break Ok(());
            };
            if let Err(error) = self.queue_bundle_branch(branch, &mut pending) {
                pending.clear();
                break Err(error);
            }
        };
        self.bundle_scratch.branches = pending;
        result
    }

    pub(super) fn queue_bundle(
        &mut self,
        target: NodeTarget,
        cache_key: u64,
        options: BundleDrawOptions,
    ) -> Result<usize, DrawCommandError<B::Error>> {
        self.validate_draw_target(&target)?;
        let bundle = self.state.loaded_bundle(cache_key)?;
        let transform = options.transform;
        let previous_dirty = self.dirty_bounds;
        let (root, previous) = match target {
            NodeTarget::Insert { parent } => (
                self.insert_validated_group(parent, group_options(options))?,
                None,
            ),
            NodeTarget::Replace { node_id } => {
                let group = GroupDrawData {
                    fill: GroupFill::new(group_options(options))?,
                    ..Default::default()
                };
                (node_id, Some(self.state.stage_bundle_group(node_id, group)))
            }
        };
        let previous_count = self.state.draw_tree.children(root).len();
        let result = self.expand_bundle(BundleBranch {
            bundle,
            bundle_parent: 0,
            scene_parent: root,
            transform,
        });
        if let Some(previous) = previous {
            let staged = self
                .state
                .draw_tree
                .replace(root, previous)
                .expect("the root is still present");
            let (old, new) = self.state.draw_tree.children(root).split_at(previous_count);
            let mut removed = mem::take(&mut self.bundle_scratch.children_to_remove);
            removed.extend_from_slice(if result.is_ok() { old } else { new });
            self.remove_subtrees(removed.iter().copied(), |_| {});
            removed.clear();
            self.bundle_scratch.children_to_remove = removed;
            if result.is_ok() {
                self.backend.unregister_shapes(&[ShapeDrawId(root)]);
                self.replace_node(root, staged, None);
            }
        } else if result.is_err() {
            self.remove_subtrees([root], |_| {});
        }
        if let Err(error) = result {
            self.dirty_bounds = previous_dirty;
            return Err(error);
        }
        self.state.register_bundle_members(root);
        Ok(root)
    }
}
