use super::draw_commands::{DrawCommand, NodeTarget};
use super::{DrawCommandError, Scene};
use crate::core::{
    BundleDrawOptions, BundleKey, Color, CompositingOptions, GroupDrawCommandOptions, NodeId,
    ShapeDrawOptions, TransformInstance,
};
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
        fill: options.default_fill,
        paint_to_scene_transform: options.compositing.transform,
        ..Default::default()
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

impl<B: RenderBackend> Scene<B> {
    fn insert_bundle_root(
        &mut self,
        bundle: &CachedBundleHandle,
        group: NodeId,
        compositing: CompositingOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let CachedBundleNode::Root(shape) = bundle.tree.get_unchecked(0) else {
            unreachable!("a cached bundle root contains its rectangle");
        };
        let bundle_root = self.queue_draw_command(
            NodeTarget::Insert {
                parent: Some(group),
            },
            DrawCommand::CachedShape {
                shape: shape.clone(),
                options: ShapeDrawOptions::new()
                    .color(Color::TRANSPARENT)
                    .compositing(compositing),
            },
        )?;
        Ok(bundle_root)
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
                    let compositing = options.compositing.clone();
                    let group = self.add_group(parent, group_options(options))?;
                    let bundle_root = self.insert_bundle_root(bundle, group, compositing)?;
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
        bundle_roots.push(root.scene_parent);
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
        if result.is_err() {
            bundle_roots.clear();
        }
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
        let target = match target {
            NodeTarget::Replace { node_id } => {
                let group = self
                    .state
                    .bundle_group(node_id.0)
                    .map(NodeId)
                    .unwrap_or(node_id);
                NodeTarget::Replace { node_id: group }
            }
            _ => target,
        };
        let compositing = options.compositing.clone();
        let transform = compositing.transform;
        let group = GroupDrawData {
            fill: GroupFill::new(group_options(options))?,
            ..Default::default()
        };
        let mut bundle_root = None;
        self.queue_generated_group(target, group, |scene, group| {
            let root = scene.insert_bundle_root(&bundle, group, compositing)?;
            bundle_root = Some(root);
            scene.expand_bundle(BundleBranch {
                bundle,
                bundle_parent: 0,
                scene_parent: root,
                transform,
            })
        })?;
        let mut bundle_roots = mem::take(&mut self.bundle_scratch.roots);
        for &bundle_root in &bundle_roots {
            self.state.register_bundle_root(bundle_root.0);
        }
        bundle_roots.clear();
        self.bundle_scratch.roots = bundle_roots;
        Ok(bundle_root.expect("successful population creates the bundle root"))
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
}
