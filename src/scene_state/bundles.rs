use super::types::{DrawTreeNode, GroupDrawData};
use super::{SceneError, SceneState, SceneStateContext};
use crate::core::bundle::{self, BundleNode, ShapeSource};
use crate::core::cache::Cache;
use crate::core::{
    geometry, Bundle, BundleDrawOptions, CachedShapeHandle, ShapeDrawOptions, TransformInstance,
};
use ahash::{HashMap, HashSet};
use easy_tree::Tree;
use std::collections::hash_map::Entry;
use std::ptr;
use std::sync::Arc;

pub(crate) enum CachedBundleNode {
    Root,
    Shape(CachedShapeHandle, ShapeDrawOptions),
    ClipRect {
        bounds: [(f32, f32); 2],
        transform: Option<TransformInstance>,
        clips_children: bool,
    },
    Bundle(CachedBundleHandle, BundleDrawOptions),
}

pub(crate) type CachedBundleHandle = Arc<CachedBundle>;

pub(crate) struct CachedBundle {
    pub(crate) tree: Tree<CachedBundleNode>,
}

/// Since Bundle can reference other Bundle that can reference another Bundle, we can have a large
/// recursive Bundle, which at a level of 4096 will cause a stack overflow on drop. This Drop impl
/// drains the contents manually to avoid recursive drops
impl Drop for CachedBundle {
    fn drop(&mut self) {
        bundle::release_nested_bundles(self, |bundle, pending| {
            bundle.tree.remove_subtree_with(0, |_, node| {
                if let CachedBundleNode::Bundle(child, _) = node {
                    pending.push(child);
                }
            });
        });
    }
}

#[derive(Default)]
struct BundleDependencies {
    shapes: HashMap<u64, CachedShapeHandle>,
    bundles: HashMap<u64, CachedBundleHandle>,
    nested: HashMap<*const Bundle, CachedBundleHandle>,
}

/// Collect children before parents and make prepared geometry available before
/// any new shape is tessellated, regardless of its position in the hierarchy.
fn collect_bundle_sources<'a>(root: &'a Bundle, tessellation_cache: &mut Cache) -> Vec<&'a Bundle> {
    let mut order = Vec::new();
    let mut visited = HashSet::default();
    let mut pending = vec![(root, false)];
    while let Some((source, children_queued)) = pending.pop() {
        if children_queued {
            order.push(source);
            continue;
        }
        if !visited.insert(ptr::from_ref(source)) {
            continue;
        }
        pending.push((source, true));
        for (_, node) in source.tree.iter() {
            match node {
                BundleNode::Bundle(child, _) => pending.push((child, false)),
                BundleNode::Shape { source, .. } if source.geometry_id.is_some() => {
                    let prepared = source.prepared.lock().expect("bundle shape lock poisoned");
                    if let Some(shape) = prepared.as_ref() {
                        tessellation_cache.refresh_shape(shape);
                    }
                }
                _ => {}
            }
        }
    }
    order
}

impl SceneStateContext {
    /// Pin all referenced assets together, then release both locks before tessellation.
    fn bundle_dependencies(&self, sources: &[&Bundle]) -> Result<BundleDependencies, SceneError> {
        let shapes = self
            .loaded_shapes
            .read()
            .expect("shared shape cache lock poisoned");
        let bundles = self
            .loaded_bundles
            .read()
            .expect("shared bundle cache lock poisoned");
        let mut dependencies = BundleDependencies::default();
        for (_, node) in sources.iter().flat_map(|source| source.tree.iter()) {
            if let BundleNode::Shape { options, .. } | BundleNode::CachedShape { options, .. } =
                node
            {
                options.background_texture.validate()?;
                options.foreground_texture.validate()?;
            }
            match node {
                BundleNode::CachedShape { cache_key, .. } => {
                    if let Entry::Vacant(entry) = dependencies.shapes.entry(*cache_key) {
                        let shape = shapes
                            .get(cache_key)
                            .ok_or(SceneError::ShapeNotLoaded(*cache_key))?;
                        entry.insert(shape.clone());
                    }
                }
                BundleNode::ClipRect { transform, .. }
                    if !geometry::is_axis_aligned_rect_transform(*transform) =>
                {
                    return Err(SceneError::UnsupportedClipRectTransform);
                }
                BundleNode::CachedBundle(key, _) => {
                    if let Entry::Vacant(entry) = dependencies.bundles.entry(*key) {
                        let bundle = bundles.get(key).ok_or(SceneError::BundleNotLoaded(*key))?;
                        entry.insert(bundle.clone());
                    }
                }
                _ => {}
            }
        }
        Ok(dependencies)
    }

    pub(super) fn clear_bundle_caches(&self) {
        let mut bundles = self
            .loaded_bundles
            .write()
            .expect("shared bundle cache lock poisoned");
        bundles.shrink_to_fit();
        // Multiple keys and nested bundles can share the same loaded tree.
        let mut visited = HashSet::default();
        let mut pending: Vec<_> = bundles.values().collect();
        while let Some(bundle) = pending.pop() {
            if !visited.insert(Arc::as_ptr(bundle)) {
                continue;
            }
            for (_, node) in bundle.tree.iter() {
                match node {
                    CachedBundleNode::Shape(shape, _) => shape.clear_higher_lods(),
                    CachedBundleNode::Bundle(child, _) => pending.push(child),
                    _ => {}
                }
            }
        }
    }
}

impl SceneState {
    pub(crate) fn is_bundle_member(&self, id: usize) -> bool {
        self.bundle_members.contains(&id)
    }

    /// Only the roots of generated subtrees belong to this placement. A caller
    /// may subsequently attach other children to the same scene node.
    pub(crate) fn register_bundle_members(&mut self, root: usize) {
        self.bundle_members.extend(self.draw_tree.children(root));
    }

    /// Temporarily install the new group so incoming members inherit the right
    /// effects, even when the old node is a stroke. Keep its resources until commit.
    pub(crate) fn stage_bundle_group(
        &mut self,
        node_id: usize,
        mut group: GroupDrawData,
    ) -> DrawTreeNode {
        group.effects = self.node_effects(node_id);
        group.effects.remove_inherited();
        let previous = self
            .draw_tree
            .replace(node_id, DrawTreeNode::Group(group))
            .expect("validated replacement target");
        self.refresh_node_group_effect_sources(node_id);
        previous
    }

    pub(crate) fn loaded_bundle(&self, cache_key: u64) -> Result<CachedBundleHandle, SceneError> {
        self.context
            .loaded_bundles
            .read()
            .expect("shared bundle cache lock poisoned")
            .get(&cache_key)
            .cloned()
            .ok_or(SceneError::BundleNotLoaded(cache_key))
    }

    fn prepare_bundle_shape(
        &mut self,
        source: &ShapeSource,
    ) -> Result<CachedShapeHandle, SceneError> {
        let mut prepared = source.prepared.lock().expect("bundle shape lock poisoned");
        if let Some(shape) = prepared.as_ref() {
            // Concurrent loads can prepare the same geometry ID in different scenes.
            let cache = &mut self.shape_resources.tessellation_cache;
            return Ok(cache.refresh_shape(shape).clone());
        }
        let shape = self.tessellate(&source.shape, source.geometry_id)?;
        *prepared = Some(shape.clone());
        Ok(shape)
    }

    pub(crate) fn load_bundle(
        &mut self,
        bundle: &Bundle,
        cache_key: u64,
    ) -> Result<(), SceneError> {
        let order = collect_bundle_sources(bundle, &mut self.shape_resources.tessellation_cache);
        let mut dependencies = self.context.bundle_dependencies(&order)?;
        let (root, children) = order.split_last().expect("load order includes the root");
        for &child in children {
            let loaded = dependencies.prepare_tree(child, self)?;
            dependencies.nested.insert(ptr::from_ref(child), loaded);
        }
        let loaded = dependencies.prepare_tree(root, self)?;
        self.context
            .loaded_bundles
            .write()
            .expect("shared bundle cache lock poisoned")
            .insert(cache_key, loaded);
        Ok(())
    }

    pub(crate) fn remove_bundle(&mut self, cache_key: u64) {
        self.context
            .loaded_bundles
            .write()
            .expect("shared bundle cache lock poisoned")
            .remove(&cache_key);
    }
}

impl BundleDependencies {
    fn prepare_node(
        &self,
        node: &BundleNode,
        scene: &mut SceneState,
    ) -> Result<CachedBundleNode, SceneError> {
        Ok(match node {
            BundleNode::Root => unreachable!("only bundle members are prepared"),
            BundleNode::Shape { source, options } => {
                CachedBundleNode::Shape(scene.prepare_bundle_shape(source)?, options.clone())
            }
            BundleNode::CachedShape { cache_key, options } => {
                CachedBundleNode::Shape(self.shapes[cache_key].clone(), options.clone())
            }
            BundleNode::ClipRect {
                bounds,
                transform,
                clips_children,
            } => CachedBundleNode::ClipRect {
                bounds: *bounds,
                transform: *transform,
                clips_children: *clips_children,
            },
            BundleNode::Bundle(child, options) => {
                CachedBundleNode::Bundle(self.nested[&Arc::as_ptr(child)].clone(), options.clone())
            }
            BundleNode::CachedBundle(key, options) => {
                CachedBundleNode::Bundle(self.bundles[key].clone(), options.clone())
            }
        })
    }

    fn prepare_tree(
        &self,
        source: &Bundle,
        scene: &mut SceneState,
    ) -> Result<CachedBundleHandle, SceneError> {
        let mut tree = Tree::new();
        let root = tree.add_node(CachedBundleNode::Root);
        let mut pending = vec![(0, root)];
        while let Some((id, parent)) = pending.pop() {
            // Edits can reuse node slots. Follow child lists to preserve paint order.
            for &child in source.tree.children(id) {
                let node = self.prepare_node(source.tree.get_unchecked(child), scene)?;
                let loaded = tree.add_child(parent, node);
                if !source.tree.children(child).is_empty() {
                    pending.push((child, loaded));
                }
            }
        }
        Ok(Arc::new(CachedBundle { tree }))
    }
}
