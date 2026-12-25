use super::types::DrawTreeNode;
use super::{SceneError, SceneState, SceneStateContext};
use crate::core::bundle::{self, BundleNode, ShapeSource};
use crate::core::cache::Cache;
use crate::core::{
    geometry, Bundle, BundleDrawOptions, BundleKey, CachedShapeHandle, Shape, ShapeDrawOptions,
    TransformInstance,
};
use ahash::{HashMap, HashSet};
use easy_tree::Tree;
use std::mem;
use std::ptr;
use std::sync::Arc;

pub(crate) enum CachedBundleNode {
    Root(CachedShapeHandle),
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

pub(super) fn clear_bundle_higher_lods<'a>(
    bundles: impl IntoIterator<Item = &'a CachedBundleHandle>,
) {
    // Multiple roots and nested bundles can share the same loaded tree.
    let mut visited = HashSet::default();
    let mut pending: Vec<_> = bundles.into_iter().collect();
    while let Some(bundle) = pending.pop() {
        if !visited.insert(Arc::as_ptr(bundle)) {
            continue;
        }
        for (_, node) in bundle.tree.iter() {
            match node {
                CachedBundleNode::Root(shape_handle) | CachedBundleNode::Shape(shape_handle, _) => {
                    shape_handle.clear_higher_lods();
                }
                CachedBundleNode::Bundle(child, _) => pending.push(child),
                _ => {}
            }
        }
    }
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

fn validate_bundle_sources(sources: &[&Bundle]) -> Result<(), SceneError> {
    for (_, node) in sources.iter().flat_map(|source| source.tree.iter()) {
        match node {
            BundleNode::Shape { options, .. } => {
                options.paint.background_texture.validate()?;
                options.paint.foreground_texture.validate()?;
            }
            BundleNode::ClipRect { transform, .. }
                if !geometry::is_axis_aligned_rect_transform(*transform) =>
            {
                return Err(SceneError::UnsupportedClipRectTransform);
            }
            _ => {}
        }
    }
    Ok(())
}

impl SceneStateContext {
    pub(super) fn clear_bundle_caches(&self) {
        let mut bundles = self
            .loaded_bundles
            .write()
            .expect("shared bundle cache lock poisoned");
        bundles.shrink_to_fit();
        clear_bundle_higher_lods(bundles.values());
    }
}

impl SceneState {
    pub(crate) fn bundle_group(&self, root: usize) -> Option<usize> {
        if !self.bundle_roots.contains(&root) {
            return None;
        }
        self.draw_tree
            .parent_index_unchecked(root)
            .filter(|&parent| {
                matches!(self.draw_tree.get_unchecked(parent), DrawTreeNode::Group(_))
            })
    }

    pub(crate) fn register_bundle_root(&mut self, root: usize) {
        self.bundle_roots.insert(root);
        self.bundle_members.insert(root);
    }

    pub(crate) fn bundle_removal_roots(
        &mut self,
        node_ids: impl IntoIterator<Item = usize>,
    ) -> Vec<usize> {
        let mut roots = mem::take(&mut self.bundle_removal_scratch);
        roots.extend(
            node_ids
                .into_iter()
                .map(|id| self.bundle_group(id).unwrap_or(id)),
        );
        roots
    }

    pub(crate) fn recycle_bundle_removal_roots(&mut self, mut roots: Vec<usize>) {
        roots.clear();
        self.bundle_removal_scratch = roots;
    }

    pub(crate) fn is_bundle_member(&self, id: usize) -> bool {
        self.bundle_members.contains(&id)
    }

    /// Only the roots of generated subtrees belong to this placement. A caller
    /// may subsequently attach other children to the same scene node.
    pub(crate) fn register_bundle_members(&mut self, root: usize) {
        self.bundle_members.extend(self.draw_tree.children(root));
    }

    pub(crate) fn loaded_bundle(
        &self,
        cache_key: BundleKey,
    ) -> Result<CachedBundleHandle, SceneError> {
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

    pub(crate) fn prepare_bundle(
        &mut self,
        bundle: &Bundle,
    ) -> Result<CachedBundleHandle, SceneError> {
        let order = collect_bundle_sources(bundle, &mut self.shape_resources.tessellation_cache);
        validate_bundle_sources(&order)?;
        let mut prepared_bundles = HashMap::default();
        let (root, children) = order.split_last().expect("load order includes the root");
        for &child in children {
            let loaded = self.prepare_bundle_tree(child, &prepared_bundles)?;
            prepared_bundles.insert(ptr::from_ref(child), loaded);
        }
        self.prepare_bundle_tree(root, &prepared_bundles)
    }

    pub(crate) fn load_bundle(
        &mut self,
        bundle: &Bundle,
        cache_key: BundleKey,
    ) -> Result<(), SceneError> {
        let loaded = self.prepare_bundle(bundle)?;
        self.context
            .loaded_bundles
            .write()
            .expect("shared bundle cache lock poisoned")
            .insert(cache_key, loaded);
        Ok(())
    }

    pub(crate) fn unload_bundle(&mut self, cache_key: BundleKey) {
        self.context
            .loaded_bundles
            .write()
            .expect("shared bundle cache lock poisoned")
            .remove(&cache_key);
    }
    fn prepare_bundle_node(
        &mut self,
        node: &BundleNode,
        prepared_bundles: &HashMap<*const Bundle, CachedBundleHandle>,
    ) -> Result<CachedBundleNode, SceneError> {
        Ok(match node {
            BundleNode::Root { bounds } => {
                CachedBundleNode::Root(self.tessellate(&Shape::rect([(0.0, 0.0), *bounds]), None)?)
            }
            BundleNode::Shape { source, options } => {
                CachedBundleNode::Shape(self.prepare_bundle_shape(source)?, options.clone())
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
            BundleNode::Bundle(child, options) => CachedBundleNode::Bundle(
                prepared_bundles[&Arc::as_ptr(child)].clone(),
                options.clone(),
            ),
        })
    }

    fn prepare_bundle_tree(
        &mut self,
        source: &Bundle,
        prepared_bundles: &HashMap<*const Bundle, CachedBundleHandle>,
    ) -> Result<CachedBundleHandle, SceneError> {
        let mut tree = Tree::new();
        let node = self.prepare_bundle_node(source.tree.get_unchecked(0), prepared_bundles)?;
        let root = tree.add_node(node);
        let mut pending = vec![(0, root)];
        while let Some((id, parent)) = pending.pop() {
            // Edits can reuse node slots. Follow child lists to preserve paint order.
            for &child in source.tree.children(id) {
                let node =
                    self.prepare_bundle_node(source.tree.get_unchecked(child), prepared_bundles)?;
                let loaded = tree.add_child(parent, node);
                if !source.tree.children(child).is_empty() {
                    pending.push((child, loaded));
                }
            }
        }
        Ok(Arc::new(CachedBundle { tree }))
    }
}
