use super::{CachedShapeHandle, Color, DrawMode, Fill, Shape, ShapeDrawOptions, TransformInstance};
use easy_tree::Tree;
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Placement and default paint for one bundle instance.
#[derive(Clone, Debug, Default)]
pub struct BundleDrawOptions {
    /// Maps bundle coordinates to the enclosing bundle or scene.
    pub transform: Option<TransformInstance>,
    /// Shapes without an explicit fill inherit the nearest enclosing fill.
    /// A local gradient uses this bundle's coordinates across all inheriting shapes.
    pub fill: Option<Fill>,
}

impl BundleDrawOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn transform(mut self, transform: TransformInstance) -> Self {
        self.transform = Some(transform);
        self
    }

    pub fn fill(mut self, fill: Fill) -> Self {
        self.fill = Some(fill);
        self
    }

    pub fn color(self, color: impl Into<Color>) -> Self {
        self.fill(Fill::Solid(color.into()))
    }
}

/// Identifies a member within a bundle and its clones. Removed IDs can be reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BundleNodeId(usize);

#[derive(Debug, Error)]
pub enum BundleError {
    #[error("Bundle node {0:?} was not found")]
    NodeNotFound(BundleNodeId),
    #[error("Stroke draw {0:?} must be a leaf")]
    StrokeDrawMustBeLeaf(BundleNodeId),
    #[error("Bundle node {0:?} has no fill")]
    UnsupportedFill(BundleNodeId),
}

pub(crate) struct ShapeSource {
    pub(crate) shape: Shape,
    pub(crate) geometry_id: Option<u64>,
    pub(crate) prepared: Mutex<Option<CachedShapeHandle>>,
}

#[derive(Clone)]
pub(crate) enum BundleNode {
    Root,
    Shape {
        source: Arc<ShapeSource>,
        options: ShapeDrawOptions,
    },
    CachedShape {
        cache_key: u64,
        options: ShapeDrawOptions,
    },
    ClipRect {
        bounds: [(f32, f32); 2],
        transform: Option<TransformInstance>,
        clips_children: bool,
    },
    Bundle(Arc<Bundle>, BundleDrawOptions),
    CachedBundle(u64, BundleDrawOptions),
}

/// An editable hierarchy of shapes, clipping rectangles and nested bundles.
///
/// Use `None` as the parent for top-level members. Siblings draw in insertion order.
/// Shape and clip transforms use bundle coordinates. A nested bundle establishes
/// its own coordinates for its contents.
///
/// [`Scene::load_bundle`](crate::Scene::load_bundle) takes a snapshot of the hierarchy
/// and resolves all cache keys in the scene's shared context.
#[derive(Clone)]
pub struct Bundle {
    pub(crate) tree: Tree<BundleNode>,
}

impl Default for Bundle {
    fn default() -> Self {
        let mut tree = Tree::new();
        tree.add_node(BundleNode::Root);
        Self { tree }
    }
}

impl AsRef<Bundle> for Bundle {
    fn as_ref(&self) -> &Bundle {
        self
    }
}

/// Drain the last owner's nested trees without recursing down the bundle hierarchy.
pub(crate) fn release_nested_bundles<T>(root: &mut T, drain: impl Fn(&mut T, &mut Vec<Arc<T>>)) {
    let mut pending = Vec::new();
    drain(root, &mut pending);
    while let Some(child) = pending.pop() {
        if let Some(mut child) = Arc::into_inner(child) {
            drain(&mut child, &mut pending);
        }
    }
}

/// Since Bundle can reference other Bundle that can reference another Bundle, we can have a large
/// recursive Bundle, which at a level of 4096 will cause a stack overflow on drop. This Drop impl
/// drains the contents manually to avoid recursive drops
impl Drop for Bundle {
    fn drop(&mut self) {
        release_nested_bundles(self, |bundle, pending| {
            bundle.tree.remove_subtree_with(0, |_, node| {
                if let BundleNode::Bundle(child, _) = node {
                    pending.push(child);
                }
            });
        });
    }
}

impl Bundle {
    pub fn new() -> Self {
        Self::default()
    }

    fn insert(
        &mut self,
        parent: Option<BundleNodeId>,
        node: BundleNode,
    ) -> Result<BundleNodeId, BundleError> {
        let parent = parent.unwrap_or(BundleNodeId(0));
        match self.tree.get(parent.0) {
            None => return Err(BundleError::NodeNotFound(parent)),
            Some(BundleNode::Shape { options, .. } | BundleNode::CachedShape { options, .. })
                if options.draw_mode == DrawMode::Stroke =>
            {
                return Err(BundleError::StrokeDrawMustBeLeaf(parent));
            }
            _ => {}
        }
        Ok(BundleNodeId(self.tree.add_child(parent.0, node)))
    }

    /// Embeds a shape in this bundle. The first load prepares its geometry, which
    /// this bundle and its clones reuse even when `geometry_id` is `None`.
    /// Equal geometry IDs allow reuse across independently added shapes and must
    /// identify identical fill and stroke geometry.
    pub fn add_shape(
        &mut self,
        shape: Shape,
        parent: Option<BundleNodeId>,
        geometry_id: Option<u64>,
        options: ShapeDrawOptions,
    ) -> Result<BundleNodeId, BundleError> {
        let source = Arc::new(ShapeSource {
            shape,
            geometry_id,
            prepared: Mutex::new(None),
        });
        self.insert(parent, BundleNode::Shape { source, options })
    }

    /// References a shape that must already be loaded when the bundle is loaded.
    pub fn add_cached_shape(
        &mut self,
        cache_key: u64,
        parent: Option<BundleNodeId>,
        options: ShapeDrawOptions,
    ) -> Result<BundleNodeId, BundleError> {
        self.insert(parent, BundleNode::CachedShape { cache_key, options })
    }

    /// The clip must be axis-aligned both locally and when placed in a scene.
    pub fn add_clipping_rect(
        &mut self,
        bounds: [(f32, f32); 2],
        parent: Option<BundleNodeId>,
        transform: Option<TransformInstance>,
        clips_children: bool,
    ) -> Result<BundleNodeId, BundleError> {
        self.insert(
            parent,
            BundleNode::ClipRect {
                bounds,
                transform,
                clips_children,
            },
        )
    }

    pub fn add_bundle(
        &mut self,
        bundle: Bundle,
        parent: Option<BundleNodeId>,
        options: BundleDrawOptions,
    ) -> Result<BundleNodeId, BundleError> {
        // The child is immutable once embedded. Cloning this tree need not recurse.
        self.insert(parent, BundleNode::Bundle(Arc::new(bundle), options))
    }

    pub fn add_cached_bundle(
        &mut self,
        cache_key: u64,
        parent: Option<BundleNodeId>,
        options: BundleDrawOptions,
    ) -> Result<BundleNodeId, BundleError> {
        self.insert(parent, BundleNode::CachedBundle(cache_key, options))
    }

    /// Sets a shape's fill or a nested bundle's default fill. Pass `None` to inherit.
    pub fn set_fill(&mut self, id: BundleNodeId, fill: Option<Fill>) -> Result<(), BundleError> {
        match self
            .tree
            .get_mut(id.0)
            .ok_or(BundleError::NodeNotFound(id))?
        {
            BundleNode::Shape { options, .. } | BundleNode::CachedShape { options, .. } => {
                options.fill = fill
            }
            BundleNode::Bundle(_, options) | BundleNode::CachedBundle(_, options) => {
                options.fill = fill
            }
            BundleNode::Root | BundleNode::ClipRect { .. } => {
                return Err(BundleError::UnsupportedFill(id))
            }
        }
        Ok(())
    }

    pub fn set_color(
        &mut self,
        id: BundleNodeId,
        color: impl Into<Color>,
    ) -> Result<(), BundleError> {
        self.set_fill(id, Some(Fill::Solid(color.into())))
    }

    pub fn set_transform(
        &mut self,
        id: BundleNodeId,
        transform: Option<TransformInstance>,
    ) -> Result<(), BundleError> {
        match self
            .tree
            .get_mut(id.0)
            .ok_or(BundleError::NodeNotFound(id))?
        {
            BundleNode::Shape { options, .. } | BundleNode::CachedShape { options, .. } => {
                options.transform = transform
            }
            BundleNode::Bundle(_, options) | BundleNode::CachedBundle(_, options) => {
                options.transform = transform
            }
            BundleNode::ClipRect {
                transform: current, ..
            } => *current = transform,
            BundleNode::Root => unreachable!("the bundle root has no public ID"),
        }
        Ok(())
    }

    /// Removes a member and all its descendants. Other members keep their IDs.
    pub fn remove_subtree(&mut self, id: BundleNodeId) {
        self.tree.remove_subtree(id.0);
    }
}
