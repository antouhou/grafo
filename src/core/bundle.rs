use super::{
    BlendMode, CachedShapeHandle, Color, CompositingOptions, DrawMode, Fill, PaintOptions, Shape,
    ShapeDrawOptions, TransformInstance,
};
use easy_tree::Tree;
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Compositing, placement and default paint for one bundle instance.
#[derive(Clone, Debug, Default)]
pub struct BundleDrawOptions {
    /// Blending and clipping apply to the root. The transform moves every member
    /// from bundle coordinates to the enclosing bundle or scene.
    pub compositing: CompositingOptions,
    /// Shapes without an explicit fill inherit the nearest enclosing fill.
    /// A local gradient uses this bundle's coordinates across all inheriting shapes.
    pub default_fill: Option<Fill>,
}

impl BundleDrawOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn compositing(mut self, compositing: CompositingOptions) -> Self {
        self.compositing = compositing;
        self
    }

    pub fn transform(mut self, transform: TransformInstance) -> Self {
        self.compositing = self.compositing.transform(transform);
        self
    }

    pub fn blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.compositing = self.compositing.blend_mode(blend_mode);
        self
    }

    pub fn clips_children(mut self, clips_children: bool) -> Self {
        self.compositing = self.compositing.clips_children(clips_children);
        self
    }

    pub fn default_fill(mut self, fill: Fill) -> Self {
        self.default_fill = Some(fill);
        self
    }

    pub fn default_color(self, color: impl Into<Color>) -> Self {
        self.default_fill(Fill::Solid(color.into()))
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
    #[error("The bundle root cannot be removed")]
    CannotRemoveRoot,
}

/// The shape geometry at the root of a bundle. Paint is supplied to [`Bundle::new`].
pub enum BundleRoot {
    /// Embeds geometry with the same sharing rules as [`Bundle::add_shape`].
    Shape {
        shape: Shape,
        geometry_id: Option<u64>,
    },
    /// The shape must already be loaded when the bundle is loaded.
    CachedShape { cache_key: u64 },
}

impl From<Shape> for BundleRoot {
    fn from(shape: Shape) -> Self {
        Self::Shape {
            shape,
            geometry_id: None,
        }
    }
}

pub(crate) struct ShapeSource {
    pub(crate) shape: Shape,
    pub(crate) geometry_id: Option<u64>,
    pub(crate) prepared: Mutex<Option<CachedShapeHandle>>,
}

#[derive(Clone)]
pub(crate) enum BundleNode {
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
/// The constructor supplies its single root. Use [`Bundle::root`] to add children
/// beneath it. Siblings draw in insertion order. The root cannot be removed.
/// Root paint belongs to the bundle definition. Each placement supplies the root's
/// compositing options through [`BundleDrawOptions`].
/// Shape and clip transforms use bundle coordinates. A nested bundle establishes
/// its own coordinates for its contents.
///
/// [`Scene::load_bundle`](crate::Scene::load_bundle) takes a snapshot of the hierarchy
/// and resolves all cache keys in the scene's shared context.
///
/// ```
/// use grafo::{Bundle, BundleError, Color, PaintOptions, Shape, ShapeDrawOptions};
///
/// # fn main() -> Result<(), BundleError> {
/// let mut bundle = Bundle::new(
///     Shape::rect([(0.0, 0.0), (20.0, 20.0)]),
///     PaintOptions::new().color(Color::WHITE),
/// );
/// bundle.add_shape(
///     Shape::rect([(2.0, 2.0), (8.0, 8.0)]),
///     bundle.root(),
///     None,
///     ShapeDrawOptions::new(),
/// )?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Bundle {
    pub(crate) tree: Tree<BundleNode>,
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
    /// Creates a bundle containing its root. Use [`Self::root`] to attach children.
    /// Pass a shape directly to use no geometry ID, or [`BundleRoot`] to supply
    /// a geometry ID or reference a cached shape. Compositing is supplied when
    /// placing the bundle, independently of its root paint.
    pub fn new(root: impl Into<BundleRoot>, paint: PaintOptions) -> Self {
        let options = ShapeDrawOptions::new().paint(paint);
        let node = match root.into() {
            BundleRoot::Shape { shape, geometry_id } => BundleNode::Shape {
                source: Arc::new(ShapeSource {
                    shape,
                    geometry_id,
                    prepared: Mutex::new(None),
                }),
                options,
            },
            BundleRoot::CachedShape { cache_key } => BundleNode::CachedShape { cache_key, options },
        };
        let mut tree = Tree::new();
        tree.add_node(node);
        Self { tree }
    }

    /// Returns the root's ID, which stays valid for the lifetime of the bundle.
    pub fn root(&self) -> BundleNodeId {
        BundleNodeId(0)
    }

    fn insert(
        &mut self,
        parent: BundleNodeId,
        node: BundleNode,
    ) -> Result<BundleNodeId, BundleError> {
        match self.tree.get(parent.0) {
            None => return Err(BundleError::NodeNotFound(parent)),
            Some(BundleNode::Shape { options, .. } | BundleNode::CachedShape { options, .. })
                if options.paint.draw_mode == DrawMode::Stroke =>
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
        parent: BundleNodeId,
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
        parent: BundleNodeId,
        options: ShapeDrawOptions,
    ) -> Result<BundleNodeId, BundleError> {
        self.insert(parent, BundleNode::CachedShape { cache_key, options })
    }

    /// The clip must be axis-aligned both locally and when placed in a scene.
    pub fn add_clipping_rect(
        &mut self,
        bounds: [(f32, f32); 2],
        parent: BundleNodeId,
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
        parent: BundleNodeId,
        options: BundleDrawOptions,
    ) -> Result<BundleNodeId, BundleError> {
        // The child is immutable once embedded. Cloning this tree need not recurse.
        self.insert(parent, BundleNode::Bundle(Arc::new(bundle), options))
    }

    pub fn add_cached_bundle(
        &mut self,
        cache_key: u64,
        parent: BundleNodeId,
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
                options.paint.fill = fill
            }
            BundleNode::Bundle(_, options) | BundleNode::CachedBundle(_, options) => {
                options.default_fill = fill
            }
            BundleNode::ClipRect { .. } => return Err(BundleError::UnsupportedFill(id)),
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
                options.compositing.transform = transform
            }
            BundleNode::Bundle(_, options) | BundleNode::CachedBundle(_, options) => {
                options.compositing.transform = transform
            }
            BundleNode::ClipRect {
                transform: current, ..
            } => *current = transform,
        }
        Ok(())
    }

    /// Removes a member and all its descendants. Other members keep their IDs.
    /// Returns an error if `id` is the root. Missing IDs are ignored.
    pub fn remove_subtree(&mut self, id: BundleNodeId) -> Result<(), BundleError> {
        if id == self.root() {
            return Err(BundleError::CannotRemoveRoot);
        }
        self.tree.remove_subtree(id.0);
        Ok(())
    }
}
