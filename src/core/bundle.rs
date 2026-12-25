use super::{
    BlendMode, CachedShapeHandle, Color, CompositingOptions, DrawMode, Fill, GeometryId, Shape,
    ShapeDrawOptions, TransformInstance,
};
use easy_tree::Tree;
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Drawing options for a bundle.
#[derive(Clone, Debug)]
pub struct BundleDrawOptions {
    /// Transform, blend mode, and artwork clipping for the bundle.
    pub compositing: CompositingOptions,
    /// Shapes without an explicit fill inherit the nearest enclosing fill.
    /// A local gradient uses this bundle's coordinates across all inheriting shapes.
    pub default_fill: Option<Fill>,
}

impl Default for BundleDrawOptions {
    fn default() -> Self {
        Self {
            compositing: CompositingOptions::new().clips_children(false),
            default_fill: None,
        }
    }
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
pub struct BundleNodeId(pub(crate) usize);

#[derive(Debug, Error)]
pub enum BundleError {
    #[error("Bundle node {0:?} was not found")]
    NodeNotFound(BundleNodeId),
    #[error("Stroke draw {0:?} must be a leaf")]
    StrokeDrawMustBeLeaf(BundleNodeId),
    #[error("Stroke draw requires a shape with stroke geometry")]
    MissingStrokeGeometry,
    #[error("Bundle node {0:?} has no fill")]
    UnsupportedFill(BundleNodeId),
    #[error("Bundle transforms can be applied only when adding a bundle to the scene")]
    RootTransformationIsNotAllowed,
    #[error("The bundle root cannot be removed")]
    CannotRemoveRoot,
}

pub(crate) struct ShapeSource {
    pub(crate) shape: Shape,
    pub(crate) geometry_id: Option<GeometryId>,
    pub(crate) prepared: Mutex<Option<CachedShapeHandle>>,
}

impl ShapeSource {
    pub(crate) fn new(shape: Shape, geometry_id: Option<GeometryId>) -> Self {
        Self {
            shape,
            geometry_id,
            prepared: Mutex::new(None),
        }
    }
}

#[derive(Clone)]
pub(crate) enum BundleNode {
    Root {
        bounds: (f32, f32),
    },
    Shape {
        source: Arc<ShapeSource>,
        options: ShapeDrawOptions,
    },
    ClipRect {
        bounds: [(f32, f32); 2],
        transform: Option<TransformInstance>,
        clips_children: bool,
    },
    Bundle(Arc<Bundle>, BundleDrawOptions),
}

/// An editable hierarchy of shapes, clipping rectangles and nested bundles.
///
/// Bundle bounds start at `(0, 0)` and extend to the supplied dimensions.
/// Use [`Bundle::root`] to add children beneath it. Siblings draw in insertion order.
/// [`Scene::add_cached_bundle`](crate::Scene::add_cached_bundle) uses
/// [`BundleDrawOptions`] to position the bundle, set its blend mode, and control
/// clipping of its artwork.
/// Shape and clip transforms use bundle coordinates. A nested bundle establishes
/// its own coordinates for its contents.
///
/// [`Scene::load_bundle`](crate::Scene::load_bundle) takes a snapshot of the hierarchy
/// and prepares its embedded geometry.
///
/// ```
/// use grafo::{Bundle, BundleError, Color, Shape, ShapeDrawOptions};
///
/// # fn main() -> Result<(), BundleError> {
/// let mut bundle = Bundle::new_with_bounds((20.0, 20.0));
/// bundle.add_shape(
///     Shape::rect([(2.0, 2.0), (8.0, 8.0)]),
///     bundle.root(),
///     None,
///     ShapeDrawOptions::new().color(Color::WHITE),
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
    /// Creates an empty bundle whose bounds extend from `(0, 0)` to `bounds`.
    pub fn new_with_bounds(bounds: (f32, f32)) -> Self {
        let mut tree = Tree::new();
        tree.add_node(BundleNode::Root { bounds });
        Self { tree }
    }

    /// Changes the bundle's dimensions without moving its artwork.
    pub fn set_bounds(&mut self, bounds: (f32, f32)) {
        let BundleNode::Root { bounds: current } = self.tree.get_unchecked_mut(0) else {
            unreachable!("the bundle root contains its dimensions");
        };
        *current = bounds;
    }

    /// Returns the root's ID, which stays valid for the lifetime of the bundle.
    pub fn root(&self) -> BundleNodeId {
        BundleNodeId(0)
    }

    pub(crate) fn insert(
        &mut self,
        parent: BundleNodeId,
        node: BundleNode,
    ) -> Result<BundleNodeId, BundleError> {
        match self.tree.get(parent.0) {
            None => return Err(BundleError::NodeNotFound(parent)),
            Some(BundleNode::Shape { options, .. })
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
    /// A stroke draw without [`Shape::with_stroke`] returns [`BundleError::MissingStrokeGeometry`].
    pub fn add_shape(
        &mut self,
        shape: Shape,
        parent: BundleNodeId,
        geometry_id: Option<GeometryId>,
        options: ShapeDrawOptions,
    ) -> Result<BundleNodeId, BundleError> {
        if !shape.supports_draw_mode(options.paint.draw_mode) {
            return Err(BundleError::MissingStrokeGeometry);
        }
        let source = Arc::new(ShapeSource::new(shape, geometry_id));
        self.insert(parent, BundleNode::Shape { source, options })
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

    /// Sets a shape's fill or a nested bundle's default fill. Pass `None` to inherit.
    pub fn set_fill(&mut self, id: BundleNodeId, fill: Option<Fill>) -> Result<(), BundleError> {
        match self
            .tree
            .get_mut(id.0)
            .ok_or(BundleError::NodeNotFound(id))?
        {
            BundleNode::Shape { options, .. } => options.paint.fill = fill,
            BundleNode::Bundle(_, options) => options.default_fill = fill,
            BundleNode::Root { .. } | BundleNode::ClipRect { .. } => {
                return Err(BundleError::UnsupportedFill(id));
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
            BundleNode::Root { .. } => return Err(BundleError::RootTransformationIsNotAllowed),
            BundleNode::Shape { options, .. } => options.compositing.transform = transform,
            BundleNode::Bundle(_, options) => options.compositing.transform = transform,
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
