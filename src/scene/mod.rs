//! Public scene construction, configuration, and rendering API.
use crate::commands::ShapeDrawId;
use crate::core::effect::{
    BackdropEffectConfig, ShapeMaskEffectBounds, ShapeMaskEffectConfig, SubtreeEffectConfig,
};
use crate::core::shape::{CachedShapeHandle, Shape, ShapeDrawOptions};
use crate::core::util::empty;
use crate::core::{
    Bundle, BundleDrawOptions, BundleKey, ClipRectOptions, EffectArguments, EffectId, EffectPass,
    GeometryKey, NodeId, TextSource, TextureSamplingError, UnsignedPhysicalRect,
};
use crate::planner::Planner;
use crate::render_backend::render_target::RenderTarget;
use crate::render_backend::{
    MaskEffectOutputCacheKey, Msaa, RenderBackend, RenderContext, UnsupportedMsaa,
};
use crate::scene_state::effects::EffectAttachmentKind;
use crate::scene_state::text::GlyphLoadError;
use crate::scene_state::types::{BundleKind, DrawTreeNode};
use crate::scene_state::{
    SceneError, SceneState, SceneStateContext, TextureUpdateTarget, SCENE_ROOT,
};
use ahash::{HashMap, HashSet};
use bundles::BundleBranch;
use damage::{mark_dirty, mark_physical_dirty, mark_shape_mask_effect_dirty, PendingDamage};
use draw_commands::{DrawCommand, NodeTarget};
use effects::{analyze_effect_passes, LoadedEffect};
#[cfg(feature = "render_metrics")]
use metrics::RenderLoopMetricsTracker;
use std::mem;
#[cfg(feature = "render_metrics")]
use std::time::Instant;
use thiserror::Error;

mod bundles;
mod damage;
mod draw_commands;
mod effects;
#[cfg(feature = "render_metrics")]
mod metrics;
mod text;

/// Scene mutation or backend resource preparation failed.
#[derive(Debug, Error)]
pub enum DrawCommandError<E> {
    #[error(transparent)]
    Scene(#[from] SceneError),
    #[error("Backend upload failed: {0}")]
    Backend(#[source] E),
}

impl<E> From<TextureSamplingError> for DrawCommandError<E> {
    fn from(error: TextureSamplingError) -> Self {
        Self::Scene(error.into())
    }
}

impl<E> From<GlyphLoadError<E>> for DrawCommandError<E> {
    fn from(error: GlyphLoadError<E>) -> Self {
        match error {
            GlyphLoadError::Scene(error) => Self::Scene(error),
            GlyphLoadError::Backend(error) => Self::Backend(error),
        }
    }
}

/// Scene attachment or backend effect validation failed.
#[derive(Debug, Error)]
pub enum EffectError<E> {
    #[error(transparent)]
    Scene(#[from] SceneError),
    #[error("Backend effect failed: {0}")]
    Backend(#[source] E),
}

/// CPU shape storage and backend context shared between scenes.
#[derive(Clone)]
pub struct SceneContext<B> {
    pub(crate) backend: B,
    pub(crate) state: SceneStateContext,
}

impl<B: RenderContext> SceneContext<B> {
    /// Releases shared disposable caches and spare capacity, preserving loaded assets.
    /// Clear each scene's caches separately to release its private rendering resources.
    pub fn clear_caches(&self) {
        for texture_id in self.state.clear_caches() {
            self.backend.remove_texture(texture_id);
        }
        self.backend.clear_caches();
    }
}

enum NodeOptions {
    Shape(GeometryKey, ShapeDrawOptions),
    Bundle(BundleDrawOptions),
    Text(BundleDrawOptions),
    ClipRect([(f32, f32); 2], ClipRectOptions),
}

/// An exclusive borrow of the scene for editing one node.
///
/// Select a [shape](Self::shape), [bundle](Self::bundle), [text run](Self::text),
/// or [clipping rectangle](Self::clipping_rect) to edit its options.
/// Dropping the handle without submitting the edits leaves the scene unchanged.
#[must_use]
pub struct NodeHandle<'a, B: RenderBackend> {
    scene: &'a mut Scene<B>,
    node_id: NodeId,
    options: NodeOptions,
}

impl<'a, B: RenderBackend> NodeHandle<'a, B> {
    /// Returns `None` unless the node is a fill or stroke draw.
    pub fn shape(self) -> Option<ShapeHandle<'a, B>> {
        let NodeOptions::Shape(key, options) = self.options else {
            return None;
        };
        Some(ShapeHandle {
            scene: self.scene,
            node_id: self.node_id,
            key,
            options,
        })
    }

    /// Returns `None` unless the node is a placed bundle.
    pub fn bundle(self) -> Option<BundleHandle<'a, B>> {
        let NodeOptions::Bundle(options) = self.options else {
            return None;
        };
        Some(BundleHandle {
            scene: self.scene,
            node_id: self.node_id,
            options,
        })
    }

    /// Returns `None` unless the node is a text run.
    pub fn text(self) -> Option<TextHandle<'a, B>> {
        let NodeOptions::Text(options) = self.options else {
            return None;
        };
        Some(TextHandle {
            scene: self.scene,
            node_id: self.node_id,
            options,
        })
    }

    /// Returns `None` unless the node is a clipping rectangle.
    pub fn clipping_rect(self) -> Option<ClipRectHandle<'a, B>> {
        let NodeOptions::ClipRect(bounds, options) = self.options else {
            return None;
        };
        Some(ClipRectHandle {
            scene: self.scene,
            node_id: self.node_id,
            bounds,
            options,
        })
    }
}

/// Edits to one fill or stroke draw.
#[must_use = "call apply() to submit the edits"]
pub struct ShapeHandle<'a, B: RenderBackend> {
    scene: &'a mut Scene<B>,
    node_id: NodeId,
    key: GeometryKey,
    options: ShapeDrawOptions,
}

impl<B: RenderBackend> ShapeHandle<'_, B> {
    pub fn options(&mut self) -> &mut ShapeDrawOptions {
        &mut self.options
    }

    pub fn set_geometry(mut self, key: GeometryKey) -> Self {
        self.key = key;
        self
    }

    pub fn apply(self) -> Result<(), DrawCommandError<B::Error>> {
        self.scene
            .update_shape(self.node_id, self.key, self.options)
    }
}

/// Edits to a placed bundle.
#[must_use = "call apply() to submit the edits"]
pub struct BundleHandle<'a, B: RenderBackend> {
    scene: &'a mut Scene<B>,
    node_id: NodeId,
    options: BundleDrawOptions,
}

impl<B: RenderBackend> BundleHandle<'_, B> {
    pub fn options(&mut self) -> &mut BundleDrawOptions {
        &mut self.options
    }

    pub fn apply(self) -> Result<(), DrawCommandError<B::Error>> {
        self.scene.update_bundle(self.node_id, self.options, true)
    }
}

/// Edits to a text run. Use [`Self::apply`] to keep its glyphs or
/// [`Self::update_source_and_apply`] to supply a new run.
#[must_use = "call apply() or update_source_and_apply() to submit the edits"]
pub struct TextHandle<'a, B: RenderBackend> {
    scene: &'a mut Scene<B>,
    node_id: NodeId,
    options: BundleDrawOptions,
}

impl<B: RenderBackend> TextHandle<'_, B> {
    pub fn options(&mut self) -> &mut BundleDrawOptions {
        &mut self.options
    }

    /// Applies the pending draw options to the existing glyphs.
    pub fn apply(self) -> Result<(), DrawCommandError<B::Error>> {
        self.scene.update_bundle(self.node_id, self.options, true)
    }

    /// Updates the run from `source` and applies the pending draw options together.
    /// An error leaves the original run and its draw options unchanged.
    ///
    /// ```no_run
    /// use grafo::{BlendMode, NodeId, Scene, TextSource};
    /// # use std::error::Error;
    /// # fn refresh(scene: &mut Scene, id: NodeId, source: &mut impl TextSource) -> Result<(), Box<dyn Error>> {
    /// let mut text = scene.get_node(id).ok_or("missing node")?
    ///     .text().ok_or("expected text")?;
    /// text.options().compositing.blend_mode = BlendMode::Multiply;
    /// text.update_source_and_apply(source)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn update_source_and_apply(
        self,
        source: impl TextSource,
    ) -> Result<(), DrawCommandError<B::Error>> {
        self.scene
            .queue_text(
                NodeTarget::Replace {
                    node_id: self.node_id,
                },
                source,
                self.options,
                true,
            )
            .map(empty)
    }
}

/// Edits to a clipping rectangle.
#[must_use = "call apply() to submit the edits"]
pub struct ClipRectHandle<'a, B: RenderBackend> {
    scene: &'a mut Scene<B>,
    node_id: NodeId,
    bounds: [(f32, f32); 2],
    options: ClipRectOptions,
}

impl<B: RenderBackend> ClipRectHandle<'_, B> {
    pub fn options(&mut self) -> &mut ClipRectOptions {
        &mut self.options
    }

    pub fn set_bounds(mut self, bounds: [(f32, f32); 2]) -> Self {
        self.bounds = bounds;
        self
    }

    pub fn apply(self) -> Result<(), DrawCommandError<B::Error>> {
        self.scene
            .update_clipping_rect(self.node_id, self.bounds, self.options)
    }
}

/// A retained scene of shapes, clipping rectangles, and effects.
pub struct Scene<B: RenderBackend> {
    state: SceneState,
    planner: Planner,
    backend: B,
    loaded_effects: HashMap<EffectId, LoadedEffect>,
    geometry_updates: Vec<(usize, CachedShapeHandle)>,
    removed_shape_ids: Vec<ShapeDrawId>,
    subtree_roots: Vec<usize>,
    bundle_branch_scratch: Vec<BundleBranch>,
    dirty_bounds: Option<UnsignedPhysicalRect>,
    pending_damage: PendingDamage,
    updated_texture_targets: HashSet<TextureUpdateTarget>,
    invalidated_mask_result_keys: Vec<MaskEffectOutputCacheKey>,
    #[cfg(feature = "render_metrics")]
    render_loop_metrics_tracker: RenderLoopMetricsTracker,
}

impl<B: RenderBackend> Scene<B> {
    /// Creates an empty scene using the supplied backend.
    /// Loaded geometry and bundles are shared through `context`.
    pub(crate) fn from_parts(backend: B, context: SceneStateContext) -> Self {
        let viewport = backend.viewport();
        Self {
            state: SceneState::new(context, viewport),
            planner: Planner::default(),
            loaded_effects: HashMap::default(),
            geometry_updates: Vec::new(),
            removed_shape_ids: Vec::new(),
            subtree_roots: Vec::new(),
            bundle_branch_scratch: Vec::new(),
            pending_damage: PendingDamage::default(),
            updated_texture_targets: HashSet::default(),
            invalidated_mask_result_keys: Vec::new(),
            dirty_bounds: Some(UnsignedPhysicalRect::from_size(
                viewport.physical_size.into(),
            )),
            backend,
            #[cfg(feature = "render_metrics")]
            render_loop_metrics_tracker: RenderLoopMetricsTracker::default(),
        }
    }

    /// Provides read-only access to backend-specific resources and diagnostics.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn texture_manager(&self) -> &B::TextureManager {
        self.backend.texture_manager()
    }

    pub fn size(&self) -> (u32, u32) {
        self.state.viewport().physical_size
    }

    pub fn scale_factor(&self) -> f64 {
        self.state.viewport().scale_factor
    }

    /// Changes the logical-to-physical scale while preserving the pixel size of original-size textures.
    /// Leaves the scene unchanged if the scale is non-finite, non-positive, or incompatible
    /// with an attached shape mask effect.
    pub fn change_scale_factor(&mut self, scale_factor: f64) -> Result<(), SceneError> {
        let previous_scale_factor = self.scale_factor();
        self.state
            .change_scale_factor(scale_factor, self.backend.maximum_texture_dimension())?;
        self.update_backend_viewport();
        if scale_factor != previous_scale_factor {
            for (shape_id, shape) in self.state.shapes_with_original_size_textures() {
                self.backend.refresh_uv(ShapeDrawId(shape_id), shape);
            }
        }
        Ok(())
    }

    pub fn resize(&mut self, new_physical_size: (u32, u32)) {
        self.state
            .resize(new_physical_size, self.backend.maximum_texture_dimension());
        self.update_backend_viewport();
    }

    /// Sets the maximum MSAA level. An unsupported request preserves the previous setting.
    /// Each target uses the highest supported mode at or below this limit.
    pub fn set_msaa(&mut self, requested: Msaa) -> Result<(), UnsupportedMsaa> {
        let previous = self.effective_msaa();
        self.backend.set_msaa(requested)?;
        if self.effective_msaa() != previous {
            self.dirty_bounds = Some(UnsignedPhysicalRect::from_size(
                self.state.viewport().physical_size.into(),
            ));
        }
        Ok(())
    }

    /// The requested limit, preserved across target changes.
    pub fn requested_msaa(&self) -> Msaa {
        self.backend.requested_msaa()
    }

    /// The mode selected for the current render format. Before the first render,
    /// WGPU uses the initial BGRA8 sRGB format.
    pub fn effective_msaa(&self) -> Msaa {
        self.backend.effective_msaa()
    }

    /// Loads fill and optional stroke geometry into the shared [`SceneContext`].
    /// Each scene applies the latest upload to existing draws before its next render.
    /// Invalid geometry or removing a stroke still in use leaves the previous geometry intact.
    pub fn load_geometry(
        &mut self,
        shape: impl AsRef<Shape>,
        key: GeometryKey,
    ) -> Result<(), SceneError> {
        self.state.load_geometry(shape, key)
    }

    /// Prevents new draws using this key. Existing draws keep their geometry and
    /// follow future uploads under the same key.
    pub fn unload_geometry(&mut self, key: GeometryKey) {
        self.state.unload_geometry(key);
    }

    /// Loads a reusable copy of a bundle under `cache_key` in the shared [`SceneContext`].
    /// Geometry and bundle keys are independent.
    /// Errors leave the previous bundle unchanged.
    pub fn load_bundle(
        &mut self,
        bundle: impl AsRef<Bundle>,
        cache_key: BundleKey,
    ) -> Result<(), SceneError> {
        self.state.load_bundle(bundle.as_ref(), cache_key)
    }

    /// Unloads a bundle without changing scene contents or other loaded bundles.
    pub fn unload_bundle(&mut self, cache_key: BundleKey) {
        self.state.unload_bundle(cache_key);
    }

    /// Adds a loaded bundle and returns its root ID.
    /// Subtree effects on the returned ID process the composited bundle.
    /// You cannot use this ID as a parent. Add members to the [`Bundle`] before loading it.
    /// Errors leave the scene unchanged.
    pub fn add_cached_bundle(
        &mut self,
        cache_key: BundleKey,
        parent: Option<NodeId>,
        options: BundleDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_bundle(NodeTarget::Insert { parent }, cache_key, options)
    }

    /// Replaces a node and all its descendants with a loaded bundle, preserving its ID.
    /// Removes the previous contents and their effects. Errors leave the scene unchanged.
    pub fn replace_with_cached_bundle(
        &mut self,
        node_id: NodeId,
        cache_key: BundleKey,
        options: BundleDrawOptions,
    ) -> Result<(), DrawCommandError<B::Error>> {
        self.queue_bundle(NodeTarget::Replace { node_id }, cache_key, options)
            .map(empty)
    }

    /// Adds the positioned glyphs from `source` as one text node. Use the returned ID
    /// to [edit the run](NodeHandle::text), replace the text, or apply a
    /// [subtree effect](Self::set_subtree_effect) to the whole run.
    /// You cannot use this ID as a parent.
    ///
    /// Set the text color with [`BundleDrawOptions::default_color`] or use
    /// [`BundleDrawOptions::default_fill`] for a gradient across the run.
    /// Glyphs with their own colors keep them.
    ///
    /// Glyphs can extend beyond [`TextSource::bounds`] by default. Provide bounds
    /// if you enable `clips_children(true)`, choose a non-default blend mode, or
    /// apply effects.
    ///
    /// If the source skips offscreen glyphs, call [`Self::replace_with_text`] when
    /// resizing the scene or a parent reveals more text.
    pub fn add_text(
        &mut self,
        source: impl TextSource,
        parent: Option<NodeId>,
        options: BundleDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_text(NodeTarget::Insert { parent }, source, options, false)
    }

    /// Queues a loaded shape and prepares backend resources for this instance.
    /// Stroke draws must be leaves. If the loaded shape lacks stroke geometry,
    /// a stroke draw returns [`SceneError::MissingStrokeGeometry`].
    pub fn add_shape(
        &mut self,
        key: GeometryKey,
        parent: Option<NodeId>,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_shape(NodeTarget::Insert { parent }, key, options)
    }

    /// Borrows the scene exclusively to edit a node. Returns `None` if the node is missing.
    ///
    /// ```no_run
    /// use grafo::{BlendMode, NodeId, PaintOptions, Scene};
    /// # use std::error::Error;
    /// # fn edit(scene: &mut Scene, id: NodeId, paint: PaintOptions) -> Result<(), Box<dyn Error>> {
    /// let mut shape = scene.get_node(id).ok_or("missing node")?
    ///     .shape().ok_or("expected a shape")?;
    /// let options = shape.options();
    /// options.paint = paint;
    /// options.compositing.blend_mode = BlendMode::Multiply;
    /// shape.apply()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn get_node(&mut self, node_id: NodeId) -> Option<NodeHandle<'_, B>> {
        let options = match self.state.draw_tree.get(node_id.0)? {
            DrawTreeNode::CachedShape(draw) => match &draw.bundle_kind {
                Some(kind) => {
                    let options = BundleDrawOptions {
                        compositing: draw.compositing_options(),
                        default_fill: self.state.bundle_default_fill(node_id.0).cloned(),
                    };
                    match kind {
                        BundleKind::Bundle(_) => NodeOptions::Bundle(options),
                        BundleKind::Text => NodeOptions::Text(options),
                    }
                }
                None => NodeOptions::Shape(draw.geometry_key?, draw.draw_options()),
            },
            DrawTreeNode::ClipRect(clip) => NodeOptions::ClipRect(clip.local_bounds, clip.options),
            DrawTreeNode::Root => return None,
        };
        Some(NodeHandle {
            scene: self,
            node_id,
            options,
        })
    }

    /// Adds a scissor clip without geometry. Rotation, skew and perspective are rejected.
    pub fn add_clipping_rect(
        &mut self,
        rect_bounds: [(f32, f32); 2],
        parent: Option<NodeId>,
        options: ClipRectOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_draw_command(
            NodeTarget::Insert { parent },
            DrawCommand::ClippingRect {
                rect_bounds,
                options,
            },
        )
    }

    /// Replaces a node and all its descendants with text, preserving its ID and parent.
    /// Removes the previous contents and their effects. An empty source leaves no children.
    /// Errors preserve the original subtree.
    /// Uses the same bounds, visibility hint and paint rules as [`Self::add_text`].
    pub fn replace_with_text(
        &mut self,
        node_id: NodeId,
        source: impl TextSource,
        options: BundleDrawOptions,
    ) -> Result<(), DrawCommandError<B::Error>> {
        self.queue_text(NodeTarget::Replace { node_id }, source, options, false)
            .map(empty)
    }

    /// Replaces one command with a loaded shape, preserving its ID.
    /// Preserves the parent, attached effects and children added separately by the caller.
    /// Replacing a bundle or text removes its generated members and default fill.
    /// Stroke draws must be leaves. If the loaded shape lacks stroke geometry,
    /// a stroke draw returns [`SceneError::MissingStrokeGeometry`] and preserves the original node.
    pub fn replace_with_shape(
        &mut self,
        node_id: NodeId,
        key: GeometryKey,
        options: ShapeDrawOptions,
    ) -> Result<(), DrawCommandError<B::Error>> {
        self.queue_shape(NodeTarget::Replace { node_id }, key, options)
            .map(empty)
    }

    /// Replaces one command with a clip rectangle, preserving its ID.
    /// Preserves children added separately by the caller. Replacing a bundle or text
    /// removes its generated members and default fill.
    /// Effects attached to this node are removed.
    pub fn replace_with_clipping_rect(
        &mut self,
        node_id: NodeId,
        rect_bounds: [(f32, f32); 2],
        options: ClipRectOptions,
    ) -> Result<(), DrawCommandError<B::Error>> {
        self.queue_draw_command(
            NodeTarget::Replace { node_id },
            DrawCommand::ClippingRect {
                rect_bounds,
                options,
            },
        )
        .map(empty)
    }

    fn remove_queued_subtrees(
        &mut self,
        node_ids: impl IntoIterator<Item = usize>,
        mut removed: impl FnMut(usize),
    ) {
        self.removed_shape_ids.clear();
        let mut has_removed_nodes = false;
        let viewport = self.state.viewport();
        self.state
            .remove_subtrees_with(node_ids, |id, node, effect, capture_output| {
                if matches!(node, DrawTreeNode::CachedShape(_)) {
                    mark_dirty(
                        &mut self.dirty_bounds,
                        node.logical_screen_bounds(),
                        viewport,
                    );
                }
                if let Some(effect) = effect {
                    mark_shape_mask_effect_dirty(&mut self.dirty_bounds, effect.bounds, viewport);
                }
                mark_physical_dirty(&mut self.dirty_bounds, capture_output);
                has_removed_nodes = true;
                if matches!(node, DrawTreeNode::CachedShape(_)) {
                    self.removed_shape_ids.push(ShapeDrawId(id));
                }
                removed(id);
            });
        if !has_removed_nodes {
            return;
        }
        if self.state.is_empty() {
            self.planner.clear();
            self.backend.clear();
        } else if !self.removed_shape_ids.is_empty() {
            self.backend.unregister_shapes(&self.removed_shape_ids);
        }
        self.removed_shape_ids.clear();
    }

    /// Removes queued nodes and their descendants. There's no singular `remove_subtree` method,
    /// as removing siblings in separate calls can lead to quadratic time complexity. Scheduling
    /// removals once a frame as a batch stays linear.
    ///
    /// Calls `removed` once per removed ID.
    /// Passing a bundle's root ID removes the whole bundle.
    /// Remaining nodes keep their IDs and effects. New nodes may reuse removed IDs.
    /// Loaded geometry, bundles and textures remain available.
    pub fn remove_subtrees(
        &mut self,
        node_ids: impl IntoIterator<Item = NodeId>,
        mut removed: impl FnMut(NodeId),
    ) {
        self.remove_queued_subtrees(node_ids.into_iter().map(|id| id.0), |id| {
            removed(NodeId(id))
        });
    }

    /// Removes all shapes, clipping rectangles, and attached effects from the scene.
    /// Loaded geometry, bundles, textures and effect definitions remain available.
    pub fn clear(&mut self) {
        let mut roots = mem::take(&mut self.subtree_roots);
        roots.extend_from_slice(self.state.draw_tree.children(SCENE_ROOT));
        self.remove_queued_subtrees(roots.drain(..), |_| {});
        self.subtree_roots = roots;
    }

    /// Releases disposable caches and spare capacity without changing scene contents or IDs.
    /// Loaded geometry, bundles, textures and effect definitions remain available. The next render
    /// rebuilds discarded resources and redraws the scene. Call after a workload shrinks or
    /// when the application receives a memory-pressure notification.
    ///
    /// Physical memory reclamation may wait for submitted GPU work or the allocator.
    /// Shared context caches can be cleared separately with [`SceneContext::clear_caches`].
    pub fn clear_caches(&mut self) {
        self.loaded_effects.shrink_to_fit();
        self.state.clear_caches();
        self.planner.clear_caches();
        self.geometry_updates.clear();
        self.geometry_updates.shrink_to_fit();
        self.removed_shape_ids.shrink_to_fit();
        self.subtree_roots.shrink_to_fit();
        self.bundle_branch_scratch.shrink_to_fit();
        self.pending_damage.clear_caches();
        self.updated_texture_targets.clear();
        self.updated_texture_targets.shrink_to_fit();
        self.invalidated_mask_result_keys.clear();
        self.invalidated_mask_result_keys.shrink_to_fit();
        self.backend.clear_caches();
        #[cfg(feature = "render_metrics")]
        self.render_loop_metrics_tracker
            .clear_caches(Instant::now());
        self.dirty_bounds = Some(UnsignedPhysicalRect::from_size(
            self.state.viewport().physical_size.into(),
        ));
    }

    /// Loads effect passes in order. Replacing an effect with different shaders or inputs
    /// detaches its instances and invalidates cached results. A failed load leaves it unchanged.
    pub fn load_effect(
        &mut self,
        effect_id: EffectId,
        passes: &[EffectPass<'_>],
    ) -> Result<(), EffectError<B::Error>> {
        let effect = analyze_effect_passes(passes);
        if !effect.allowed_effect_kinds.is_valid() {
            return Err(SceneError::IncompatibleEffectInputs(effect_id).into());
        }
        let replaced = self
            .backend
            .load_effect(effect_id, passes)
            .map_err(EffectError::Backend)?;
        self.loaded_effects.insert(effect_id, effect);
        if replaced {
            self.remove_effect_attachments(effect_id);
        }
        Ok(())
    }

    pub fn unload_effect(&mut self, effect_id: EffectId) {
        self.remove_effect_attachments(effect_id);
        self.loaded_effects.remove(&effect_id);
        self.backend.unload_effect(effect_id);
    }

    /// Sets an effect applied to the node and its descendants.
    ///
    /// Captures all descendants rendered within the shape's bounds and uses that as an input for
    /// the effect. Overflowing children are not included into the capture. The output is drawn in
    /// a place of the shape. You can reserve additional space around the shape for the output via
    /// the effect config, if the output needs to expand original shape.
    ///
    /// If the effect uses `EffectInputSource::Backdrop`, the scene behind the subtree is captured
    /// at the same coordinates and resolution as the content. Any additional space around the
    /// shape includes the surrounding scene in the backdrop and is transparent in the content.
    pub fn set_subtree_effect(
        &mut self,
        node_id: NodeId,
        arguments: EffectArguments<'_>,
        config: SubtreeEffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        let node_id = node_id.0;
        let needs_backdrop = self
            .validate_effect_attachment(node_id, arguments, EffectAttachmentKind::Subtree)?
            .needs_backdrop;
        let had_capture = self.has_content_capture(node_id);
        let previous_output = self.state.content_capture_output(node_id);
        self.state.set_subtree_effect(
            node_id,
            arguments,
            config,
            needs_backdrop,
            self.backend.maximum_texture_dimension(),
        )?;
        mark_physical_dirty(&mut self.dirty_bounds, previous_output);
        mark_physical_dirty(
            &mut self.dirty_bounds,
            self.state.content_capture_output(node_id),
        );
        self.mark_node_bounds_dirty(node_id);
        self.mark_content_capture_transition(node_id, had_capture);
        Ok(())
    }

    /// Removes the node's subtree effect without changing its blend mode.
    pub fn remove_subtree_effect(&mut self, node_id: NodeId) {
        let node_id = node_id.0;
        let had_capture = self.has_content_capture(node_id);
        let previous_output = self.state.content_capture_output(node_id);
        if self
            .state
            .remove_subtree_effect(node_id, self.backend.maximum_texture_dimension())
        {
            mark_physical_dirty(&mut self.dirty_bounds, previous_output);
            mark_physical_dirty(
                &mut self.dirty_bounds,
                self.state.content_capture_output(node_id),
            );
            self.mark_node_bounds_dirty(node_id);
            self.mark_content_capture_transition(node_id, had_capture);
        }
    }

    /// A backdrop filter: Filters previously rendered scene pixels behind the
    /// node. Perfect fit for frosted glass background and similar effects. The same effect can be
    /// achieved with a subtree effect with a backdrop source pass, but this method is simpler when
    /// you only need to filter the backdrop.
    ///
    /// Effect config can be used to control capture area and padding around the input, independently
    /// of the node's own config
    pub fn set_backdrop_effect(
        &mut self,
        node_id: NodeId,
        arguments: EffectArguments<'_>,
        config: BackdropEffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        let node_id = node_id.0;
        self.validate_effect_attachment(node_id, arguments, EffectAttachmentKind::Backdrop)?;
        self.state.set_backdrop_effect(
            node_id,
            arguments,
            config,
            self.backend.maximum_texture_dimension(),
        )?;
        // Damage expansion performed before planning will include the capture region
        self.mark_node_bounds_dirty(node_id);
        Ok(())
    }

    /// Removes the node's backdrop effect.
    pub fn remove_backdrop_effect(&mut self, node_id: NodeId) {
        let node_id = node_id.0;
        if self.state.remove_backdrop_effect(node_id) {
            self.mark_node_bounds_dirty(node_id);
        }
        self.backend.remove_backdrop_effect(ShapeDrawId(node_id));
    }

    /// Applies an effect to the shape's white geometric coverage alpha mask. Perfect for things
    /// like box shadows. Note that this works for simple geometric shapes only: if you want to
    /// add effects like shadows to [`Bundle`], you need to use the [`Scene::set_subtree_effect`]
    /// method, and attach a pass that produces an alpha mask.
    ///
    /// The input is an alpha mask of the shape it is attached to. It excludes the shape's fill,
    /// textures, and children. The result is drawn behind the shape.
    pub fn set_shape_mask_effect(
        &mut self,
        node_id: NodeId,
        arguments: EffectArguments<'_>,
        config: ShapeMaskEffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        let node_id = node_id.0;
        self.validate_effect_attachment(node_id, arguments, EffectAttachmentKind::ShapeMask)?;
        let old_bounds = self
            .state
            .shape_mask_effects
            .get(&node_id)
            .map(|effect| effect.bounds);
        let previous_content_output = self.state.content_capture_output(node_id);
        self.state.set_shape_mask_effect(
            node_id,
            arguments,
            config,
            self.backend.maximum_texture_dimension(),
        )?;
        self.backend
            .set_shape_mask_effect_geometry(ShapeDrawId(node_id), self.state.shape(node_id)?);
        if let Some(bounds) = old_bounds {
            self.mark_shape_mask_effect_dirty(bounds);
        }
        self.mark_shape_mask_effect_dirty(self.state.shape_mask_effect(node_id)?.bounds);
        mark_physical_dirty(&mut self.dirty_bounds, previous_content_output);
        mark_physical_dirty(
            &mut self.dirty_bounds,
            self.state.content_capture_output(node_id),
        );
        Ok(())
    }

    /// Removes the shape's mask effect while keeping its fill and children.
    pub fn remove_shape_mask_effect(&mut self, node_id: NodeId) {
        let node_id = node_id.0;
        let previous_content_output = self.state.content_capture_output(node_id);
        let bounds = self
            .state
            .shape_mask_effects
            .get(&node_id)
            .map(|effect| effect.bounds);
        self.state
            .remove_shape_mask_effect(node_id, self.backend.maximum_texture_dimension());
        if let Some(bounds) = bounds {
            self.mark_shape_mask_effect_dirty(bounds);
        }
        self.backend.remove_shape_mask_effect(ShapeDrawId(node_id));
        if bounds.is_some() {
            mark_physical_dirty(&mut self.dirty_bounds, previous_content_output);
            mark_physical_dirty(
                &mut self.dirty_bounds,
                self.state.content_capture_output(node_id),
            );
        }
    }

    /// Enables a red overlay at 25% opacity over the current surface redraw bounds.
    /// Disabled by default. Pixmap output and the retained scene stay unchanged.
    /// Toggling the overlay does not request a scene redraw.
    pub fn set_dirty_region_overlay_enabled(&mut self, enabled: bool) {
        self.backend.set_dirty_region_overlay_enabled(enabled);
    }

    /// Returns whether surface redraw bounds are highlighted.
    pub fn is_dirty_region_overlay_enabled(&self) -> bool {
        self.backend.is_dirty_region_overlay_enabled()
    }

    fn process_texture_updates(&mut self, maximum_texture_dimension: u32) {
        let viewport = self.state.viewport();
        let dirty_bounds = &mut self.dirty_bounds;
        let mask_keys = &mut self.invalidated_mask_result_keys;
        self.state.drain_texture_updates();
        self.updated_texture_targets.clear();
        mask_keys.clear();
        for target in self.state.texture_update_targets() {
            if !self.updated_texture_targets.insert(target) {
                continue;
            }
            match target {
                TextureUpdateTarget::ShapePaint(shape_id) => {
                    let DrawTreeNode::CachedShape(shape) =
                        self.state.draw_tree.get_unchecked(shape_id)
                    else {
                        unreachable!("paint textures belong to shape nodes");
                    };
                    self.backend
                        .refresh_uv(ShapeDrawId(shape_id), &shape.instance);
                    mark_dirty(dirty_bounds, shape.logical_screen_bounds, viewport);
                }
                TextureUpdateTarget::EffectOutput { node_id, kind } => match kind {
                    EffectAttachmentKind::Subtree => {
                        mark_physical_dirty(
                            dirty_bounds,
                            self.state.content_capture_output(node_id),
                        );
                    }
                    EffectAttachmentKind::Backdrop => {
                        mark_physical_dirty(
                            dirty_bounds,
                            self.state.backdrop_effect_output(node_id),
                        );
                    }
                    EffectAttachmentKind::ShapeMask => {
                        let mask = &self.state.shape_mask_effects[&node_id];
                        mask_keys.extend(mask.texture_cache_key());
                        let node = self.state.draw_tree.get_unchecked(node_id);
                        if mask.can_render(node, viewport, maximum_texture_dimension) {
                            mark_shape_mask_effect_dirty(dirty_bounds, mask.bounds, viewport);
                        }
                    }
                },
            }
        }
        self.state.drain_unused_mask_keys_into(mask_keys);
        if !mask_keys.is_empty() {
            mask_keys.sort_unstable();
            mask_keys.dedup();
            self.backend.invalidate_mask_results(mask_keys);
        }
    }

    /// Renders the scene to `target`, resizing it to match the target's physical size.
    ///
    /// Pixmap pixels are ready on success and unchanged on error. Surface rendering
    /// submits and presents the frame, though GPU work may still be pending.
    /// For targets that support incremental updates, preserve their contents
    /// between calls so the backend can skip unchanged pixels.
    pub fn render<'target>(
        &mut self,
        target: impl Into<B::Target<'target>>,
    ) -> Result<(), B::Error> {
        let mut target = target.into();
        let maximum_texture_dimension = self.backend.maximum_texture_dimension();
        let size = target.validate_size(maximum_texture_dimension)?;
        #[cfg(feature = "render_metrics")]
        let started_at = Instant::now();
        let needs_full_redraw = self.backend.prepare_target(&mut target)?;
        if self.size() != size {
            self.resize(size);
        } else if needs_full_redraw {
            self.dirty_bounds = Some(UnsignedPhysicalRect::from_size(size.into()));
        }
        self.process_geometry_updates()?;
        self.state.compact_effect_storage();
        self.pending_damage
            .apply(&self.state, &mut self.dirty_bounds);
        let viewport = self.state.viewport();
        self.state.prepare_inherited_fills(|id, shape| {
            self.backend.refresh_paint(ShapeDrawId(id), &shape.instance);
            mark_dirty(
                &mut self.dirty_bounds,
                shape.logical_screen_bounds,
                viewport,
            );
        });
        self.process_texture_updates(maximum_texture_dimension);
        self.dirty_bounds = self.state.expand_effect_damage(self.dirty_bounds);
        self.state
            .finish_preparation(self.backend.texture_manager());
        // The command planning should be the last step: it needs expanded damage region to plan
        //  properly
        let commands = self
            .planner
            .plan(&self.state, maximum_texture_dimension, self.dirty_bounds);
        self.backend.render(self.dirty_bounds, commands, target)?;
        self.dirty_bounds = None;
        #[cfg(feature = "render_metrics")]
        self.render_loop_metrics_tracker
            .record_successful_render(started_at, Instant::now());
        Ok(())
    }
}

impl<B: RenderBackend> Scene<B> {
    fn validate_effect_attachment(
        &self,
        node_id: usize,
        arguments: EffectArguments<'_>,
        attachment: EffectAttachmentKind,
    ) -> Result<&LoadedEffect, EffectError<B::Error>> {
        SceneState::validate_user_node_id(node_id)?;
        let effect_id = arguments.effect_id;
        let effect = self
            .loaded_effects
            .get(&effect_id)
            .ok_or(SceneError::EffectNotLoaded(effect_id))?;
        if !effect.is_allowed(attachment) {
            return Err(SceneError::EffectNotAllowed(effect_id).into());
        }
        self.state.shape(node_id)?;
        self.backend
            .validate_effect_arguments(arguments)
            .map_err(EffectError::Backend)?;
        Ok(effect)
    }

    fn has_content_capture(&self, node_id: usize) -> bool {
        self.state
            .content_captures
            .get(&node_id)
            .is_some_and(|capture| capture.output_bounds.is_some())
    }

    fn mark_content_capture_transition(&mut self, node_id: usize, had_capture: bool) {
        if had_capture != self.has_content_capture(node_id) {
            self.pending_damage
                .insert_if_unclipped(node_id, &self.state);
        }
    }

    fn update_backend_viewport(&mut self) {
        let viewport = self.state.viewport();
        self.dirty_bounds = Some(UnsignedPhysicalRect::from_size(
            viewport.physical_size.into(),
        ));
        self.backend.resize(viewport);
    }

    fn remove_effect_attachments(&mut self, effect_id: EffectId) {
        self.state.remove_effect_attachments(
            effect_id,
            self.backend.maximum_texture_dimension(),
            |attachment| {
                mark_physical_dirty(&mut self.dirty_bounds, attachment.damage_bounds);
                match attachment.kind {
                    EffectAttachmentKind::Subtree => self.subtree_roots.push(attachment.node_id),
                    EffectAttachmentKind::Backdrop => {
                        self.backend
                            .remove_backdrop_effect(ShapeDrawId(attachment.node_id));
                    }
                    EffectAttachmentKind::ShapeMask => {
                        self.backend
                            .remove_shape_mask_effect(ShapeDrawId(attachment.node_id));
                    }
                }
            },
        );
        for node_id in self.subtree_roots.drain(..) {
            self.pending_damage
                .insert_if_unclipped(node_id, &self.state);
        }
        self.backend.invalidate_effect(effect_id);
    }

    fn mark_shape_mask_effect_dirty(&mut self, bounds: ShapeMaskEffectBounds) {
        mark_shape_mask_effect_dirty(&mut self.dirty_bounds, bounds, self.state.viewport());
    }
}

impl<B: RenderBackend> Drop for Scene<B> {
    fn drop(&mut self) {
        self.state.release_text_glyphs();
        self.state
            .unload_unused_bitmap_glyphs(self.backend.texture_manager());
    }
}

#[cfg(test)]
pub(crate) mod tests;
