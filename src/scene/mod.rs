//! Public scene construction, configuration, and rendering API.
use crate::commands::ShapeDrawId;
use crate::core::effect::{
    BackdropEffectConfig, ShapeMaskEffectBounds, ShapeMaskEffectConfig, SubtreeEffectConfig,
};
use crate::core::shape::{Shape, ShapeDrawOptions};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    Bundle, BundleDrawOptions, BundleKey, EffectId, EffectPass, GeometryId,
    GroupDrawCommandOptions, NodeId, ShapeKey, TextSource, TextureId, TextureSamplingError,
    UnsignedPhysicalRect,
};
use crate::planner::Planner;
use crate::render_backend::render_target::RenderTarget;
use crate::render_backend::{MaskEffectOutputCacheKey, RenderBackend, RenderContext};
use crate::scene_state::effects::{
    EffectAttachment, EffectAttachmentKind, EffectAttachments, EffectConfig,
};
use crate::scene_state::paint::GroupFill;
use crate::scene_state::text::GlyphLoadError;
use crate::scene_state::types::{DrawTreeNode, GroupDrawData};
use crate::scene_state::{
    SceneError, SceneState, SceneStateContext, TextureUpdateTarget, SCENE_ROOT,
};
use ahash::{HashMap, HashSet};
use bundles::BundleScratch;
use damage::{mark_dirty, mark_physical_dirty, mark_shape_mask_effect_dirty, PendingDamage};
use draw_commands::{DrawCommand, NodeTarget};
use effects::{analyze_effect_passes, LoadedEffect};
use groups::GroupEffectScratch;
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
mod groups;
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

/// A retained scene of groups, shapes, clipping rectangles, and effects.
pub struct Scene<B: RenderBackend> {
    state: SceneState,
    planner: Planner,
    backend: B,
    loaded_effects: HashMap<EffectId, LoadedEffect>,
    removed_shape_ids: Vec<ShapeDrawId>,
    group_child_ids_to_remove: Vec<usize>,
    bundle_scratch: BundleScratch,
    group_effect_scratch: GroupEffectScratch,
    dirty_bounds: Option<UnsignedPhysicalRect>,
    pending_damage: PendingDamage,
    updated_texture_targets: HashSet<TextureUpdateTarget>,
    invalidated_mask_result_keys: Vec<MaskEffectOutputCacheKey>,
    #[cfg(feature = "render_metrics")]
    render_loop_metrics_tracker: RenderLoopMetricsTracker,
}

impl<B: RenderBackend> Scene<B> {
    /// Creates an empty scene using the supplied backend.
    /// Loaded shapes and bundles are shared through `context`.
    pub(crate) fn from_parts(backend: B, context: SceneStateContext) -> Self {
        let viewport = backend.viewport();
        Self {
            state: SceneState::new(context, viewport),
            planner: Planner::default(),
            loaded_effects: HashMap::default(),
            removed_shape_ids: Vec::new(),
            group_child_ids_to_remove: Vec::new(),
            bundle_scratch: BundleScratch::default(),
            group_effect_scratch: GroupEffectScratch::default(),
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

    pub fn set_msaa_samples(&mut self, samples: u32) {
        self.backend.set_msaa_samples(samples);
        self.dirty_bounds = Some(UnsignedPhysicalRect::from_size(
            self.state.viewport().physical_size.into(),
        ));
    }

    /// Tessellates the fill and optional stroke and stores the shape under `cache_key`
    /// in the shared [`SceneContext`]. A successful load replaces any entry with that key.
    ///
    /// An optional `geometry_id` enables tessellation reuse within the scene. Equal IDs
    /// must identify identical fill and stroke geometry.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Tessellation`] for a tessellation failure or
    /// [`SceneError::InvalidStrokeGeometry`] for invalid stroke geometry.
    /// Both errors preserve any existing entry under `cache_key`.
    pub fn load_shape(
        &mut self,
        shape: impl AsRef<Shape>,
        cache_key: ShapeKey,
        geometry_id: Option<GeometryId>,
    ) -> Result<(), SceneError> {
        self.state.load_shape(shape, cache_key, geometry_id)
    }

    /// Unloads a shape from the shared [`SceneContext`] without changing queued draws.
    pub fn unload_shape(&mut self, cache_key: ShapeKey) {
        self.state.unload_shape(cache_key);
    }

    /// Loads a reusable copy of a bundle under `cache_key` in the shared [`SceneContext`].
    /// Shape and bundle keys are independent.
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
    /// Errors leave the scene unchanged.
    pub fn add_cached_bundle(
        &mut self,
        cache_key: BundleKey,
        parent: Option<NodeId>,
        options: BundleDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_bundle(NodeTarget::Insert { parent }, cache_key, options)
    }

    /// Replaces a node or bundle with a loaded bundle and returns its new root ID.
    /// Removes the previous contents and their effects. Errors leave the scene unchanged.
    pub fn replace_with_cached_bundle(
        &mut self,
        node_id: NodeId,
        cache_key: BundleKey,
        options: BundleDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_bundle(NodeTarget::Replace { node_id }, cache_key, options)
    }

    /// Note: This is a convenience helper for internal purposes only for now - used to group text
    /// glyphs. Since the scene is a tree already, you don't need to do anything to group members or
    /// attach effects to the subtree - adding children to a node already creates a subtree.
    ///
    /// Going to keep it private until I come up with a better API.
    ///
    /// Adds a structural group. Doesn't draw or clip anything by itself, but will propagate effects
    /// set to it to all its descendants. Individual group members can override effects. If you are
    /// looking for an effect over the composited result of a subtree, set it on the root of the
    /// subtree, not on the group itself. Groups are purely structural for convenience.
    /// Individual member overrides survive changes to or removal of the group's effect.
    /// The group fill is inherited by descendants without an explicit fill. Its paint transform
    /// applies only to that inherited fill. Invalid local-gradient paint transforms are rejected.
    pub(crate) fn add_group(
        &mut self,
        parent: Option<NodeId>,
        options: GroupDrawCommandOptions,
    ) -> Result<NodeId, SceneError> {
        let parent = parent.map(|id| id.0);
        self.state.validate_parent(parent)?;
        self.insert_validated_group(parent, options)
    }

    fn insert_validated_group(
        &mut self,
        parent: Option<usize>,
        options: GroupDrawCommandOptions,
    ) -> Result<NodeId, SceneError> {
        let group = GroupDrawData {
            fill: GroupFill::new(options)?,
            ..Default::default()
        };
        Ok(NodeId(self.state.insert_node(
            DrawTreeNode::Group(group),
            parent,
            self.backend.maximum_texture_dimension(),
        )))
    }

    /// Queues a shape without retaining it in the loaded-shape cache.
    /// Equal geometry IDs must identify identical fill and stroke geometry.
    /// Children inherit clipping unless their parent uses `clips_children(false)`.
    /// Stroke draws must be leaves. Without [`Shape::with_stroke`], a stroke draw
    /// returns [`SceneError::MissingStrokeGeometry`].
    pub fn add_shape(
        &mut self,
        shape: impl AsRef<Shape>,
        parent: Option<NodeId>,
        geometry_id: Option<GeometryId>,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_draw_command(
            NodeTarget::Insert { parent },
            DrawCommand::Shape {
                shape: shape.as_ref(),
                geometry_id,
                options,
            },
        )
    }

    /// Adds a text from a source to the scene. Text node can do everything a shape or a rect can -
    /// you apply to it a gradient fill, backdrop filters, mask effects, etc. This method supplies
    /// the current visible bounds to the text source. If you want to change the size of the parent
    /// node, call `Scene::replace_with_text` to update the bounds. While text is a node like any
    /// other, don't try to manually add children to it. This can mess up both children and text -
    /// create a proper container instead.
    /// Local gradients use text-source coordinates across the whole run. An unset fill inherits
    /// the enclosing group's fill and paint coordinates.
    /// Drawing outline glyphs in stroke mode returns [`SceneError::MissingStrokeGeometry`].
    /// Bitmap and color glyphs keep their own paint.
    pub fn add_text(
        &mut self,
        source: impl TextSource,
        parent: Option<NodeId>,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_text(NodeTarget::Insert { parent }, source, options)
    }

    /// Queues a loaded shape and prepares backend resources for this instance.
    /// Stroke draws must be leaves. If the loaded shape lacks stroke geometry,
    /// a stroke draw returns [`SceneError::MissingStrokeGeometry`].
    pub fn add_cached_shape(
        &mut self,
        cache_key: ShapeKey,
        parent: Option<NodeId>,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_cached_shape(NodeTarget::Insert { parent }, cache_key, options)
    }

    /// Adds a scissor clip without geometry. Rotation, skew and perspective are rejected.
    pub fn add_clipping_rect(
        &mut self,
        rect_bounds: [(f32, f32); 2],
        parent: Option<NodeId>,
        transform: Option<impl Into<InstanceTransform>>,
        clips_children: bool,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_draw_command(
            NodeTarget::Insert { parent },
            DrawCommand::ClippingRect {
                rect_bounds,
                transform: transform.map(Into::into),
                clips_children,
            },
        )
    }

    /// Replaces one command with a shape and returns its unchanged ID.
    /// Equal geometry IDs must identify identical fill and stroke geometry.
    /// Preserves the parent, attached effects and children added separately by the caller.
    /// Replacing a bundle or text removes its generated members.
    /// Stroke draws must be leaves. Without [`Shape::with_stroke`], a stroke draw
    /// returns [`SceneError::MissingStrokeGeometry`] and preserves the original node.
    /// Replacing a group moves its effects onto the shape. Descendants keep their own
    /// effects and those supplied by nested groups.
    pub fn replace_with_shape(
        &mut self,
        node_id: NodeId,
        shape: impl AsRef<Shape>,
        geometry_id: Option<GeometryId>,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_draw_command(
            NodeTarget::Replace { node_id },
            DrawCommand::Shape {
                shape: shape.as_ref(),
                geometry_id,
                options,
            },
        )
    }

    /// Replaces a node and all its descendants with text, preserving its ID and parent.
    /// Removes the previous contents and their effects. An empty source leaves no children.
    /// Errors preserve the original subtree.
    /// Drawing outline glyphs in stroke mode returns [`SceneError::MissingStrokeGeometry`].
    /// Supplies the current visible bounds to the source. Call after changing the source or
    /// resizing a parent node. Resize the scene first when the target dimensions change.
    /// While text is a node like any other, don't try to manually add children to it. This can mess
    /// up both children and text - create a proper container instead.
    pub fn replace_with_text(
        &mut self,
        node_id: NodeId,
        source: impl TextSource,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_text(NodeTarget::Replace { node_id }, source, options)
    }

    /// Replaces one command with a loaded shape and returns its unchanged ID.
    /// Preserves the parent, attached effects and children added separately by the caller.
    /// Replacing a bundle or text removes its generated members.
    /// Stroke draws must be leaves. If the loaded shape lacks stroke geometry,
    /// a stroke draw returns [`SceneError::MissingStrokeGeometry`] and preserves the original node.
    /// Group effects follow the same rules as [`Scene::replace_with_shape`].
    pub fn replace_with_cached_shape(
        &mut self,
        node_id: NodeId,
        cache_key: ShapeKey,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_cached_shape(NodeTarget::Replace { node_id }, cache_key, options)
    }

    /// Replaces one command with a clip rectangle and returns its unchanged ID.
    /// Preserves children added separately by the caller. Replacing a bundle or text
    /// removes its generated members.
    /// Effects attached to this node are removed. Children without their own effect
    /// of the same kind inherit effects from parent groups after replacement.
    pub fn replace_with_clipping_rect(
        &mut self,
        node_id: NodeId,
        rect_bounds: [(f32, f32); 2],
        transform: Option<impl Into<InstanceTransform>>,
        clips_children: bool,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.queue_draw_command(
            NodeTarget::Replace { node_id },
            DrawCommand::ClippingRect {
                rect_bounds,
                transform: transform.map(Into::into),
                clips_children,
            },
        )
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

    /// Removes queued nodes and their descendants.
    ///
    /// Calls `removed` once per removed ID.
    /// Passing a bundle's root ID removes the whole bundle.
    /// Remaining nodes keep their IDs and effects. New nodes may reuse removed IDs.
    /// Loaded shapes, bundles and textures remain available.
    pub fn remove_subtrees(
        &mut self,
        node_ids: impl IntoIterator<Item = NodeId>,
        mut removed: impl FnMut(NodeId),
    ) {
        let roots = self
            .state
            .bundle_removal_roots(node_ids.into_iter().map(|id| id.0));
        self.remove_queued_subtrees(roots.iter().copied(), |id| removed(NodeId(id)));
        self.state.recycle_bundle_removal_roots(roots);
    }

    /// Removes all groups, shapes, clipping rectangles, and attached effects from the scene.
    /// Loaded shapes, bundles, textures and effect definitions remain available.
    pub fn clear(&mut self) {
        let mut roots = mem::take(&mut self.group_child_ids_to_remove);
        roots.extend_from_slice(self.state.draw_tree.children(SCENE_ROOT));
        self.remove_queued_subtrees(roots.drain(..), |_| {});
        self.group_child_ids_to_remove = roots;
    }

    /// Releases disposable caches and spare capacity without changing scene contents or IDs.
    /// Loaded shapes, bundles, textures and effect definitions remain available. The next render
    /// rebuilds discarded resources and redraws the scene. Call after a workload shrinks or
    /// when the application receives a memory-pressure notification.
    ///
    /// Physical memory reclamation may wait for submitted GPU work or the allocator.
    /// Shared context caches can be cleared separately with [`SceneContext::clear_caches`].
    pub fn clear_caches(&mut self) {
        self.loaded_effects.shrink_to_fit();
        self.state.clear_caches();
        self.planner.clear_caches();
        self.removed_shape_ids.shrink_to_fit();
        self.group_child_ids_to_remove.shrink_to_fit();
        self.bundle_scratch = BundleScratch::default();
        self.group_effect_scratch.clear_caches();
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
        effect_id: EffectId,
        params: &[u8],
        texture_ids: &[TextureId],
        config: SubtreeEffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        let node_id = node_id.0;
        self.validate_effect_target(node_id, effect_id, EffectAttachmentKind::Subtree)?;
        if matches!(
            self.state.draw_tree.get(node_id),
            Some(DrawTreeNode::Group(_))
        ) {
            return self.set_group_effect(
                node_id,
                effect_id,
                params,
                texture_ids,
                EffectConfig::Subtree(config),
            );
        }
        self.state.shape(node_id)?;
        self.backend
            .validate_effect_arguments(effect_id, params, texture_ids)
            .map_err(EffectError::Backend)?;
        let had_capture = self.has_content_capture(node_id);
        let previous_output = self.state.content_capture_output(node_id);
        self.state.set_subtree_effect(
            node_id,
            effect_id,
            params,
            texture_ids,
            config,
            self.loaded_effects[&effect_id].needs_backdrop,
            self.backend.maximum_texture_dimension(),
        )?;
        mark_physical_dirty(&mut self.dirty_bounds, previous_output);
        mark_physical_dirty(
            &mut self.dirty_bounds,
            self.state.content_capture_output(node_id),
        );
        self.mark_shape_dirty(node_id);
        self.mark_content_capture_transition(node_id, had_capture);
        Ok(())
    }

    /// Removes the node's subtree effect without changing its blend mode.
    pub fn remove_subtree_effect(&mut self, node_id: NodeId) {
        let node_id = node_id.0;
        if matches!(
            self.state.draw_tree.get(node_id),
            Some(DrawTreeNode::Group(_))
        ) {
            self.remove_group_effect(node_id, EffectAttachmentKind::Subtree);
            return;
        }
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
            self.mark_shape_dirty(node_id);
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
        effect_id: EffectId,
        params: &[u8],
        texture_ids: &[TextureId],
        config: BackdropEffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        let node_id = node_id.0;
        self.validate_effect_target(node_id, effect_id, EffectAttachmentKind::Backdrop)?;
        if matches!(
            self.state.draw_tree.get(node_id),
            Some(DrawTreeNode::Group(_))
        ) {
            return self.set_group_effect(
                node_id,
                effect_id,
                params,
                texture_ids,
                EffectConfig::Backdrop(config),
            );
        }
        self.state.shape(node_id)?;
        self.backend
            .validate_effect_arguments(effect_id, params, texture_ids)
            .map_err(EffectError::Backend)?;
        self.state.set_backdrop_effect(
            node_id,
            effect_id,
            params,
            texture_ids,
            config,
            self.backend.maximum_texture_dimension(),
        )?;
        // Damage expansion performed before planning will include the capture region
        self.mark_shape_dirty(node_id);
        Ok(())
    }

    /// Removes the node's backdrop effect.
    pub fn remove_backdrop_effect(&mut self, node_id: NodeId) {
        let node_id = node_id.0;
        if matches!(
            self.state.draw_tree.get(node_id),
            Some(DrawTreeNode::Group(_))
        ) {
            self.remove_group_effect(node_id, EffectAttachmentKind::Backdrop);
            return;
        }
        if self.state.remove_backdrop_effect(node_id) {
            self.mark_shape_dirty(node_id);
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
        effect_id: EffectId,
        params: &[u8],
        texture_ids: &[TextureId],
        config: ShapeMaskEffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        let node_id = node_id.0;
        self.validate_effect_target(node_id, effect_id, EffectAttachmentKind::ShapeMask)?;
        if matches!(
            self.state.draw_tree.get(node_id),
            Some(DrawTreeNode::Group(_))
        ) {
            return self.set_group_effect(
                node_id,
                effect_id,
                params,
                texture_ids,
                EffectConfig::ShapeMask(config),
            );
        }
        self.state.shape(node_id)?;
        self.backend
            .validate_effect_arguments(effect_id, params, texture_ids)
            .map_err(EffectError::Backend)?;
        let old_bounds = self
            .state
            .shape_mask_effects
            .get(&node_id)
            .map(|effect| effect.bounds);
        let previous_content_output = self.state.content_capture_output(node_id);
        self.state.set_shape_mask_effect(
            node_id,
            effect_id,
            params,
            texture_ids,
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
        if matches!(
            self.state.draw_tree.get(node_id),
            Some(DrawTreeNode::Group(_))
        ) {
            self.remove_group_effect(node_id, EffectAttachmentKind::ShapeMask);
            return;
        }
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
            .record_presented_frame(started_at, Instant::now());
        Ok(())
    }
}

impl<B: RenderBackend> Scene<B> {
    fn validate_effect_target(
        &self,
        node_id: usize,
        effect_id: EffectId,
        attachment: EffectAttachmentKind,
    ) -> Result<(), SceneError> {
        SceneState::validate_user_node_id(node_id)?;
        let effect = self
            .loaded_effects
            .get(&effect_id)
            .ok_or(SceneError::EffectNotLoaded(effect_id))?;
        if !effect.is_allowed(attachment) {
            return Err(SceneError::EffectNotAllowed(effect_id));
        }
        Ok(())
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

    fn effect_parameters(&self, attachment: &EffectAttachment) -> &[u8] {
        self.state
            .effect_parameters_storage
            .get(attachment.instance.parameters)
            .bytes
    }

    fn effect_texture_ids(&self, attachment: &EffectAttachment) -> &[TextureId] {
        self.state
            .effect_texture_ids_storage
            .get(attachment.instance.textures)
    }

    fn set_effect(
        &mut self,
        node_id: NodeId,
        effect_id: EffectId,
        params: &[u8],
        texture_ids: &[TextureId],
        config: EffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        match config {
            EffectConfig::Subtree(config) => {
                self.set_subtree_effect(node_id, effect_id, params, texture_ids, config)
            }
            EffectConfig::Backdrop(config) => {
                self.set_backdrop_effect(node_id, effect_id, params, texture_ids, config)
            }
            EffectConfig::ShapeMask(config) => {
                self.set_shape_mask_effect(node_id, effect_id, params, texture_ids, config)
            }
        }
    }

    fn apply_stored_effect(
        &mut self,
        node_id: usize,
        attachment: EffectAttachment,
        parameters: &mut Vec<u8>,
        texture_ids: &mut Vec<TextureId>,
    ) -> Result<(), EffectError<B::Error>> {
        parameters.clear();
        parameters.extend_from_slice(self.effect_parameters(&attachment));
        texture_ids.clear();
        texture_ids.extend_from_slice(self.effect_texture_ids(&attachment));
        self.set_effect(
            NodeId(node_id),
            attachment.instance.effect_id,
            parameters,
            texture_ids,
            attachment.config,
        )?;
        self.state.set_shape_effect_source(
            node_id,
            attachment.config.kind(),
            attachment.source_group_id,
        );
        Ok(())
    }

    fn apply_effects(
        &mut self,
        node_id: usize,
        effects: EffectAttachments,
    ) -> Result<(), DrawCommandError<B::Error>> {
        if effects.iter().next().is_none() {
            return Ok(());
        }
        let mut scratch = mem::take(&mut self.group_effect_scratch);
        let result = effects.iter().copied().try_for_each(|effect| {
            self.apply_stored_effect(
                node_id,
                effect,
                &mut scratch.parameters,
                &mut scratch.texture_ids,
            )
        });
        scratch.parameters.clear();
        scratch.texture_ids.clear();
        self.group_effect_scratch = scratch;
        result.map_err(|error| match error {
            EffectError::Scene(error) => DrawCommandError::Scene(error),
            EffectError::Backend(error) => DrawCommandError::Backend(error),
        })
    }

    fn remove_effect_attachments(&mut self, effect_id: EffectId) {
        self.state.remove_effect_attachments(
            effect_id,
            self.backend.maximum_texture_dimension(),
            |attachment| {
                self.group_effect_scratch
                    .removed_effects
                    .push((attachment.node_id, attachment.kind));
                mark_physical_dirty(&mut self.dirty_bounds, attachment.damage_bounds);
                match attachment.kind {
                    EffectAttachmentKind::Subtree => {}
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
        for &(node_id, kind) in &self.group_effect_scratch.removed_effects {
            if matches!(kind, EffectAttachmentKind::Subtree) {
                self.pending_damage
                    .insert_if_unclipped(node_id, &self.state);
            }
        }
        self.restore_inherited_effects_after_detachment();
        self.backend.invalidate_effect(effect_id);
    }

    fn mark_shape_dirty(&mut self, node_id: usize) {
        if let Some(DrawTreeNode::CachedShape(shape)) = self.state.draw_tree.get(node_id) {
            mark_dirty(
                &mut self.dirty_bounds,
                shape.logical_screen_bounds,
                self.state.viewport(),
            );
        }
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
