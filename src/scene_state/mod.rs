//! CPU scene descriptions, tessellation caches and effect attachments.
use crate::core::effect::ShapeMaskEffectBounds;
use crate::core::shape::{
    CachedShapeHandle, Shape, ShapeDrawOptions, ShapeInstance, ShapeResources,
};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    geometry, BundleKey, GeometryId, NodeId, ShapeKey, TextureId, UnsignedPhysicalRect, Viewport,
};
use crate::render_backend::texture_manager::{
    TextureManager, TextureUpdatePublisher, TextureUpdateSubscription,
};
use crate::render_backend::MaskEffectOutputCacheKey;
use ahash::{HashMap, HashMapExt, HashSet, RandomState};
use bundles::CachedBundleHandle;
use content_captures::ContentCaptureData;
use easy_tree::Tree;
use effect_damage::{EffectDamage, EffectDamageKind};
use effects::argument_storage::{EffectParameterStorage, EffectTextureIdsStorage};
use effects::{
    resolve_backdrop_effect, BackdropEffectInstance, EffectAttachmentKind, EffectAttachments,
    GroupEffectIndex, ShapeMaskEffectInstance,
};
pub use errors::SceneError;
use std::sync::{Arc, RwLock};
use text::GlyphCache;
use texture_index::TextureIndex;
pub(crate) use texture_index::TextureUpdateTarget;
use types::{CachedShapeDrawData, ClipRectDrawData, DrawTreeNode, GroupDrawData};

pub(crate) mod bundles;
pub(crate) mod content_captures;
mod effect_damage;
pub(crate) mod effects;
mod errors;
pub(crate) mod paint;
#[cfg(test)]
mod tests;
pub(crate) mod text;
mod texture_index;
pub(crate) mod types;

/// Loaded CPU geometry shared by scenes. Keys identify shape content.
#[derive(Clone, Default)]
pub(crate) struct SceneStateContext {
    loaded_shapes: Arc<RwLock<HashMap<ShapeKey, CachedShapeHandle>>>,
    loaded_bundles: Arc<RwLock<HashMap<BundleKey, CachedBundleHandle>>>,
    glyph_cache: Arc<RwLock<GlyphCache>>,
    glyph_hasher: RandomState,
    texture_updates: TextureUpdatePublisher,
}

impl SceneStateContext {
    pub(crate) fn new(texture_updates: TextureUpdatePublisher) -> Self {
        Self {
            texture_updates,
            ..Self::default()
        }
    }

    pub(crate) fn clear_caches(&self) -> Vec<TextureId> {
        let unused_texture_ids = self
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned")
            .clear_caches();
        let mut loaded_shapes = self
            .loaded_shapes
            .write()
            .expect("shared shape cache lock poisoned");
        for shape in loaded_shapes.values() {
            shape.clear_higher_lods();
        }
        loaded_shapes.shrink_to_fit();
        drop(loaded_shapes);
        self.clear_bundle_caches();
        self.texture_updates.clear_caches();
        unused_texture_ids
    }
}

pub(crate) const SCENE_ROOT: usize = 0;

fn empty_draw_tree() -> Tree<DrawTreeNode> {
    let mut tree = Tree::new();
    tree.add_node(DrawTreeNode::Group(GroupDrawData::default()));
    tree
}

/// Owns CPU descriptions and rasterization settings.
pub(crate) struct SceneState {
    pub(crate) draw_tree: Tree<DrawTreeNode>,
    texture_index: TextureIndex,
    texture_updates: TextureUpdateSubscription,
    updated_texture_ids: Vec<TextureId>,
    context: SceneStateContext,
    viewport: Viewport,
    shape_resources: ShapeResources,
    pub(crate) effect_parameters_storage: EffectParameterStorage,
    pub(crate) effect_texture_ids_storage: EffectTextureIdsStorage,
    pub(crate) content_captures: HashMap<usize, ContentCaptureData>,
    pub(crate) backdrop_effects: HashMap<usize, BackdropEffectInstance>,
    effect_damage: EffectDamage,
    pub(crate) shape_mask_effects: HashMap<usize, ShapeMaskEffectInstance>,
    detached_mask_effect_keys: HashSet<MaskEffectOutputCacheKey>,
    text_glyphs: HashMap<usize, u64>,
    bundle_members: HashSet<usize>,
    bundle_roots: HashSet<usize>,
    bundle_removal_scratch: Vec<usize>,
    group_effect_source_scratch: Vec<usize>,
    group_effect_index: GroupEffectIndex,
    has_pending_fill_changes: bool,
    fill_source_scratch: Vec<(usize, Option<usize>)>,
}

impl SceneState {
    /// Creates an empty scene for the supplied output dimensions and rasterization settings.
    pub(crate) fn new(context: SceneStateContext, viewport: Viewport) -> Self {
        context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned")
            .scene_count += 1;
        Self {
            texture_updates: context.texture_updates.subscribe(),
            updated_texture_ids: Vec::new(),
            context,
            viewport,
            draw_tree: empty_draw_tree(),
            texture_index: TextureIndex::default(),
            shape_resources: ShapeResources::new(),
            effect_parameters_storage: EffectParameterStorage::default(),
            effect_texture_ids_storage: EffectTextureIdsStorage::default(),
            content_captures: HashMap::new(),
            backdrop_effects: HashMap::new(),
            effect_damage: EffectDamage::default(),
            shape_mask_effects: HashMap::new(),
            detached_mask_effect_keys: HashSet::default(),
            text_glyphs: HashMap::default(),
            bundle_members: HashSet::default(),
            bundle_roots: HashSet::default(),
            bundle_removal_scratch: Vec::new(),
            group_effect_source_scratch: Vec::new(),
            group_effect_index: GroupEffectIndex::default(),
            has_pending_fill_changes: false,
            fill_source_scratch: Vec::new(),
        }
    }

    /// Returns output dimensions and the logical-to-physical scale.
    pub(crate) fn viewport(&self) -> Viewport {
        self.viewport
    }

    fn clear_tessellation_lods(&self) {
        for (_, node) in self.draw_tree.iter() {
            if let DrawTreeNode::CachedShape(shape) = node {
                shape.instance.cached_shape.clear_higher_lods();
            }
        }
    }

    pub(crate) fn clear_caches(&mut self) {
        self.effect_parameters_storage.request_compaction();
        self.effect_texture_ids_storage.request_compaction();
        self.compact_effect_storage();
        self.effect_parameters_storage.clear_caches();
        self.effect_texture_ids_storage.clear_caches();
        self.shape_resources.clear_caches();
        self.clear_tessellation_lods();
        self.texture_index.clear_caches();
        self.texture_updates.clear_caches();
        self.updated_texture_ids.clear();
        self.updated_texture_ids.shrink_to_fit();
        self.content_captures.shrink_to_fit();
        self.backdrop_effects.shrink_to_fit();
        self.effect_damage.clear_caches();
        self.shape_mask_effects.shrink_to_fit();
        self.detached_mask_effect_keys.clear();
        self.detached_mask_effect_keys.shrink_to_fit();
        self.text_glyphs.shrink_to_fit();
        self.bundle_members.shrink_to_fit();
        self.bundle_roots.shrink_to_fit();
        self.bundle_removal_scratch.shrink_to_fit();
        self.group_effect_source_scratch.clear();
        self.group_effect_source_scratch.shrink_to_fit();
        self.group_effect_index.clear_caches();
        self.fill_source_scratch.clear();
        self.fill_source_scratch.shrink_to_fit();
        if self.is_empty() {
            self.draw_tree = empty_draw_tree();
        }
    }

    /// Updates effect bounds and backdrop captures for the new scale.
    /// Preserves settings and attachments if any shape mask effect cannot use the new values.
    pub(crate) fn change_scale_factor(
        &mut self,
        scale_factor: f64,
        maximum_texture_dimension: u32,
    ) -> Result<(), SceneError> {
        if !geometry::is_valid_scale_factor(scale_factor) {
            return Err(SceneError::InvalidScaleFactor(scale_factor));
        }
        if let Err(error) = self.refresh_shape_mask_effect_bounds(scale_factor) {
            self.refresh_shape_mask_effect_bounds(self.viewport.scale_factor)
                .expect(
                    "failed to restore shape mask effect bounds with previous rasterization settings",
                );
            return Err(error);
        }
        self.viewport.scale_factor = scale_factor;
        self.refresh_backdrop_capture_bounds(maximum_texture_dimension);
        self.refresh_all_content_capture_bounds(maximum_texture_dimension);
        Ok(())
    }

    /// Updates output dimensions and refreshes backdrop captures.
    pub(crate) fn resize(&mut self, physical_size: (u32, u32), maximum_texture_dimension: u32) {
        self.viewport.physical_size = physical_size;
        self.refresh_backdrop_capture_bounds(maximum_texture_dimension);
        self.refresh_all_content_capture_bounds(maximum_texture_dimension);
    }

    pub(crate) fn load_shape(
        &mut self,
        shape: impl AsRef<Shape>,
        cache_key: ShapeKey,
        geometry_id: Option<GeometryId>,
    ) -> Result<(), SceneError> {
        let shape = self.tessellate(shape.as_ref(), geometry_id)?;
        self.context
            .loaded_shapes
            .write()
            .expect("shared shape cache lock poisoned")
            .insert(cache_key, shape);
        Ok(())
    }

    pub(crate) fn unload_shape(&mut self, cache_key: ShapeKey) {
        self.context
            .loaded_shapes
            .write()
            .expect("shared shape cache lock poisoned")
            .remove(&cache_key);
    }

    pub(crate) fn tessellate(
        &mut self,
        shape: &Shape,
        geometry_id: Option<GeometryId>,
    ) -> Result<CachedShapeHandle, SceneError> {
        Ok(CachedShapeHandle::new(
            shape,
            &mut self.shape_resources,
            geometry_id,
        )?)
    }

    pub(crate) fn prepare_shape_draw(
        &mut self,
        shape: CachedShapeHandle,
        options: ShapeDrawOptions,
    ) -> Result<DrawTreeNode, SceneError> {
        Ok(DrawTreeNode::CachedShape(CachedShapeDrawData::prepare(
            shape,
            options,
            self.viewport.scale_factor,
            &mut self.shape_resources,
        )?))
    }

    pub(crate) fn loaded_shape(
        &self,
        cache_key: ShapeKey,
    ) -> Result<CachedShapeHandle, SceneError> {
        self.context
            .loaded_shapes
            .read()
            .expect("shared shape cache lock poisoned")
            .get(&cache_key)
            .cloned()
            .ok_or(SceneError::ShapeNotLoaded(cache_key))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.draw_tree.children(SCENE_ROOT).is_empty()
    }

    pub(crate) fn validate_user_node_id(node_id: usize) -> Result<(), SceneError> {
        if node_id == SCENE_ROOT {
            return Err(SceneError::InvalidNodeId(NodeId(node_id)));
        }
        Ok(())
    }

    pub(crate) fn validate_parent(&self, parent: Option<usize>) -> Result<(), SceneError> {
        if let Some(parent) = parent {
            Self::validate_user_node_id(parent)?;
            let node = self
                .draw_tree
                .get(parent)
                .ok_or(SceneError::InvalidNodeId(NodeId(parent)))?;
            if node.is_stroke_draw() {
                return Err(SceneError::StrokeDrawMustBeLeaf(NodeId(parent)));
            }
        }
        Ok(())
    }

    /// Removed node slots can be reused by the next insertion.
    pub(crate) fn next_node_id(&self) -> usize {
        self.draw_tree.next_node_id()
    }

    pub(crate) fn prepare_clipping_rect(
        rect_bounds: [(f32, f32); 2],
        transform: Option<InstanceTransform>,
        clips_children: bool,
    ) -> Result<DrawTreeNode, SceneError> {
        if !geometry::is_axis_aligned_rect_transform(transform) {
            return Err(SceneError::UnsupportedClipRectTransform);
        }
        Ok(DrawTreeNode::ClipRect(ClipRectDrawData::new(
            rect_bounds,
            transform,
            clips_children,
        )))
    }

    /// The parent must be validated before insertion.
    pub(crate) fn insert_node(
        &mut self,
        node: DrawTreeNode,
        parent: Option<usize>,
        maximum_texture_dimension: u32,
    ) -> usize {
        self.has_pending_fill_changes = true;
        self.refresh_tessellation_cache(&node);
        self.texture_index.replace_paint(self.next_node_id(), &node);
        self.group_effect_index.replace(
            self.next_node_id(),
            EffectAttachments::default(),
            node.group_effects(),
        );
        let node_id = self.draw_tree.add_child(parent.unwrap_or(SCENE_ROOT), node);
        self.refresh_node_group_effect_sources(node_id);
        self.refresh_content_capture_bounds(node_id, maximum_texture_dimension);
        node_id
    }

    pub(crate) fn is_generated_child(&self, node_id: usize) -> bool {
        self.is_text_glyph(node_id) || self.is_bundle_member(node_id)
    }

    /// Temporarily install the new group so incoming members inherit the right
    /// effects, even when the old node is a stroke. Keep its resources until commit.
    pub(crate) fn stage_generated_group(
        &mut self,
        node_id: usize,
        group: GroupDrawData,
    ) -> DrawTreeNode {
        let previous = self
            .draw_tree
            .replace(node_id, DrawTreeNode::Group(group))
            .expect("validated replacement target");
        self.refresh_node_group_effect_sources(node_id);
        previous
    }

    pub(crate) fn replace_node(
        &mut self,
        node_id: usize,
        mut node: DrawTreeNode,
        shape_mask_effect_bounds: Option<ShapeMaskEffectBounds>,
        maximum_texture_dimension: u32,
    ) -> DrawTreeNode {
        self.has_pending_fill_changes = true;
        if let (DrawTreeNode::CachedShape(previous), DrawTreeNode::CachedShape(replacement)) =
            (self.draw_tree.get_unchecked(node_id), &mut node)
        {
            replacement.inherited_effect_sources = previous.inherited_effect_sources;
        }
        self.refresh_tessellation_cache(&node);
        self.texture_index.replace_paint(node_id, &node);
        let previous = self.draw_tree.get_unchecked(node_id);
        let replacement_effects = node.group_effects();
        self.group_effect_index
            .replace(node_id, previous.group_effects(), replacement_effects);
        if let DrawTreeNode::Group(group) = previous {
            group.effects.release_replaced_arguments(
                &replacement_effects,
                &mut self.effect_parameters_storage,
                &mut self.effect_texture_ids_storage,
            );
        }
        if matches!(node, DrawTreeNode::CachedShape(_)) {
            if let Some(bounds) = shape_mask_effect_bounds {
                self.shape_mask_effects
                    .get_mut(&node_id)
                    .expect("replacement retains the validated attachment")
                    .bounds = bounds;
            }
        } else if matches!(previous, DrawTreeNode::CachedShape(_)) {
            self.detach_replaced_shape_effects(node_id, &replacement_effects);
        }
        let refreshed_backdrop = self.backdrop_effects.get(&node_id).map(|instance| {
            resolve_backdrop_effect(
                node_id,
                &node,
                instance.effect,
                instance.config,
                self.viewport,
                maximum_texture_dimension,
            )
        });
        let previous = self
            .draw_tree
            .replace(node_id, node)
            .expect("replacement node was validated before resource preparation");
        if let Some(glyph_key) = self.text_glyphs.remove(&node_id) {
            self.context
                .glyph_cache
                .write()
                .expect("shared glyph cache lock poisoned")
                .release(glyph_key);
        }
        if !matches!(previous, DrawTreeNode::CachedShape(_))
            || !matches!(
                self.draw_tree.get_unchecked(node_id),
                DrawTreeNode::CachedShape(_)
            )
        {
            self.refresh_group_effect_sources(node_id);
        }
        if let Some((instance, entry)) = refreshed_backdrop {
            self.replace_backdrop_effect(node_id, instance, entry);
        }
        self.refresh_content_capture_bounds(node_id, maximum_texture_dimension);
        previous
    }

    fn refresh_tessellation_cache(&mut self, node: &DrawTreeNode) {
        if let DrawTreeNode::CachedShape(shape) = node {
            self.shape_resources
                .tessellation_cache
                .refresh_shape(&shape.instance.cached_shape);
        }
    }

    pub(crate) fn shape(&self, node_id: usize) -> Result<&ShapeInstance, SceneError> {
        match self
            .draw_tree
            .get(node_id)
            .ok_or(SceneError::NodeNotFound(NodeId(node_id)))?
        {
            DrawTreeNode::CachedShape(shape) => Ok(&shape.instance),
            DrawTreeNode::Group(_) | DrawTreeNode::ClipRect(_) => Err(
                SceneError::UnsupportedNodeOperation(NodeId(node_id), "effects"),
            ),
        }
    }

    /// Removes nodes, their descendants and attached effects.
    /// Calls `removed` once per removed node. New nodes may reuse removed IDs.
    pub(crate) fn remove_subtrees_with(
        &mut self,
        node_ids: impl IntoIterator<Item = usize>,
        mut removed: impl FnMut(
            usize,
            DrawTreeNode,
            Option<ShapeMaskEffectInstance>,
            Option<UnsignedPhysicalRect>,
        ),
    ) {
        let mut effect_removals = self.effect_damage.removal_batch();
        let node_ids = node_ids.into_iter().filter(|&id| id != SCENE_ROOT);
        self.draw_tree.remove_subtrees_with(node_ids, |id, node| {
            self.bundle_members.remove(&id);
            self.bundle_roots.remove(&id);
            self.group_effect_index
                .replace(id, node.group_effects(), EffectAttachments::default());
            if let DrawTreeNode::Group(group) = &node {
                for effect in group.effects.iter() {
                    self.effect_parameters_storage
                        .release(effect.instance.parameters);
                    self.effect_texture_ids_storage
                        .release(effect.instance.textures);
                }
            }
            if let Some(glyph_key) = self.text_glyphs.remove(&id) {
                self.context
                    .glyph_cache
                    .write()
                    .expect("shared glyph cache lock poisoned")
                    .release(glyph_key);
            }
            self.texture_index.remove_paint(id);
            let capture_output = effect_removals.remove(EffectDamageKind::Content, id);
            if let Some(effect) = self
                .content_captures
                .remove(&id)
                .and_then(|capture| capture.effect)
            {
                effects::release_effect_arguments(
                    id,
                    EffectAttachmentKind::Subtree,
                    effect.parameters,
                    effect.textures,
                    &mut self.texture_index,
                    &mut self.effect_parameters_storage,
                    &mut self.effect_texture_ids_storage,
                );
            }
            if let Some(backdrop) = self.backdrop_effects.remove(&id) {
                effects::release_effect_arguments(
                    id,
                    EffectAttachmentKind::Backdrop,
                    backdrop.effect.parameters,
                    backdrop.effect.textures,
                    &mut self.texture_index,
                    &mut self.effect_parameters_storage,
                    &mut self.effect_texture_ids_storage,
                );
            }
            effect_removals.remove(EffectDamageKind::Backdrop, id);
            let shape_mask_effect = self.shape_mask_effects.remove(&id);
            if let Some(effect) = shape_mask_effect {
                effects::release_effect_arguments(
                    id,
                    EffectAttachmentKind::ShapeMask,
                    effect.parameters,
                    effect.textures,
                    &mut self.texture_index,
                    &mut self.effect_parameters_storage,
                    &mut self.effect_texture_ids_storage,
                );
                self.detached_mask_effect_keys
                    .extend(effect.texture_cache_key());
            }
            removed(id, node, shape_mask_effect, capture_output);
        });
        drop(effect_removals);
        if self.is_empty() {
            self.effect_parameters_storage.clear();
            self.effect_texture_ids_storage.clear();
        }
    }

    pub(crate) fn drain_texture_updates(&mut self) {
        self.texture_updates
            .drain_into(&mut self.updated_texture_ids);
    }

    pub(crate) fn texture_update_targets(&self) -> impl Iterator<Item = TextureUpdateTarget> + '_ {
        self.updated_texture_ids
            .iter()
            .flat_map(|&texture_id| self.texture_index.uses(texture_id))
    }

    pub(crate) fn backdrop_effect_output(&self, node_id: usize) -> Option<UnsignedPhysicalRect> {
        self.effect_damage
            .output_region(EffectDamageKind::Backdrop, node_id)
    }

    pub(crate) fn expand_effect_damage(
        &mut self,
        dirty_bounds: Option<UnsignedPhysicalRect>,
    ) -> Option<UnsignedPhysicalRect> {
        self.effect_damage
            .expand(self.viewport.physical_size.into(), dirty_bounds)
    }

    pub(crate) fn finish_preparation(&mut self, texture_manager: &impl TextureManager) {
        self.shape_resources.tessellation_cache.end_frame();
        self.unload_unused_glyphs(texture_manager);
    }
}
