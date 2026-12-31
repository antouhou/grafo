//! CPU scene descriptions, tessellation caches and effect attachments.
use crate::core::effect::ShapeMaskEffectBounds;
use crate::core::shape::{
    CachedShapeHandle, Shape, ShapeDrawOptions, ShapeInstance, ShapeResources,
};
use crate::core::{
    geometry, BundleKey, ClipRectOptions, DrawMode, GeometryId, GeometryKey, NodeId,
    PositionedGlyph, TextureId, UnsignedPhysicalRect, Viewport,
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
    resolve_backdrop_effect, BackdropEffectInstance, EffectAttachmentKind, ShapeMaskEffectInstance,
};
pub use errors::SceneError;
use geometry_cache::{GeometryCache, GeometryIndex};
use paint::BundleFill;
use std::sync::{Arc, RwLock};
use text::GlyphCache;
use texture_index::TextureIndex;
pub(crate) use texture_index::TextureUpdateTarget;
use types::{CachedShapeDrawData, ClipRectDrawData, DrawTreeNode};

pub(crate) mod bundles;
pub(crate) mod content_captures;
mod effect_damage;
pub(crate) mod effects;
mod errors;
mod geometry_cache;
pub(crate) mod paint;
#[cfg(test)]
mod tests;
pub(crate) mod text;
mod texture_index;
pub(crate) mod types;

/// Loaded CPU geometry shared by scenes.
#[derive(Clone, Default)]
pub(crate) struct SceneStateContext {
    geometry_cache: Arc<RwLock<GeometryCache>>,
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
        self.geometry_cache
            .write()
            .expect("geometry cache lock poisoned")
            .clear_caches();
        self.clear_bundle_caches();
        self.texture_updates.clear_caches();
        unused_texture_ids
    }
}

pub(crate) const SCENE_ROOT: usize = 0;

fn empty_draw_tree() -> Tree<DrawTreeNode> {
    let mut tree = Tree::new();
    tree.add_node(DrawTreeNode::Root);
    tree
}

/// Owns CPU descriptions and rasterization settings.
pub(crate) struct SceneState {
    pub(crate) draw_tree: Tree<DrawTreeNode>,
    geometry_index: Arc<GeometryIndex>,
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
    text_glyphs: HashMap<usize, PositionedGlyph<u64>>,
    bundle_fills: HashMap<usize, BundleFill>,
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
        let geometry_index = context
            .geometry_cache
            .write()
            .expect("geometry cache lock poisoned")
            .subscribe();
        Self {
            geometry_index,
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
            bundle_fills: HashMap::default(),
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
        self.geometry_index.clear_caches();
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
        self.bundle_fills.shrink_to_fit();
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
    ) -> Result<CachedShapeDrawData, SceneError> {
        let lod = shape.lod_for_draw(
            options.draw_mode,
            options.compositing.transform,
            self.viewport.scale_factor,
        );
        self.prepare_shape_draw_at_lod(shape, options, lod)
    }

    pub(crate) fn prepare_shape_draw_at_lod(
        &mut self,
        shape: CachedShapeHandle,
        options: ShapeDrawOptions,
        lod: usize,
    ) -> Result<CachedShapeDrawData, SceneError> {
        if !shape.source().supports_draw_mode(options.draw_mode) {
            return Err(SceneError::MissingStrokeGeometry);
        }
        let tessellation =
            shape.tessellation_at_lod(options.draw_mode, lod, &mut self.shape_resources)?;
        Ok(CachedShapeDrawData::from_tessellation(
            shape,
            options,
            lod,
            tessellation,
        ))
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
                .ok_or(SceneError::NodeNotFound(NodeId(parent)))?;
            if node.is_stroke_draw() {
                return Err(SceneError::StrokeDrawMustBeLeaf(NodeId(parent)));
            }
            if node.is_bundle_root() {
                return Err(SceneError::UnsupportedNodeOperation(
                    NodeId(parent),
                    "adding children",
                ));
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
        options: ClipRectOptions,
    ) -> Result<DrawTreeNode, SceneError> {
        if !geometry::is_axis_aligned_rect_transform(options.transform) {
            return Err(SceneError::UnsupportedClipRectTransform);
        }
        Ok(DrawTreeNode::ClipRect(ClipRectDrawData::new(
            rect_bounds,
            options.transform,
            options.clips_children,
        )))
    }

    pub(crate) fn invalidate_inherited_fills(&mut self) {
        self.has_pending_fill_changes = true;
    }

    fn index_draw_node(
        &mut self,
        node_id: usize,
        previous_geometry: Option<(GeometryKey, DrawMode)>,
    ) {
        let node = self.draw_tree.get_unchecked(node_id);
        if let DrawTreeNode::CachedShape(shape) = node {
            self.shape_resources
                .tessellation_cache
                .refresh_shape(&shape.instance.cached_shape);
        }
        let geometry = node.keyed_geometry();
        // Keyed draws cannot belong to a bundle or supply inherited fills.
        if previous_geometry.is_none() || geometry.is_none() {
            self.invalidate_inherited_fills();
        }
        self.geometry_index
            .update(node_id, previous_geometry, geometry);
        self.update_texture_index(node_id);
    }

    /// Public insertions must validate the parent before insertion.
    pub(crate) fn insert_node(
        &mut self,
        node: DrawTreeNode,
        parent: Option<usize>,
        maximum_texture_dimension: u32,
    ) -> usize {
        let node_id = self.draw_tree.add_child(parent.unwrap_or(SCENE_ROOT), node);
        self.index_draw_node(node_id, None);
        self.refresh_content_capture_bounds(node_id, maximum_texture_dimension);
        node_id
    }

    pub(crate) fn release_text_glyph(&mut self, node_id: usize) {
        if let Some(glyph) = self.text_glyphs.remove(&node_id) {
            self.release_glyph(glyph.key);
        }
    }

    pub(crate) fn refresh_effect_bounds(
        &mut self,
        node_id: usize,
        mask_bounds: Option<ShapeMaskEffectBounds>,
        maximum_texture_dimension: u32,
    ) {
        if let Some(bounds) = mask_bounds {
            self.shape_mask_effects
                .get_mut(&node_id)
                .expect("shape mask bounds require a validated attachment")
                .bounds = bounds;
        }
        self.refresh_node_backdrop(node_id, maximum_texture_dimension);
        self.refresh_content_capture_bounds(node_id, maximum_texture_dimension);
    }

    fn refresh_node_backdrop(&mut self, node_id: usize, maximum_texture_dimension: u32) {
        let Some(instance) = self.backdrop_effects.get(&node_id) else {
            return;
        };
        let (instance, entry) = resolve_backdrop_effect(
            node_id,
            self.draw_tree.get_unchecked(node_id),
            instance.effect,
            instance.config,
            self.viewport,
            maximum_texture_dimension,
        );
        self.replace_backdrop_effect(node_id, instance, entry);
    }

    fn remove_shape_effects(&mut self, node_id: usize, maximum_texture_dimension: u32) {
        self.remove_subtree_effect(node_id, maximum_texture_dimension);
        self.remove_backdrop_effect(node_id);
        self.remove_shape_mask_effect(node_id, maximum_texture_dimension);
    }

    pub(crate) fn replace_node(
        &mut self,
        node_id: usize,
        node: DrawTreeNode,
        shape_mask_effect_bounds: Option<ShapeMaskEffectBounds>,
        maximum_texture_dimension: u32,
    ) {
        if !matches!(node, DrawTreeNode::CachedShape(_))
            && matches!(
                self.draw_tree.get_unchecked(node_id),
                DrawTreeNode::CachedShape(_)
            )
        {
            self.remove_shape_effects(node_id, maximum_texture_dimension);
        }
        let previous = self
            .draw_tree
            .replace(node_id, node)
            .expect("replacement node was validated before resource preparation");
        self.index_draw_node(node_id, previous.keyed_geometry());
        self.remove_bundle_fill(node_id);
        self.release_text_glyph(node_id);
        self.refresh_effect_bounds(node_id, shape_mask_effect_bounds, maximum_texture_dimension);
    }

    pub(crate) fn shape_draw(&self, id: usize) -> &CachedShapeDrawData {
        let DrawTreeNode::CachedShape(draw) = self.draw_tree.get_unchecked(id) else {
            unreachable!("expected a shape draw");
        };
        draw
    }

    pub(crate) fn shape_draw_mut(&mut self, id: usize) -> &mut CachedShapeDrawData {
        let Some(DrawTreeNode::CachedShape(draw)) = self.draw_tree.get_mut(id) else {
            unreachable!("expected a shape draw");
        };
        draw
    }

    pub(crate) fn shape(&self, node_id: usize) -> Result<&ShapeInstance, SceneError> {
        match self
            .draw_tree
            .get(node_id)
            .ok_or(SceneError::NodeNotFound(NodeId(node_id)))?
        {
            DrawTreeNode::CachedShape(shape) => Ok(&shape.instance),
            DrawTreeNode::Root | DrawTreeNode::ClipRect(_) => Err(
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
            self.bundle_fills.remove(&id);
            if let Some(glyph) = self.text_glyphs.remove(&id) {
                self.context
                    .glyph_cache
                    .write()
                    .expect("shared glyph cache lock poisoned")
                    .release(glyph.key);
            }
            self.geometry_index.remove(id, &node);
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
