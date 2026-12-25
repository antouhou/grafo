use super::content_groups::{requires_content_group, resolve_content_group};
use super::effect_damage::{EffectDamageEntry, EffectDamageKind};
use super::types::DrawTreeNode;
use super::{SceneError, SceneState};
use crate::core::effect::{
    self, BackdropEffectConfig, ContentEffectConfig, ShapeMaskEffectBounds, ShapeMaskEffectConfig,
};
use crate::core::{geometry, EffectId, NodeId, TextureId, Viewport};
use crate::render_backend::MaskEffectOutputCacheKey;
use argument_storage::EffectArgumentHandle;
pub(super) use attachments::release_effect_arguments;
pub(crate) use attachments::{
    EffectAttachment, EffectAttachmentKind, EffectAttachments, EffectConfig, EffectInstance,
    RemovedEffectAttachment,
};
pub(crate) use backdrops::validate_backdrop_config;
pub(crate) use backdrops::BackdropEffectInstance;
pub(super) use group_index::GroupEffectIndex;

pub(crate) mod argument_storage;
mod attachments;
mod backdrops;
mod group_index;
mod groups;

/// A cached shape mask effect attachment. GPU parameter resources are created only on cache misses.
#[derive(Clone, Copy)]
pub(crate) struct ShapeMaskEffectInstance {
    pub effect_id: EffectId,
    pub parameters: EffectArgumentHandle<u8>,
    pub textures: EffectArgumentHandle<TextureId>,
    pub config: ShapeMaskEffectConfig,
    pub bounds: ShapeMaskEffectBounds,
}

impl ShapeMaskEffectInstance {
    pub(crate) fn can_render(
        &self,
        node: &DrawTreeNode,
        viewport: Viewport,
        maximum_texture_dimension: u32,
    ) -> bool {
        let DrawTreeNode::CachedShape(shape) = node else {
            return false;
        };
        shape.has_geometry()
            && effect::validate_texture_size(
                self.bounds.texture_size.into(),
                viewport.physical_size.into(),
                maximum_texture_dimension,
            )
            .is_ok()
    }

    pub(crate) fn texture_cache_key(&self) -> Option<MaskEffectOutputCacheKey> {
        let range = self.textures.range;
        (range.start != range.end).then_some(MaskEffectOutputCacheKey {
            effect_id: self.effect_id,
            texture_ids_hash: self.textures.hash,
        })
    }
}

pub(crate) fn validate_shape_mask_effect_config(
    config: &ShapeMaskEffectConfig,
) -> Result<(), SceneError> {
    if !(config.downsample > 0.0 && config.downsample <= 1.0) {
        return Err(SceneError::InvalidParams(format!(
            "shape mask effect downsample must be in the range (0.0, 1.0], got {}",
            config.downsample
        )));
    }

    let outsets = [
        config.left_outset,
        config.top_outset,
        config.right_outset,
        config.bottom_outset,
    ];
    if outsets
        .iter()
        .any(|outset| !outset.is_finite() || *outset < 0.0)
    {
        return Err(SceneError::InvalidParams(
            "shape mask effect outsets must be finite and non-negative".to_string(),
        ));
    }

    Ok(())
}

/// A content shader attachment and its filtering configuration.
#[derive(Clone, Copy)]
pub(crate) struct ContentEffectInstance {
    pub effect_id: EffectId,
    pub parameters: EffectArgumentHandle<u8>,
    pub textures: EffectArgumentHandle<TextureId>,
    pub config: ContentEffectConfig,
    pub needs_backdrop: bool,
}

pub(super) fn resolve_backdrop_effect(
    node_id: usize,
    node: &DrawTreeNode,
    effect: EffectInstance,
    config: BackdropEffectConfig,
    viewport: Viewport,
    maximum_texture_dimension: u32,
) -> (BackdropEffectInstance, Option<EffectDamageEntry>) {
    let instance = BackdropEffectInstance::new(
        effect,
        config,
        node.logical_screen_bounds(),
        viewport,
        maximum_texture_dimension,
    );
    let entry = EffectDamageEntry::backdrop(node_id, node, instance.capture_bounds, viewport);
    (instance, entry)
}

impl SceneState {
    pub(crate) fn compact_effect_storage(&mut self) {
        if !self.effect_parameters_storage.needs_compaction()
            && !self.effect_texture_ids_storage.needs_compaction()
        {
            return;
        }
        for (parameters, textures) in attachments::attachment_arguments_mut(
            &mut self.content_groups,
            &mut self.backdrop_effects,
            &mut self.shape_mask_effects,
            &mut self.draw_tree,
        ) {
            self.effect_parameters_storage
                .mark_for_compaction(parameters);
            self.effect_texture_ids_storage
                .mark_for_compaction(textures);
        }
        self.effect_parameters_storage.compact();
        self.effect_texture_ids_storage.compact();
    }

    pub(crate) fn shape_mask_effect(
        &self,
        node_id: usize,
    ) -> Result<&ShapeMaskEffectInstance, SceneError> {
        self.shape_mask_effects
            .get(&node_id)
            .ok_or(SceneError::NodeNotFound(NodeId(node_id)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_subtree_effect(
        &mut self,
        node_id: usize,
        effect_id: EffectId,
        parameters: &[u8],
        texture_ids: &[TextureId],
        config: ContentEffectConfig,
        needs_backdrop: bool,
        maximum_texture_dimension: u32,
    ) -> Result<(), SceneError> {
        self.shape(node_id)?;
        if !config.is_valid() {
            return Err(SceneError::InvalidParams(
                "content effect outsets must be finite and non-negative, and downsample must be in the range (0.0, 1.0]".to_string(),
            ));
        }
        let previous = self
            .content_groups
            .get(&node_id)
            .and_then(|group| group.effect);
        let parameters = self
            .effect_parameters_storage
            .replace(previous.map(|effect| effect.parameters), parameters);
        let textures = self.update_shape_effect_bindings(
            node_id,
            EffectAttachmentKind::Content,
            previous.map(|effect| effect.textures),
            texture_ids,
        );
        let effect = ContentEffectInstance {
            effect_id,
            parameters,
            textures,
            config,
            needs_backdrop,
        };
        let (group, entry) = resolve_content_group(
            node_id,
            self.draw_tree.get_unchecked(node_id),
            Some(effect),
            self.shape_mask_effects.get(&node_id),
            self.viewport,
            maximum_texture_dimension,
        );
        self.replace_content_group(node_id, group, entry);
        Ok(())
    }

    pub(crate) fn remove_subtree_effect(
        &mut self,
        node_id: usize,
        maximum_texture_dimension: u32,
    ) -> bool {
        let Some(group) = self.content_groups.get_mut(&node_id) else {
            return false;
        };
        let Some(effect) = group.effect.take() else {
            return false;
        };
        self.remove_shape_effect_bindings(
            node_id,
            EffectAttachmentKind::Content,
            effect.parameters,
            effect.textures,
        );
        self.refresh_content_group_bounds(node_id, maximum_texture_dimension);
        true
    }

    pub(super) fn replace_backdrop_effect(
        &mut self,
        node_id: usize,
        instance: BackdropEffectInstance,
        entry: Option<EffectDamageEntry>,
    ) {
        self.effect_damage
            .replace(EffectDamageKind::Backdrop, node_id, entry);
        self.backdrop_effects.insert(node_id, instance);
    }

    pub(crate) fn set_backdrop_effect(
        &mut self,
        node_id: usize,
        effect_id: EffectId,
        parameters: &[u8],
        texture_ids: &[TextureId],
        config: BackdropEffectConfig,
        maximum_texture_dimension: u32,
    ) -> Result<(), SceneError> {
        self.shape(node_id)?;
        validate_backdrop_config(&config)?;
        let previous = self
            .backdrop_effects
            .get(&node_id)
            .map(|backdrop| backdrop.effect);
        let parameters = self
            .effect_parameters_storage
            .replace(previous.map(|effect| effect.parameters), parameters);
        let textures = self.update_shape_effect_bindings(
            node_id,
            EffectAttachmentKind::Backdrop,
            previous.map(|effect| effect.textures),
            texture_ids,
        );
        let effect = EffectInstance {
            effect_id,
            parameters,
            textures,
        };
        let (instance, entry) = resolve_backdrop_effect(
            node_id,
            self.draw_tree.get_unchecked(node_id),
            effect,
            config,
            self.viewport,
            maximum_texture_dimension,
        );
        self.replace_backdrop_effect(node_id, instance, entry);
        Ok(())
    }

    /// Refreshes capture bounds, viewport overlap and allocation limits after viewport changes.
    pub(super) fn refresh_backdrop_capture_bounds(&mut self, maximum_texture_dimension: u32) {
        let entries = self
            .backdrop_effects
            .iter_mut()
            .filter_map(|(&node_id, instance)| {
                let node = self.draw_tree.get(node_id)?;
                let (updated, entry) = resolve_backdrop_effect(
                    node_id,
                    node,
                    instance.effect,
                    instance.config,
                    self.viewport,
                    maximum_texture_dimension,
                );
                *instance = updated;
                entry
            });
        self.effect_damage.rebuild(entries);
    }

    pub(crate) fn remove_backdrop_effect(&mut self, node_id: usize) -> bool {
        let Some(backdrop) = self.backdrop_effects.remove(&node_id) else {
            return false;
        };
        self.remove_shape_effect_bindings(
            node_id,
            EffectAttachmentKind::Backdrop,
            backdrop.effect.parameters,
            backdrop.effect.textures,
        );
        self.effect_damage
            .remove(EffectDamageKind::Backdrop, node_id);
        true
    }

    /// Attaches an effect using the scene's rasterization settings.
    /// Leaves the previous attachment unchanged if its bounds cannot be calculated.
    pub(crate) fn set_shape_mask_effect(
        &mut self,
        node_id: usize,
        effect_id: EffectId,
        parameters: &[u8],
        texture_ids: &[TextureId],
        config: ShapeMaskEffectConfig,
        maximum_texture_dimension: u32,
    ) -> Result<(), SceneError> {
        let shape = self.shape(node_id)?;
        validate_shape_mask_effect_config(&config)?;
        let bounds = ShapeMaskEffectBounds::new(
            shape.local_bounds(),
            config,
            shape.transform,
            self.viewport.scale_factor,
        )
        .ok_or(SceneError::InvalidShapeMaskEffectBounds(NodeId(node_id)))?;
        let previous = self.shape_mask_effects.get(&node_id).copied();
        let parameters = self
            .effect_parameters_storage
            .replace(previous.map(|effect| effect.parameters), parameters);
        let textures = self.update_shape_effect_bindings(
            node_id,
            EffectAttachmentKind::ShapeMask,
            previous.map(|effect| effect.textures),
            texture_ids,
        );
        let effect = ShapeMaskEffectInstance {
            effect_id,
            parameters,
            textures,
            config,
            bounds,
        };
        self.shape_mask_effects.insert(node_id, effect);
        if let Some(previous) = previous {
            if previous.texture_cache_key() != effect.texture_cache_key() {
                self.detached_mask_effect_keys
                    .extend(previous.texture_cache_key());
            }
        }
        self.refresh_content_group_bounds(node_id, maximum_texture_dimension);
        Ok(())
    }

    /// Refreshes cached rectangles using the supplied rasterization settings.
    pub(super) fn refresh_shape_mask_effect_bounds(
        &mut self,
        scale_factor: f64,
    ) -> Result<(), SceneError> {
        for (&node_id, effect) in &mut self.shape_mask_effects {
            let node = self
                .draw_tree
                .get(node_id)
                .ok_or(SceneError::NodeNotFound(NodeId(node_id)))?;
            let DrawTreeNode::CachedShape(shape) = node else {
                return Err(SceneError::UnsupportedNodeOperation(
                    NodeId(node_id),
                    "effects",
                ));
            };
            effect.bounds = ShapeMaskEffectBounds::new(
                shape.instance.local_bounds(),
                effect.config,
                shape.instance.transform,
                scale_factor,
            )
            .ok_or(SceneError::InvalidShapeMaskEffectBounds(NodeId(node_id)))?;
        }
        Ok(())
    }

    pub(crate) fn remove_shape_mask_effect(
        &mut self,
        node_id: usize,
        maximum_texture_dimension: u32,
    ) {
        if let Some(effect) = self.shape_mask_effects.remove(&node_id) {
            self.detached_mask_effect_keys
                .extend(effect.texture_cache_key());
            self.remove_shape_effect_bindings(
                node_id,
                EffectAttachmentKind::ShapeMask,
                effect.parameters,
                effect.textures,
            );
            self.refresh_content_group_bounds(node_id, maximum_texture_dimension);
        }
    }

    pub(crate) fn remove_effect_attachments(
        &mut self,
        effect_id: EffectId,
        maximum_texture_dimension: u32,
        mut removed: impl FnMut(RemovedEffectAttachment),
    ) {
        self.remove_group_effect_attachments(effect_id);
        self.content_groups.retain(|node_id, group| {
            let Some(effect) = group.effect.filter(|effect| effect.effect_id == effect_id) else {
                return true;
            };
            group.effect = None;
            if let Some(DrawTreeNode::CachedShape(shape)) = self.draw_tree.get_mut(*node_id) {
                shape.inherited_effect_sources.content = None;
            }
            let mut damage_bounds = self
                .effect_damage
                .output_region(EffectDamageKind::Content, *node_id);
            let should_keep_group = match self.draw_tree.get(*node_id) {
                Some(node) if requires_content_group(node, None) => {
                    let (updated, entry) = resolve_content_group(
                        *node_id,
                        node,
                        None,
                        self.shape_mask_effects.get(node_id),
                        self.viewport,
                        maximum_texture_dimension,
                    );
                    *group = updated;
                    if let Some(output) = entry.and_then(|entry| entry.target_region) {
                        damage_bounds =
                            Some(damage_bounds.map_or(output, |bounds| bounds.union(&output)));
                    }
                    self.effect_damage
                        .replace(EffectDamageKind::Content, *node_id, entry);
                    true
                }
                _ => {
                    self.effect_damage
                        .remove(EffectDamageKind::Content, *node_id);
                    false
                }
            };
            release_effect_arguments(
                *node_id,
                EffectAttachmentKind::Content,
                effect.parameters,
                effect.textures,
                &mut self.texture_index,
                &mut self.effect_parameters_storage,
                &mut self.effect_texture_ids_storage,
            );
            removed(RemovedEffectAttachment {
                node_id: *node_id,
                kind: EffectAttachmentKind::Content,
                damage_bounds,
            });
            should_keep_group
        });
        self.backdrop_effects.retain(|node_id, instance| {
            if instance.effect.effect_id != effect_id {
                return true;
            }
            if let Some(DrawTreeNode::CachedShape(shape)) = self.draw_tree.get_mut(*node_id) {
                shape.inherited_effect_sources.backdrop = None;
            }
            self.effect_damage
                .remove(EffectDamageKind::Backdrop, *node_id);
            let damage_bounds = self.draw_tree.get(*node_id).and_then(|node| {
                geometry::logical_bounds_to_viewport_rect(
                    node.logical_screen_bounds(),
                    self.viewport,
                )
            });
            release_effect_arguments(
                *node_id,
                EffectAttachmentKind::Backdrop,
                instance.effect.parameters,
                instance.effect.textures,
                &mut self.texture_index,
                &mut self.effect_parameters_storage,
                &mut self.effect_texture_ids_storage,
            );
            removed(RemovedEffectAttachment {
                node_id: *node_id,
                kind: EffectAttachmentKind::Backdrop,
                damage_bounds,
            });
            false
        });
        self.shape_mask_effects.retain(|node_id, instance| {
            if instance.effect_id != effect_id {
                return true;
            }
            if let Some(DrawTreeNode::CachedShape(shape)) = self.draw_tree.get_mut(*node_id) {
                shape.inherited_effect_sources.shape_mask = None;
            }
            let mut damage_bounds = geometry::logical_bounds_to_viewport_rect(
                instance.bounds.logical_screen_bounds,
                self.viewport,
            );
            if let (Some(group), Some(node)) = (
                self.content_groups.get_mut(node_id),
                self.draw_tree.get(*node_id),
            ) {
                if let Some(output) = self
                    .effect_damage
                    .output_region(EffectDamageKind::Content, *node_id)
                {
                    damage_bounds =
                        Some(damage_bounds.map_or(output, |bounds| bounds.union(&output)));
                }
                let (updated, entry) = resolve_content_group(
                    *node_id,
                    node,
                    group.effect,
                    None,
                    self.viewport,
                    maximum_texture_dimension,
                );
                *group = updated;
                if let Some(output) = entry.and_then(|entry| entry.target_region) {
                    damage_bounds =
                        Some(damage_bounds.map_or(output, |bounds| bounds.union(&output)));
                }
                self.effect_damage
                    .replace(EffectDamageKind::Content, *node_id, entry);
            }
            release_effect_arguments(
                *node_id,
                EffectAttachmentKind::ShapeMask,
                instance.parameters,
                instance.textures,
                &mut self.texture_index,
                &mut self.effect_parameters_storage,
                &mut self.effect_texture_ids_storage,
            );
            removed(RemovedEffectAttachment {
                node_id: *node_id,
                kind: EffectAttachmentKind::ShapeMask,
                damage_bounds,
            });
            false
        });
    }
}

#[cfg(test)]
mod tests;
