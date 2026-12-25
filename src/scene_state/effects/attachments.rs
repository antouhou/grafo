use super::argument_storage::{
    EffectArgumentHandle, EffectParameterStorage, EffectTextureIdsStorage,
};
use super::{
    validate_backdrop_config, validate_shape_mask_effect_config, BackdropEffectInstance,
    ShapeMaskEffectInstance,
};
use crate::core::effect::{BackdropEffectConfig, ShapeMaskEffectConfig, SubtreeEffectConfig};
use crate::core::{EffectId, TextureId, UnsignedPhysicalRect};
use crate::render_backend::MaskEffectOutputCacheKey;
use crate::scene_state::content_captures::ContentCaptureData;
use crate::scene_state::effect_damage::EffectDamageKind;
use crate::scene_state::texture_index::TextureIndex;
use crate::scene_state::types::{DrawTreeNode, GroupEffectSources};
use crate::scene_state::{SceneError, SceneState};
use ahash::HashMap;
use easy_tree::Tree;

/// Arguments shared by subtree and backdrop effect attachments.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectInstance {
    /// The loaded effect's ID.
    pub effect_id: EffectId,
    pub parameters: EffectArgumentHandle<u8>,
    pub textures: EffectArgumentHandle<TextureId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EffectAttachmentKind {
    Subtree,
    Backdrop,
    ShapeMask,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum EffectConfig {
    Subtree(SubtreeEffectConfig),
    Backdrop(BackdropEffectConfig),
    ShapeMask(ShapeMaskEffectConfig),
}

impl EffectConfig {
    pub(crate) fn kind(self) -> EffectAttachmentKind {
        match self {
            Self::Subtree(_) => EffectAttachmentKind::Subtree,
            Self::Backdrop(_) => EffectAttachmentKind::Backdrop,
            Self::ShapeMask(_) => EffectAttachmentKind::ShapeMask,
        }
    }

    pub(crate) fn validate(self) -> Result<(), SceneError> {
        match self {
            Self::Subtree(config) if !config.is_valid() => Err(SceneError::InvalidParams(
                "invalid subtree effect config".to_string(),
            )),
            Self::Backdrop(config) => validate_backdrop_config(&config),
            Self::ShapeMask(config) => validate_shape_mask_effect_config(&config),
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectAttachment {
    pub instance: EffectInstance,
    pub config: EffectConfig,
    pub source_group_id: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EffectAttachments {
    pub subtree: Option<EffectAttachment>,
    pub backdrop: Option<EffectAttachment>,
    pub shape_mask: Option<EffectAttachment>,
}

impl EffectAttachments {
    pub(crate) fn get(&self, kind: EffectAttachmentKind) -> Option<EffectAttachment> {
        match kind {
            EffectAttachmentKind::Subtree => self.subtree,
            EffectAttachmentKind::Backdrop => self.backdrop,
            EffectAttachmentKind::ShapeMask => self.shape_mask,
        }
    }

    pub(crate) fn get_mut(&mut self, kind: EffectAttachmentKind) -> &mut Option<EffectAttachment> {
        match kind {
            EffectAttachmentKind::Subtree => &mut self.subtree,
            EffectAttachmentKind::Backdrop => &mut self.backdrop,
            EffectAttachmentKind::ShapeMask => &mut self.shape_mask,
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &EffectAttachment> {
        self.subtree
            .iter()
            .chain(self.backdrop.iter())
            .chain(self.shape_mask.iter())
    }

    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = &mut EffectAttachment> {
        self.subtree
            .iter_mut()
            .chain(self.backdrop.iter_mut())
            .chain(self.shape_mask.iter_mut())
    }

    pub(crate) fn inherit_from(&mut self, parent: Self) {
        self.subtree = self.subtree.or(parent.subtree);
        self.backdrop = self.backdrop.or(parent.backdrop);
        self.shape_mask = self.shape_mask.or(parent.shape_mask);
    }

    pub(super) fn remove_effect(
        &mut self,
        effect_id: EffectId,
        parameters_storage: &mut EffectParameterStorage,
        texture_ids_storage: &mut EffectTextureIdsStorage,
    ) {
        for attachment in [&mut self.subtree, &mut self.backdrop, &mut self.shape_mask] {
            if let Some(effect) =
                attachment.take_if(|effect| effect.instance.effect_id == effect_id)
            {
                parameters_storage.release(effect.instance.parameters);
                texture_ids_storage.release(effect.instance.textures);
            }
        }
    }

    pub(in crate::scene_state) fn release_replaced_arguments(
        &self,
        replacement: &Self,
        parameters_storage: &mut EffectParameterStorage,
        texture_ids_storage: &mut EffectTextureIdsStorage,
    ) {
        for effect in self.iter() {
            let previous = effect.instance;
            let retained = replacement
                .get(effect.config.kind())
                .map(|next| next.instance);
            if retained.is_none_or(|next| next.parameters.range != previous.parameters.range) {
                parameters_storage.release(previous.parameters);
            }
            if retained.is_none_or(|next| next.textures.range != previous.textures.range) {
                texture_ids_storage.release(previous.textures);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RemovedEffectAttachment {
    pub node_id: usize,
    pub kind: EffectAttachmentKind,
    pub damage_bounds: Option<UnsignedPhysicalRect>,
}

pub(in crate::scene_state) fn release_effect_arguments(
    node_id: usize,
    kind: EffectAttachmentKind,
    parameters: EffectArgumentHandle<u8>,
    textures: EffectArgumentHandle<TextureId>,
    texture_index: &mut TextureIndex,
    parameters_storage: &mut EffectParameterStorage,
    texture_ids_storage: &mut EffectTextureIdsStorage,
) {
    texture_index.remove_effect(node_id, kind, texture_ids_storage.get(textures));
    parameters_storage.release(parameters);
    texture_ids_storage.release(textures);
}

pub(super) fn attachment_arguments_mut<'scene>(
    content_captures: &'scene mut HashMap<usize, ContentCaptureData>,
    backdrop_effects: &'scene mut HashMap<usize, BackdropEffectInstance>,
    shape_mask_effects: &'scene mut HashMap<usize, ShapeMaskEffectInstance>,
    draw_tree: &'scene mut Tree<DrawTreeNode>,
) -> impl Iterator<
    Item = (
        &'scene mut EffectArgumentHandle<u8>,
        &'scene mut EffectArgumentHandle<TextureId>,
    ),
> {
    content_captures
        .values_mut()
        .filter_map(|capture| capture.effect.as_mut())
        .map(|effect| (&mut effect.parameters, &mut effect.textures))
        .chain(
            backdrop_effects
                .values_mut()
                .map(|effect| (&mut effect.effect.parameters, &mut effect.effect.textures)),
        )
        .chain(
            shape_mask_effects
                .values_mut()
                .map(|effect| (&mut effect.parameters, &mut effect.textures)),
        )
        .chain(
            draw_tree
                .iter_mut()
                .filter_map(|(_, node)| match node {
                    DrawTreeNode::Group(group) => Some(&mut group.effects),
                    _ => None,
                })
                .flat_map(|effects| {
                    effects.iter_mut().map(|effect| {
                        (
                            &mut effect.instance.parameters,
                            &mut effect.instance.textures,
                        )
                    })
                }),
        )
}

impl SceneState {
    pub(in crate::scene_state) fn detach_replaced_shape_effects(
        &mut self,
        node_id: usize,
        replacement: &EffectAttachments,
    ) {
        let previous = self.node_effects(node_id);
        for effect in previous.iter() {
            self.texture_index.remove_effect(
                node_id,
                effect.config.kind(),
                self.effect_texture_ids_storage
                    .get(effect.instance.textures),
            );
        }
        previous.release_replaced_arguments(
            replacement,
            &mut self.effect_parameters_storage,
            &mut self.effect_texture_ids_storage,
        );
        if self.content_captures.remove(&node_id).is_some() {
            self.effect_damage
                .remove(EffectDamageKind::Content, node_id);
        }
        if self.backdrop_effects.remove(&node_id).is_some() {
            self.effect_damage
                .remove(EffectDamageKind::Backdrop, node_id);
        }
        if let Some(mask) = self.shape_mask_effects.remove(&node_id) {
            self.detached_mask_effect_keys
                .extend(mask.texture_cache_key());
        }
    }

    pub(super) fn update_shape_effect_bindings(
        &mut self,
        node_id: usize,
        kind: EffectAttachmentKind,
        previous: Option<EffectArgumentHandle<TextureId>>,
        texture_ids: &[TextureId],
    ) -> EffectArgumentHandle<TextureId> {
        self.set_shape_effect_source(node_id, kind, None);
        let previous_ids = previous
            .map(|textures| self.effect_texture_ids_storage.get(textures))
            .unwrap_or_default();
        let ids_changed =
            self.texture_index
                .replace_effect(node_id, kind, previous_ids, texture_ids);
        match previous {
            Some(handle) if !ids_changed => handle,
            Some(handle) => self
                .effect_texture_ids_storage
                .overwrite(handle, texture_ids),
            None => self.effect_texture_ids_storage.store(texture_ids),
        }
    }

    pub(super) fn remove_shape_effect_bindings(
        &mut self,
        node_id: usize,
        kind: EffectAttachmentKind,
        parameters: EffectArgumentHandle<u8>,
        textures: EffectArgumentHandle<TextureId>,
    ) {
        release_effect_arguments(
            node_id,
            kind,
            parameters,
            textures,
            &mut self.texture_index,
            &mut self.effect_parameters_storage,
            &mut self.effect_texture_ids_storage,
        );
        self.set_shape_effect_source(node_id, kind, None);
    }

    /// A detached binding can still be shared by another mask.
    pub(crate) fn drain_unused_mask_keys_into(
        &mut self,
        output: &mut Vec<MaskEffectOutputCacheKey>,
    ) {
        if self.detached_mask_effect_keys.is_empty() {
            return;
        }
        for key in self
            .shape_mask_effects
            .values()
            .filter_map(ShapeMaskEffectInstance::texture_cache_key)
        {
            self.detached_mask_effect_keys.remove(&key);
            if self.detached_mask_effect_keys.is_empty() {
                return;
            }
        }
        output.extend(self.detached_mask_effect_keys.drain());
    }

    pub(crate) fn node_effects(&self, node_id: usize) -> EffectAttachments {
        if let Some(DrawTreeNode::Group(group)) = self.draw_tree.get(node_id) {
            return group.effects;
        }
        let sources = match self.draw_tree.get(node_id) {
            Some(DrawTreeNode::CachedShape(shape)) => shape.inherited_effect_sources,
            _ => GroupEffectSources::default(),
        };
        EffectAttachments {
            subtree: self
                .content_captures
                .get(&node_id)
                .and_then(|capture| capture.effect)
                .map(|effect| EffectAttachment {
                    instance: EffectInstance {
                        effect_id: effect.effect_id,
                        parameters: effect.parameters,
                        textures: effect.textures,
                    },
                    config: EffectConfig::Subtree(effect.config),
                    source_group_id: sources.subtree,
                }),
            backdrop: self
                .backdrop_effects
                .get(&node_id)
                .map(|effect| EffectAttachment {
                    instance: effect.effect,
                    config: EffectConfig::Backdrop(effect.config),
                    source_group_id: sources.backdrop,
                }),
            shape_mask: self
                .shape_mask_effects
                .get(&node_id)
                .map(|effect| EffectAttachment {
                    instance: EffectInstance {
                        effect_id: effect.effect_id,
                        parameters: effect.parameters,
                        textures: effect.textures,
                    },
                    config: EffectConfig::ShapeMask(effect.config),
                    source_group_id: sources.shape_mask,
                }),
        }
    }
}
