use super::argument_storage::{
    EffectArgumentHandle, EffectParameterStorage, EffectTextureIdsStorage,
};
use super::{
    validate_backdrop_config, validate_shape_mask_effect_config, BackdropEffectInstance,
    ShapeMaskEffectInstance,
};
use crate::core::effect::{BackdropEffectConfig, ContentEffectConfig, ShapeMaskEffectConfig};
use crate::core::UnsignedPhysicalRect;
use crate::render_backend::MaskEffectOutputCacheKey;
use crate::scene_state::content_groups::ContentGroup;
use crate::scene_state::effect_damage::EffectDamageKind;
use crate::scene_state::texture_index::TextureIndex;
use crate::scene_state::types::{DrawTreeNode, GroupEffectSources};
use crate::scene_state::{SceneError, SceneState};
use ahash::HashMap;
use easy_tree::Tree;

/// Arguments shared by content and backdrop effect attachments.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectInstance {
    /// The loaded effect's ID.
    pub effect_id: u64,
    pub parameters: EffectArgumentHandle<u8>,
    pub textures: EffectArgumentHandle<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EffectAttachmentKind {
    Content,
    Backdrop,
    ShapeMask,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum EffectConfig {
    Content(ContentEffectConfig),
    Backdrop(BackdropEffectConfig),
    ShapeMask(ShapeMaskEffectConfig),
}

impl EffectConfig {
    pub(crate) fn kind(self) -> EffectAttachmentKind {
        match self {
            Self::Content(_) => EffectAttachmentKind::Content,
            Self::Backdrop(_) => EffectAttachmentKind::Backdrop,
            Self::ShapeMask(_) => EffectAttachmentKind::ShapeMask,
        }
    }

    pub(crate) fn validate(self) -> Result<(), SceneError> {
        match self {
            Self::Content(config) if !config.is_valid() => Err(SceneError::InvalidParams(
                "invalid content effect config".to_string(),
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
    pub content: Option<EffectAttachment>,
    pub backdrop: Option<EffectAttachment>,
    pub shape_mask: Option<EffectAttachment>,
}

impl EffectAttachments {
    pub(crate) fn get(&self, kind: EffectAttachmentKind) -> Option<EffectAttachment> {
        match kind {
            EffectAttachmentKind::Content => self.content,
            EffectAttachmentKind::Backdrop => self.backdrop,
            EffectAttachmentKind::ShapeMask => self.shape_mask,
        }
    }

    pub(crate) fn get_mut(&mut self, kind: EffectAttachmentKind) -> &mut Option<EffectAttachment> {
        match kind {
            EffectAttachmentKind::Content => &mut self.content,
            EffectAttachmentKind::Backdrop => &mut self.backdrop,
            EffectAttachmentKind::ShapeMask => &mut self.shape_mask,
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &EffectAttachment> {
        self.content
            .iter()
            .chain(self.backdrop.iter())
            .chain(self.shape_mask.iter())
    }

    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = &mut EffectAttachment> {
        self.content
            .iter_mut()
            .chain(self.backdrop.iter_mut())
            .chain(self.shape_mask.iter_mut())
    }

    pub(crate) fn for_group_members(mut self, group_id: usize) -> Self {
        for effect in self.iter_mut() {
            effect.source_group_id.get_or_insert(group_id);
        }
        self
    }

    pub(crate) fn inherit_from(&mut self, parent: Self) {
        self.content = self.content.or(parent.content);
        self.backdrop = self.backdrop.or(parent.backdrop);
        self.shape_mask = self.shape_mask.or(parent.shape_mask);
    }

    pub(crate) fn remove_inherited(&mut self) {
        for effect in [&mut self.content, &mut self.backdrop, &mut self.shape_mask] {
            if effect.is_some_and(|effect| effect.source_group_id.is_some()) {
                *effect = None;
            }
        }
    }

    pub(super) fn remove_effect(
        &mut self,
        effect_id: u64,
        parameters_storage: &mut EffectParameterStorage,
        texture_ids_storage: &mut EffectTextureIdsStorage,
    ) {
        for attachment in [&mut self.content, &mut self.backdrop, &mut self.shape_mask] {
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
    textures: EffectArgumentHandle<u64>,
    texture_index: &mut TextureIndex,
    parameters_storage: &mut EffectParameterStorage,
    texture_ids_storage: &mut EffectTextureIdsStorage,
) {
    texture_index.remove_effect(node_id, kind, texture_ids_storage.get(textures));
    parameters_storage.release(parameters);
    texture_ids_storage.release(textures);
}

pub(super) fn attachment_arguments_mut<'scene>(
    content_groups: &'scene mut HashMap<usize, ContentGroup>,
    backdrop_effects: &'scene mut HashMap<usize, BackdropEffectInstance>,
    shape_mask_effects: &'scene mut HashMap<usize, ShapeMaskEffectInstance>,
    draw_tree: &'scene mut Tree<DrawTreeNode>,
) -> impl Iterator<
    Item = (
        &'scene mut EffectArgumentHandle<u8>,
        &'scene mut EffectArgumentHandle<u64>,
    ),
> {
    content_groups
        .values_mut()
        .filter_map(|group| group.effect.as_mut())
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
        if self.content_groups.remove(&node_id).is_some() {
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
        previous: Option<EffectArgumentHandle<u64>>,
        texture_ids: &[u64],
    ) -> EffectArgumentHandle<u64> {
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
        textures: EffectArgumentHandle<u64>,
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
            content: self
                .content_groups
                .get(&node_id)
                .and_then(|group| group.effect)
                .map(|effect| EffectAttachment {
                    instance: EffectInstance {
                        effect_id: effect.effect_id,
                        parameters: effect.parameters,
                        textures: effect.textures,
                    },
                    config: EffectConfig::Content(effect.config),
                    source_group_id: sources.content,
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
