use super::argument_storage::{
    EffectArgumentHandle, EffectParameterStorage, EffectTextureIdsStorage,
};
use super::{BackdropEffectInstance, ShapeMaskEffectInstance};
use crate::core::{EffectId, TextureId, UnsignedPhysicalRect};
use crate::render_backend::MaskEffectOutputCacheKey;
use crate::scene_state::content_captures::ContentCaptureData;
use crate::scene_state::texture_index::TextureIndex;
use crate::scene_state::SceneState;
use ahash::HashMap;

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
}

impl SceneState {
    pub(super) fn update_shape_effect_bindings(
        &mut self,
        node_id: usize,
        kind: EffectAttachmentKind,
        previous: Option<EffectArgumentHandle<TextureId>>,
        texture_ids: &[TextureId],
    ) -> EffectArgumentHandle<TextureId> {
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
}
