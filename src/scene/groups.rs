use super::draw_commands::NodeTarget;
use super::{DrawCommandError, EffectError, Scene};
use crate::commands::ShapeDrawId;
use crate::core::effect::ShapeMaskEffectBounds;
use crate::core::{EffectId, NodeId, TextureId};
use crate::render_backend::RenderBackend;
use crate::scene_state::effects::{
    EffectAttachment, EffectAttachmentKind, EffectAttachments, EffectConfig,
};
use crate::scene_state::types::{DrawTreeNode, GroupDrawData};
use crate::scene_state::{SceneError, SCENE_ROOT};
use std::mem;

pub(super) struct PendingMemberEffectAttachment {
    node_id: usize,
    attachment: EffectAttachment,
}

#[derive(Default)]
pub(super) struct GroupEffectScratch {
    members: Vec<usize>,
    pending_member_effects: Vec<PendingMemberEffectAttachment>,
    pub(super) parameters: Vec<u8>,
    pub(super) texture_ids: Vec<TextureId>,
    pub(super) removed_effects: Vec<(usize, EffectAttachmentKind)>,
}

impl GroupEffectScratch {
    pub(super) fn clear_caches(&mut self) {
        *self = Self::default();
    }
}

impl<B: RenderBackend> Scene<B> {
    pub(super) fn remove_generated_children(&mut self, root: usize) {
        let mut removed = mem::take(&mut self.group_child_ids_to_remove);
        removed.extend(
            self.state
                .draw_tree
                .children(root)
                .iter()
                .copied()
                .filter(|&id| self.state.is_generated_child(id)),
        );
        self.remove_queued_subtrees(removed.iter().copied(), |_| {});
        removed.clear();
        self.group_child_ids_to_remove = removed;
    }

    /// The target must be validated. Population may only append new children.
    pub(super) fn queue_generated_group(
        &mut self,
        target: NodeTarget,
        group: GroupDrawData,
        populate: impl FnOnce(&mut Self, NodeId) -> Result<(), DrawCommandError<B::Error>>,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        let previous_dirty = self.dirty_bounds;
        let (root, previous) = match target {
            NodeTarget::Insert { parent } => (
                self.state.insert_node(
                    DrawTreeNode::Group(group),
                    parent.map(|id| id.0),
                    self.backend.maximum_texture_dimension(),
                ),
                None,
            ),
            NodeTarget::Replace { node_id } => (
                node_id.0,
                Some(self.state.stage_generated_group(node_id.0, group)),
            ),
        };
        let previous_child_count = self.state.draw_tree.children(root).len();
        let result = populate(self, NodeId(root));
        if let Some(previous) = previous {
            let staged = self
                .state
                .draw_tree
                .replace(root, previous)
                .expect("the generated group is still present");
            let (old, new) = self
                .state
                .draw_tree
                .children(root)
                .split_at(previous_child_count);
            let mut removed = mem::take(&mut self.group_child_ids_to_remove);
            removed.extend_from_slice(if result.is_ok() { old } else { new });
            self.remove_queued_subtrees(removed.iter().copied(), |_| {});
            removed.clear();
            self.group_child_ids_to_remove = removed;
            if result.is_ok() {
                self.backend.unregister_shapes(&[ShapeDrawId(root)]);
                self.replace_node(root, staged, None);
            }
        } else if result.is_err() {
            self.remove_queued_subtrees([root], |_| {});
        }
        if let Err(error) = result {
            self.dirty_bounds = previous_dirty;
            return Err(error);
        }
        Ok(NodeId(root))
    }

    fn collect_member_effect_attachments(
        &self,
        node_id: usize,
        effects: EffectAttachments,
        members: &mut Vec<usize>,
        pending: &mut Vec<PendingMemberEffectAttachment>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        for &attachment in effects.iter() {
            self.backend
                .validate_effect_arguments(
                    attachment.instance.effect_id,
                    self.effect_parameters(&attachment),
                    self.effect_texture_ids(&attachment),
                )
                .map_err(DrawCommandError::Backend)?;
            let kind = attachment.config.kind();
            self.state
                .collect_surviving_group_members(node_id, kind, members);
            for &member_id in members.iter() {
                if self
                    .state
                    .node_effects(member_id)
                    .get(kind)
                    .is_some_and(|effect| effect.source_group_id.is_none())
                {
                    continue;
                }
                if let EffectConfig::ShapeMask(config) = attachment.config {
                    let shape = self.state.shape(member_id)?;
                    ShapeMaskEffectBounds::new(
                        shape.local_bounds(),
                        config,
                        shape.transform,
                        self.state.viewport().scale_factor,
                    )
                    .ok_or(SceneError::InvalidShapeMaskEffectBounds(NodeId(member_id)))?;
                }
                pending.push(PendingMemberEffectAttachment {
                    node_id: member_id,
                    attachment,
                });
            }
        }
        Ok(())
    }

    fn discard_member_effects(&mut self, mut pending: Vec<PendingMemberEffectAttachment>) {
        pending.clear();
        self.group_effect_scratch.pending_member_effects = pending;
    }

    pub(super) fn prepare_inherited_member_effects(
        &mut self,
        node_id: usize,
        effects: EffectAttachments,
    ) -> Result<Vec<PendingMemberEffectAttachment>, DrawCommandError<B::Error>> {
        let mut scratch = mem::take(&mut self.group_effect_scratch);
        let mut pending = mem::take(&mut scratch.pending_member_effects);
        let result = self.collect_member_effect_attachments(
            node_id,
            effects,
            &mut scratch.members,
            &mut pending,
        );
        scratch.members.clear();
        self.group_effect_scratch = scratch;
        if let Err(error) = result {
            self.discard_member_effects(pending);
            return Err(error);
        }
        Ok(pending)
    }

    pub(super) fn apply_member_effects(
        &mut self,
        pending: Vec<PendingMemberEffectAttachment>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let result = pending.iter().try_for_each(|member| {
            let mut effects = EffectAttachments::default();
            *effects.get_mut(member.attachment.config.kind()) = Some(member.attachment);
            self.apply_effects(member.node_id, effects)
        });
        self.discard_member_effects(pending);
        result
    }

    fn set_group_member_effects(
        &mut self,
        group_id: usize,
        members: &[usize],
        effect_id: EffectId,
        params: &[u8],
        texture_ids: &[TextureId],
        config: EffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        if let EffectConfig::ShapeMask(config) = config {
            for &member_id in members {
                let shape = self.state.shape(member_id)?;
                ShapeMaskEffectBounds::new(
                    shape.local_bounds(),
                    config,
                    shape.transform,
                    self.state.viewport().scale_factor,
                )
                .ok_or(SceneError::InvalidShapeMaskEffectBounds(NodeId(member_id)))?;
            }
        }
        for &member_id in members {
            self.set_effect(NodeId(member_id), effect_id, params, texture_ids, config)?;
            self.state
                .set_shape_effect_source(member_id, config.kind(), Some(group_id));
        }
        Ok(())
    }

    pub(super) fn set_group_effect(
        &mut self,
        node_id: usize,
        effect_id: EffectId,
        params: &[u8],
        texture_ids: &[TextureId],
        config: EffectConfig,
    ) -> Result<(), EffectError<B::Error>> {
        self.backend
            .validate_effect_arguments(effect_id, params, texture_ids)
            .map_err(EffectError::Backend)?;
        config.validate()?;
        let mut scratch = mem::take(&mut self.group_effect_scratch);
        self.state
            .collect_group_members(node_id, config.kind(), &mut scratch.members);
        scratch.members.retain(|&member_id| {
            self.state
                .node_effects(member_id)
                .get(config.kind())
                .is_none_or(|effect| effect.source_group_id.is_some())
        });
        let result = self.set_group_member_effects(
            node_id,
            &scratch.members,
            effect_id,
            params,
            texture_ids,
            config,
        );
        scratch.members.clear();
        self.group_effect_scratch = scratch;
        result?;

        self.state
            .set_group_effect(node_id, effect_id, params, texture_ids, config);
        Ok(())
    }

    fn restore_group_effect(
        &mut self,
        node_id: usize,
        kind: EffectAttachmentKind,
        parameters: &mut Vec<u8>,
        texture_ids: &mut Vec<TextureId>,
    ) {
        if let Some(effect) = self.state.inherited_effects(node_id).get(kind) {
            if self
                .apply_stored_effect(node_id, effect, parameters, texture_ids)
                .is_err()
            {
                tracing::warn!(
                    node_id,
                    effect_id = effect.instance.effect_id.0,
                    "Could not restore inherited group effect"
                );
            }
        }
    }

    pub(super) fn remove_group_effect(&mut self, node_id: usize, kind: EffectAttachmentKind) {
        if node_id == SCENE_ROOT || !self.state.remove_group_effect(node_id, kind) {
            return;
        }
        let mut scratch = mem::take(&mut self.group_effect_scratch);
        self.state
            .collect_group_members(node_id, kind, &mut scratch.members);
        scratch.members.retain(|&member_id| {
            self.state
                .node_effects(member_id)
                .get(kind)
                .is_some_and(|effect| effect.source_group_id == Some(node_id))
        });
        for &member_id in &scratch.members {
            match kind {
                EffectAttachmentKind::Subtree => self.remove_subtree_effect(NodeId(member_id)),
                EffectAttachmentKind::Backdrop => self.remove_backdrop_effect(NodeId(member_id)),
                EffectAttachmentKind::ShapeMask => self.remove_shape_mask_effect(NodeId(member_id)),
            }
            self.restore_group_effect(
                member_id,
                kind,
                &mut scratch.parameters,
                &mut scratch.texture_ids,
            );
        }
        scratch.members.clear();
        scratch.parameters.clear();
        scratch.texture_ids.clear();
        self.group_effect_scratch = scratch;
    }

    pub(super) fn restore_inherited_effects_after_detachment(&mut self) {
        let mut scratch = mem::take(&mut self.group_effect_scratch);
        for &(node_id, kind) in &scratch.removed_effects {
            self.restore_group_effect(
                node_id,
                kind,
                &mut scratch.parameters,
                &mut scratch.texture_ids,
            );
        }
        scratch.removed_effects.clear();
        scratch.parameters.clear();
        scratch.texture_ids.clear();
        self.group_effect_scratch = scratch;
    }

    pub(super) fn remove_inherited_member_effects(&mut self, node_id: usize) {
        let mut scratch = mem::take(&mut self.group_effect_scratch);
        for kind in [
            EffectAttachmentKind::Subtree,
            EffectAttachmentKind::Backdrop,
            EffectAttachmentKind::ShapeMask,
        ] {
            self.state
                .collect_group_members(node_id, kind, &mut scratch.members);
            for &member_id in &scratch.members {
                let is_inherited = self
                    .state
                    .node_effects(member_id)
                    .get(kind)
                    .is_some_and(|effect| effect.source_group_id.is_some());
                if is_inherited {
                    match kind {
                        EffectAttachmentKind::Subtree => {
                            self.remove_subtree_effect(NodeId(member_id))
                        }
                        EffectAttachmentKind::Backdrop => {
                            self.remove_backdrop_effect(NodeId(member_id))
                        }
                        EffectAttachmentKind::ShapeMask => {
                            self.remove_shape_mask_effect(NodeId(member_id))
                        }
                    }
                }
            }
        }
        scratch.members.clear();
        self.group_effect_scratch = scratch;
    }
}
