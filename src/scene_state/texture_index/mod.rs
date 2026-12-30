use super::effects::EffectAttachmentKind;
use super::types::DrawTreeNode;
use super::SceneState;
use crate::core::{ShapeInstance, ShapeTextureFitMode, TextureId};
use ahash::{HashMap, HashSet};
use smallvec::SmallVec;
use std::collections::hash_map::Entry;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TextureUpdateTarget {
    ShapePaint(usize),
    EffectOutput {
        node_id: usize,
        kind: EffectAttachmentKind,
    },
}

enum TextureUsers {
    // Keep the map entry when its only user is temporarily removed during replacement.
    Inline(Option<TextureUpdateTarget>),
    Shared(HashSet<TextureUpdateTarget>),
}

impl TextureUsers {
    fn insert(&mut self, target: TextureUpdateTarget) {
        match self {
            Self::Inline(Some(first)) if *first != target => {
                *self = Self::Shared([*first, target].into_iter().collect());
            }
            Self::Inline(user) => *user = Some(target),
            Self::Shared(users) => {
                users.insert(target);
            }
        }
    }

    fn remove(&mut self, target: TextureUpdateTarget) {
        match self {
            Self::Inline(user) => {
                if *user == Some(target) {
                    *user = None;
                }
            }
            Self::Shared(users) => {
                users.remove(&target);
            }
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Inline(user) => user.is_none(),
            Self::Shared(users) => users.is_empty(),
        }
    }
}

fn paint_texture_ids(node: &DrawTreeNode) -> SmallVec<[TextureId; 2]> {
    let mut texture_ids = SmallVec::new();
    if let DrawTreeNode::CachedShape(shape) = node {
        for texture_id in shape
            .instance
            .textures
            .iter()
            .filter_map(|texture| texture.texture_id)
        {
            if !texture_ids.contains(&texture_id) {
                texture_ids.push(texture_id);
            }
        }
    }
    texture_ids
}

#[derive(Default)]
pub(super) struct TextureIndex {
    uses_by_texture: HashMap<TextureId, TextureUsers>,
    // Effect attachments already own their ordered texture IDs.
    paint_textures_by_shape: HashMap<usize, SmallVec<[TextureId; 2]>>,
}

impl TextureIndex {
    pub(super) fn clear_caches(&mut self) {
        for uses in self.uses_by_texture.values_mut() {
            if let TextureUsers::Shared(users) = uses {
                users.shrink_to_fit();
            }
        }
        self.uses_by_texture.shrink_to_fit();
        self.paint_textures_by_shape.shrink_to_fit();
    }

    pub(super) fn uses(
        &self,
        texture_id: TextureId,
    ) -> impl Iterator<Item = TextureUpdateTarget> + '_ {
        let (single, shared) = match self.uses_by_texture.get(&texture_id) {
            Some(TextureUsers::Inline(user)) => (user.as_ref(), Default::default()),
            Some(TextureUsers::Shared(users)) => (None, users.iter()),
            None => Default::default(),
        };
        single.into_iter().chain(shared).copied()
    }

    fn insert(&mut self, usage: TextureUpdateTarget, texture_ids: &[TextureId]) {
        for &texture_id in texture_ids {
            self.uses_by_texture
                .entry(texture_id)
                .and_modify(|users| users.insert(usage))
                .or_insert(TextureUsers::Inline(Some(usage)));
        }
    }

    fn remove(&mut self, usage: TextureUpdateTarget, texture_ids: &[TextureId]) {
        for &texture_id in texture_ids {
            if let Entry::Occupied(mut entry) = self.uses_by_texture.entry(texture_id) {
                let uses = entry.get_mut();
                uses.remove(usage);
                if uses.is_empty() {
                    entry.remove();
                }
            }
        }
    }

    pub(super) fn replace_paint(&mut self, shape_id: usize, node: &DrawTreeNode) {
        let texture_ids = paint_texture_ids(node);
        if self.paint_textures_by_shape.get(&shape_id) == Some(&texture_ids) {
            return;
        }
        self.remove_paint(shape_id);
        if texture_ids.is_empty() {
            return;
        }
        self.insert(TextureUpdateTarget::ShapePaint(shape_id), &texture_ids);
        self.paint_textures_by_shape.insert(shape_id, texture_ids);
    }

    pub(super) fn remove_paint(&mut self, shape_id: usize) {
        if let Some(texture_ids) = self.paint_textures_by_shape.remove(&shape_id) {
            self.remove(TextureUpdateTarget::ShapePaint(shape_id), &texture_ids);
        }
    }

    pub(super) fn replace_effect(
        &mut self,
        node_id: usize,
        kind: EffectAttachmentKind,
        previous: &[TextureId],
        current: &[TextureId],
    ) -> bool {
        if previous == current {
            return false;
        }
        let usage = TextureUpdateTarget::EffectOutput { node_id, kind };
        // Defer empty-set removal so reordered IDs reuse their own allocations.
        for texture_id in previous {
            if let Some(uses) = self.uses_by_texture.get_mut(texture_id) {
                uses.remove(usage);
            }
        }
        self.insert(usage, current);
        for &texture_id in previous {
            if let Entry::Occupied(entry) = self.uses_by_texture.entry(texture_id) {
                if entry.get().is_empty() {
                    entry.remove();
                }
            }
        }
        true
    }

    pub(super) fn remove_effect(
        &mut self,
        node_id: usize,
        kind: EffectAttachmentKind,
        texture_ids: &[TextureId],
    ) {
        self.remove(
            TextureUpdateTarget::EffectOutput { node_id, kind },
            texture_ids,
        );
    }
}

impl SceneState {
    pub(crate) fn update_texture_index(&mut self, id: usize) {
        self.texture_index
            .replace_paint(id, self.draw_tree.get_unchecked(id));
    }

    pub(crate) fn shapes_with_original_size_textures(
        &self,
    ) -> impl Iterator<Item = (usize, &ShapeInstance)> {
        self.texture_index
            .paint_textures_by_shape
            .keys()
            .filter_map(|&shape_id| {
                let shape = self
                    .shape(shape_id)
                    .expect("paint textures belong to shape nodes");
                let has_original_size_texture = shape.textures.iter().any(|texture| {
                    texture.texture_id.is_some()
                        && texture.fit_mode == ShapeTextureFitMode::OriginalSize
                });
                has_original_size_texture.then_some((shape_id, shape))
            })
    }
}

#[cfg(test)]
mod tests;
