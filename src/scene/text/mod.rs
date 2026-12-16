use super::draw_commands::NodeTarget;
use super::{DrawCommandError, Scene};
use crate::core::{
    geometry, GroupDrawCommandOptions, MathRect, ShapeDrawOptions, Size, TextSource,
    TransformInstance,
};
use crate::render_backend::RenderBackend;
use crate::scene_state::paint::GroupFill;
use crate::scene_state::types::GroupDrawData;
use std::mem;

#[derive(Default)]
pub(super) struct TextScratch {
    child_ids_to_remove: Vec<usize>,
}

impl TextScratch {
    pub(super) fn clear_caches(&mut self) {
        *self = Self::default();
    }
}

impl<B: RenderBackend> Scene<B> {
    pub(super) fn remove_text_glyphs(&mut self, node_id: usize) {
        let mut glyph_ids = mem::take(&mut self.text_scratch.child_ids_to_remove);
        glyph_ids.extend(
            self.state
                .draw_tree
                .children(node_id)
                .iter()
                .copied()
                .filter(|&id| self.state.is_text_glyph(id)),
        );
        self.remove_subtrees(glyph_ids.iter().copied(), |_| {});
        glyph_ids.clear();
        self.text_scratch.child_ids_to_remove = glyph_ids;
    }

    fn text_visible_bounds(
        &self,
        target: &NodeTarget,
        transform: Option<TransformInstance>,
    ) -> Option<MathRect> {
        let viewport = self.state.viewport();
        let scale = viewport.scale_factor as f32;
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let mut bounds = MathRect::from_size(Size::from(viewport.physical_size).to_f32()) / scale;
        let replaced = match *target {
            NodeTarget::Insert { .. } => None,
            NodeTarget::Replace { node_id } => Some(node_id),
        };
        let mut ancestor = match *target {
            NodeTarget::Insert { parent } => parent,
            NodeTarget::Replace { node_id } => Some(node_id),
        };
        // TODO: cache that, this is not good
        while let Some(node_id) = ancestor {
            let node = self.state.draw_tree.get(node_id)?;
            if Some(node_id) != replaced
                && node.has_child_clip()
                && node.logical_screen_bounds().is_finite()
            {
                bounds = bounds
                    .intersection(&node.logical_screen_bounds())
                    .unwrap_or_else(MathRect::zero);
            }
            ancestor = self.state.draw_tree.parent_index_unchecked(node_id);
        }
        if bounds.is_empty() {
            return Some(MathRect::zero());
        }
        // Keep geometry contributing antialiasing coverage along the boundary.
        let guard = (1.0 / viewport.scale_factor) as f32;
        geometry::logical_screen_rect_to_local_bounds(bounds.inflate(guard, guard), transform)
    }

    fn queue_glyphs(
        &mut self,
        group_id: usize,
        source: &mut impl TextSource,
        options: ShapeDrawOptions,
    ) -> Result<(), DrawCommandError<B::Error>> {
        while let Some(glyph) = source.next_glyph() {
            let Some(cache_key) = self.state.load_glyph(source, &glyph.key)? else {
                continue;
            };
            let offset = TransformInstance::translation(glyph.position.0, glyph.position.1);
            let transform = options
                .transform
                .map_or(offset, |transform| offset.then(&transform));
            let glyph_id = match self.add_cached_shape(
                cache_key,
                Some(group_id),
                options.clone().transform(transform),
            ) {
                Ok(glyph_id) => glyph_id,
                Err(error) => {
                    self.state.release_glyph(cache_key);
                    return Err(error);
                }
            };
            self.state.register_text_glyph(glyph_id);
        }
        Ok(())
    }

    pub(super) fn queue_text(
        &mut self,
        target: NodeTarget,
        mut source: impl TextSource,
        mut options: ShapeDrawOptions,
    ) -> Result<usize, DrawCommandError<B::Error>> {
        self.validate_draw_target(&target)?;
        let group = GroupDrawData {
            fill: GroupFill::new(GroupDrawCommandOptions {
                fill: options.fill.take(),
                paint_to_scene_transform: options.transform,
                ..Default::default()
            })?,
            ..Default::default()
        };
        source.set_visible_bounds(self.text_visible_bounds(&target, options.transform));
        self.queue_generated_group(target, group, |scene, root| {
            scene.queue_glyphs(root, &mut source, options)
        })
    }
}

#[cfg(all(test, feature = "cosmic-text"))]
mod tests;
