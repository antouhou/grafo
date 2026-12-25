use super::draw_commands::{DrawCommand, NodeTarget};
use super::{DrawCommandError, Scene};
use crate::core::{
    geometry, BundleDrawOptions, Color, GroupDrawCommandOptions, MathRect, NodeId,
    ShapeDrawOptions, ShapeTextureOptions, Size, TextSource, TransformInstance,
};
use crate::render_backend::RenderBackend;
use crate::scene_state::paint::GroupFill;
use crate::scene_state::text::{GlyphHandle, LoadedGlyph};
use crate::scene_state::types::GroupDrawData;

impl<B: RenderBackend> Scene<B> {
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
            NodeTarget::Replace { node_id } => Some(node_id.0),
        };
        let mut ancestor = match *target {
            NodeTarget::Insert { parent } => parent.map(|id| id.0),
            NodeTarget::Replace { node_id } => Some(node_id.0),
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
        group_id: NodeId,
        source: &mut impl TextSource,
        options: ShapeDrawOptions,
    ) -> Result<(), DrawCommandError<B::Error>> {
        while let Some(glyph) = source.next_glyph() {
            let Some(LoadedGlyph { cache_key, handle }) =
                self.state
                    .load_glyph(source, &glyph.key, self.backend.texture_manager())?
            else {
                continue;
            };
            let offset = TransformInstance::translation(glyph.position.0, glyph.position.1);
            let transform = options
                .compositing
                .transform
                .map_or(offset, |transform| offset.then(&transform));
            let target = NodeTarget::Insert {
                parent: Some(group_id),
            };
            let result = match handle {
                GlyphHandle::Outline(shape_handle) => self.queue_draw_command(
                    target,
                    DrawCommand::CachedShape {
                        shape: shape_handle,
                        options: options.clone().transform(transform),
                    },
                ),
                GlyphHandle::Colr(bundle_handle) => {
                    // Internal glyph clips must survive caller child-clipping options
                    self.queue_prepared_bundle(
                        target,
                        bundle_handle,
                        BundleDrawOptions::new()
                            .blend_mode(options.compositing.blend_mode)
                            .transform(transform),
                    )
                }
                GlyphHandle::Bitmap(bitmap) => self.queue_draw_command(
                    target,
                    DrawCommand::CachedShape {
                        shape: bitmap.shape,
                        options: ShapeDrawOptions::new()
                            .compositing(options.compositing.clone())
                            .transform(transform)
                            .color(Color::TRANSPARENT)
                            .background_texture(ShapeTextureOptions::new(bitmap.texture_id)),
                    },
                ),
            };
            let glyph_node_id = match result {
                Ok(glyph_id) => glyph_id.0,
                Err(error) => {
                    self.state.release_glyph(cache_key);
                    return Err(error);
                }
            };
            let glyph_owner = self
                .state
                .bundle_group(glyph_node_id)
                .unwrap_or(glyph_node_id);
            self.state.register_text_glyph(glyph_owner, cache_key);
        }
        Ok(())
    }

    pub(super) fn queue_text(
        &mut self,
        target: NodeTarget,
        mut source: impl TextSource,
        mut options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.validate_draw_target(&target)?;
        options.paint.background_texture.validate()?;
        options.paint.foreground_texture.validate()?;
        let group = GroupDrawData {
            fill: GroupFill::new(GroupDrawCommandOptions {
                fill: options.paint.fill.take(),
                paint_to_scene_transform: options.compositing.transform,
                ..Default::default()
            })?,
            ..Default::default()
        };
        source.set_visible_bounds(self.text_visible_bounds(&target, options.compositing.transform));
        self.queue_generated_group(target, group, |scene, root| {
            scene.queue_glyphs(root, &mut source, options)
        })
    }
}

#[cfg(all(test, feature = "cosmic-text"))]
mod tests;
