use super::draw_commands::{DrawCommand, NodeTarget};
use super::{DrawCommandError, Scene};
use crate::core::{
    geometry, BundleDrawOptions, Color, MathRect, NodeId, Shape, ShapeDrawOptions,
    ShapeTextureOptions, Size, TextSource, TransformInstance,
};
use crate::render_backend::RenderBackend;
use crate::scene_state::text::{GlyphHandle, LoadedGlyph};
use crate::scene_state::types::BundleKind;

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
                // A pending upload can expose glyphs outside the old clip.
                && !node.geometry_key().is_some_and(|key| self.state.has_pending_geometry(key))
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
        root: NodeId,
        source: &mut impl TextSource,
        placement: Option<TransformInstance>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        while let Some(glyph) = source.next_glyph() {
            let Some(LoadedGlyph { cache_key, handle }) =
                self.state
                    .load_glyph(source, &glyph.key, self.backend.texture_manager())?
            else {
                continue;
            };
            let offset = TransformInstance::translation(glyph.position.0, glyph.position.1);
            let transform = placement.map_or(offset, |transform| offset.then(&transform));
            let result = match handle {
                GlyphHandle::Outline(shape_handle) => self.insert_bundle_member(
                    root,
                    DrawCommand::CachedShape {
                        shape: shape_handle,
                        options: ShapeDrawOptions::new().transform(transform),
                    },
                ),
                GlyphHandle::Colr(bundle_handle) => self.queue_prepared_bundle(
                    NodeTarget::Insert { parent: Some(root) },
                    bundle_handle,
                    BundleDrawOptions::new().transform(transform),
                ),
                GlyphHandle::Bitmap(bitmap) => self.insert_bundle_member(
                    root,
                    DrawCommand::CachedShape {
                        shape: bitmap.shape,
                        options: ShapeDrawOptions::new()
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
            self.state.register_text_glyph(glyph_node_id, cache_key);
        }
        Ok(())
    }

    pub(super) fn queue_text(
        &mut self,
        target: NodeTarget,
        mut source: impl TextSource,
        options: BundleDrawOptions,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.validate_draw_target(&target)?;
        let bounds = source.bounds().unwrap_or_else(MathRect::zero);
        let rectangle = Shape::rect([bounds.min.into(), bounds.max.into()]);
        let shape = self.state.tessellate(&rectangle, None)?;
        let placement = options.compositing.transform;
        let visible = self.text_visible_bounds(&target, placement);
        self.queue_bundle_contents(target, BundleKind::Text, shape, options, |scene, root| {
            source.set_visible_bounds(visible);
            scene.queue_glyphs(root, &mut source, placement)
        })
    }
}

#[cfg(all(test, feature = "cosmic-text"))]
mod tests;
