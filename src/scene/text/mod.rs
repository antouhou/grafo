use super::draw_commands::{DrawCommand, NodeTarget};
use super::{DrawCommandError, Scene};
use crate::core::{
    geometry, BundleDrawOptions, CachedShapeHandle, Color, MathRect, NodeId, PositionedGlyph,
    Shape, ShapeDrawOptions, ShapeTextureOptions, Size, TextSource, TransformInstance,
};
use crate::render_backend::RenderBackend;
use crate::scene_state::text::{GlyphHandle, LoadedGlyph};
use crate::scene_state::types::BundleKind;
use crate::scene_state::SceneError;

pub(super) fn glyph_transform(
    glyph_position: (f32, f32),
    text_area_placement: Option<TransformInstance>,
) -> TransformInstance {
    let glyph_offset = TransformInstance::translation(glyph_position.0, glyph_position.1);
    text_area_placement.map_or(glyph_offset, |transform| glyph_offset.then(&transform))
}

impl<B: RenderBackend> Scene<B> {
    pub(super) fn prepare_text_shape(
        &mut self,
        bounds: MathRect,
    ) -> Result<CachedShapeHandle, SceneError> {
        let rectangle = Shape::rect([bounds.min.into(), bounds.max.into()]);
        self.state.tessellate(&rectangle, None)
    }

    pub(super) fn text_visible_bounds(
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

    pub(super) fn insert_glyph(
        &mut self,
        root: NodeId,
        glyph: LoadedGlyph,
        position: (f32, f32),
        text_area_placement: Option<TransformInstance>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        let LoadedGlyph { cache_key, handle } = glyph;
        let transform = glyph_transform(position, text_area_placement);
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
        let glyph = PositionedGlyph {
            key: cache_key,
            position,
        };
        self.state.register_text_glyph(glyph_node_id, glyph);
        Ok(())
    }

    pub(super) fn queue_glyphs(
        &mut self,
        root: NodeId,
        source: &mut impl TextSource,
        text_area_placement: Option<TransformInstance>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        while let Some(glyph) = source.next_glyph() {
            let Some(loaded) =
                self.state
                    .load_glyph(source, &glyph.key, self.backend.texture_manager())?
            else {
                continue;
            };
            self.insert_glyph(root, loaded, glyph.position, text_area_placement)?;
        }
        Ok(())
    }

    pub(super) fn update_glyph_transforms(
        &mut self,
        root: NodeId,
        placement: Option<TransformInstance>,
    ) -> Result<(), DrawCommandError<B::Error>> {
        for index in 0..self.state.draw_tree.children(root.0).len() {
            let id = self.state.draw_tree.children(root.0)[index];
            let draw = self.state.shape_draw(id);
            let mut compositing = draw.compositing_options();
            compositing.transform = Some(glyph_transform(self.state.glyph_position(id), placement));
            if draw.bundle_kind.is_some() {
                self.update_bundle(
                    NodeId(id),
                    BundleDrawOptions::new().compositing(compositing),
                    true,
                )?;
            } else {
                let update = draw.compositing_update(compositing);
                self.update_draw_options(NodeId(id), update, None)?;
            }
        }
        Ok(())
    }

    pub(super) fn queue_text(
        &mut self,
        target: NodeTarget,
        mut source: impl TextSource,
        options: BundleDrawOptions,
        preserve_root: bool,
    ) -> Result<NodeId, DrawCommandError<B::Error>> {
        self.validate_draw_target(&target)?;
        let bounds = source.bounds().unwrap_or_else(MathRect::zero);
        let placement = options.compositing.transform;
        let visible = self.text_visible_bounds(&target, placement);
        let mut populate = |scene: &mut Self, root| {
            source.set_visible_bounds(visible);
            scene.queue_glyphs(root, &mut source, placement)
        };
        if let (NodeTarget::Replace { node_id }, true) = (&target, preserve_root) {
            let previous = self.state.shape(node_id.0)?.cached_shape.source();
            if previous.local_bounds() == bounds {
                self.replace_bundle_children(*node_id, |scene, root| {
                    populate(scene, root)?;
                    scene.update_bundle(root, options, false)
                })?;
                return Ok(*node_id);
            }
        }
        let shape = self.prepare_text_shape(bounds)?;
        self.queue_bundle_contents(
            target,
            BundleKind::Text,
            shape,
            options,
            preserve_root,
            populate,
        )
    }
}

#[cfg(all(test, feature = "cosmic-text"))]
mod tests;
