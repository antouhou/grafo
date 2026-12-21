use super::draw_commands::{DrawCommand, NodeTarget};
use super::{DrawCommandError, Scene};
use crate::core::{
    geometry, BundleDrawOptions, GlyphBitmap, GlyphBitmapFormat, GroupDrawCommandOptions, MathRect,
    Shape, ShapeDrawOptions, Size, TextSource, TransformInstance,
};
use crate::render_backend::texture_manager::{
    AlphaMode, RgbEncoding, TextureManager, TextureMipmaps, TexturePixelFormat, TexturePixelLayout,
    TextureStorageFormat,
};
use crate::render_backend::RenderBackend;
use crate::scene_state::paint::GroupFill;
use crate::scene_state::text::{BitmapGlyphHandle, GlyphHandle, LoadedGlyph};
use crate::scene_state::types::GroupDrawData;
use crate::scene_state::SceneError;
use lyon::tessellation::GeometryBuilderError;

impl<B: RenderBackend> Scene<B> {
    #[allow(dead_code)]
    pub(in crate::scene) fn load_bitmap_glyph(
        &mut self,
        bitmap: GlyphBitmap<'_>,
        cache_key: u64,
    ) -> Result<Option<BitmapGlyphHandle>, DrawCommandError<B::Error>> {
        let (format, alpha) = match bitmap.format {
            GlyphBitmapFormat::Rgba8 => (
                TexturePixelFormat::Rgba8,
                AlphaMode::PremultipliedInLinearSpace,
            ),
            GlyphBitmapFormat::Bgra8 => (
                TexturePixelFormat::Bgra8,
                AlphaMode::PremultipliedInEncodedSpace,
            ),
            GlyphBitmapFormat::Alpha8 => {
                // TODO: Upload alpha-only glyph bitmaps.
                return Ok(None);
            }
        };
        let [(left, top), (right, bottom)] = bitmap.bounds;
        if ![left, top, right, bottom]
            .iter()
            .all(|value| value.is_finite())
            || ![right - left, bottom - top]
                .iter()
                .all(|&size| size.is_finite() && size > 0.0)
        {
            return Err(
                SceneError::Tessellation(GeometryBuilderError::InvalidVertex.into()).into(),
            );
        }
        let pixels = TexturePixelLayout {
            size: bitmap.pixel_size,
            bytes_per_row: (bitmap.pixel_size.0 as usize).saturating_mul(format.bytes_per_pixel()),
            format,
            encoding: RgbEncoding::Srgb,
            alpha,
        }
        .pixels(bitmap.pixels);
        let shape = self.state.tessellate(&Shape::rect(bitmap.bounds), None)?;
        self.texture_manager()
            .allocate_texture_with_pixels(
                cache_key,
                TextureStorageFormat::Rgba8Srgb,
                TextureMipmaps::None,
                pixels,
            )
            .map_err(DrawCommandError::Backend)?;
        Ok(Some(BitmapGlyphHandle {
            shape,
            texture_id: cache_key,
        }))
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
            let Some(LoadedGlyph { cache_key, handle }) =
                self.state.load_glyph(source, &glyph.key)?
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
            };
            let glyph_node_id = match result {
                Ok(glyph_id) => glyph_id,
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
        mut options: ShapeDrawOptions,
    ) -> Result<usize, DrawCommandError<B::Error>> {
        self.validate_draw_target(&target)?;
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
