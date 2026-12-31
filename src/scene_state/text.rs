use super::bundles::{clear_bundle_higher_lods, CachedBundleHandle};
use super::{SceneError, SceneState};
use crate::core::{
    colr, CachedShapeHandle, GeometryId, GlyphBitmap, GlyphBitmapFormat, GlyphContent,
    PositionedGlyph, Shape, TextSource, TextureId,
};
use crate::render_backend::texture_manager::{
    AlphaMode, RgbEncoding, TextureManager, TextureMipmaps, TextureStorageFormat,
    TextureUploadFormat, TextureUploadLayout,
};
use ahash::{HashMap, HashSet};
use lyon::path::PathEvent;
use lyon::tessellation::GeometryBuilderError;
use std::any;
use thiserror::Error;

#[derive(Debug, Error)]
pub(crate) enum GlyphLoadError<BackendError> {
    #[error(transparent)]
    Scene(#[from] SceneError),
    #[error("Glyph texture upload failed: {0}")]
    Backend(#[source] BackendError),
}

#[derive(Debug, Clone)]
pub(crate) struct BitmapGlyphHandle {
    pub(crate) shape: CachedShapeHandle,
    pub(crate) texture_id: TextureId,
}

#[derive(Clone)]
pub(crate) enum GlyphHandle {
    Outline(CachedShapeHandle),
    Colr(CachedBundleHandle),
    Bitmap(BitmapGlyphHandle),
}

#[derive(Clone)]
pub(crate) struct LoadedGlyph {
    pub(crate) cache_key: u64,
    pub(crate) handle: GlyphHandle,
}

struct GlyphCacheEntry {
    glyph_handle: LoadedGlyph,
    placement_count: usize,
}

#[derive(Default)]
pub(super) struct GlyphCache {
    entries: HashMap<u64, GlyphCacheEntry>,
    vector_glyphs_to_remove: HashSet<u64>,
    bitmap_glyphs_to_remove: HashSet<u64>,
    pub(super) scene_count: usize,
}

impl GlyphCache {
    fn remove_unused_bitmaps(&mut self) -> impl Iterator<Item = TextureId> + '_ {
        let entries = &mut self.entries;
        let pending_glyph_keys = if self.bitmap_glyphs_to_remove.is_empty() {
            None
        } else {
            Some(self.bitmap_glyphs_to_remove.drain())
        };
        pending_glyph_keys
            .into_iter()
            .flatten()
            .filter_map(|glyph_key| {
                let entry = entries.remove(&glyph_key)?;
                match entry.glyph_handle.handle {
                    GlyphHandle::Bitmap(bitmap_handle) => Some(bitmap_handle.texture_id),
                    _ => None,
                }
            })
    }

    fn remove_unused(&mut self) -> impl Iterator<Item = TextureId> + '_ {
        if !self.vector_glyphs_to_remove.is_empty() {
            for glyph_key in self.vector_glyphs_to_remove.drain() {
                self.entries.remove(&glyph_key);
            }
        }
        self.remove_unused_bitmaps()
    }

    pub(super) fn clear_caches(&mut self) -> Vec<TextureId> {
        let unused_texture_ids = self.remove_unused().collect();
        for entry in self.entries.values() {
            if let GlyphHandle::Outline(shape_handle) = &entry.glyph_handle.handle {
                shape_handle.clear_higher_lods();
            }
            if let GlyphHandle::Bitmap(bitmap_handle) = &entry.glyph_handle.handle {
                bitmap_handle.shape.clear_higher_lods();
            }
        }
        clear_bundle_higher_lods(self.entries.values().filter_map(|entry| {
            if let GlyphHandle::Colr(bundle_handle) = &entry.glyph_handle.handle {
                Some(bundle_handle)
            } else {
                None
            }
        }));
        self.entries.shrink_to_fit();
        self.vector_glyphs_to_remove.shrink_to_fit();
        self.bitmap_glyphs_to_remove.shrink_to_fit();
        unused_texture_ids
    }

    pub(super) fn release(&mut self, glyph_key: u64) {
        let Some(entry) = self.entries.get_mut(&glyph_key) else {
            return;
        };
        entry.placement_count -= 1;
        if entry.placement_count == 0 {
            if matches!(&entry.glyph_handle.handle, GlyphHandle::Bitmap(_)) {
                self.bitmap_glyphs_to_remove.insert(glyph_key);
            } else {
                self.vector_glyphs_to_remove.insert(glyph_key);
            }
        }
    }
}

impl SceneState {
    pub(crate) fn has_text_glyphs(&self) -> bool {
        !self.text_glyphs.is_empty()
    }

    pub(crate) fn glyph_position(&self, node_id: usize) -> (f32, f32) {
        self.text_glyphs[&node_id].position
    }

    pub(crate) fn register_text_glyph(&mut self, node_id: usize, glyph: PositionedGlyph<u64>) {
        self.text_glyphs.insert(node_id, glyph);
    }

    fn load_outline_glyph(
        &mut self,
        events: &[PathEvent],
        cache_key: u64,
    ) -> Result<Option<LoadedGlyph>, SceneError> {
        let shape_handle = CachedShapeHandle::from_fill_events(
            events,
            &mut self.shape_resources,
            GeometryId(cache_key),
        )?;
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        let entry = glyph_cache
            .entries
            .entry(cache_key)
            .or_insert(GlyphCacheEntry {
                glyph_handle: LoadedGlyph {
                    cache_key,
                    handle: GlyphHandle::Outline(shape_handle),
                },
                placement_count: 0,
            });
        if matches!(&entry.glyph_handle.handle, GlyphHandle::Outline(shape_handle) if !shape_handle.has_outline())
        {
            glyph_cache.vector_glyphs_to_remove.insert(cache_key);
            return Ok(None);
        }
        entry.placement_count += 1;
        let loaded_glyph = entry.glyph_handle.clone();
        glyph_cache.vector_glyphs_to_remove.remove(&cache_key);
        Ok(Some(loaded_glyph))
    }

    fn load_colr_glyph(
        &mut self,
        glyph: &colr::Glyph<'_>,
        cache_key: u64,
    ) -> Result<Option<LoadedGlyph>, SceneError> {
        let bundle = glyph.to_bundle()?;
        let bundle_handle = self.prepare_bundle(&bundle)?;
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        let entry = glyph_cache
            .entries
            .entry(cache_key)
            .or_insert(GlyphCacheEntry {
                glyph_handle: LoadedGlyph {
                    cache_key,
                    handle: GlyphHandle::Colr(bundle_handle),
                },
                placement_count: 0,
            });
        entry.placement_count += 1;
        let loaded_glyph = entry.glyph_handle.clone();
        glyph_cache.vector_glyphs_to_remove.remove(&cache_key);
        Ok(Some(loaded_glyph))
    }

    pub(crate) fn load_bitmap_glyph<Manager: TextureManager>(
        &mut self,
        bitmap: GlyphBitmap<'_>,
        cache_key: u64,
        texture_manager: &Manager,
    ) -> Result<Option<LoadedGlyph>, GlyphLoadError<Manager::Error>> {
        let (format, alpha) = match bitmap.format {
            GlyphBitmapFormat::Rgba8 => (
                TextureUploadFormat::Rgba8,
                AlphaMode::PremultipliedInLinearSpace,
            ),
            GlyphBitmapFormat::Bgra8 => (
                TextureUploadFormat::Bgra8,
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
        let pixels = TextureUploadLayout {
            size: bitmap.pixel_size,
            bytes_per_row: (bitmap.pixel_size.0 as usize).saturating_mul(format.bytes_per_pixel()),
            format,
            encoding: RgbEncoding::Srgb,
            alpha,
        }
        .pixels(bitmap.pixels);
        let shape = self.tessellate(&Shape::rect(bitmap.bounds), None)?;
        let texture_id = TextureId(cache_key);
        texture_manager
            .allocate_texture_with_pixels(
                texture_id,
                TextureStorageFormat::Rgba8Srgb,
                TextureMipmaps::None,
                pixels,
            )
            .map_err(GlyphLoadError::Backend)?;
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        let entry = glyph_cache
            .entries
            .entry(cache_key)
            .or_insert(GlyphCacheEntry {
                glyph_handle: LoadedGlyph {
                    cache_key,
                    handle: GlyphHandle::Bitmap(BitmapGlyphHandle { shape, texture_id }),
                },
                placement_count: 0,
            });
        entry.placement_count += 1;
        let loaded_glyph = entry.glyph_handle.clone();
        glyph_cache.bitmap_glyphs_to_remove.remove(&cache_key);
        Ok(Some(loaded_glyph))
    }

    pub(crate) fn load_glyph<Source: TextSource, Manager: TextureManager>(
        &mut self,
        source: &mut Source,
        key: &Source::GlyphKey,
        texture_manager: &Manager,
    ) -> Result<Option<LoadedGlyph>, GlyphLoadError<Manager::Error>> {
        let cache_key = self
            .context
            .glyph_hasher
            .hash_one((any::type_name::<Source::GlyphKey>(), key));
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        if let Some(entry) = glyph_cache.entries.get_mut(&cache_key) {
            if matches!(&entry.glyph_handle.handle, GlyphHandle::Outline(shape_handle) if !shape_handle.has_outline())
            {
                return Ok(None);
            }
            entry.placement_count += 1;
            let loaded_glyph = entry.glyph_handle.clone();
            if matches!(&loaded_glyph.handle, GlyphHandle::Bitmap(_)) {
                glyph_cache.bitmap_glyphs_to_remove.remove(&cache_key);
            } else {
                glyph_cache.vector_glyphs_to_remove.remove(&cache_key);
            }
            return Ok(Some(loaded_glyph));
        }
        drop(glyph_cache);
        match source.glyph_content(key) {
            Some(GlyphContent::Outline(events)) => Ok(self.load_outline_glyph(events, cache_key)?),
            Some(GlyphContent::Colr(glyph)) => Ok(self.load_colr_glyph(&glyph, cache_key)?),
            Some(GlyphContent::Bitmap(bitmap)) => {
                self.load_bitmap_glyph(bitmap, cache_key, texture_manager)
            }
            None => Ok(None),
        }
    }

    pub(crate) fn release_glyph(&mut self, glyph_key: u64) {
        self.context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned")
            .release(glyph_key);
    }

    pub(crate) fn release_text_glyphs(&mut self) {
        if !self.has_text_glyphs() {
            return;
        }
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        for (_, glyph) in self.text_glyphs.drain() {
            glyph_cache.release(glyph.key);
        }
    }

    pub(crate) fn unload_unused_glyphs(&mut self, texture_manager: &impl TextureManager) {
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        for texture_id in glyph_cache.remove_unused() {
            texture_manager.remove_texture(texture_id);
        }
    }

    pub(crate) fn unload_unused_bitmap_glyphs(&mut self, texture_manager: &impl TextureManager) {
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        if glyph_cache.scene_count == 1 {
            for texture_id in glyph_cache.remove_unused_bitmaps() {
                texture_manager.remove_texture(texture_id);
            }
        }
    }
}

impl Drop for SceneState {
    fn drop(&mut self) {
        self.release_text_glyphs();
        self.context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned")
            .scene_count -= 1;
    }
}
