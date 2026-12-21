use super::bundles::{clear_bundle_higher_lods, CachedBundleHandle};
use super::{SceneError, SceneState};
use crate::core::{colr, CachedShapeHandle, GlyphContent, TextSource};
use ahash::{HashMap, HashSet};
use lyon::path::PathEvent;
use std::any;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(crate) struct BitmapGlyphHandle {
    pub(crate) shape: CachedShapeHandle,
    pub(crate) texture_id: u64,
}

#[derive(Clone)]
pub(crate) enum GlyphHandle {
    Outline(CachedShapeHandle),
    Colr(CachedBundleHandle),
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
    glyphs_to_remove: HashSet<u64>,
}

impl GlyphCache {
    fn remove_unused(&mut self) {
        if self.glyphs_to_remove.is_empty() {
            return;
        }
        for glyph_key in self.glyphs_to_remove.drain() {
            self.entries.remove(&glyph_key);
        }
    }

    pub(super) fn clear_caches(&mut self) {
        self.remove_unused();
        for entry in self.entries.values() {
            if let GlyphHandle::Outline(shape_handle) = &entry.glyph_handle.handle {
                shape_handle.clear_higher_lods();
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
        self.glyphs_to_remove.shrink_to_fit();
    }

    pub(super) fn release(&mut self, glyph_key: u64) {
        let Some(entry) = self.entries.get_mut(&glyph_key) else {
            return;
        };
        entry.placement_count -= 1;
        if entry.placement_count == 0 {
            self.glyphs_to_remove.insert(glyph_key);
        }
    }
}

impl SceneState {
    pub(crate) fn is_text_glyph(&self, node_id: usize) -> bool {
        self.text_glyphs.contains_key(&node_id)
    }

    pub(crate) fn has_text_glyphs(&self) -> bool {
        !self.text_glyphs.is_empty()
    }

    pub(crate) fn register_text_glyph(&mut self, node_id: usize, glyph_key: u64) {
        self.text_glyphs.insert(node_id, glyph_key);
    }

    fn load_outline_glyph(
        &mut self,
        events: &[PathEvent],
        geometry_id: u64,
    ) -> Result<Option<LoadedGlyph>, SceneError> {
        let shape_handle =
            CachedShapeHandle::from_fill_events(events, &mut self.shape_resources, geometry_id)?;
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        let entry = glyph_cache
            .entries
            .entry(geometry_id)
            .or_insert(GlyphCacheEntry {
                glyph_handle: LoadedGlyph {
                    cache_key: geometry_id,
                    handle: GlyphHandle::Outline(shape_handle),
                },
                placement_count: 0,
            });
        if matches!(&entry.glyph_handle.handle, GlyphHandle::Outline(shape_handle) if !shape_handle.has_outline())
        {
            glyph_cache.glyphs_to_remove.insert(geometry_id);
            return Ok(None);
        }
        entry.placement_count += 1;
        let loaded_glyph = entry.glyph_handle.clone();
        glyph_cache.glyphs_to_remove.remove(&geometry_id);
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
        glyph_cache.glyphs_to_remove.remove(&cache_key);
        Ok(Some(loaded_glyph))
    }

    pub(crate) fn load_glyph<Source: TextSource>(
        &mut self,
        source: &mut Source,
        key: &Source::GlyphKey,
    ) -> Result<Option<LoadedGlyph>, SceneError> {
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
            glyph_cache.glyphs_to_remove.remove(&cache_key);
            return Ok(Some(loaded_glyph));
        }
        drop(glyph_cache);
        match source.glyph_content(key) {
            Some(GlyphContent::Outline(events)) => self.load_outline_glyph(events, cache_key),
            Some(GlyphContent::Colr(glyph)) => self.load_colr_glyph(&glyph, cache_key),
            Some(GlyphContent::Bitmap(_)) => Ok(None),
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

    pub(super) fn unload_unused_glyphs(&mut self) {
        self.context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned")
            .remove_unused();
    }
}

impl Drop for SceneState {
    fn drop(&mut self) {
        if !self.has_text_glyphs() {
            return;
        }
        let mut glyph_cache = self
            .context
            .glyph_cache
            .write()
            .expect("shared glyph cache lock poisoned");
        for &glyph_key in self.text_glyphs.values() {
            glyph_cache.release(glyph_key);
        }
    }
}
