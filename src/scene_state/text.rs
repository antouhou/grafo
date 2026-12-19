use super::{SceneError, SceneState};
use crate::core::{colr, CachedShapeHandle, GlyphContent, TextSource};
use ahash::{HashMap, HashSet};
use lyon::path::PathEvent;
use std::any;

pub(crate) struct LoadedGlyph {
    pub(crate) cache_key: u64,
    pub(crate) shape_handle: CachedShapeHandle,
}

#[derive(Default)]
pub(super) struct GlyphUsage {
    counts: HashMap<u64, usize>,
    glyphs_to_remove: HashSet<u64>,
}

impl GlyphUsage {
    fn remove_unused(&mut self, loaded_shapes: &mut HashMap<u64, CachedShapeHandle>) {
        for glyph_key in self.glyphs_to_remove.drain() {
            self.counts.remove(&glyph_key);
            loaded_shapes.remove(&glyph_key);
        }
    }

    pub(super) fn clear_caches(&mut self, loaded_shapes: &mut HashMap<u64, CachedShapeHandle>) {
        self.remove_unused(loaded_shapes);
        self.counts.shrink_to_fit();
        self.glyphs_to_remove.shrink_to_fit();
    }

    fn insert(&mut self, glyph_key: u64) {
        *self.counts.entry(glyph_key).or_default() += 1;
        self.glyphs_to_remove.remove(&glyph_key);
    }

    pub(super) fn remove(&mut self, glyph_key: u64) {
        let Some(count) = self.counts.get_mut(&glyph_key) else {
            return;
        };
        *count -= 1;
        if *count == 0 {
            self.glyphs_to_remove.insert(glyph_key);
        }
    }

    pub(super) fn forget(&mut self, cache_key: u64) {
        self.counts.remove(&cache_key);
        self.glyphs_to_remove.remove(&cache_key);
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
        let mut glyph_usage = self
            .context
            .glyph_usage
            .write()
            .expect("shared glyph usage lock poisoned");
        let shape_handle = self
            .context
            .loaded_shapes
            .write()
            .expect("shared shape cache lock poisoned")
            .entry(geometry_id)
            .or_insert(shape_handle)
            .clone();
        let has_outline = shape_handle.has_outline();
        if has_outline {
            glyph_usage.insert(geometry_id);
        } else {
            glyph_usage.counts.entry(geometry_id).or_default();
            glyph_usage.glyphs_to_remove.insert(geometry_id);
        }
        Ok(has_outline.then_some(LoadedGlyph {
            cache_key: geometry_id,
            shape_handle,
        }))
    }

    fn load_colr_glyph(
        &mut self,
        _glyph: &colr::Glyph<'_>,
        _glyph_id: u64,
    ) -> Result<Option<LoadedGlyph>, SceneError> {
        // TODO: Extract the color glyph's paths and paint commands.
        Ok(None)
    }

    pub(crate) fn load_glyph<Source: TextSource>(
        &mut self,
        source: &mut Source,
        key: &Source::GlyphKey,
    ) -> Result<Option<LoadedGlyph>, SceneError> {
        let geometry_id = self
            .context
            .glyph_hasher
            .hash_one((any::type_name::<Source::GlyphKey>(), key));
        let mut glyph_usage = self
            .context
            .glyph_usage
            .write()
            .expect("shared glyph usage lock poisoned");
        if let Ok(shape_handle) = self.loaded_shape(geometry_id) {
            if !shape_handle.has_outline() {
                return Ok(None);
            }
            glyph_usage.insert(geometry_id);
            return Ok(Some(LoadedGlyph {
                cache_key: geometry_id,
                shape_handle,
            }));
        }
        drop(glyph_usage);
        match source.glyph_content(key) {
            Some(GlyphContent::Outline(events)) => self.load_outline_glyph(events, geometry_id),
            Some(GlyphContent::Colr(glyph)) => self.load_colr_glyph(&glyph, geometry_id),
            Some(GlyphContent::Bitmap(_)) => Ok(None),
            None => Ok(None),
        }
    }

    pub(crate) fn release_glyph(&mut self, glyph_key: u64) {
        self.context
            .glyph_usage
            .write()
            .expect("shared glyph usage lock poisoned")
            .remove(glyph_key);
    }

    pub(super) fn unload_unused_glyphs(&mut self) {
        let mut glyph_usage = self
            .context
            .glyph_usage
            .write()
            .expect("shared glyph usage lock poisoned");
        if glyph_usage.glyphs_to_remove.is_empty() {
            return;
        }
        let mut loaded_shapes = self
            .context
            .loaded_shapes
            .write()
            .expect("shared shape cache lock poisoned");
        glyph_usage.remove_unused(&mut loaded_shapes);
    }
}

impl Drop for SceneState {
    fn drop(&mut self) {
        if !self.has_text_glyphs() {
            return;
        }
        let mut glyph_usage = self
            .context
            .glyph_usage
            .write()
            .expect("shared glyph usage lock poisoned");
        for &glyph_key in self.text_glyphs.values() {
            glyph_usage.remove(glyph_key);
        }
    }
}
