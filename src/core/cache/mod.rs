use crate::core::shape::boundary::{PathBoundaryEdge, RoundedRectBoundary};
use crate::core::shape::{CachedShapeHandle, Shape};
use crate::core::vertex::CustomVertex;
use ahash::{HashMap, HashMapExt};
use lyon::tessellation::VertexBuffers;
use std::collections::hash_map::Entry;
use std::hash::Hash;
use std::mem;
use std::sync::Arc;

#[derive(Debug)]
pub struct CachedTessellation {
    /// Original shape shared by its fill and stroke tessellations.
    pub(crate) source: Arc<Shape>,
    pub(crate) is_rect: bool,
    pub(crate) boundary_edges: Vec<PathBoundaryEdge>,
    pub(crate) rounded_rect_boundary: Option<RoundedRectBoundary>,
    pub(crate) vertex_buffers: Arc<VertexBuffers<CustomVertex, u32>>,
    pub(crate) local_bounds: [(f32, f32); 2],
    pub(crate) texture_mapping_size: [f32; 2],
}

pub(crate) struct FrameCache<K, V> {
    previous_frame: HashMap<K, V>,
    current_frame: HashMap<K, V>,
}

impl<K, V> FrameCache<K, V>
where
    K: Eq + Hash,
{
    pub(crate) fn new() -> Self {
        Self {
            previous_frame: HashMap::new(),
            current_frame: HashMap::new(),
        }
    }

    pub(crate) fn get(&mut self, cache_key: &K) -> Option<V>
    where
        V: Clone,
    {
        if let Some(value) = self.current_frame.get(cache_key) {
            return Some(value.clone());
        }
        let (key, value) = self.previous_frame.remove_entry(cache_key)?;
        Some(self.current_frame.entry(key).or_insert(value).clone())
    }

    pub(crate) fn get_mut(&mut self, cache_key: &K) -> Option<&mut V>
    where
        K: Clone,
    {
        match self.current_frame.entry(cache_key.clone()) {
            Entry::Occupied(entry) => Some(entry.into_mut()),
            Entry::Vacant(entry) => {
                let value = self.previous_frame.remove(entry.key())?;
                Some(entry.insert(value))
            }
        }
    }

    pub(crate) fn get_or_insert_with(
        &mut self,
        key: K,
        create: impl FnOnce() -> V,
    ) -> (&mut V, bool) {
        match self.current_frame.entry(key) {
            Entry::Occupied(entry) => (entry.into_mut(), true),
            Entry::Vacant(entry) => {
                let previous = self.previous_frame.remove(entry.key());
                let was_cached = previous.is_some();
                (entry.insert(previous.unwrap_or_else(create)), was_cached)
            }
        }
    }

    pub(crate) fn insert(&mut self, cache_key: K, value: V) {
        self.previous_frame.remove(&cache_key);
        self.current_frame.insert(cache_key, value);
    }

    pub(crate) fn remove(&mut self, cache_key: &K) -> Option<V> {
        self.current_frame
            .remove(cache_key)
            .or_else(|| self.previous_frame.remove(cache_key))
    }

    pub(crate) fn retain(&mut self, mut predicate: impl FnMut(&K, &mut V) -> bool) {
        self.previous_frame
            .retain(|cache_key, value| predicate(cache_key, value));
        self.current_frame
            .retain(|cache_key, value| predicate(cache_key, value));
    }

    pub(crate) fn clear(&mut self) {
        self.previous_frame.clear();
        self.current_frame.clear();
    }

    pub(crate) fn clear_caches(&mut self) {
        self.clear();
        self.previous_frame.shrink_to_fit();
        self.current_frame.shrink_to_fit();
    }

    /// Yields unused entries. Dropping the iterator discards the remainder.
    pub(crate) fn end_frame(&mut self) -> impl Iterator<Item = (K, V)> + '_ {
        mem::swap(&mut self.previous_frame, &mut self.current_frame);
        self.current_frame.drain()
    }
}

pub(crate) struct Cache {
    entries: FrameCache<u64, CachedShapeHandle>,
}

impl Cache {
    pub(crate) fn new() -> Self {
        Self {
            entries: FrameCache::new(),
        }
    }

    pub(crate) fn clear_caches(&mut self) {
        self.entries.clear_caches();
    }

    pub(crate) fn get_shape(&mut self, geometry_id: &u64) -> Option<CachedShapeHandle> {
        self.entries.get(geometry_id)
    }

    pub(crate) fn insert_shape(&mut self, shape: &CachedShapeHandle) {
        if let Some(geometry_id) = shape.geometry_id {
            self.entries.insert(geometry_id, shape.clone());
        }
    }

    pub(crate) fn refresh_shape(&mut self, shape: &CachedShapeHandle) {
        if let Some(geometry_id) = shape.geometry_id {
            self.entries
                .get_or_insert_with(geometry_id, || shape.clone());
        }
    }

    pub(crate) fn end_frame(&mut self) {
        drop(self.entries.end_frame());
    }
}

#[cfg(test)]
mod tests;
