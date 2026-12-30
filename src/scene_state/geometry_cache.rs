use super::types::DrawTreeNode;
use super::{SceneError, SceneState};
use crate::core::{CachedShapeHandle, DrawMode, GeometryKey, Shape};
use ahash::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};

#[derive(Default)]
struct GeometryUsers {
    inline_node: Option<usize>,
    additional_nodes: HashSet<usize>,
    strokes: usize,
    pending_index: Option<usize>,
}

#[derive(Default)]
struct GeometryIndexData {
    users: HashMap<GeometryKey, GeometryUsers>,
    pending: Vec<(GeometryKey, CachedShapeHandle)>,
}

impl GeometryIndexData {
    fn insert(&mut self, key: GeometryKey, id: usize, stroke: bool) {
        let users = self.users.entry(key).or_default();
        if users.inline_node.is_none() {
            users.inline_node = Some(id);
        } else {
            users.additional_nodes.insert(id);
        }
        users.strokes += usize::from(stroke);
    }

    fn remove(&mut self, key: GeometryKey, id: usize, stroke: bool) {
        let users = self.users.get_mut(&key).expect("indexed geometry");
        if users.inline_node == Some(id) {
            users.inline_node = None;
        } else {
            users.additional_nodes.remove(&id);
        }
        users.strokes -= usize::from(stroke);
        if users.inline_node.is_some() || !users.additional_nodes.is_empty() {
            return;
        }
        if let Some(slot) = users.pending_index {
            self.pending.swap_remove(slot);
            if let Some((moved, _)) = self.pending.get(slot) {
                self.users
                    .get_mut(moved)
                    .expect("pending geometry")
                    .pending_index = Some(slot);
            }
        }
        self.users.remove(&key);
    }

    fn publish(&mut self, key: GeometryKey, shape: &CachedShapeHandle) {
        let Some(users) = self.users.get_mut(&key) else {
            return;
        };
        if let Some(slot) = users.pending_index {
            self.pending[slot].1 = shape.clone();
        } else {
            users.pending_index = Some(self.pending.len());
            self.pending.push((key, shape.clone()));
        }
    }
}

#[derive(Default)]
pub(super) struct GeometryIndex(Mutex<GeometryIndexData>);

impl GeometryIndex {
    fn lock(&self) -> MutexGuard<'_, GeometryIndexData> {
        self.0.lock().expect("geometry index lock poisoned")
    }

    fn update(
        &self,
        id: usize,
        previous: Option<(GeometryKey, DrawMode)>,
        current: Option<(GeometryKey, DrawMode)>,
    ) {
        if previous == current {
            return;
        }
        let mut index = self.lock();
        if let Some((key, mode)) = previous {
            index.remove(key, id, mode == DrawMode::Stroke);
        }
        if let Some((key, mode)) = current {
            index.insert(key, id, mode == DrawMode::Stroke);
        }
    }

    pub(super) fn remove(&self, id: usize, node: &DrawTreeNode) {
        if let Some(key) = node.geometry_key() {
            self.lock().remove(key, id, node.is_stroke_draw());
        }
    }

    fn uses_stroke(&self, key: GeometryKey) -> bool {
        self.lock()
            .users
            .get(&key)
            .is_some_and(|users| users.strokes != 0)
    }

    fn has_pending_update(&self, key: GeometryKey) -> bool {
        self.lock().users[&key].pending_index.is_some()
    }

    fn publish(&self, key: GeometryKey, shape: &CachedShapeHandle) {
        self.lock().publish(key, shape);
    }

    fn retry(&self, updates: impl Iterator<Item = (GeometryKey, CachedShapeHandle)>) {
        let mut index = self.lock();
        for (key, shape) in updates {
            // A concurrent upload supersedes the failed one.
            if index.users[&key].pending_index.is_none() {
                index.publish(key, &shape);
            }
        }
    }

    fn drain_into(&self, draws: &mut Vec<(usize, CachedShapeHandle)>) {
        let GeometryIndexData { users, pending } = &mut *self.lock();
        for (key, shape) in pending.drain(..) {
            let users = users.get_mut(&key).expect("pending geometry");
            users.pending_index = None;
            let nodes = users.inline_node.iter().chain(&users.additional_nodes);
            draws.extend(nodes.map(|&id| (id, shape.clone())));
        }
    }

    pub(super) fn clear_caches(&self) {
        let mut index = self.lock();
        for users in index.users.values_mut() {
            users.additional_nodes.shrink_to_fit();
        }
        index.users.shrink_to_fit();
        index.pending.shrink_to_fit();
    }
}

#[derive(Default)]
pub(crate) struct GeometryCache {
    loaded: HashMap<GeometryKey, CachedShapeHandle>,
    scenes: Vec<Weak<GeometryIndex>>,
}

impl GeometryCache {
    pub(super) fn subscribe(&mut self) -> Arc<GeometryIndex> {
        let index = Arc::default();
        self.scenes.retain(|scene| scene.strong_count() != 0);
        self.scenes.push(Arc::downgrade(&index));
        index
    }

    pub(super) fn clear_caches(&mut self) {
        for geometry in self.loaded.values() {
            geometry.clear_higher_lods();
        }
        self.loaded.shrink_to_fit();
        self.scenes.retain(|scene| scene.strong_count() != 0);
        self.scenes.shrink_to_fit();
    }

    pub(crate) fn get(&self, key: GeometryKey) -> Result<CachedShapeHandle, SceneError> {
        self.loaded
            .get(&key)
            .cloned()
            .ok_or(SceneError::GeometryNotLoaded(key))
    }

    fn load(&mut self, key: GeometryKey, shape: CachedShapeHandle) -> Result<(), SceneError> {
        if !shape.source().supports_draw_mode(DrawMode::Stroke)
            && self
                .scenes
                .iter()
                .filter_map(Weak::upgrade)
                .any(|scene| scene.uses_stroke(key))
        {
            return Err(SceneError::MissingStrokeGeometry);
        }
        for scene in self.scenes.iter().filter_map(Weak::upgrade) {
            scene.publish(key, &shape);
        }
        self.loaded.insert(key, shape);
        Ok(())
    }
}

impl SceneState {
    pub(crate) fn update_geometry_index(
        &self,
        id: usize,
        previous: Option<(GeometryKey, DrawMode)>,
    ) {
        let current = self.draw_tree.get_unchecked(id).keyed_geometry();
        self.geometry_index.update(id, previous, current);
    }

    pub(crate) fn geometry_cache(&self) -> Arc<RwLock<GeometryCache>> {
        Arc::clone(&self.context.geometry_cache)
    }

    pub(crate) fn load_geometry(
        &mut self,
        shape: impl AsRef<Shape>,
        key: GeometryKey,
    ) -> Result<(), SceneError> {
        let shape = self.tessellate(shape.as_ref(), None)?;
        self.context
            .geometry_cache
            .write()
            .expect("geometry cache lock poisoned")
            .load(key, shape)
    }

    pub(crate) fn unload_geometry(&mut self, key: GeometryKey) {
        self.context
            .geometry_cache
            .write()
            .expect("geometry cache lock poisoned")
            .loaded
            .remove(&key);
    }

    pub(crate) fn has_pending_geometry(&self, key: GeometryKey) -> bool {
        self.geometry_index.has_pending_update(key)
    }

    pub(crate) fn drain_geometry_updates(&self, draws: &mut Vec<(usize, CachedShapeHandle)>) {
        self.geometry_index.drain_into(draws);
    }

    pub(crate) fn retry_geometry_updates(&self, draws: &mut Vec<(usize, CachedShapeHandle)>) {
        self.geometry_index
            .retry(draws.drain(..).map(|(id, shape)| {
                let key = self
                    .draw_tree
                    .get_unchecked(id)
                    .geometry_key()
                    .expect("indexed shape");
                (key, shape)
            }));
    }
}
