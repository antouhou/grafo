use crate::commands::EffectParameters;
use crate::core::packed_slice_storage::{PackedSliceRange, PackedSliceStorage};
use crate::core::TextureId;
use ahash::RandomState;
use std::hash::Hash;
use std::marker::PhantomData;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EffectArgumentHandle<T> {
    pub range: PackedSliceRange,
    pub hash: u64,
    element: PhantomData<T>,
}

#[derive(Default)]
pub(crate) struct EffectArgumentStorage<T> {
    slices: PackedSliceStorage<T>,
    hasher: RandomState,
}

impl<T: Copy + Hash + PartialEq> EffectArgumentStorage<T> {
    pub(crate) fn store(&mut self, values: &[T]) -> EffectArgumentHandle<T> {
        EffectArgumentHandle {
            range: self.slices.store(values),
            hash: self.hasher.hash_one(values),
            element: PhantomData,
        }
    }

    pub(in crate::scene_state) fn release(&mut self, argument: EffectArgumentHandle<T>) {
        if argument.range.start != argument.range.end {
            self.request_compaction();
        }
    }

    pub(super) fn overwrite(
        &mut self,
        previous: EffectArgumentHandle<T>,
        values: &[T],
    ) -> EffectArgumentHandle<T> {
        let stored = self.slices.get_mut(previous.range);
        if stored.len() == values.len() {
            stored.copy_from_slice(values);
            return EffectArgumentHandle {
                hash: self.hasher.hash_one(values),
                ..previous
            };
        }
        self.release(previous);
        self.store(values)
    }

    pub(super) fn replace(
        &mut self,
        previous: Option<EffectArgumentHandle<T>>,
        values: &[T],
    ) -> EffectArgumentHandle<T> {
        match previous {
            Some(handle) if self.slices.get(handle.range) == values => handle,
            Some(handle) => self.overwrite(handle, values),
            None => self.store(values),
        }
    }

    pub(crate) fn request_compaction(&mut self) {
        self.slices.request_compaction();
    }

    pub(crate) fn needs_compaction(&self) -> bool {
        self.slices.needs_compaction()
    }

    pub(crate) fn mark_for_compaction(&mut self, argument: &mut EffectArgumentHandle<T>) {
        self.slices.mark_for_compaction(&mut argument.range);
    }

    pub(crate) fn compact(&mut self) {
        self.slices.compact();
    }

    pub(crate) fn clear(&mut self) {
        self.slices.clear();
    }

    pub(crate) fn clear_caches(&mut self) {
        self.slices.clear_caches();
    }
}

pub(crate) type EffectParameterStorage = EffectArgumentStorage<u8>;
pub(crate) type EffectTextureIdsStorage = EffectArgumentStorage<TextureId>;

impl EffectParameterStorage {
    pub(crate) fn get(&self, parameters: EffectArgumentHandle<u8>) -> EffectParameters<'_> {
        EffectParameters {
            bytes: self.slices.get(parameters.range),
            hash: parameters.hash,
        }
    }
}

impl EffectTextureIdsStorage {
    pub(crate) fn get(&self, textures: EffectArgumentHandle<TextureId>) -> &[TextureId] {
        self.slices.get(textures.range)
    }
}
