use crate::commands::EffectParameters;
use crate::core::packed_slice_storage::{PackedSliceRange, PackedSliceStorage};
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
    pub(crate) slices: PackedSliceStorage<T>,
    hasher: RandomState,
}

impl<T: Copy + Hash> EffectArgumentStorage<T> {
    pub(crate) fn store(&mut self, values: &[T]) -> EffectArgumentHandle<T> {
        EffectArgumentHandle {
            range: self.slices.store(values),
            hash: self.hasher.hash_one(values),
            element: PhantomData,
        }
    }

    pub(crate) fn request_compaction(&mut self) {
        self.slices.request_compaction();
    }

    pub(crate) fn needs_compaction(&self) -> bool {
        self.slices.needs_compaction()
    }

    pub(crate) fn compact(&mut self, argument: &mut EffectArgumentHandle<T>) {
        self.slices.mark_for_compaction(&mut argument.range);
    }

    pub(crate) fn finish_compaction(&mut self) {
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
pub(crate) type EffectTextureIdsStorage = EffectArgumentStorage<u64>;

impl EffectParameterStorage {
    pub(crate) fn get(&self, parameters: EffectArgumentHandle<u8>) -> EffectParameters<'_> {
        EffectParameters {
            bytes: self.slices.get(parameters.range),
            hash: parameters.hash,
        }
    }
}

impl EffectTextureIdsStorage {
    pub(crate) fn get(&self, textures: EffectArgumentHandle<u64>) -> &[u64] {
        self.slices.get(textures.range)
    }
}
