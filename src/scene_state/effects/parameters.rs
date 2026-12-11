use crate::commands::EffectParameters;
use crate::core::packed_slice_storage::{PackedSliceRange, PackedSliceStorage};
use ahash::RandomState;

pub(crate) type EffectParameterRange = PackedSliceRange;

#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectParametersHandle {
    pub range: EffectParameterRange,
    pub hash: u64,
}

#[derive(Default)]
pub(crate) struct EffectParameterStorage {
    pub(crate) bytes: PackedSliceStorage<u8>,
    hasher: RandomState,
}

impl EffectParameterStorage {
    pub(crate) fn store(&mut self, parameters: &[u8]) -> EffectParametersHandle {
        EffectParametersHandle {
            range: self.bytes.store(parameters),
            hash: self.hasher.hash_one(parameters),
        }
    }

    pub(crate) fn get(&self, parameters: EffectParametersHandle) -> EffectParameters<'_> {
        EffectParameters {
            bytes: self.bytes.get(parameters.range),
            hash: parameters.hash,
        }
    }

    pub(crate) fn request_compaction(&mut self) {
        self.bytes.request_compaction();
    }

    pub(crate) fn needs_compaction(&self) -> bool {
        self.bytes.needs_compaction()
    }

    pub(crate) fn compact(&mut self, parameters: &mut EffectParametersHandle) {
        self.bytes.mark_for_compaction(&mut parameters.range);
    }

    pub(crate) fn finish_compaction(&mut self) {
        self.bytes.compact();
    }

    pub(crate) fn clear(&mut self) {
        self.bytes.clear();
    }

    pub(crate) fn clear_caches(&mut self) {
        self.bytes.clear_caches();
    }
}
