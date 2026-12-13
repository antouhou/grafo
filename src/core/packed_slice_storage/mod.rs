use std::mem;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackedSliceRange {
    pub start: usize,
    pub end: usize,
}

pub(crate) struct PackedSliceStorage<T> {
    pub(crate) values: Vec<T>,
    compacted: Vec<T>,
    needs_compaction: bool,
}

impl<T> Default for PackedSliceStorage<T> {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            compacted: Vec::new(),
            needs_compaction: false,
        }
    }
}

impl<T: Copy> PackedSliceStorage<T> {
    pub(crate) fn store(&mut self, values: &[T]) -> PackedSliceRange {
        let start = self.values.len();
        self.values.extend_from_slice(values);
        PackedSliceRange {
            start,
            end: self.values.len(),
        }
    }

    pub(crate) fn get(&self, range: PackedSliceRange) -> &[T] {
        &self.values[range.start..range.end]
    }

    pub(crate) fn get_mut(&mut self, range: PackedSliceRange) -> &mut [T] {
        &mut self.values[range.start..range.end]
    }

    pub(crate) fn request_compaction(&mut self) {
        self.needs_compaction = true;
    }

    pub(crate) fn needs_compaction(&self) -> bool {
        self.needs_compaction
    }

    /// Call over all values that need to be compacted, then immediately call `compact`.
    pub(crate) fn mark_for_compaction(&mut self, range: &mut PackedSliceRange) {
        if !self.needs_compaction {
            return;
        }
        let start = self.compacted.len();
        self.compacted
            .extend_from_slice(&self.values[range.start..range.end]);
        range.start = start;
        range.end = self.compacted.len();
    }

    pub(crate) fn compact(&mut self) {
        if !self.needs_compaction {
            return;
        }
        mem::swap(&mut self.values, &mut self.compacted);
        self.compacted.clear();
        self.needs_compaction = false;
    }

    pub(crate) fn clear(&mut self) {
        self.values.clear();
        self.compacted.clear();
        self.needs_compaction = false;
    }

    pub(crate) fn clear_caches(&mut self) {
        self.values.shrink_to_fit();
        self.compacted.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests;
