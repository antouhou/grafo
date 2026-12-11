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

    pub(crate) fn request_compaction(&mut self) {
        self.needs_compaction = true;
    }

    /// Removes unused values and updates live ranges when compaction is requested.
    /// Ranges omitted from a requested compaction become invalid.
    pub(crate) fn compact<'ranges>(
        &mut self,
        ranges: impl Iterator<Item = &'ranges mut PackedSliceRange>,
    ) {
        if !self.needs_compaction {
            return;
        }
        self.compacted.clear();
        for range in ranges {
            let start = self.compacted.len();
            self.compacted
                .extend_from_slice(&self.values[range.start..range.end]);
            range.start = start;
            range.end = self.compacted.len();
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
