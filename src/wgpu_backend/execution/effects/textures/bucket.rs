use crate::commands::PooledTextureId;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::mem;

struct TextureEntry<T> {
    texture_id: PooledTextureId,
    texture: T,
}

impl<T> PartialEq for TextureEntry<T> {
    fn eq(&self, other: &Self) -> bool {
        self.texture_id == other.texture_id
    }
}

impl<T> Eq for TextureEntry<T> {}

impl<T> PartialOrd for TextureEntry<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for TextureEntry<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        other.texture_id.cmp(&self.texture_id)
    }
}

/// Reuse textures in creation order, independent of their return order.
pub(super) struct TextureBucket<T> {
    available: BinaryHeap<TextureEntry<T>>,
    pub(super) should_retain_when_empty: bool,
}

impl<T> Default for TextureBucket<T> {
    fn default() -> Self {
        Self {
            available: BinaryHeap::new(),
            should_retain_when_empty: false,
        }
    }
}

impl<T> TextureBucket<T> {
    pub(super) fn acquire(&mut self) -> Option<T> {
        self.available.pop().map(|entry| entry.texture)
    }

    pub(super) fn recycle(&mut self, texture_id: PooledTextureId, texture: T) {
        self.available.push(TextureEntry {
            texture_id,
            texture,
        });
    }

    /// Returns whether to keep this bucket and resets the one-frame retention flag.
    pub(super) fn finish_frame(&mut self) -> bool {
        mem::take(&mut self.should_retain_when_empty) || !self.available.is_empty()
    }

    pub(super) fn discard_unused(&mut self) {
        self.available.clear();
    }
}
