use crate::core::TextureId;
use ahash::HashSet;
use futures_core::Stream;
pub use pixels::{
    AlphaMode, RgbEncoding, TexturePixels, TextureStorageFormat, TextureUploadFormat,
    TextureUploadLayout,
};
use std::future::Future;
use std::sync::{Arc, Mutex, Weak};
use thiserror::Error;

mod pixels;

/// Mipmap allocation and generation for a source texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureMipmaps {
    /// Stores only the original image.
    #[default]
    None,
    /// Stores a full mip chain and regenerates it after every successful pixel upload.
    Generate,
}

/// A texture upload failed in the backend or while reading its byte source.
#[derive(Debug, Error)]
pub enum TextureStreamError<BackendError, SourceError> {
    #[error("Texture upload failed: {0}")]
    Backend(#[from] BackendError),
    #[error("Texture byte source failed: {0}")]
    Source(#[source] SourceError),
}

/// Textures are addressed by ID. Dimensions are `(width, height)` in pixels.
/// Allocation preserves any existing texture at that ID on failure.
pub trait TextureManager {
    type Error;

    /// Removes all textures and their cached bindings.
    fn clear(&self);

    /// Allocates a texture of the given size and storage format, replacing the entry at this ID.
    fn allocate_texture_with_format(
        &self,
        texture_id: TextureId,
        size: (u32, u32),
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
    ) -> Result<(), Self::Error>;

    /// Allocates a texture the size of `pixels` and initializes it, replacing the entry at this ID.
    fn allocate_texture_with_pixels(
        &self,
        texture_id: TextureId,
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
        pixels: TexturePixels<'_>,
    ) -> Result<(), Self::Error>;

    /// Allocates and initializes a texture from a stream of decoded pixel byte chunks.
    /// Consumes the prefix required by `layout`, including padding between rows.
    /// The final row needs no trailing padding. Extra bytes are ignored without waiting for EOF.
    /// A source error, early EOF, or cancellation before completion preserves the previous texture.
    fn allocate_texture_with_stream<Source, Chunk, SourceError>(
        &self,
        texture_id: TextureId,
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
        layout: TextureUploadLayout,
        source: Source,
    ) -> impl Future<Output = Result<(), TextureStreamError<Self::Error, SourceError>>>
    where
        Source: Stream<Item = Result<Chunk, SourceError>>,
        Chunk: AsRef<[u8]>;

    /// Allocates an RGBA8 sRGB texture, replacing the entry at this ID.
    fn allocate_texture(
        &self,
        texture_id: TextureId,
        size: (u32, u32),
        mipmaps: TextureMipmaps,
    ) -> Result<(), Self::Error> {
        self.allocate_texture_with_format(
            texture_id,
            size,
            TextureStorageFormat::Rgba8Srgb,
            mipmaps,
        )
    }

    /// Allocates an RGBA8 sRGB texture and fills it from tightly packed rows.
    /// RGB must be premultiplied in linear space, then encoded as sRGB. For straight-alpha
    /// input, use [`premultiply_rgba8_srgb_inplace`](crate::core::color::premultiply_rgba8_srgb_inplace).
    fn allocate_texture_with_data(
        &self,
        texture_id: TextureId,
        size: (u32, u32),
        mipmaps: TextureMipmaps,
        bytes: &[u8],
    ) -> Result<(), Self::Error> {
        let pixels = TexturePixels::rgba8_srgb(bytes, size, AlphaMode::PremultipliedInLinearSpace);
        self.allocate_texture_with_pixels(
            texture_id,
            TextureStorageFormat::Rgba8Srgb,
            mipmaps,
            pixels,
        )
    }

    /// Writes `pixels` at the given top-left destination in pixel coordinates.
    /// The rectangle must fit inside the allocated texture.
    /// Regenerates the mipmaps when allocated with [`TextureMipmaps::Generate`].
    fn load_data_into_texture(
        &self,
        texture_id: TextureId,
        origin: (u32, u32),
        pixels: TexturePixels<'_>,
    ) -> Result<(), Self::Error>;

    /// Writes streamed decoded pixels at the given top-left destination in pixel coordinates.
    /// The rectangle must fit inside the allocated texture. Consumes the prefix required by
    /// `layout`, including padding between rows. The final row needs no trailing padding.
    /// Extra bytes are ignored without waiting for EOF. A source error, early EOF, or cancellation
    /// before completion preserves the previous texture contents.
    /// When allocated with [`TextureMipmaps::Generate`], regenerates the mipmap data.
    fn stream_data_into_texture<Source, Chunk, SourceError>(
        &self,
        texture_id: TextureId,
        origin: (u32, u32),
        layout: TextureUploadLayout,
        source: Source,
    ) -> impl Future<Output = Result<(), TextureStreamError<Self::Error, SourceError>>>
    where
        Source: Stream<Item = Result<Chunk, SourceError>>,
        Chunk: AsRef<[u8]>;

    /// Removes the texture identified by `texture_id` and its cached bindings.
    fn remove_texture(&self, texture_id: TextureId);

    /// Returns whether the ID has an allocated texture, even if no pixels were uploaded.
    fn is_texture_loaded(&self, texture_id: TextureId) -> bool;
}

type PendingTextureUpdates = Mutex<HashSet<TextureId>>;

/// An independent collection of changed source texture IDs.
pub(crate) struct TextureUpdateSubscription {
    pending: Arc<PendingTextureUpdates>,
}

impl TextureUpdateSubscription {
    pub(crate) fn clear_caches(&self) {
        self.pending
            .lock()
            .expect("pending texture updates lock poisoned")
            .shrink_to_fit();
    }

    /// Replaces `texture_ids` with pending changes, consuming them from this subscription.
    /// Repeated changes to an ID are coalesced. ID order is unspecified.
    pub(crate) fn drain_into(&mut self, texture_ids: &mut Vec<TextureId>) {
        texture_ids.clear();
        texture_ids.extend(
            self.pending
                .lock()
                .expect("pending texture updates lock poisoned")
                .drain(),
        );
    }
}

/// Delivers source texture changes to subscribers.
/// Cloned publishers share subscriptions; dropping a subscription releases its pending changes.
#[derive(Clone, Default)]
pub(crate) struct TextureUpdatePublisher {
    subscriptions: Arc<Mutex<Vec<Weak<PendingTextureUpdates>>>>,
}

impl TextureUpdatePublisher {
    pub(crate) fn clear_caches(&self) {
        let mut subscriptions = self
            .subscriptions
            .lock()
            .expect("texture subscriptions lock poisoned");
        subscriptions.retain(|subscription| subscription.strong_count() != 0);
        subscriptions.shrink_to_fit();
        for pending in subscriptions.iter().filter_map(Weak::upgrade) {
            pending
                .lock()
                .expect("pending texture updates lock poisoned")
                .shrink_to_fit();
        }
    }

    /// Subscribes to changes published after this call
    pub(crate) fn subscribe(&self) -> TextureUpdateSubscription {
        let pending = Arc::new(Mutex::new(HashSet::default()));
        let mut subscriptions = self
            .subscriptions
            .lock()
            .expect("texture subscriptions lock poisoned");
        subscriptions.retain(|subscription| subscription.strong_count() != 0);
        subscriptions.push(Arc::downgrade(&pending));
        TextureUpdateSubscription { pending }
    }

    /// Records a change for every current subscriber
    pub(crate) fn publish(&self, texture_id: TextureId) {
        self.subscriptions
            .lock()
            .expect("texture subscriptions lock poisoned")
            .retain(|subscription| {
                let Some(pending) = subscription.upgrade() else {
                    return false;
                };
                pending
                    .lock()
                    .expect("pending texture updates lock poisoned")
                    .insert(texture_id);
                true
            });
    }
}

#[cfg(test)]
mod tests;
