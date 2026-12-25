use super::operations::TextureUploadOperation;
use super::upload::stream::{feed_texture_stream, TextureBatchWriter};
use super::upload::{TextureUpload, TextureUploadBatch};
use super::{TextureManagerError, WgpuTextureManager};
use crate::core::TextureId;
use crate::render_backend::texture_manager::{
    TextureMipmaps, TexturePixels, TextureStorageFormat, TextureStreamError, TextureUploadLayout,
};
use crate::wgpu_backend::WgpuBackendError;
use futures_core::Stream;
use wgpu::{Texture, TextureUsages};

struct WgpuTextureBatchWriter<'a> {
    manager: &'a WgpuTextureManager,
    texture: &'a Texture,
}

impl TextureBatchWriter for WgpuTextureBatchWriter<'_> {
    async fn write(&mut self, batch: TextureUploadBatch<'_>) -> Result<(), WgpuBackendError> {
        self.manager
            .uploads
            .write_async(self.texture, batch)
            .await
            .map_err(WgpuBackendError::from)
    }
}

impl WgpuTextureManager {
    pub(super) fn update_storage_format(
        &self,
        texture_id: TextureId,
        origin: (u32, u32),
        size: (u32, u32),
    ) -> Result<TextureStorageFormat, WgpuBackendError> {
        self.ensure_available()?;
        let textures = self
            .texture_storage
            .read()
            .expect("texture storage lock poisoned");
        let entry = textures
            .get(&texture_id)
            .ok_or(TextureManagerError::TextureNotFound(texture_id))?;
        let (_, storage_format) = entry.source.upload_destination(texture_id, origin, size)?;
        Ok(storage_format)
    }

    pub(super) fn upload_slice(
        &self,
        operation: &TextureUploadOperation,
        texture: &Texture,
        storage_format: TextureStorageFormat,
        pixels: TexturePixels<'_>,
    ) -> Result<(), WgpuBackendError> {
        let mut remaining = pixels
            .validated_bytes()
            .map_err(TextureManagerError::from)?;
        let mut upload =
            TextureUpload::new(storage_format, pixels.layout).map_err(TextureManagerError::from)?;
        while !upload.is_complete() {
            operation.check()?;
            let consumed = upload.convert_into_batch(remaining);
            remaining = &remaining[consumed..];
            if upload.is_batch_ready() {
                self.uploads.write(texture, upload.batch())?;
                upload.clear_batch();
            }
        }
        Ok(())
    }

    pub(super) fn update_slice(
        &self,
        texture_id: TextureId,
        origin: (u32, u32),
        pixels: TexturePixels<'_>,
    ) -> Result<(), WgpuBackendError> {
        self.ensure_available()?;
        let operation = self.operations.begin(texture_id)?;
        let storage = self.update_storage_format(texture_id, origin, pixels.layout.size)?;
        pixels
            .validated_bytes()
            .map_err(TextureManagerError::from)?;
        let patch = self.create_texture(
            pixels.layout.size,
            storage,
            TextureMipmaps::None,
            TextureUsages::COPY_SRC,
        )?;
        self.upload_slice(&operation, &patch, storage, pixels)?;
        operation.commit_update(self, &patch, origin)
    }

    pub(super) async fn upload_stream<Source, Chunk, SourceError>(
        &self,
        operation: &TextureUploadOperation,
        texture: &Texture,
        storage_format: TextureStorageFormat,
        layout: TextureUploadLayout,
        source: Source,
    ) -> Result<(), TextureStreamError<WgpuBackendError, SourceError>>
    where
        Source: Stream<Item = Result<Chunk, SourceError>>,
        Chunk: AsRef<[u8]>,
    {
        let mut writer = WgpuTextureBatchWriter {
            manager: self,
            texture,
        };
        feed_texture_stream(operation, storage_format, layout, source, &mut writer).await
    }
}
