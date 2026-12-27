use super::texture_sampling::{TextureSamplerKey, TextureSamplers};
use super::WgpuBackendError;
use crate::core::TextureId;
use crate::render_backend::texture_manager::{
    TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat, TextureStreamError,
    TextureUpdatePublisher, TextureUploadLayout,
};
use crate::render_backend::PixelBufferError;
use futures_core::Stream;
use operations::TextureUploadOperations;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use thiserror::Error;
pub use upload::transfer::TextureTransferError;
use upload::transfer::TextureUploadQueue;
use upload::TextureUpload;
use wgpu::{
    Extent3d, RenderPipeline, Sampler, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureView, TextureViewDescriptor,
};

mod inputs;
mod mipmaps;
mod operations;
mod streaming;
mod upload;

#[derive(Debug, Error)]
pub enum TextureManagerError {
    #[error("Texture {0} already has an active upload")]
    TextureBusy(TextureId),
    #[error("Texture upload was cancelled")]
    UploadCancelled,
    #[error(transparent)]
    Transfer(#[from] TextureTransferError),
    #[error("Texture dimensions {size:?} must each be between 1 and {max_dimension}")]
    InvalidDimensions {
        size: (u32, u32),
        max_dimension: u32,
    },
    #[error("Texture {0} is external and cannot receive pixel uploads")]
    ExternalTexture(TextureId),
    #[error("Expected a single-sampled 2D texture input with TEXTURE_BINDING usage")]
    InvalidTextureInput,
    #[error("Unsupported input texture format: {0:?}")]
    UnsupportedTextureFormat(TextureFormat),
    #[error("View size {0:?} does not match any mip level of the texture")]
    InvalidViewSize((u32, u32)),
    #[error("Texture {0} not found")]
    TextureNotFound(TextureId),
    #[error(transparent)]
    InvalidPixels(#[from] PixelBufferError),
    #[error("Upload of {size:?} pixels at {origin:?} exceeds texture dimensions {texture_size:?}")]
    OutOfBounds {
        size: (u32, u32),
        origin: (u32, u32),
        texture_size: (u32, u32),
    },
}

enum TextureSource {
    Internal {
        texture: Texture,
        storage_format: TextureStorageFormat,
        sampling_view: OnceLock<TextureView>,
    },
    External {
        view: TextureView,
        size: (u32, u32),
    },
}

impl TextureSource {
    fn internal(texture: Texture, storage_format: TextureStorageFormat) -> Self {
        Self::Internal {
            texture,
            storage_format,
            sampling_view: OnceLock::new(),
        }
    }

    fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Internal { texture, .. } => (texture.width(), texture.height()),
            Self::External { size, .. } => *size,
        }
    }

    fn sampling_view(&self) -> &TextureView {
        match self {
            Self::Internal {
                texture,
                sampling_view,
                ..
            } => {
                sampling_view.get_or_init(|| texture.create_view(&TextureViewDescriptor::default()))
            }
            Self::External { view, .. } => view,
        }
    }

    fn upload_destination(
        &self,
        texture_id: TextureId,
        origin: (u32, u32),
        size: (u32, u32),
    ) -> Result<(&Texture, TextureStorageFormat), TextureManagerError> {
        let Self::Internal {
            texture,
            storage_format,
            ..
        } = self
        else {
            return Err(TextureManagerError::ExternalTexture(texture_id));
        };
        let texture_size = self.dimensions();
        if u64::from(origin.0) + u64::from(size.0) > u64::from(texture_size.0)
            || u64::from(origin.1) + u64::from(size.1) > u64::from(texture_size.1)
        {
            return Err(TextureManagerError::OutOfBounds {
                origin,
                size,
                texture_size,
            });
        }
        Ok((texture, *storage_format))
    }
}

struct ManagedTexture {
    source: TextureSource,
    // Physical replacements share this lock; removal ends the registration.
    commit_lock: Arc<Mutex<()>>,
}

struct TextureResources {
    samplers: TextureSamplers,
    transparent_texture: OnceLock<(TextureView, Sampler)>,
    rgba8_srgb_mipmap_pipeline: OnceLock<RenderPipeline>,
    rgba16_float_mipmap_pipeline: OnceLock<RenderPipeline>,
}

/// Resource counts for a [`WgpuTextureManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureResourceCounts {
    /// Number of registered texture IDs, including external textures.
    pub texture_count: usize,
    /// Number of cached shape bind groups across all textures and samplers.
    pub cached_bind_group_count: usize,
}

/// Allocates, registers and updates GPU textures.
///
/// Cloned managers share textures. All dimensions are `(width, height)` in pixels.
/// Native managers can be shared between threads. Browser managers must stay on their creating thread.
/// Uploads to [`TextureStorageFormat::Rgba16Float`] clamp converted colors to the finite binary16 range.
/// Synchronous uploads may block on native targets.
/// Prefer streaming methods for large browser uploads to reduce temporary memory use.
/// For concurrent uploads on a single-threaded executor, await the streaming methods
/// so earlier uploads can resume.
/// Successful uploads are available to subsequent rendering. GPU execution may still be in progress.
/// Only one upload can target an ID at a time. Removing a texture cancels its pending upload.
///
/// # Examples
///
/// ```rust,no_run
/// use grafo::{
///     AlphaMode, Scene, TextureId, TextureManager, TextureMipmaps, TexturePixels,
///     TextureStorageFormat, WgpuBackendError,
/// };
/// # fn example(scene: &Scene) -> Result<(), WgpuBackendError> {
/// let texture_manager = scene.texture_manager();
/// let texture_id = TextureId(42);
/// let texture_dimensions = (256, 256);
/// let mut data = vec![255u8; 256 * 256 * 4];
///
/// let pixels = TexturePixels::rgba8_srgb(&data, texture_dimensions, AlphaMode::Opaque);
/// texture_manager.allocate_texture_with_pixels(
///     texture_id,
///     TextureStorageFormat::Rgba8Srgb,
///     TextureMipmaps::None,
///     pixels,
/// )?;
///
/// data.fill(128);
/// let pixels = TexturePixels::rgba8_srgb(&data, texture_dimensions, AlphaMode::Straight);
/// texture_manager.load_data_into_texture(texture_id, (0, 0), pixels)?;
/// assert!(texture_manager.is_texture_loaded(texture_id));
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct WgpuTextureManager {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    resources: Arc<TextureResources>,
    // Operations needing both locks acquire storage before the bind-group cache.
    texture_storage: Arc<RwLock<HashMap<TextureId, ManagedTexture>>>,
    /// Both shape texture layers use the same layout across scenes and MSAA settings.
    shape_bind_group_cache: Arc<RwLock<BindGroupCache>>,
    updates: TextureUpdatePublisher,
    operations: TextureUploadOperations,
    uploads: Arc<TextureUploadQueue>,
    is_device_lost: Arc<AtomicBool>,
}

type BindGroupCache = HashMap<TextureId, HashMap<TextureSamplerKey, Arc<wgpu::BindGroup>>>;

impl WgpuTextureManager {
    pub(crate) fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        updates: TextureUpdatePublisher,
        is_device_lost: Arc<AtomicBool>,
    ) -> Self {
        let operations = TextureUploadOperations::default();
        let uploads = Arc::new(TextureUploadQueue::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            Arc::clone(&is_device_lost),
            operations.failure_signal(),
        ));
        Self {
            device,
            queue,
            resources: Arc::new(TextureResources {
                samplers: TextureSamplers::default(),
                transparent_texture: OnceLock::new(),
                rgba8_srgb_mipmap_pipeline: OnceLock::new(),
                rgba16_float_mipmap_pipeline: OnceLock::new(),
            }),
            texture_storage: Arc::new(RwLock::new(HashMap::new())),
            shape_bind_group_cache: Arc::new(RwLock::new(HashMap::new())),
            updates,
            operations,
            uploads,
            is_device_lost,
        }
    }

    /// Counts registered textures and cached shape bind groups.
    pub fn resource_counts(&self) -> TextureResourceCounts {
        let texture_storage = self.texture_storage.read().unwrap();
        let bind_group_cache = self.shape_bind_group_cache.read().unwrap();
        TextureResourceCounts {
            texture_count: texture_storage.len(),
            cached_bind_group_count: bind_group_cache.values().map(HashMap::len).sum(),
        }
    }

    /// Releases cached bindings and spare storage while preserving all loaded textures.
    pub fn clear_caches(&self) {
        let mut texture_storage = self
            .texture_storage
            .write()
            .expect("texture storage lock poisoned");
        let mut bind_group_cache = self
            .shape_bind_group_cache
            .write()
            .expect("shape bind-group cache lock poisoned");
        bind_group_cache.clear();
        bind_group_cache.shrink_to_fit();
        for texture in texture_storage.values_mut() {
            if let TextureSource::Internal { sampling_view, .. } = &mut texture.source {
                sampling_view.take();
            }
        }
        texture_storage.shrink_to_fit();
        self.updates.clear_caches();
    }

    pub(crate) fn sampler(&self, key: TextureSamplerKey) -> &Sampler {
        self.resources.samplers.get(&self.device, key)
    }

    fn ensure_available(&self) -> Result<(), WgpuBackendError> {
        if self.is_device_lost.load(Ordering::Relaxed) {
            Err(WgpuBackendError::DeviceLost)
        } else {
            Ok(())
        }
    }

    pub(super) fn device_loss_notifier(&self) -> impl Fn() + Send + Sync + 'static {
        self.uploads.device_loss_notifier()
    }

    fn validate_dimensions(&self, size: (u32, u32)) -> Result<(), TextureManagerError> {
        let max_dimension = self.device.limits().max_texture_dimension_2d;
        let valid_dimensions = 1..=max_dimension;
        if !valid_dimensions.contains(&size.0) || !valid_dimensions.contains(&size.1) {
            return Err(TextureManagerError::InvalidDimensions {
                size,
                max_dimension,
            });
        }
        Ok(())
    }

    fn create_texture(
        &self,
        size: (u32, u32),
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
        usage: TextureUsages,
    ) -> Result<Texture, WgpuBackendError> {
        self.ensure_available()?;
        Ok(self.device.create_texture(&TextureDescriptor {
            label: Some("source_texture"),
            size: Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: match mipmaps {
                TextureMipmaps::None => 1,
                TextureMipmaps::Generate => size.0.max(size.1).ilog2() + 1,
            },
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: match storage_format {
                TextureStorageFormat::Rgba8Srgb => TextureFormat::Rgba8UnormSrgb,
                TextureStorageFormat::Rgba16Float => TextureFormat::Rgba16Float,
            },
            usage: usage
                | TextureUsages::COPY_DST
                | match mipmaps {
                    TextureMipmaps::None => TextureUsages::empty(),
                    TextureMipmaps::Generate => {
                        TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT
                    }
                },
            view_formats: &[],
        }))
    }

    fn allocate(
        &self,
        texture_id: TextureId,
        size: (u32, u32),
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
        pixels: Option<TexturePixels<'_>>,
    ) -> Result<(), WgpuBackendError> {
        self.ensure_available()?;
        self.validate_dimensions(size)?;
        let upload = pixels
            .map(|pixels| TextureUpload::from_pixels(storage_format, pixels))
            .transpose()
            .map_err(TextureManagerError::from)?;
        let operation = self.operations.begin(texture_id)?;
        let texture = self.create_texture(
            size,
            storage_format,
            mipmaps,
            TextureUsages::TEXTURE_BINDING,
        )?;
        if let Some((upload, bytes)) = upload {
            self.upload_slice(&operation, &texture, upload, bytes)?;
            operation.check()?;
            self.submit_mipmaps(&texture);
        }
        operation.commit_registration(self, TextureSource::internal(texture, storage_format))
    }

    /// Returns a cached bind group for the texture, creating it with the shape layout if needed.
    pub(crate) fn get_or_create_shape_bind_group(
        &self,
        layout: &wgpu::BindGroupLayout,
        texture_id: TextureId,
        sampler: TextureSamplerKey,
    ) -> Result<Arc<wgpu::BindGroup>, TextureManagerError> {
        if let Some(bind_group) = self
            .shape_bind_group_cache
            .read()
            .unwrap()
            .get(&texture_id)
            .and_then(|bindings| bindings.get(&sampler))
            .cloned()
        {
            return Ok(bind_group);
        }

        // Hold storage through cache insertion so replacement cannot leave a stale binding.
        let storage = self.texture_storage.read().unwrap();
        let entry = storage
            .get(&texture_id)
            .ok_or(TextureManagerError::TextureNotFound(texture_id))?;
        let view = entry.source.sampling_view();
        let bind_group = Arc::new(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(self.sampler(sampler)),
                },
            ],
            label: Some("shape_texture_bind_group_cached"),
        }));

        self.shape_bind_group_cache
            .write()
            .unwrap()
            .entry(texture_id)
            .or_default()
            .insert(sampler, bind_group.clone());

        Ok(bind_group)
    }

    pub(crate) fn texture_view(&self, texture_id: TextureId) -> Option<TextureView> {
        self.texture_storage
            .read()
            .expect("texture storage lock poisoned")
            .get(&texture_id)
            .map(|entry| entry.source.sampling_view().clone())
    }

    fn texture_commit_lock(&self, texture_id: TextureId) -> Arc<Mutex<()>> {
        self.texture_storage
            .read()
            .expect("texture storage lock poisoned")
            .get(&texture_id)
            .map(|entry| Arc::clone(&entry.commit_lock))
            .unwrap_or_default()
    }

    pub(crate) fn texture_dimensions(&self, texture_id: TextureId) -> Option<(u32, u32)> {
        self.texture_storage
            .read()
            .unwrap()
            .get(&texture_id)
            .map(|entry| entry.source.dimensions())
    }
}

impl TextureManager for WgpuTextureManager {
    type Error = WgpuBackendError;

    fn allocate_texture_with_format(
        &self,
        texture_id: TextureId,
        texture_dimensions: (u32, u32),
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
    ) -> Result<(), Self::Error> {
        self.allocate(
            texture_id,
            texture_dimensions,
            storage_format,
            mipmaps,
            None,
        )
    }

    fn allocate_texture_with_pixels(
        &self,
        texture_id: TextureId,
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
        pixels: TexturePixels<'_>,
    ) -> Result<(), Self::Error> {
        self.allocate(
            texture_id,
            pixels.layout.size,
            storage_format,
            mipmaps,
            Some(pixels),
        )
    }

    fn load_data_into_texture(
        &self,
        texture_id: TextureId,
        origin: (u32, u32),
        pixels: TexturePixels<'_>,
    ) -> Result<(), Self::Error> {
        self.update_slice(texture_id, origin, pixels)
    }

    async fn allocate_texture_with_stream<Source, Chunk, SourceError>(
        &self,
        texture_id: TextureId,
        storage_format: TextureStorageFormat,
        mipmaps: TextureMipmaps,
        layout: TextureUploadLayout,
        source: Source,
    ) -> Result<(), TextureStreamError<Self::Error, SourceError>>
    where
        Source: Stream<Item = Result<Chunk, SourceError>>,
        Chunk: AsRef<[u8]>,
    {
        self.ensure_available()?;
        self.validate_dimensions(layout.size)?;
        let upload = TextureUpload::new(storage_format, layout)?;
        let operation = self.operations.begin(texture_id)?;
        let texture = self.create_texture(
            layout.size,
            storage_format,
            mipmaps,
            TextureUsages::TEXTURE_BINDING,
        )?;
        self.upload_stream(&operation, &texture, upload, source)
            .await?;
        operation.check()?;
        self.submit_mipmaps(&texture);
        operation
            .commit_registration(self, TextureSource::internal(texture, storage_format))
            .map_err(TextureStreamError::Backend)
    }

    async fn stream_data_into_texture<Source, Chunk, SourceError>(
        &self,
        texture_id: TextureId,
        origin: (u32, u32),
        layout: TextureUploadLayout,
        source: Source,
    ) -> Result<(), TextureStreamError<Self::Error, SourceError>>
    where
        Source: Stream<Item = Result<Chunk, SourceError>>,
        Chunk: AsRef<[u8]>,
    {
        self.ensure_available()?;
        let operation = self.operations.begin(texture_id)?;
        let storage = self.update_storage_format(texture_id, origin, layout.size)?;
        let upload = TextureUpload::new(storage, layout)?;
        let patch = self.create_texture(
            layout.size,
            storage,
            TextureMipmaps::None,
            TextureUsages::COPY_SRC,
        )?;
        self.upload_stream(&operation, &patch, upload, source)
            .await?;
        operation
            .commit_update(self, &patch, origin)
            .map_err(TextureStreamError::Backend)
    }

    fn remove_texture(&self, texture_id: TextureId) {
        self.operations.remove(
            texture_id,
            &self.texture_storage,
            &self.shape_bind_group_cache,
            &self.updates,
        );
    }

    fn is_texture_loaded(&self, texture_id: TextureId) -> bool {
        self.texture_storage
            .read()
            .unwrap()
            .contains_key(&texture_id)
    }
}
