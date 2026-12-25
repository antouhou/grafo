use super::{TextureManagerError, TextureSource, WgpuTextureManager};
use crate::core::TextureId;
use crate::wgpu_backend::WgpuBackendError;
use wgpu::{
    AddressMode, Device, Extent3d, FilterMode, MipmapFilterMode, Origin3d, Queue, Sampler,
    SamplerDescriptor, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};

fn validate_texture_input(texture: &Texture) -> Result<(), TextureManagerError> {
    if texture.dimension() != TextureDimension::D2
        || texture.sample_count() != 1
        || !texture.usage().contains(TextureUsages::TEXTURE_BINDING)
    {
        return Err(TextureManagerError::InvalidTextureInput);
    }
    match texture.format() {
        TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb
        | TextureFormat::Rgba16Float => Ok(()),
        format => Err(TextureManagerError::UnsupportedTextureFormat(format)),
    }
}

fn create_transparent_texture_and_sampler(
    device: &Device,
    queue: &Queue,
    label: &'static str,
) -> (TextureView, Sampler) {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&TextureViewDescriptor::default());
    let transparent: [u8; 4] = [0, 0, 0, 0];
    queue.write_texture(
        TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        &transparent,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );

    let sampler = device.create_sampler(&SamplerDescriptor {
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Linear,
        ..Default::default()
    });
    (view, sampler)
}

impl WgpuTextureManager {
    /// Register an external texture.
    ///
    /// - Single-sampled 2D texture on the scene's device, one layer, `TEXTURE_BINDING` usage.
    /// - RGBA8 or BGRA8 UNORM (linear or sRGB), or RGBA16Float.
    /// - Shape textures must use premultiplied alpha in linear space.
    ///
    /// Grafo only reads the texture. Call [`Self::mark_texture_changed`] after writes.
    pub fn register_texture(
        &self,
        texture_id: TextureId,
        texture: &Texture,
    ) -> Result<(), WgpuBackendError> {
        self.ensure_available()?;
        validate_texture_input(texture)?;
        if texture.depth_or_array_layers() != 1 {
            return Err(TextureManagerError::InvalidTextureInput.into());
        }
        let operation = self.operations.begin(texture_id)?;
        operation.commit_registration(
            self,
            TextureSource::External {
                view: texture.create_view(&TextureViewDescriptor::default()),
                size: (texture.width(), texture.height()),
            },
        )
    }

    /// Register an external texture view.
    ///
    /// Use a 2D view of one layer. Pass the first visible mip's dimensions as `size`.
    /// See [`Self::register_texture`] for texture requirements.
    pub fn register_texture_view(
        &self,
        texture_id: TextureId,
        view: &TextureView,
        size: (u32, u32),
    ) -> Result<(), WgpuBackendError> {
        self.ensure_available()?;
        let texture = view.texture();
        validate_texture_input(texture)?;
        let matches_mip = (0..texture.mip_level_count()).any(|level| {
            let extent = texture.size().mip_level_size(level, TextureDimension::D2);
            (extent.width, extent.height) == size
        });
        if !matches_mip {
            return Err(TextureManagerError::InvalidViewSize(size).into());
        }
        self.operations.begin(texture_id)?.commit_registration(
            self,
            TextureSource::External {
                view: view.clone(),
                size,
            },
        )
    }

    /// Notify scenes that a texture changed.
    ///
    /// After submitting pixel and mipmap updates, call once per affected ID before rendering.
    pub fn mark_texture_changed(&self, texture_id: TextureId) -> Result<(), WgpuBackendError> {
        self.ensure_available()?;
        let storage = self
            .texture_storage
            .read()
            .expect("texture storage lock poisoned");
        if !storage.contains_key(&texture_id) {
            return Err(TextureManagerError::TextureNotFound(texture_id).into());
        }
        self.updates.publish(texture_id);
        Ok(())
    }

    pub(crate) fn transparent_texture_and_sampler(&self) -> &(TextureView, Sampler) {
        self.resources.transparent_texture.get_or_init(|| {
            create_transparent_texture_and_sampler(
                &self.device,
                &self.queue,
                "default_transparent_texture",
            )
        })
    }

    /// Replaces `output` with sampling resources in ID order.
    /// Missing IDs share a transparent texture.
    pub(crate) fn resolve_texture_inputs(
        &self,
        texture_ids: &[TextureId],
        output: &mut Vec<TextureView>,
    ) {
        output.clear();
        if texture_ids.is_empty() {
            return;
        }
        output.reserve(texture_ids.len());
        let (transparent, _) = self.transparent_texture_and_sampler();
        let storage = self
            .texture_storage
            .read()
            .expect("texture storage lock poisoned");
        output.extend(
            texture_ids
                .iter()
                .map(|texture_id| match storage.get(texture_id) {
                    Some(entry) => entry.source.sampling_view().clone(),
                    None => transparent.clone(),
                }),
        );
    }
}

#[cfg(test)]
mod tests;
