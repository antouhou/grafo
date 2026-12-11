use super::WgpuTextureManager;
use wgpu::{
    AddressMode, Device, Extent3d, FilterMode, MipmapFilterMode, Origin3d, Queue, Sampler,
    SamplerDescriptor, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};

#[derive(Clone)]
pub(crate) struct SampledTexture {
    pub(crate) texture: Texture,
    pub(crate) view: TextureView,
}

fn create_transparent_texture_and_sampler(
    device: &Device,
    queue: &Queue,
    label: &'static str,
) -> (SampledTexture, Sampler) {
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
    (SampledTexture { texture, view }, sampler)
}

impl WgpuTextureManager {
    pub(crate) fn transparent_texture_and_sampler(&self) -> &(SampledTexture, Sampler) {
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
        texture_ids: &[u64],
        output: &mut Vec<SampledTexture>,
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
                    Some(entry) => SampledTexture {
                        texture: entry.texture.clone(),
                        view: entry.sampling_view().clone(),
                    },
                    None => transparent.clone(),
                }),
        );
    }
}

#[cfg(test)]
mod tests;
