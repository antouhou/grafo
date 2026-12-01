use crate::core::cache::FrameCache;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindingResource,
    CommandEncoder, Device, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureViewDescriptor,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct DestinationDescriptor {
    size: [u32; 2],
    format: TextureFormat,
    sample_count: u32,
}

struct DestinationSnapshot {
    texture: Texture,
    layout: BindGroupLayout,
    binding: BindGroup,
}

impl DestinationSnapshot {
    fn new(device: &Device, source: &Texture, layout: &BindGroupLayout) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("multisample_blend_destination"),
            size: source.size(),
            mip_level_count: 1,
            sample_count: source.sample_count(),
            dimension: TextureDimension::D2,
            format: source.format(),
            usage: TextureUsages::COPY_DST
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let binding = device.create_bind_group(&BindGroupDescriptor {
            label: Some("multisample_blend_destination"),
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&view),
            }],
        });
        Self {
            texture,
            layout: layout.clone(),
            binding,
        }
    }
}

pub(in crate::wgpu_backend::execution) struct BlendDestinationSnapshots {
    snapshots: FrameCache<DestinationDescriptor, DestinationSnapshot>,
}

impl Default for BlendDestinationSnapshots {
    fn default() -> Self {
        Self {
            snapshots: FrameCache::new(),
        }
    }
}

impl BlendDestinationSnapshots {
    pub(in crate::wgpu_backend::execution) fn finish_render(&mut self) {
        drop(self.snapshots.end_frame());
    }

    pub(in crate::wgpu_backend::execution) fn prepare(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        source: &Texture,
        layout: &BindGroupLayout,
    ) -> BindGroup {
        let descriptor = DestinationDescriptor {
            size: [source.width(), source.height()],
            format: source.format(),
            sample_count: source.sample_count(),
        };
        let (snapshot, _) = self.snapshots.get_or_insert_with(descriptor, || {
            DestinationSnapshot::new(device, source, layout)
        });
        if snapshot.layout != *layout {
            *snapshot = DestinationSnapshot::new(device, source, layout);
        }
        // Each copy follows the previous blend pass, so matching attachments share storage.
        encoder.copy_texture_to_texture(
            source.as_image_copy(),
            snapshot.texture.as_image_copy(),
            source.size(),
        );
        snapshot.binding.clone()
    }
}
