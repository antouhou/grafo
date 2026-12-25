use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBindingType, BufferSize,
    Device, Sampler, SamplerBindingType, ShaderStages, TextureSampleType, TextureView,
    TextureViewDimension,
};

pub(crate) fn backdrop_layer_params(
    capture_origin: (i32, i32),
    source_size: (u32, u32),
) -> [i32; 4] {
    // WGPU's texture dimension limit is below i32::MAX.
    [
        capture_origin.0,
        capture_origin.1,
        i32::try_from(source_size.0).expect("backdrop source width must fit in i32"),
        i32::try_from(source_size.1).expect("backdrop source height must fit in i32"),
    ]
}

/// Creates the layout for input textures followed by their shared sampler at group 0.
pub(crate) fn create_effect_input_bind_group_layout(
    device: &Device,
    input_count: u32,
) -> BindGroupLayout {
    let mut entries = Vec::with_capacity(input_count as usize + 1);
    for binding in 0..input_count {
        entries.push(BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                multisampled: false,
                view_dimension: TextureViewDimension::D2,
                sample_type: TextureSampleType::Float { filterable: true },
            },
            count: None,
        });
    }
    entries.push(BindGroupLayoutEntry {
        binding: input_count,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Sampler(SamplerBindingType::Filtering),
        count: None,
    });
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("effect_input_bgl"),
        entries: &entries,
    })
}

/// Creates the user parameter uniform layout at group 1, binding 0.
pub(crate) fn create_effect_params_bind_group_layout(
    device: &Device,
    size: BufferSize,
) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("effect_params_bgl"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(size),
            },
            count: None,
        }],
    })
}

pub(crate) fn create_backdrop_layer_composite_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    foreground_view: &TextureView,
    params_buffer: &Buffer,
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("backdrop_layer_composite_bind_group"),
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(foreground_view),
            },
            BindGroupEntry {
                binding: 1,
                resource: params_buffer.as_entire_binding(),
            },
        ],
    })
}

/// Creates a texture binding for effect input or compositing.
pub(crate) fn create_texture_sample_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    texture_view: &TextureView,
    sampler: &Sampler,
    label: Option<&str>,
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label,
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(texture_view),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// Create a bind group for effect parameter uniforms.
pub(crate) fn create_params_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    buffer: &Buffer,
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("effect_params_bg"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}
