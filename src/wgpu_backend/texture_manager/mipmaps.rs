use super::WgpuTextureManager;
use wgpu::{
    BindGroupDescriptor, BindGroupEntry, BindingResource, Color, ColorTargetState, ColorWrites,
    CommandEncoder, CommandEncoderDescriptor, Device, FragmentState, LoadOp, Operations,
    RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor,
    ShaderModuleDescriptor, ShaderSource, StoreOp, Texture, TextureFormat, TextureView,
    TextureViewDescriptor, VertexState,
};

const MIPMAP_SHADER: &str = include_str!("../../shaders/texture_mipmaps.wgsl");

fn create_pipeline(device: &Device, format: TextureFormat) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("texture_mipmaps"),
        source: ShaderSource::Wgsl(MIPMAP_SHADER.into()),
    });
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("texture_mipmaps"),
        layout: None,
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vertex_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fragment_main"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn mipmap_view(texture: &Texture, level: u32) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        label: Some("texture_mipmap"),
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

impl WgpuTextureManager {
    pub(super) fn generate_mipmaps(&self, encoder: &mut CommandEncoder, texture: &Texture) {
        if texture.mip_level_count() == 1 {
            return;
        }
        let pipeline_cache = match texture.format() {
            TextureFormat::Rgba8UnormSrgb => &self.resources.rgba8_srgb_mipmap_pipeline,
            TextureFormat::Rgba16Float => &self.resources.rgba16_float_mipmap_pipeline,
            _ => unreachable!("managed textures use RGBA8 sRGB or RGBA16 float"),
        };
        let pipeline =
            pipeline_cache.get_or_init(|| create_pipeline(&self.device, texture.format()));
        let layout = pipeline.get_bind_group_layout(0);
        let mut source = mipmap_view(texture, 0);
        for level in 1..texture.mip_level_count() {
            let destination = mipmap_view(texture, level);
            let binding = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("texture_mipmap_source"),
                layout: &layout,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&source),
                }],
            });
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("generate_texture_mipmap"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &destination,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::TRANSPARENT),
                            store: StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &binding, &[]);
                pass.draw(0..3, 0..1);
            }
            source = destination;
        }
    }

    pub(super) fn submit_mipmaps(&self, texture: &Texture) {
        if texture.mip_level_count() == 1 {
            return;
        }
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("generate_texture_mipmaps"),
            });
        self.generate_mipmaps(&mut encoder, texture);
        self.queue.submit([encoder.finish()]);
    }
}
