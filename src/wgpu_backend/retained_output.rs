use super::execution::effects;
use super::execution::targets::{self, RegionClear};
use super::resources::RendererPipelineResources;
use super::texture_sampling::TextureSamplerKey;
use crate::core::{TextureMipmapMode, UnsignedPhysicalRect};
use crate::render_backend::render_target::{
    CompressionCurve, SurfaceColorSpace, SurfaceFormat, DEFAULT_REFERENCE_WHITE_NITS,
};
use bytemuck::{Pod, Zeroable};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    Backend, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBindingType, BufferUsages, Color, ColorTargetState, ColorWrites, CommandEncoder,
    CompareFunction, CompositeAlphaMode, DepthStencilState, Device, Extent3d, FragmentState,
    LoadOp, MultisampleState, Operations, PipelineCompilationOptions, PipelineLayout,
    PipelineLayoutDescriptor, Queue, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, StoreOp, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
    VertexState,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfacePresentationUniforms {
    hdr_headroom: f32,
    linear_output_scale: f32,
    padding: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct OutputColorFormat {
    pub(super) texture_format: TextureFormat,
    color_space: SurfaceColorSpace,
    alpha_mode: CompositeAlphaMode,
    compression_curve: Option<CompressionCurve>,
    needs_linear_output_scale: bool,
}

impl OutputColorFormat {
    pub fn for_surface(
        format: SurfaceFormat,
        alpha_mode: CompositeAlphaMode,
        backend: Backend,
        surface_auto_compression: Option<CompressionCurve>,
        needs_linear_output_scale: bool,
    ) -> Self {
        let alpha_mode = match (backend, alpha_mode) {
            // wgpu 30.0.2 advertises PostMultiplied for nonopaque CAMetalLayers.
            (Backend::Metal, CompositeAlphaMode::PostMultiplied) => {
                CompositeAlphaMode::PreMultiplied
            }
            (
                _,
                mode @ (CompositeAlphaMode::PreMultiplied | CompositeAlphaMode::PostMultiplied),
            ) => mode,
            _ => CompositeAlphaMode::Opaque,
        };
        Self {
            texture_format: format.texture_format.into(),
            color_space: format.color_space,
            alpha_mode,
            compression_curve: surface_auto_compression,
            needs_linear_output_scale,
        }
    }

    pub fn opaque(texture_format: TextureFormat) -> Self {
        Self {
            texture_format,
            color_space: SurfaceColorSpace::Srgb,
            alpha_mode: CompositeAlphaMode::Opaque,
            compression_curve: None,
            needs_linear_output_scale: false,
        }
    }

    fn has_compression(self) -> bool {
        self.compression_curve.is_some()
            && !matches!(
                self.color_space,
                SurfaceColorSpace::Srgb | SurfaceColorSpace::DisplayP3
            )
    }

    fn needs_sdr_clamp(self) -> bool {
        // UNORM clips on write. Encoded premultiplied output must clip before multiplying by alpha.
        let clips_on_write = matches!(
            self.texture_format.remove_srgb_suffix(),
            TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm | TextureFormat::Rgb10a2Unorm
        );
        matches!(
            self.color_space,
            SurfaceColorSpace::Srgb | SurfaceColorSpace::DisplayP3
        ) && (!clips_on_write || self.alpha_mode == CompositeAlphaMode::PreMultiplied)
    }
}

fn create_output_pipeline(
    device: &Device,
    shader: &ShaderModule,
    output_format: OutputColorFormat,
    fragment_entry_point: &str,
    sample_count: u32,
    depth_stencil: Option<DepthStencilState>,
    layout: Option<&PipelineLayout>,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(fragment_entry_point),
        layout,
        vertex: VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(FragmentState {
            module: shader,
            entry_point: Some(fragment_entry_point),
            compilation_options: PipelineCompilationOptions {
                constants: &[
                    (
                        "has_compression",
                        f64::from(output_format.has_compression()),
                    ),
                    (
                        "use_reinhard_compression",
                        f64::from(
                            output_format.compression_curve == Some(CompressionCurve::Reinhard),
                        ),
                    ),
                    (
                        "linear_output",
                        f64::from(
                            output_format.color_space == SurfaceColorSpace::ExtendedSrgbLinear,
                        ),
                    ),
                    (
                        "needs_linear_output_scale",
                        f64::from(output_format.needs_linear_output_scale),
                    ),
                    ("clamp_to_sdr", f64::from(output_format.needs_sdr_clamp())),
                    (
                        "attachment_is_srgb",
                        f64::from(output_format.texture_format.is_srgb()),
                    ),
                    (
                        "straight_alpha",
                        f64::from(output_format.alpha_mode == CompositeAlphaMode::PostMultiplied),
                    ),
                    (
                        "premultiplied_alpha",
                        f64::from(output_format.alpha_mode == CompositeAlphaMode::PreMultiplied),
                    ),
                    (
                        "output_is_display_p3",
                        f64::from(matches!(
                            output_format.color_space,
                            SurfaceColorSpace::DisplayP3 | SurfaceColorSpace::ExtendedDisplayP3
                        )),
                    ),
                    (
                        "output_is_pq",
                        f64::from(matches!(
                            output_format.color_space,
                            SurfaceColorSpace::Bt2100Pq { .. }
                        )),
                    ),
                    (
                        "output_is_hlg",
                        f64::from(matches!(
                            output_format.color_space,
                            SurfaceColorSpace::Bt2100Hlg { .. }
                        )),
                    ),
                    (
                        "reference_white_nits",
                        match output_format.color_space {
                            SurfaceColorSpace::Bt2100Pq {
                                reference_white_nits,
                            }
                            | SurfaceColorSpace::Bt2100Hlg {
                                reference_white_nits,
                            } => f64::from(reference_white_nits),
                            _ => f64::from(DEFAULT_REFERENCE_WHITE_NITS),
                        },
                    ),
                ],
                ..Default::default()
            },
            targets: &[Some(ColorTargetState {
                format: output_format.texture_format,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil,
        multisample: MultisampleState {
            count: sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache: None,
    })
}

pub(super) struct RetainedOutputResources {
    shader: ShaderModule,
    texture_layout: BindGroupLayout,
    presentation_uniform_layout: BindGroupLayout,
    presentation_layout: PipelineLayout,
}

impl RetainedOutputResources {
    pub fn new(device: &Device) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("retained_output"),
            source: ShaderSource::Wgsl(
                concat!(
                    include_str!("../shaders/tone_mapping.wgsl"),
                    "\n",
                    include_str!("../shaders/retained_output.wgsl"),
                )
                .into(),
            ),
        });
        let texture_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("retained_output_texture"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let presentation_uniform_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("surface_presentation_uniforms"),
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let presentation_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("present_retained_output"),
            bind_group_layouts: &[Some(&texture_layout), Some(&presentation_uniform_layout)],
            immediate_size: 0,
        });
        Self {
            shader,
            texture_layout,
            presentation_uniform_layout,
            presentation_layout,
        }
    }
}

/// One persistent image shared by all destinations of this scene.
pub(super) struct RetainedOutput {
    pub texture: Texture,
    pub view: TextureView,
    clear_pipeline: RenderPipeline,
    present_binding: BindGroup,
    blit_binding: Option<BindGroup>,
    last_output_view: Option<TextureView>,
}

impl RetainedOutput {
    pub fn new(
        device: &Device,
        resources: &RetainedOutputResources,
        size: (u32, u32),
        render_format: TextureFormat,
        samples: u32,
    ) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("retained_output"),
            size: Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: render_format,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let clear_pipeline = create_output_pipeline(
            device,
            &resources.shader,
            OutputColorFormat::opaque(render_format),
            "fs_clear",
            samples,
            Some(DepthStencilState {
                format: TextureFormat::Depth24PlusStencil8,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            None,
        );
        let present_binding = device.create_bind_group(&BindGroupDescriptor {
            label: Some("retained_output"),
            layout: &resources.texture_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&view),
            }],
        });
        Self {
            texture,
            view,
            clear_pipeline,
            present_binding,
            blit_binding: None,
            last_output_view: None,
        }
    }

    /// A new destination needs all pixels, even if the retained image did not change.
    pub(super) fn plan_view_update<'view>(
        &mut self,
        output: Option<&'view TextureView>,
        damage: Option<UnsignedPhysicalRect>,
    ) -> Option<(&'view TextureView, UnsignedPhysicalRect)> {
        if self.last_output_view.as_ref() == output {
            return output.zip(damage);
        }
        self.last_output_view = output.cloned();
        let view = output?;
        let size = (self.texture.width(), self.texture.height());
        Some((view, UnsignedPhysicalRect::from_size(size.into())))
    }

    pub(super) fn write_to_view(
        &mut self,
        device: &Device,
        pipelines: &RendererPipelineResources,
        encoder: &mut CommandEncoder,
        output: &TextureView,
        region: UnsignedPhysicalRect,
    ) {
        let binding = self.blit_binding.get_or_insert_with(|| {
            // The two images have identical dimensions. Keep adjacent texels separate.
            let sampler = pipelines
                .shapes
                .texture_manager
                .sampler(TextureSamplerKey::Nearest {
                    mipmap: TextureMipmapMode::None,
                });
            effects::create_texture_sample_bind_group(
                device,
                &pipelines.composite_resources.bind_group_layout,
                &self.view,
                sampler,
                Some("retained_output_blit"),
            )
        });
        let is_partial_update =
            region.width() != self.texture.width() || region.height() != self.texture.height();
        targets::blit_texture(
            encoder,
            output,
            &pipelines.backdrops.texture_blit_pipeline,
            binding,
            is_partial_update.then_some(region),
            "write_retained_output",
        );
    }

    /// Clears changed pixels at the start of the scene's first render pass.
    pub fn region_clear(&self, scissor: UnsignedPhysicalRect) -> RegionClear<'_> {
        RegionClear {
            pipeline: &self.clear_pipeline,
            scissor,
        }
    }
}

/// Presentation pipelines for one window surface configuration.
pub(super) struct SurfacePresentation {
    present_pipeline: RenderPipeline,
    dirty_region_overlay_pipeline: RenderPipeline,
    uniform_buffer: Buffer,
    uniform_binding: BindGroup,
}

impl SurfacePresentation {
    pub fn new(
        device: &Device,
        resources: &RetainedOutputResources,
        output_format: OutputColorFormat,
        hdr_headroom: Option<f32>,
        linear_output_scale: f32,
    ) -> Self {
        let present_pipeline = create_output_pipeline(
            device,
            &resources.shader,
            output_format,
            "fs_present",
            1,
            None,
            Some(&resources.presentation_layout),
        );
        let dirty_region_overlay_pipeline = create_output_pipeline(
            device,
            &resources.shader,
            output_format,
            "fs_dirty_region_overlay",
            1,
            None,
            Some(&resources.presentation_layout),
        );
        let uniforms = SurfacePresentationUniforms {
            hdr_headroom: hdr_headroom.unwrap_or(0.0),
            linear_output_scale,
            padding: [0.0; 2],
        };
        let uniform_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("surface_presentation_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let uniform_binding = device.create_bind_group(&BindGroupDescriptor {
            label: Some("surface_presentation_uniforms"),
            layout: &resources.presentation_uniform_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            present_pipeline,
            dirty_region_overlay_pipeline,
            uniform_buffer,
            uniform_binding,
        }
    }

    pub(super) fn update_display_settings(
        &self,
        queue: &Queue,
        hdr_headroom: Option<f32>,
        linear_output_scale: f32,
    ) {
        let uniforms = SurfacePresentationUniforms {
            hdr_headroom: hdr_headroom.unwrap_or(0.0),
            linear_output_scale,
            padding: [0.0; 2],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Copies the clean scene to the disposable output.
    pub fn present(
        &self,
        encoder: &mut CommandEncoder,
        retained: &RetainedOutput,
        output: &TextureView,
        overlay: Option<UnsignedPhysicalRect>,
    ) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("present_retained_output"),
            color_attachments: &[Some(RenderPassColorAttachment {
                depth_slice: None,
                view: output,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::TRANSPARENT),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.present_pipeline);
        pass.set_bind_group(0, &retained.present_binding, &[]);
        pass.set_bind_group(1, &self.uniform_binding, &[]);
        pass.draw(0..3, 0..1);
        if let Some(scissor) = overlay {
            targets::set_scissor(&mut pass, scissor);
            pass.set_pipeline(&self.dirty_region_overlay_pipeline);
            pass.draw(0..3, 0..1);
        }
    }
}
