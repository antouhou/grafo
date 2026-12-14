use super::execution::blending::BlendPipelineResources;
use super::execution::effects;
use super::execution::shape_mask_effects::ShapeMaskEffectRendererResources;
use super::execution::shapes::coverage;
use super::execution::shapes::{ShapePipelineLayouts, ShapePipelineVariants};
use super::resources::{BackdropPipelineResources, RendererPipelineResources, ShapePipelines};
use super::{WgpuBackend, WgpuContext};
use crate::core::util::to_logical;
use crate::wgpu_backend::pipeline::Uniforms;
use std::sync::Arc;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindingResource,
    BufferUsages, Device, FilterMode, MipmapFilterMode, Sampler, SamplerDescriptor, TextureFormat,
    TextureView,
};

impl ShapePipelines {
    pub(in crate::wgpu_backend) fn new(
        context: &WgpuContext,
        format: TextureFormat,
        physical_size: (u32, u32),
        scale_factor: f64,
        msaa_sample_count: u32,
        gradient_layout: Option<BindGroupLayout>,
    ) -> Self {
        let device = &context.device;
        let canvas_logical_size = to_logical(physical_size, scale_factor);

        let layouts = ShapePipelineLayouts::new(device, gradient_layout);
        let and_uniforms = Uniforms::new(
            canvas_logical_size.0,
            canvas_logical_size.1,
            scale_factor as f32,
        );
        let decrementing_uniforms = and_uniforms;
        let create_uniform_buffer = |uniforms: &Uniforms| {
            device.create_buffer_init(&BufferInitDescriptor {
                label: Some("shape_uniforms"),
                contents: bytemuck::bytes_of(uniforms),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            })
        };
        let and_uniform_buffer = create_uniform_buffer(&and_uniforms);
        let decrementing_uniform_buffer = create_uniform_buffer(&decrementing_uniforms);
        let empty_coverage = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("empty_coverage"),
            contents: &[0; 64],
            usage: BufferUsages::STORAGE,
        });
        let and_bind_group = coverage::create_bind_group(
            device,
            &layouts.uniform,
            &and_uniform_buffer,
            [&empty_coverage; 3],
            Some(&empty_coverage),
        );
        let decrementing_bind_group = coverage::create_bind_group(
            device,
            &layouts.uniform,
            &decrementing_uniform_buffer,
            [&empty_coverage; 3],
            Some(&empty_coverage),
        );
        let linear_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let (transparent, sampler) = context.texture_manager.transparent_texture_and_sampler();
        let default_background_texture_bind_group =
            WgpuBackend::create_default_shape_texture_bind_group(
                device,
                &transparent.view,
                sampler,
                &layouts.background_texture,
            );
        let default_foreground_texture_bind_group =
            WgpuBackend::create_default_shape_texture_bind_group(
                device,
                &transparent.view,
                sampler,
                &layouts.foreground_texture,
            );
        Self {
            variants: ShapePipelineVariants::new(device, format, msaa_sample_count),
            layouts,
            empty_coverage,
            and_bind_group,
            decrementing_bind_group,
            default_shape_texture_bind_groups: [
                Arc::new(default_background_texture_bind_group),
                Arc::new(default_foreground_texture_bind_group),
            ],
            texture_manager: context.texture_manager.clone(),
            and_uniforms,
            and_uniform_buffer,
            decrementing_uniforms,
            decrementing_uniform_buffer,
            linear_clamp_sampler,
        }
    }
}

impl BackdropPipelineResources {
    pub(in crate::wgpu_backend) fn new(
        device: &Device,
        format: TextureFormat,
        composite_layout: &BindGroupLayout,
    ) -> Self {
        Self {
            texture_blit_pipeline: effects::compile_texture_blit_pipeline(
                device,
                format,
                composite_layout,
            ),
            layer_composite_resources: effects::compile_backdrop_layer_composite_pipeline(
                device, format,
            ),
        }
    }
}

impl RendererPipelineResources {
    pub(in crate::wgpu_backend) fn new(
        context: &WgpuContext,
        format: TextureFormat,
        physical_size: (u32, u32),
        scale_factor: f64,
        msaa_sample_count: u32,
    ) -> Self {
        let device = &context.device;
        let shapes = ShapePipelines::new(
            context,
            format,
            physical_size,
            scale_factor,
            msaa_sample_count,
            None,
        );
        let composite_resources =
            effects::compile_composite_pipeline(device, format, msaa_sample_count);
        let blending = BlendPipelineResources::new(
            device,
            format,
            msaa_sample_count,
            &shapes.layouts.uniform,
            &composite_resources.bind_group_layout,
        );
        let backdrops =
            BackdropPipelineResources::new(device, format, &composite_resources.bind_group_layout);
        Self {
            shapes,
            blending,
            shape_mask_effects: ShapeMaskEffectRendererResources::new(device, format),
            effect_sampler: device.create_sampler(&SamplerDescriptor {
                address_mode_u: AddressMode::ClampToEdge,
                address_mode_v: AddressMode::ClampToEdge,
                address_mode_w: AddressMode::ClampToEdge,
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                mipmap_filter: MipmapFilterMode::Linear,
                ..Default::default()
            }),
            composite_resources,
            backdrops,
        }
    }
}

impl WgpuBackend {
    fn create_default_shape_texture_bind_group(
        device: &Device,
        texture_view: &TextureView,
        sampler: &Sampler,
        shape_texture_bind_group_layout: &BindGroupLayout,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            layout: shape_texture_bind_group_layout,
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
            label: Some("default_shape_texture_bind_group_transparent"),
        })
    }
}
