use super::execution::blending::BlendPipelineResources;
use super::execution::effects::{
    compile_composite_pipeline, EffectExecutionResources, EffectRegistry,
};
use super::execution::shapes::ShapeExecutionResources;
use super::execution::textures::IntermediateTextureResources;
use super::resources::{
    BackdropPipelineResources, BackendResources, Buffers, RendererPipelineResources,
};
use super::{WgpuBackend, WgpuContext};
use crate::core::Viewport;
use crate::render_backend::Msaa;
use std::sync::Arc;
use wgpu::TextureFormat;

impl WgpuBackend {
    pub(in crate::wgpu_backend) fn initialize(
        context: Arc<WgpuContext>,
        format: TextureFormat,
        physical_size: (u32, u32),
        scale_factor: f64,
        requested_msaa: Msaa,
    ) -> Self {
        let effective_msaa = context.msaa.effective_mode(format, requested_msaa);
        let device = context.device.clone();
        let pipeline_resources = RendererPipelineResources::new(
            &context,
            format,
            physical_size,
            scale_factor,
            effective_msaa.sample_count(),
        );
        let queue = context.queue.clone();
        let effect_registry = EffectRegistry::new(&device);

        let supports_base_vertex = context.supports_base_vertex;
        Self {
            context,
            device,
            queue,
            render_format: format,
            readback_bytes: Vec::new(),
            viewport: Viewport {
                physical_size,
                scale_factor,
            },
            pipeline_resources,
            argb_readback: None,
            byte_readback: None,
            retained_output: None,
            is_dirty_region_overlay_enabled: false,
            requested_msaa,
            effective_msaa,
            msaa_color_texture: None,
            msaa_color_texture_view: None,
            depth_stencil_texture: None,
            depth_stencil_view: None,
            effect_registry,
            #[cfg(feature = "render_metrics")]
            last_phase_timings: Default::default(),
            #[cfg(feature = "render_metrics")]
            last_retained_output_update_cpu_time: Default::default(),
            resources: BackendResources {
                shape_execution: ShapeExecutionResources::new(),
                effect_execution: EffectExecutionResources::default(),
                textures: IntermediateTextureResources::new(),
                #[cfg(feature = "render_metrics")]
                pipeline_switch_counts: Default::default(),
                #[cfg(feature = "render_metrics")]
                shape_mask_effect_cache_metrics: Default::default(),
                buffers: Buffers {
                    supports_base_vertex,
                    aggregated_vertex_buffer: None,
                    aggregated_index_buffer: None,
                    aggregated_instance_transform_buffer: None,
                    aggregated_instance_color_buffer: None,
                    aggregated_instance_metadata_buffer: None,
                },
            },
        }
    }

    pub(super) fn set_render_format(&mut self, format: TextureFormat) {
        if self.render_format != format {
            self.effect_registry
                .recreate_pipelines(&self.device, format);
            self.configure_rendering(format, self.requested_msaa);
        }
    }

    pub(super) fn configure_rendering(&mut self, format: TextureFormat, requested: Msaa) {
        self.requested_msaa = requested;
        let effective = self.context.msaa.effective_mode(format, requested);
        if self.effective_msaa != effective {
            self.invalidate_render_targets();
        } else if self.render_format != format {
            self.invalidate_color_targets();
        } else {
            return;
        }
        self.render_format = format;
        self.effective_msaa = effective;
        self.recreate_pipelines();
    }

    fn recreate_pipelines(&mut self) {
        let sample_count = self.effective_msaa.sample_count();
        self.pipeline_resources
            .shapes
            .variants
            .reconfigure(self.render_format, sample_count);
        self.resources
            .shape_execution
            .texture_materials
            .invalidate_bindings();

        self.resources.textures.clear_shape_mask_effects();
        self.pipeline_resources.composite_resources =
            compile_composite_pipeline(&self.device, self.render_format, sample_count);
        self.pipeline_resources.blending = BlendPipelineResources::new(
            &self.device,
            self.render_format,
            sample_count,
            &self.pipeline_resources.shapes.layouts.uniform,
            &self
                .pipeline_resources
                .composite_resources
                .bind_group_layout,
        );
        self.pipeline_resources
            .shape_mask_effects
            .recreate_pipeline(&self.device, self.render_format);

        self.pipeline_resources.backdrops = BackdropPipelineResources::new(
            &self.device,
            self.render_format,
            &self
                .pipeline_resources
                .composite_resources
                .bind_group_layout,
        );

        for resources in self.resources.shape_execution.draws.values_mut() {
            resources.clear_under_fill_binding();
        }

        self.resources
            .effect_execution
            .backdrop_composites
            .invalidate_bindings();
    }
}
