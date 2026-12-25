use super::retained_output::{OutputColorFormat, SurfacePresentation};
use super::surface_format::{
    render_format_for_surface, resolve_surface_display_settings, surface_format_settings,
    SurfaceDisplaySettings, SurfaceFormatSettings, SurfaceOutputLuminance,
};
use super::{BackendCreationError, SurfaceError, WgpuBackend, WgpuBackendError, WgpuContext};
use crate::core::util::to_logical;
use crate::core::Viewport;
use crate::render_backend::render_target::{
    CompressionCurve, HdrHeadroomConfig, RenderTargetError, Surface, SurfaceFormat,
    SurfaceFormatConfig, SurfaceOptions,
};
use crate::wgpu_backend::pipeline::{create_and_depth_texture, create_msaa_color_texture};
use std::sync::Arc;
use tracing::warn;
use wgpu::{
    DisplayHdrInfo, PresentMode, Surface as WgpuSurface, SurfaceConfiguration, SurfaceTarget,
};

/// WGPU handle, configuration, and presentation resources for a Grafo surface.
pub struct WgpuSurfaceState {
    pub(super) presentation: SurfacePresentation,
    pub(super) surface: Option<WgpuSurface<'static>>,
    pub(super) configuration: SurfaceConfiguration,
    pub(super) context: Arc<WgpuContext>,
    pub(super) transparent: bool,
    pub(super) format_config: SurfaceFormatConfig,
    pub(super) hdr_headroom_config: HdrHeadroomConfig,
    pub(super) surface_auto_compression: Option<CompressionCurve>,
    pub(super) format_settings: SurfaceFormatSettings,
    pub(super) display_settings: SurfaceDisplaySettings,
}

impl WgpuSurfaceState {
    pub(super) fn handle(&self) -> Result<&WgpuSurface<'static>, SurfaceError> {
        self.surface.as_ref().ok_or(SurfaceError::Lost)
    }

    pub(crate) fn format_config(&self) -> SurfaceFormatConfig {
        self.format_config
    }

    pub(crate) fn format(&self) -> SurfaceFormat {
        self.display_settings.format
    }

    pub(crate) fn hdr_headroom_config(&self) -> HdrHeadroomConfig {
        self.hdr_headroom_config
    }

    pub(crate) fn hdr_headroom(&self) -> Option<f32> {
        self.display_settings.hdr_headroom
    }

    fn apply_display_settings(&mut self, settings: SurfaceDisplaySettings) {
        if self.display_settings.requires_pipeline_rebuild(&settings) {
            self.presentation = SurfacePresentation::new(
                &self.context.device,
                &self.context.retained_output_resources,
                OutputColorFormat::for_surface(
                    settings.format,
                    self.configuration.alpha_mode,
                    self.context.adapter.get_info().backend,
                    self.surface_auto_compression,
                    settings.needs_linear_output_scale(),
                ),
                settings.hdr_headroom,
                settings.linear_output_scale,
            );
        } else if self.display_settings != settings {
            self.presentation.update_display_settings(
                &self.context.queue,
                settings.hdr_headroom,
                settings.linear_output_scale,
            );
        }
        self.display_settings = settings;
    }

    pub(crate) fn refresh_display_info(&mut self) -> Result<(), SurfaceError> {
        if !self
            .format_settings
            .needs_display_info(self.hdr_headroom_config)
        {
            return Ok(());
        }
        let display_hdr_info = self.handle()?.display_hdr_info(&self.context.adapter);
        let settings = resolve_surface_display_settings(
            self.format_settings,
            self.hdr_headroom_config,
            &display_hdr_info,
            SurfaceOutputLuminance::for_backend(self.context.adapter.get_info().backend),
        );
        self.apply_display_settings(settings);
        Ok(())
    }

    pub(crate) fn set_format_config(
        &mut self,
        format_config: SurfaceFormatConfig,
    ) -> Result<bool, BackendCreationError> {
        let capabilities = self.handle()?.get_capabilities(&self.context.adapter);
        let output_luminance =
            SurfaceOutputLuminance::for_backend(self.context.adapter.get_info().backend);
        let format_settings = surface_format_settings(&capabilities, format_config)?;
        if self.format_settings == format_settings {
            self.format_config = format_config;
            return Ok(false);
        }

        let display_hdr_info = if format_settings.needs_display_info(self.hdr_headroom_config) {
            self.handle()?.display_hdr_info(&self.context.adapter)
        } else {
            DisplayHdrInfo::default()
        };
        let settings = resolve_surface_display_settings(
            format_settings,
            self.hdr_headroom_config,
            &display_hdr_info,
            output_luminance,
        );
        let texture_format = settings.format.texture_format.into();
        let color_space = settings.format.color_space.into();
        let needs_configuration = self.configuration.format != texture_format
            || self.configuration.color_space != color_space;
        self.apply_display_settings(settings);
        self.configuration.format = texture_format;
        self.configuration.color_space = color_space;
        self.format_config = format_config;
        self.format_settings = format_settings;
        Ok(needs_configuration)
    }
}

impl Surface<WgpuSurfaceState> {
    /// Recreates a lost surface for the supplied target using the current rendering settings.
    /// On Metal, call from the main thread to resolve automatic display settings.
    pub fn recreate(
        &mut self,
        target: impl Into<SurfaceTarget<'static>>,
    ) -> Result<(), BackendCreationError> {
        // Release the lost surface before binding the target again.
        drop(self.resource_mut().surface.take());
        self.invalidate();
        let resource = self.resource();
        *self = resource.context.create_surface(
            target,
            self.size(),
            SurfaceOptions {
                vsync: self.vsync(),
                transparent: resource.transparent,
                format_config: resource.format_config,
                hdr_headroom_config: resource.hdr_headroom_config,
                surface_auto_compression: resource.surface_auto_compression,
            },
        )?;
        Ok(())
    }
}

impl WgpuBackend {
    fn invalidate_render_targets(&mut self) {
        self.invalidate_color_targets();
        self.depth_stencil_texture = None;
        self.depth_stencil_view = None;
    }

    pub(in crate::wgpu_backend) fn resize(&mut self, viewport: Viewport) {
        if self.context.ensure_available().is_err() {
            return;
        }
        let physical_size_changed = self.viewport.physical_size != viewport.physical_size;
        let should_rebuild_coverage =
            physical_size_changed || self.viewport.scale_factor != viewport.scale_factor;
        self.viewport = viewport;
        let new_physical_size = viewport.physical_size;

        let pipelines = &mut self.pipeline_resources.shapes;
        let logical_size = to_logical(new_physical_size, self.viewport.scale_factor);
        pipelines.and_uniforms.canvas_size = [logical_size.0, logical_size.1];
        pipelines.and_uniforms.scale_factor = self.viewport.scale_factor as f32;

        pipelines.decrementing_uniforms.canvas_size = [logical_size.0, logical_size.1];
        pipelines.decrementing_uniforms.scale_factor = self.viewport.scale_factor as f32;

        self.queue.write_buffer(
            &pipelines.and_uniform_buffer,
            0,
            bytemuck::cast_slice(&[pipelines.and_uniforms]),
        );
        self.queue.write_buffer(
            &pipelines.decrementing_uniform_buffer,
            0,
            bytemuck::cast_slice(&[pipelines.decrementing_uniforms]),
        );
        if should_rebuild_coverage {
            let shapes = &mut self.resources.shape_execution;
            shapes.coverage_cache.reset_for_viewport(viewport);
            shapes.clip_coverage.clear();
            for resources in shapes.draws.values_mut() {
                if let Some(coverage) = &mut resources.path_coverage {
                    *coverage = shapes.coverage_cache.prepare(
                        &coverage.tessellation,
                        coverage.transform,
                        viewport,
                    );
                    if let Some(location) = resources.geometry_buffer_location {
                        shapes.instance_metadata[location.instance_index].coverage_translation =
                            coverage.translation;
                    }
                }
            }
        }

        if physical_size_changed {
            self.invalidate_render_targets();
        }
    }

    pub fn set_msaa_samples(&mut self, samples: u32) {
        let sample_count = Self::normalize_msaa_sample_count(samples);
        if sample_count == self.msaa_sample_count {
            return;
        }

        self.msaa_sample_count = sample_count;
        self.recreate_pipelines();
        self.invalidate_render_targets();
    }

    pub(in crate::wgpu_backend) fn normalize_msaa_sample_count(requested: u32) -> u32 {
        match requested {
            0 | 1 => 1,
            2..=4 => 4,
            _ => {
                warn!(
                    "Requested MSAA sample count {} is not widely supported, clamping to 4",
                    requested
                );
                4
            }
        }
    }

    pub(super) fn invalidate_color_targets(&mut self) {
        self.retained_output = None;
        self.msaa_color_texture = None;
        self.msaa_color_texture_view = None;
        self.resources.textures.pool.clear();
    }

    pub(in crate::wgpu_backend) fn recreate_msaa_texture(&mut self) {
        let texture = create_msaa_color_texture(
            &self.device,
            self.viewport.physical_size,
            self.render_format,
            self.msaa_sample_count,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.msaa_color_texture = Some(texture);
        self.msaa_color_texture_view = Some(view);
    }

    /// Recreate the cached depth/stencil texture to match current physical size and MSAA settings.
    pub(in crate::wgpu_backend) fn recreate_depth_stencil_texture(&mut self) {
        let texture = create_and_depth_texture(
            &self.device,
            self.viewport.physical_size,
            self.msaa_sample_count,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_stencil_texture = Some(texture);
        self.depth_stencil_view = Some(view);
    }

    pub(super) fn prepare_surface(
        &mut self,
        surface: &mut Surface<WgpuSurfaceState>,
    ) -> Result<(), WgpuBackendError> {
        let resource = surface.resource();
        if !Arc::ptr_eq(&self.context, &resource.context) {
            return Err(RenderTargetError::IncompatibleSurface.into());
        }
        self.set_render_format(render_format_for_surface(resource.format()));
        if !surface.needs_configuration() {
            return Ok(());
        }
        let (width, height) = surface.size();
        let present_mode = if surface.vsync() {
            PresentMode::AutoVsync
        } else {
            PresentMode::AutoNoVsync
        };
        let resource = surface.resource_mut();
        resource.configuration.width = width;
        resource.configuration.height = height;
        resource.configuration.present_mode = present_mode;
        resource
            .handle()?
            .configure(&self.device, &resource.configuration);
        surface.finish_configuration();
        Ok(())
    }
}
