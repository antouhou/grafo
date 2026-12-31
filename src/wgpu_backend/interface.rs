use super::render_target::{self, WgpuRenderTarget};
use super::texture_manager::WgpuTextureManager;
use super::{readback, WgpuBackend, WgpuBackendError};
use crate::commands::{RenderCommand, ShapeDrawId};
use crate::core::shape::ShapeInstance;
use crate::core::{EffectArguments, EffectId, EffectPass, Viewport};
use crate::render_backend::render_target::PixmapFormat;
use crate::render_backend::{MaskEffectOutputCacheKey, Msaa, RenderBackend, UnsupportedMsaa};
use crate::UnsignedPhysicalRect;
use wgpu::TextureFormat;

impl RenderBackend for WgpuBackend {
    type Target<'target> = WgpuRenderTarget<'target>;
    type Error = WgpuBackendError;
    type TextureManager = WgpuTextureManager;

    fn register_shape(
        &mut self,
        id: ShapeDrawId,
        shape: &ShapeInstance,
    ) -> Result<(), Self::Error> {
        let shapes = &mut self.resources.shape_execution;
        let (coverage, range) = shapes.prepare_draw_geometry(shape, self.viewport)?;
        shapes.register_draw(id, Default::default());
        shapes.set_transform(id, shape.transform, coverage, range);
        if shape.tessellation().is_some() {
            self.refresh_paint(id, shape);
            self.refresh_textures(id, shape);
        }
        Ok(())
    }

    fn refresh_transform(
        &mut self,
        id: ShapeDrawId,
        shape: &ShapeInstance,
    ) -> Result<(), Self::Error> {
        let shapes = &mut self.resources.shape_execution;
        let (coverage, range) = shapes.prepare_draw_geometry(shape, self.viewport)?;
        shapes.set_transform(id, shape.transform, coverage, range);
        Ok(())
    }

    fn refresh_textures(&mut self, id: ShapeDrawId, shape: &ShapeInstance) {
        self.resources.shape_execution.refresh_textures(
            id,
            shape,
            &self.pipeline_resources.shapes.texture_manager,
            self.viewport.scale_factor,
        );
    }

    fn refresh_uv(&mut self, id: ShapeDrawId, shape: &ShapeInstance) {
        self.resources.shape_execution.refresh_uv(
            id,
            shape,
            &self.pipeline_resources.shapes.texture_manager,
            self.viewport.scale_factor,
        );
    }

    fn refresh_paint(&mut self, id: ShapeDrawId, shape: &ShapeInstance) {
        self.resources.shape_execution.refresh_paint(id, shape);
    }

    fn unregister_shapes(&mut self, ids: &[ShapeDrawId]) {
        self.resources.shape_execution.remove_draws(ids);
    }

    fn clear(&mut self) {
        self.resources.shape_execution.clear();
    }

    fn clear_caches(&mut self) {
        self.clear_caches();
    }

    fn texture_manager(&self) -> &Self::TextureManager {
        self.texture_manager()
    }

    fn maximum_texture_dimension(&self) -> u32 {
        self.device.limits().max_texture_dimension_2d
    }

    fn viewport(&self) -> Viewport {
        self.viewport
    }

    fn load_effect(
        &mut self,
        effect_id: EffectId,
        passes: &[EffectPass<'_>],
    ) -> Result<bool, Self::Error> {
        self.effect_registry
            .load(&self.device, self.render_format, effect_id, passes)
            .map_err(WgpuBackendError::Effect)
    }

    fn validate_effect_arguments(&self, arguments: EffectArguments<'_>) -> Result<(), Self::Error> {
        self.effect_registry
            .validate_arguments(arguments)
            .map_err(WgpuBackendError::Effect)
    }

    fn unload_effect(&mut self, effect_id: EffectId) {
        self.effect_registry.unload(effect_id);
    }

    fn invalidate_effect(&mut self, effect_id: EffectId) {
        self.resources
            .textures
            .invalidate_shape_mask_effect(effect_id);
    }

    fn invalidate_mask_results(&mut self, keys: &[MaskEffectOutputCacheKey]) {
        self.resources.textures.invalidate_mask_results(keys);
    }

    fn set_shape_mask_effect_geometry(&mut self, id: ShapeDrawId, shape: &ShapeInstance) {
        self.resources
            .shape_execution
            .draws
            .get_mut(&id.0)
            .expect("shape registered before effects are attached")
            .mask_tessellation = shape.tessellation().cloned();
    }

    fn remove_shape_mask_effect(&mut self, id: ShapeDrawId) {
        if let Some(resources) = self.resources.shape_execution.draws.get_mut(&id.0) {
            resources.mask_tessellation = None;
        }
    }

    fn remove_backdrop_effect(&mut self, id: ShapeDrawId) {
        if let Some(resources) = self.resources.shape_execution.draws.get_mut(&id.0) {
            resources.clear_under_fill_binding();
        }
    }

    fn resize(&mut self, viewport: Viewport) {
        self.resize(viewport);
    }

    fn set_msaa(&mut self, requested: Msaa) -> Result<(), UnsupportedMsaa> {
        self.context.msaa.validate(requested)?;
        self.configure_rendering(self.render_format, requested);
        Ok(())
    }

    fn requested_msaa(&self) -> Msaa {
        self.requested_msaa
    }

    fn effective_msaa(&self) -> Msaa {
        self.effective_msaa
    }

    fn set_dirty_region_overlay_enabled(&mut self, enabled: bool) {
        self.is_dirty_region_overlay_enabled = enabled;
    }

    fn is_dirty_region_overlay_enabled(&self) -> bool {
        self.is_dirty_region_overlay_enabled
    }

    fn prepare_target(&mut self, target: &mut Self::Target<'_>) -> Result<bool, Self::Error> {
        self.context.ensure_available()?;
        match target {
            WgpuRenderTarget::Surface(surface) => self.prepare_surface(surface)?,
            WgpuRenderTarget::TextureView(view) => {
                self.set_render_format(render_target::validate_texture_target(view)?)
            }
            WgpuRenderTarget::Pixmap(pixels) => {
                let layout = pixels.layout();
                readback::validate_readback_size(layout, &self.device.limits())?;
                let format = match layout.format() {
                    PixmapFormat::Bgra8 | PixmapFormat::Argb32 => TextureFormat::Bgra8UnormSrgb,
                    PixmapFormat::Rgba8 => TextureFormat::Rgba8UnormSrgb,
                };
                self.set_render_format(format);
            }
        }
        Ok(self.retained_output.is_none())
    }

    fn render<'scene>(
        &mut self,
        root_scissor: Option<UnsignedPhysicalRect>,
        commands: impl Iterator<Item = RenderCommand<'scene>>,
        target: Self::Target<'_>,
    ) -> Result<(), Self::Error> {
        self.context.ensure_available()?;
        self.resources.shape_execution.compact_draw_buffers();
        let result = match target {
            WgpuRenderTarget::Surface(surface) => self
                .render_surface(root_scissor, commands, surface)
                .map_err(WgpuBackendError::Surface),
            WgpuRenderTarget::TextureView(view) => {
                self.render_texture_view(root_scissor, commands, view);
                Ok(())
            }
            WgpuRenderTarget::Pixmap(mut pixels) => {
                if pixels.layout().format() == PixmapFormat::Argb32 {
                    self.render_argb_pixels(root_scissor, commands, &mut pixels)
                } else {
                    self.render_byte_pixels(root_scissor, commands, &mut pixels)
                }
                .map_err(WgpuBackendError::Readback)
            }
        };
        result.or_else(|error| {
            self.context.ensure_available()?;
            Err(error)
        })
    }
}
