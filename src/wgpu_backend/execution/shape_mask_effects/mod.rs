use super::draws;
use super::effects::{
    apply_effect_passes, EffectCaptureTextures, EffectExecutionResources, EffectPassRunConfig,
    EffectRegistry,
};
use super::render_pass::RenderPass;
use super::shapes::coverage::{CoverageBuffers, CoverageUpload};
use super::shapes::ShapeExecutionResources;
use super::textures::{
    CachedShapeMask, IntermediateTexture, IntermediateTextureResources, ShapeMaskCacheKey,
    ShapeMaskEffectCacheKey,
};
use crate::commands::{EffectCommandConfig, IntermediateTextureId, MaskTarget, ShapeMaskDraw};
use crate::core::vertex::InstanceTransform;
use crate::render_backend::MaskEffectOutputCacheKey;
#[cfg(feature = "render_metrics")]
use crate::wgpu_backend::metrics::ShapeMaskEffectCacheMetrics;
use crate::wgpu_backend::resources::Buffers;
use crate::wgpu_backend::resources::ShapePipelines;
use bytemuck::{Pod, Zeroable};
pub(in crate::wgpu_backend) use pipelines::ShapeMaskEffectRendererResources;
use std::sync::Arc;
use wgpu::{
    BindGroupLayout, Color, CommandEncoder, Device, LoadOp, Operations, Queue,
    RenderPassColorAttachment, RenderPassDescriptor, Sampler, StoreOp, TextureFormat,
};

mod pipelines;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MaskUniform {
    local_origin: [f32; 2],
    logical_size: [f32; 2],
}

#[derive(Clone)]
pub(super) struct CompletedMask {
    pub(super) texture: IntermediateTextureId,
    key: ShapeMaskCacheKey,
    #[cfg(feature = "render_metrics")]
    was_cached: bool,
}

pub(in crate::wgpu_backend) struct ShapeMaskEffectExecutionResources<'a> {
    pub device: &'a Device,
    pub queue: &'a Queue,
    pub registry: &'a EffectRegistry,
    pub sampler: &'a Sampler,
    pub composite_layout: &'a BindGroupLayout,
    pub format: TextureFormat,
    pub pipelines: &'a ShapeMaskEffectRendererResources,
    pub shape_pipelines: &'a ShapePipelines,
    pub buffers: &'a Buffers,
    pub shapes: &'a ShapeExecutionResources,
    pub effects: &'a mut EffectExecutionResources,
    pub textures: &'a mut IntermediateTextureResources,
    #[cfg(feature = "render_metrics")]
    pub metrics: &'a mut ShapeMaskEffectCacheMetrics,
}

impl ShapeMaskEffectExecutionResources<'_> {
    pub(super) fn draw_mask(
        &mut self,
        encoder: &mut CommandEncoder,
        target: MaskTarget,
        command: ShapeMaskDraw,
    ) -> CompletedMask {
        let shape = self.shapes.draw_resources(command.shape);
        let key = ShapeMaskCacheKey {
            tessellation: Arc::clone(
                shape
                    .mask_tessellation
                    .as_ref()
                    .expect("shape mask effect geometry was prepared when attached"),
            ),
            local_raster_origin: command.local_physical_origin,
            raster_size: target.size,
            scale_factor_bits: command.scale_factor.to_bits(),
            downsample_bits: command.downsample.to_bits(),
            texture_format: self.format,
        };
        let (_, _was_cached) = self
            .textures
            .shape_masks
            .get_or_insert_with(key.clone(), || {
                let [width, height] = target.size;
                let texture = self.textures.pool.acquire_color_only(
                    self.device,
                    width,
                    height,
                    self.format,
                    1,
                );
                let mut uniform = MaskUniform {
                    local_origin: [command.local_bounds[0].0, command.local_bounds[0].1],
                    logical_size: [
                        command.local_bounds[1].0 - command.local_bounds[0].0,
                        command.local_bounds[1].1 - command.local_bounds[0].1,
                    ],
                };
                let coverage = if let Some(path) = &shape.path_coverage {
                    let scale_x = width as f32 / uniform.logical_size[0];
                    let scale_y = height as f32 / uniform.logical_size[1];
                    let transform = InstanceTransform::affine_2d(
                        scale_x,
                        0.0,
                        0.0,
                        scale_y,
                        -uniform.local_origin[0] * scale_x,
                        -uniform.local_origin[1] * scale_y,
                    );
                    let builder = &mut self.effects.coverage_builder;
                    let geometry = &mut self.effects.coverage_geometry;
                    geometry.clear();
                    let coverage_draw = builder.build(
                        &path.tessellation,
                        Some(transform),
                        1.0,
                        (width, height),
                        geometry,
                    );
                    uniform.logical_size = [width as f32, height as f32];
                    let buffers = self.effects.mask_coverage_buffers.acquire(|| None);
                    let mesh = CoverageUpload {
                        geometry,
                        solid_tile_count: coverage_draw.range.solid_tile_count,
                    };
                    let index_storage = &mut self.effects.coverage_indices;
                    let buffers = match buffers {
                        Some(buffers) => {
                            buffers.update(
                                self.device,
                                self.queue,
                                mesh,
                                self.shape_pipelines,
                                index_storage,
                            );
                            buffers
                        }
                        None => buffers.insert(CoverageBuffers::new(
                            self.device,
                            self.queue,
                            mesh,
                            self.shape_pipelines,
                            index_storage,
                        )),
                    };
                    Some(&*buffers)
                } else {
                    None
                };
                let binding = if let Some(coverage) = &coverage {
                    let buffer = self.effects.parameters.prepare_buffer(
                        self.device,
                        self.queue,
                        bytemuck::bytes_of(&uniform),
                    );
                    coverage.create_mask_bind_group(
                        self.device,
                        &self.pipelines.coverage_layout,
                        buffer,
                    )
                } else {
                    self.effects
                        .parameters
                        .prepare(
                            self.device,
                            self.queue,
                            &self.pipelines.mask_bind_group_layout,
                            bytemuck::bytes_of(&uniform),
                        )
                        .clone()
                };
                let mut pass = RenderPass::new(encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("shape_mask"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        depth_slice: None,
                        view: &texture.color_view,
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
                }));
                pass.set_scissor(command.clip.scissor);
                pass.set_stencil_reference(command.clip.stencil_reference);
                if let Some(coverage) = &coverage {
                    pass.set_bind_group(0, &binding, &[]);
                    coverage.bind(&mut pass);
                    coverage.draw(
                        &mut pass,
                        self.pipelines.coverage_pipelines.each_ref(),
                        0..1,
                    );
                } else {
                    draws::draw_shape_mask(
                        &mut pass,
                        shape
                            .geometry_buffer_location
                            .expect("planned mask has uploaded geometry")
                            .geometry_range,
                        &self.pipelines.mask_pipeline,
                        &binding,
                        self.buffers,
                    );
                }
                drop(pass);
                CachedShapeMask { texture }
            });
        CompletedMask {
            texture: target.texture,
            key,
            #[cfg(feature = "render_metrics")]
            was_cached: _was_cached,
        }
    }

    pub(super) fn apply_effect(
        &mut self,
        encoder: &mut CommandEncoder,
        command: &EffectCommandConfig,
        mask: CompletedMask,
    ) {
        assert_eq!(Some(mask.texture), command.inputs.mask);
        let key = ShapeMaskEffectCacheKey {
            mask_key: mask.key,
            effect_key: MaskEffectOutputCacheKey {
                effect_id: command.effect_id,
                texture_ids_hash: command.texture_ids_hash,
            },
            parameters_hash: command.parameters.hash,
        };
        let texture = if let Some(texture) = self.textures.shape_mask_effect_results.get(&key) {
            #[cfg(feature = "render_metrics")]
            {
                self.metrics.hits += 1;
            }
            texture
        } else {
            #[cfg(feature = "render_metrics")]
            {
                self.metrics.misses += 1;
                if mask.was_cached {
                    self.metrics.mask_hits += 1;
                } else {
                    self.metrics.generated_masks += 1;
                }
                self.metrics.executed_passes += self.registry.pass_count(command.effect_id) as u64;
            }
            let mask_texture = &mut self
                .textures
                .shape_masks
                .get_mut(&key.mask_key)
                .expect("mask was completed before its effect")
                .texture;
            let output = apply_effect_passes(
                self.registry,
                self.device,
                self.queue,
                self.effects,
                encoder,
                &mut self.textures.pool,
                EffectPassRunConfig {
                    effect_id: command.effect_id,
                    params: command.parameters.bytes,
                    texture_ids: command.texture_ids,
                    texture_manager: &self.shape_pipelines.texture_manager,
                    captures: EffectCaptureTextures {
                        mask: Some(mask_texture),
                        ..Default::default()
                    },
                    effect_sampler: self.sampler,
                    composite_bind_group_layout: self.composite_layout,
                    create_composite_bind_group: true,
                    width: key.mask_key.raster_size[0],
                    height: key.mask_key.raster_size[1],
                    texture_format: self.format,
                    label: "shape_mask_effect",
                },
            );
            let (texture, bind_group) = output.into_final_output();
            self.textures.insert_cached(
                key,
                IntermediateTexture {
                    texture,
                    bind_group,
                },
            )
        };
        self.textures.insert_cached_output(command.output, texture);
    }
}
