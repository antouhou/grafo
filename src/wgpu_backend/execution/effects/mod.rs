use crate::core::{EffectId, TextureId};
use crate::wgpu_backend::texture_manager::WgpuTextureManager;
pub(crate) use bindings::{backdrop_layer_params, create_texture_sample_bind_group};
pub(crate) use composite::{
    compile_backdrop_layer_composite_pipeline, compile_composite_pipeline,
    compile_texture_blit_pipeline, CompositePipelineResources,
};
pub(in crate::wgpu_backend) use instructions::EffectContext;
pub(crate) use parameters::EffectExecutionResources;
pub(crate) use registry::EffectRegistry;
pub(crate) use textures::{OffscreenTexturePool, PooledTexture};
use wgpu::{
    BindGroup, BindGroupLayout, Color, CommandEncoder, Device, LoadOp, Operations, Queue,
    RenderPassColorAttachment, RenderPassDescriptor, Sampler, StoreOp, TextureFormat,
};

mod bindings;
mod composite;
mod input_bindings;
pub(in crate::wgpu_backend::execution) mod instructions;
mod parameters;
mod pass_textures;
mod registry;
mod shaders;
mod textures;

pub(crate) struct AppliedEffectOutput {
    pub(crate) composite_bind_group: Option<BindGroup>,
    pub(crate) final_output_texture: PooledTexture,
}

impl AppliedEffectOutput {
    pub(crate) fn into_final_output(self) -> (PooledTexture, Option<BindGroup>) {
        (self.final_output_texture, self.composite_bind_group)
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct EffectCaptureTextures<'a> {
    pub(crate) mask: Option<&'a PooledTexture>,
    pub(crate) backdrop: Option<&'a PooledTexture>,
    pub(crate) content: Option<&'a PooledTexture>,
}

pub(crate) struct EffectPassRunConfig<'a> {
    pub(crate) effect_id: EffectId,
    pub(crate) params: &'a [u8],
    pub(crate) texture_ids: &'a [TextureId],
    pub(crate) texture_manager: &'a WgpuTextureManager,
    pub(crate) captures: EffectCaptureTextures<'a>,
    pub(crate) effect_sampler: &'a Sampler,
    pub(crate) composite_bind_group_layout: &'a BindGroupLayout,
    pub(crate) create_composite_bind_group: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) texture_format: TextureFormat,
    pub(crate) label: &'static str,
}

pub(crate) fn apply_effect_passes(
    registry: &EffectRegistry,
    device: &Device,
    queue: &Queue,
    resources: &mut EffectExecutionResources,
    encoder: &mut CommandEncoder,
    texture_pool: &mut OffscreenTexturePool,
    config: EffectPassRunConfig<'_>,
) -> AppliedEffectOutput {
    let loaded_effect = registry
        .loaded
        .get(&config.effect_id)
        .expect("effect attachments reference registered effects");
    let parameter_binding = loaded_effect.parameters.as_ref().map(|layout| {
        resources
            .parameters
            .prepare(device, queue, &layout.bind_group_layout, config.params)
    });

    let pass_textures = &mut resources.pass_textures;
    pass_textures.begin(
        loaded_effect.passes.len(),
        config.texture_manager,
        config.texture_ids,
    );
    for (pass_index, effect_pass) in loaded_effect.passes.iter().enumerate() {
        let output_texture = pass_textures.take_reusable().unwrap_or_else(|| {
            texture_pool.acquire_color_only(
                device,
                config.width,
                config.height,
                config.texture_format,
                1,
            )
        });
        let inputs = effect_pass
            .inputs
            .iter()
            .map(|input| pass_textures.input(input.source, config.captures));
        let input_bind_group = resources.input_bindings.prepare(
            device,
            &effect_pass.input_bind_group_layout,
            config.effect_sampler,
            inputs,
        );

        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some(config.label),
            color_attachments: &[Some(RenderPassColorAttachment {
                depth_slice: None,
                view: &output_texture.color_view,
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

        pass.set_pipeline(&effect_pass.pipeline);
        pass.set_bind_group(0, &input_bind_group, &[]);

        if effect_pass.has_params {
            if let Some(binding) = parameter_binding {
                pass.set_bind_group(1, binding, &[]);
            }
        }

        pass.draw(0..3, 0..1);
        drop(pass);
        pass_textures.store(pass_index, output_texture);
        pass_textures.release(&effect_pass.outputs_to_release);
    }

    let mut final_output_texture = pass_textures.finish();

    let composite_bind_group = config.create_composite_bind_group.then(|| {
        final_output_texture
            .composite_bind_group(
                device,
                config.composite_bind_group_layout,
                config.effect_sampler,
            )
            .clone()
    });

    AppliedEffectOutput {
        composite_bind_group,
        final_output_texture,
    }
}
