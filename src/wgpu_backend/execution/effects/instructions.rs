use super::{
    apply_effect_passes, EffectCaptureTextures, EffectExecutionResources, EffectPassRunConfig,
    EffectRegistry,
};
use crate::commands::{EffectCommandConfig, IntermediateTextureId};
use crate::wgpu_backend::execution::textures::{IntermediateTextureResources, PlannedTexture};
use crate::wgpu_backend::texture_manager::WgpuTextureManager;
use wgpu::{BindGroupLayout, CommandEncoder, Device, Queue, Sampler, TextureFormat};

#[derive(Clone, Copy)]
pub(in crate::wgpu_backend) struct EffectContext<'a> {
    pub device: &'a Device,
    pub queue: &'a Queue,
    pub registry: &'a EffectRegistry,
    pub texture_manager: &'a WgpuTextureManager,
    pub sampler: &'a Sampler,
    pub composite_layout: &'a BindGroupLayout,
    pub format: TextureFormat,
}

pub(in crate::wgpu_backend::execution) fn execute_effect(
    encoder: &mut CommandEncoder,
    command: &EffectCommandConfig,
    context: &EffectContext<'_>,
    create_composite_bind_group: bool,
    resources: &mut EffectExecutionResources,
    textures: &mut IntermediateTextureResources,
) {
    let resolve_capture = |texture| {
        let IntermediateTextureId::Planned(index) = texture else {
            unreachable!("effect commands consume planned texture outputs");
        };
        let PlannedTexture::Work(index) = textures.planned[index] else {
            unreachable!("effect input must be a completed texture");
        };
        &textures.work_textures[index]
    };
    let captures = EffectCaptureTextures {
        mask: command.inputs.mask.map(resolve_capture),
        backdrop: command.inputs.backdrop.map(resolve_capture),
        content: command.inputs.content.map(resolve_capture),
    };
    let source = captures
        .content
        .or(captures.backdrop)
        .or(captures.mask)
        .expect("effect attachments supply a capture texture");
    let width = source.color_texture.width();
    let height = source.color_texture.height();
    let output = apply_effect_passes(
        context.registry,
        context.device,
        context.queue,
        resources,
        encoder,
        &mut textures.pool,
        EffectPassRunConfig {
            effect_id: command.effect_id,
            params: command.parameters.bytes,
            texture_ids: command.texture_ids,
            texture_manager: context.texture_manager,
            captures,
            effect_sampler: context.sampler,
            composite_bind_group_layout: context.composite_layout,
            create_composite_bind_group,
            width,
            height,
            texture_format: context.format,
            label: "planned_effect",
        },
    );
    let (texture, _) = output.into_final_output();
    textures.insert_planned(command.output, texture);
}
