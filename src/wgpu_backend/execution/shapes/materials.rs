use super::{
    DrawGradient, ShapeDrawResources, ShapeExecutionResources, ShapeShaderType,
    TextureSamplingCoordinatesUniform,
};
use crate::commands::{
    ShapeDraw, ShapeDrawId, ShapeDrawMaterial, ShapeTextureLayer, ShapeTextureSource,
};
use crate::core::slot_pool::SlotPool;
use crate::wgpu_backend::execution::instructions::ExecutionContext;
use crate::wgpu_backend::execution::textures::IntermediateTextureResources;
use crate::wgpu_backend::execution::uniforms;
use crate::wgpu_backend::gradient::{GpuGradientColorParams, GpuMaterialParams, GradientMaterial};
use crate::wgpu_backend::texture_sampling::{ShapeTextureSamplingModes, TextureSamplerKey};
use std::mem;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindingResource, Buffer,
    CommandEncoder, Device, Sampler, TextureView,
};

impl From<ShapeDrawMaterial> for ShapeShaderType {
    fn from(material: ShapeDrawMaterial) -> Self {
        let sampling_modes = ShapeTextureSamplingModes::from(material);
        match (
            material.has_gradient_fill,
            material.under_fill_texture.is_some(),
        ) {
            (true, true) => Self::GradientUnderFillTexture(sampling_modes),
            (false, true) => Self::UnderFillTexture(sampling_modes),
            (true, false) => Self::Gradient(sampling_modes),
            (false, false) if sampling_modes == ShapeTextureSamplingModes::default() => Self::Solid,
            (false, false) => Self::Textured(sampling_modes),
        }
    }
}

struct TextureMaterialBinding {
    view: TextureView,
    sampler: TextureSamplerKey,
    gradient_view: Option<TextureView>,
    bind_group: BindGroup,
}

#[derive(Default)]
struct TextureMaterialSlot {
    params_buffer: Option<Buffer>,
    binding: Option<TextureMaterialBinding>,
}

/// GPU material slots survive queue clearing. Each use before submission gets its own buffer.
#[derive(Default)]
pub(in crate::wgpu_backend) struct TextureMaterialPool {
    slots: SlotPool<TextureMaterialSlot>,
}

impl TextureMaterialPool {
    pub(in crate::wgpu_backend) fn clear_caches(&mut self) {
        *self = Self::default();
    }

    pub(in crate::wgpu_backend) fn begin_render(&mut self) {
        self.slots.reset();
    }

    /// Release surplus resources after submission while retaining the current working set.
    pub(in crate::wgpu_backend) fn finish_render(&mut self) {
        self.slots.truncate_unused();
    }

    pub(in crate::wgpu_backend) fn invalidate_bindings(&mut self) {
        for slot in self.slots.iter_mut() {
            slot.binding = None;
        }
    }
}

fn create_material_binding(
    device: &Device,
    layout: &BindGroupLayout,
    params_buffer: &Buffer,
    sampler: &Sampler,
    gradient_sampler: &Sampler,
    texture_view: &TextureView,
    gradient_view: Option<&TextureView>,
) -> BindGroup {
    let shared_entries = [
        BindGroupEntry {
            binding: 0,
            resource: params_buffer.as_entire_binding(),
        },
        BindGroupEntry {
            binding: 3,
            resource: BindingResource::TextureView(texture_view),
        },
        BindGroupEntry {
            binding: 4,
            resource: BindingResource::Sampler(sampler),
        },
    ];
    let gradient_entries;
    let entries = if let Some(gradient_view) = gradient_view {
        gradient_entries = [
            shared_entries[0].clone(),
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(gradient_view),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::Sampler(gradient_sampler),
            },
            shared_entries[1].clone(),
            shared_entries[2].clone(),
        ];
        &gradient_entries[..]
    } else {
        &shared_entries[..]
    };
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("shape_texture_material"),
        layout,
        entries,
    })
}

impl ShapeDrawResources {
    fn gradient_material(&self) -> &GradientMaterial {
        let Some(DrawGradient::Prepared(material)) = &self.gradient else {
            unreachable!("gradient fills have a prepared material binding")
        };
        material
    }

    /// Draws reference reusable bindings whose allocation lifetime survives queue clearing.
    fn prepare_texture_material(
        &mut self,
        has_gradient_fill: bool,
        encoder: &mut CommandEncoder,
        layer: ShapeTextureLayer,
        materials: &mut TextureMaterialPool,
        context: &ExecutionContext<'_>,
        textures: &IntermediateTextureResources,
    ) {
        let device = context.device;
        let pipelines = &context.pipelines.shapes;
        let managed_view;
        let view = match layer.source {
            ShapeTextureSource::None => unreachable!("under-fill materials have a texture"),
            ShapeTextureSource::Managed(texture_id) => {
                managed_view = pipelines
                    .texture_manager
                    .texture_view(texture_id)
                    .unwrap_or_else(|| {
                        pipelines
                            .texture_manager
                            .transparent_texture_and_sampler()
                            .0
                            .clone()
                    });
                &managed_view
            }
            ShapeTextureSource::Intermediate(texture_id) => {
                textures.texture(texture_id).sampling_view()
            }
        };
        let sampling_coordinates =
            TextureSamplingCoordinatesUniform::from(layer.sampling_coordinates);
        let sampler = TextureSamplerKey::from(layer.sampling);
        let gradient = has_gradient_fill.then(|| self.gradient_material());
        let params = GpuMaterialParams::for_texture_sampling_coordinates(sampling_coordinates);
        let gradient_view = gradient.map(|material| material.ramp_view.as_ref().clone());
        let slot = materials.slots.acquire(TextureMaterialSlot::default);
        let buffer = uniforms::prepare_buffer(
            &mut slot.params_buffer,
            device,
            context.queue,
            &params,
            "shape_texture_material_params",
        );
        if let Some(gradient) = gradient {
            encoder.copy_buffer_to_buffer(
                &gradient.params_buffer,
                0,
                buffer,
                0,
                mem::size_of::<GpuGradientColorParams>() as u64,
            );
        }
        if let Some(binding) = slot.binding.as_ref().filter(|binding| {
            binding.view == *view
                && binding.sampler == sampler
                && binding.gradient_view == gradient_view
        }) {
            self.texture_material_bind_group = Some(binding.bind_group.clone());
            return;
        }

        let layouts = &pipelines.layouts;
        let layout = if gradient_view.is_some() {
            &layouts.gradient_under_fill
        } else {
            &layouts.under_fill
        };
        let binding = create_material_binding(
            device,
            layout,
            buffer,
            pipelines.texture_manager.sampler(sampler),
            &pipelines.linear_clamp_sampler,
            view,
            gradient_view.as_ref(),
        );
        self.texture_material_bind_group = Some(binding.clone());
        slot.binding = Some(TextureMaterialBinding {
            view: view.clone(),
            sampler,
            gradient_view,
            bind_group: binding,
        });
    }

    pub(in crate::wgpu_backend) fn material_bind_group(
        &self,
        material: ShapeDrawMaterial,
    ) -> Option<&BindGroup> {
        if material.under_fill_texture.is_some() {
            Some(
                self.texture_material_bind_group
                    .as_ref()
                    .expect("under-fill textures have a prepared material binding"),
            )
        } else if material.has_gradient_fill {
            Some(&self.gradient_material().bind_group)
        } else {
            None
        }
    }
}

impl ShapeExecutionResources {
    pub(in crate::wgpu_backend) fn prepare_gradient(
        &mut self,
        id: ShapeDrawId,
        context: &ExecutionContext<'_>,
    ) {
        let draw = self.draws.get_mut(&id.0).expect("draw was registered");
        let Some(DrawGradient::Pending(gradient)) = &draw.gradient else {
            return;
        };
        let pipelines = &context.pipelines.shapes;
        let material = self.gradient_cache.get_or_create_material(
            gradient.data(),
            context.device,
            context.queue,
            &pipelines.layouts.gradient,
            &pipelines.linear_clamp_sampler,
        );
        draw.gradient = Some(DrawGradient::Prepared(material));
    }

    pub(in crate::wgpu_backend) fn prepare_texture_material(
        &mut self,
        encoder: &mut CommandEncoder,
        draw: ShapeDraw,
        context: &ExecutionContext<'_>,
        textures: &IntermediateTextureResources,
    ) {
        let Some(layer) = draw.material.under_fill_texture else {
            return;
        };
        if draw.material.has_gradient_fill {
            self.prepare_gradient(draw.id, context);
        }
        self.draws
            .get_mut(&draw.id.0)
            .expect("material draw was uploaded")
            .prepare_texture_material(
                draw.material.has_gradient_fill,
                encoder,
                layer,
                &mut self.texture_materials,
                context,
                textures,
            );
    }
}
