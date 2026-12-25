use super::bindings::create_effect_params_bind_group_layout;
use crate::core::{EffectInput, EffectInputSource, EffectPass};
use crate::wgpu_backend::errors::{EffectResourceError, EffectShaderError};
use naga::front::wgsl;
use naga::valid::Validator;
use naga::{AddressSpace, ShaderStage};
use std::fmt::Write;
use wgpu::{
    BindGroupLayout, BlendState, BufferSize, ColorTargetState, ColorWrites, Device, FragmentState,
    MultisampleState, PipelineLayout, PipelineLayoutDescriptor, PrimitiveState, PrimitiveTopology,
    RenderPipeline, RenderPipelineDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    TextureFormat, VertexState,
};
/// Draws a fullscreen triangle from three vertex indices, without a vertex buffer.
/// Effect and composite passes share this shader.
pub(crate) const FULLSCREEN_TRIANGLE_VS: &str =
    include_str!("../../../../shaders/fullscreen_triangle_vs.wgsl");

mod inputs;

pub(super) struct LoadedEffectInput {
    pub name: Box<str>,
    pub source: EffectInputSource,
}

fn create_effect_pass_pipeline(
    device: &Device,
    shader: &ShaderModule,
    layout: &PipelineLayout,
    format: TextureFormat,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("effect_pass_pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module: shader,
            entry_point: Some("vs_triangle"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(FragmentState {
            module: shader,
            entry_point: Some("effect_main"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format,
                blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: ColorWrites::ALL,
            })],
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// A single compiled pass within a multi-pass effect.
pub(crate) struct LoadedEffectPass {
    // Boxes emphasize that the sizes of those don't change
    source: Box<str>,
    pub(super) inputs: Box<[LoadedEffectInput]>,
    pub(super) outputs_to_release: Box<[usize]>,
    shader: ShaderModule,
    pipeline_layout: PipelineLayout,
    /// The compiled render pipeline for this pass's fullscreen triangle.
    pub pipeline: RenderPipeline,
    pub input_bind_group_layout: BindGroupLayout,
    /// Whether this pass references user parameters at `@group(1)`.
    pub has_params: bool,
}

impl LoadedEffectPass {
    /// Changes the target format while retaining the shader and binding layouts.
    pub(crate) fn recreate_pipeline(&mut self, device: &Device, format: TextureFormat) {
        self.pipeline =
            create_effect_pass_pipeline(device, &self.shader, &self.pipeline_layout, format);
    }
}

pub(super) struct EffectParameterLayout {
    pub size: BufferSize,
    pub bind_group_layout: BindGroupLayout,
}

/// Compiled effect passes cached by `effect_id` and shared across nodes.
pub(crate) struct LoadedEffect {
    /// Compiled passes, executed in declaration order.
    pub passes: Vec<LoadedEffectPass>,
    /// Number of texture IDs required from each attachment.
    pub texture_input_count: usize,
    /// Shared by all passes that declare a parameter uniform at group 1.
    pub(super) parameters: Option<EffectParameterLayout>,
}

impl LoadedEffect {
    pub(super) fn matches(&self, passes: &[EffectPass<'_>]) -> bool {
        self.passes.len() == passes.len()
            && self.passes.iter().zip(passes).all(|(loaded, requested)| {
                loaded.source.as_ref() == requested.source
                    && loaded.inputs.len() == requested.inputs.len()
                    && loaded
                        .inputs
                        .iter()
                        .zip(requested.inputs)
                        .all(|(loaded, requested)| {
                            loaded.name.as_ref() == requested.name
                                && loaded.source == requested.source
                        })
            })
    }
}

/// Combines the built-in vertex shader, input bindings, and user fragment shader into one module.
pub(crate) fn build_effect_wgsl(user_fragment_source: &str, inputs: &[EffectInput<'_>]) -> String {
    let mut source = String::from(FULLSCREEN_TRIANGLE_VS);
    source.push('\n');
    for (input_index, input) in inputs.iter().enumerate() {
        let name = input.name;
        writeln!(
            source,
            "@group(0) @binding({input_index}) var {name}: texture_2d<f32>;"
        )
        .expect("writing to a String cannot fail");
    }
    let input_count = inputs.len();
    writeln!(
        source,
        "@group(0) @binding({input_count}) var s_input: sampler;"
    )
    .expect("writing to a String cannot fail");
    source.push_str(user_fragment_source);
    source
}

/// Validates the complete effect module and returns its parameter uniform's size in bytes.
fn validate_effect_shader(
    source: &str,
    inputs: &[EffectInput<'_>],
    validator: &mut Validator,
) -> Result<Option<BufferSize>, EffectShaderError> {
    let module =
        wgsl::parse_str(source).map_err(|error| EffectShaderError::Parse(Box::new(error)))?;
    validator
        .validate(&module)
        .map_err(|error| EffectShaderError::Validation(Box::new(error)))?;
    if !module.entry_points.iter().any(|entry_point| {
        entry_point.name == "effect_main" && entry_point.stage == ShaderStage::Fragment
    }) {
        return Err(EffectShaderError::MissingFragmentEntryPoint);
    }

    let mut parameter_size = None;
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = &variable.binding else {
            continue;
        };
        let is_generated_input = binding.group == 0
            && match variable.name.as_deref() {
                Some("s_input") => binding.binding as usize == inputs.len(),
                Some(name) => inputs
                    .get(binding.binding as usize)
                    .is_some_and(|input| input.name == name),
                _ => false,
            };
        if is_generated_input {
            continue;
        }
        if binding.group != 1 || binding.binding != 0 || variable.space != AddressSpace::Uniform {
            return Err(EffectShaderError::UnsupportedBinding {
                group: binding.group,
                binding: binding.binding,
            });
        }
        if parameter_size.is_some() {
            return Err(EffectShaderError::DuplicateParameterBinding);
        }
        let size = module.types[variable.ty].inner.size(module.to_ctx());
        parameter_size = BufferSize::new(u64::from(size));
    }
    Ok(parameter_size)
}

/// Compiles one or more WGSL passes into an effect.
///
/// Each entry in `passes` describes a WGSL fragment shader for one pass.
/// Passes that use user parameters share the uniform layout at group 1.
///
/// For single-pass effects, pass a one-element slice.
pub(crate) fn compile_effect(
    device: &Device,
    passes: &[EffectPass<'_>],
    format: TextureFormat,
    input_bind_group_layouts: &[BindGroupLayout],
    validator: &mut Validator,
) -> Result<LoadedEffect, EffectResourceError> {
    let input_plan = inputs::validate_and_plan(passes)?;
    let validated_passes = passes
        .iter()
        .enumerate()
        .map(|(pass_index, pass)| {
            let source = build_effect_wgsl(pass.source, pass.inputs);
            let parameter_size = validate_effect_shader(&source, pass.inputs, validator)
                .map_err(|reason| EffectResourceError::InvalidShader { pass_index, reason })?;
            Ok((source, parameter_size))
        })
        .collect::<Result<Vec<_>, EffectResourceError>>()?;

    // All passes read the same bytes, starting at offset zero.
    let largest_uniform = validated_passes.iter().filter_map(|(_, size)| *size).max();
    let parameters = if let Some(size) = largest_uniform {
        let maximum = device.limits().max_uniform_buffer_binding_size;
        if size.get() > maximum {
            return Err(EffectResourceError::InvalidParams(format!(
                "effect parameter uniform requires {size} bytes, exceeding the device limit of {maximum} bytes"
            )));
        }
        Some(EffectParameterLayout {
            size,
            bind_group_layout: create_effect_params_bind_group_layout(device, size),
        })
    } else {
        None
    };

    let mut compiled_passes = Vec::with_capacity(passes.len());

    for (pass_index, ((full_wgsl, parameter_size), outputs_to_release)) in validated_passes
        .into_iter()
        .zip(input_plan.output_releases)
        .enumerate()
    {
        let input_bind_group_layout = &input_bind_group_layouts[pass_index];
        let shader_label = format!("effect_pass{pass_index}_shader");
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some(&shader_label),
            source: ShaderSource::Wgsl(full_wgsl.into()),
        });

        // Include group 1 only for passes that reference it.
        let layout_label = format!("effect_pass{pass_index}_layout");
        let bind_group_layouts = [
            Some(input_bind_group_layout),
            parameters.as_ref().map(|layout| &layout.bind_group_layout),
        ];
        let layout_count = if parameter_size.is_some() { 2 } else { 1 };
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(&layout_label),
            bind_group_layouts: &bind_group_layouts[..layout_count],
            immediate_size: 0,
        });

        let pipeline = create_effect_pass_pipeline(device, &shader, &pipeline_layout, format);

        compiled_passes.push(LoadedEffectPass {
            source: passes[pass_index].source.into(),
            inputs: passes[pass_index]
                .inputs
                .iter()
                .map(|input| LoadedEffectInput {
                    name: input.name.into(),
                    source: input.source,
                })
                .collect(),
            outputs_to_release: outputs_to_release.into_boxed_slice(),
            shader,
            pipeline_layout,
            pipeline,
            input_bind_group_layout: input_bind_group_layout.clone(),
            has_params: parameter_size.is_some(),
        });
    }

    Ok(LoadedEffect {
        passes: compiled_passes,
        texture_input_count: input_plan.texture_input_count,
        parameters,
    })
}

#[cfg(test)]
mod tests;
