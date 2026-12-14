use crate::commands::TexturePlacement;
use crate::core::vertex::{InstanceTransform, TextureUvTransform};
use crate::core::{BlendMode, EffectInput, EffectInputSource, EffectPass};
use crate::render_backend::render_target::{
    CompressionCurve, SurfaceColorSpace, SurfaceFormat, TextureFormat as SurfaceTextureFormat,
};
use crate::render_backend::texture_manager::{
    AlphaMode, TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat,
    TextureUpdatePublisher,
};
use crate::wgpu_backend::execution::effects::EffectRegistry;
use crate::wgpu_backend::execution::shapes::{ShapeGeometryType, ShapeShaderType, StencilAction};
use crate::wgpu_backend::pipeline;
use crate::wgpu_backend::resources::{RendererPipelineResources, ShapePipelines};
use crate::wgpu_backend::retained_output::{
    OutputColorFormat, RetainedOutput, RetainedOutputResources, SurfacePresentation,
};
use crate::wgpu_backend::texture_manager::WgpuTextureManager;
use crate::wgpu_backend::texture_sampling::{ShapeTextureSamplingModes, TextureSamplingMode};
use crate::wgpu_backend::WgpuContext;
use grafo_test_scenes::shaders::{BOKEH_WGSL, DISSOLVE_MAP_WGSL, DISSOLVE_WGSL, REFRACTION_WGSL};
use std::sync::{atomic::AtomicBool, Arc};
use wgpu::hal::{api::Noop, Instance as HalInstance};
use wgpu::{
    Backend, BackendOptions, Backends, CompositeAlphaMode, Device, DeviceDescriptor,
    DownlevelFlags, ErrorFilter, ErrorScopeGuard, Instance, InstanceDescriptor, Limits,
    NoopBackendOptions, TextureFormat,
};

/// A procedural pass with no texture inputs.
const PROCEDURAL_FRAGMENT: &str = r#"
@fragment
fn effect_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 1.0, 1.0);
}
"#;

const MULTI_INPUT_FRAGMENT: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return (textureSample(image, s_input, uv) + textureSample(tint, s_input, uv)
        + textureSample(combined, s_input, uv) + textureSample(repeated, s_input, uv)) / 4.0;
}
"#;

const PASSTHROUGH_FRAGMENT: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(image, s_input, uv);
}
"#;

const BLEND_MODES: [(BlendMode, bool); 28] = [
    (BlendMode::Clear, false),
    (BlendMode::Source, false),
    (BlendMode::Destination, false),
    (BlendMode::SourceOver, false),
    (BlendMode::DestinationOver, false),
    (BlendMode::SourceIn, false),
    (BlendMode::DestinationIn, false),
    (BlendMode::SourceOut, false),
    (BlendMode::DestinationOut, false),
    (BlendMode::SourceAtop, false),
    (BlendMode::DestinationAtop, false),
    (BlendMode::Xor, false),
    (BlendMode::Plus, false),
    (BlendMode::Screen, false),
    (BlendMode::Overlay, true),
    (BlendMode::Darken, true),
    (BlendMode::Lighten, true),
    (BlendMode::ColorDodge, true),
    (BlendMode::ColorBurn, true),
    (BlendMode::HardLight, true),
    (BlendMode::SoftLight, true),
    (BlendMode::Difference, true),
    (BlendMode::Exclusion, false),
    (BlendMode::Multiply, true),
    (BlendMode::Hue, true),
    (BlendMode::Saturation, true),
    (BlendMode::Color, true),
    (BlendMode::Luminosity, true),
];

fn validation_context(requires_16_byte_bindings: bool) -> WgpuContext {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::NOOP,
        backend_options: BackendOptions {
            noop: NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..InstanceDescriptor::new_without_display_handle()
    });
    // Only reduce capabilities of an adapter enumerated from this instance.
    let adapter = unsafe {
        let hal_instance = instance.as_hal::<Noop>().unwrap();
        let mut adapter = hal_instance.enumerate_adapters(None).remove(0);
        adapter.capabilities.downlevel.flags.set(
            DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED,
            !requires_16_byte_bindings,
        );
        instance.create_adapter_from_hal(adapter)
    };
    assert_eq!(adapter.get_info().backend, Backend::Noop);
    assert_eq!(
        adapter
            .get_downlevel_capabilities()
            .flags
            .contains(DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED),
        !requires_16_byte_bindings,
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
        required_limits: Limits {
            max_inter_stage_shader_variables: 10,
            ..Limits::default()
        },
        ..Default::default()
    }))
    .unwrap();
    let device = Arc::new(device);
    let queue = Arc::new(queue);
    let is_device_lost = Arc::new(AtomicBool::new(false));
    WgpuContext {
        instance: Arc::new(instance),
        adapter: Arc::new(adapter),
        supports_base_vertex: true,
        retained_output_resources: RetainedOutputResources::new(&device),
        texture_manager: WgpuTextureManager::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            TextureUpdatePublisher::default(),
            Arc::clone(&is_device_lost),
        ),
        device,
        queue,
        is_device_lost,
    }
}

fn collect_validation_error(scope: ErrorScopeGuard, name: &str, failures: &mut Vec<String>) {
    if let Some(error) = pollster::block_on(scope.pop()) {
        failures.push(format!("{name}: {error}"));
    }
}

fn validate_shape_variant(
    shapes: &ShapePipelines,
    geometry: ShapeGeometryType,
    shader_type: ShapeShaderType,
) {
    for uses_clip_mask in [false, true] {
        for stencil in [StencilAction::Keep, StencilAction::Increment] {
            shapes.get(geometry, shader_type, stencil, uses_clip_mask);
        }
    }
}

fn validate_shape_geometry(shapes: &ShapePipelines, geometry: ShapeGeometryType) {
    let sampling_choices = [
        None,
        Some(TextureSamplingMode::Hardware),
        Some(TextureSamplingMode::Cubic),
    ];
    for background in sampling_choices {
        for foreground in sampling_choices {
            for has_under_fill in [false, true] {
                let sampling_modes = ShapeTextureSamplingModes {
                    background,
                    foreground,
                };
                let color_shader_type = if has_under_fill {
                    ShapeShaderType::UnderFillTexture(sampling_modes)
                } else if background.is_some() || foreground.is_some() {
                    ShapeShaderType::Textured(sampling_modes)
                } else {
                    ShapeShaderType::Solid
                };
                let gradient_shader_type = if has_under_fill {
                    ShapeShaderType::GradientUnderFillTexture(sampling_modes)
                } else {
                    ShapeShaderType::Gradient(sampling_modes)
                };
                for shader_type in [color_shader_type, gradient_shader_type] {
                    validate_shape_variant(shapes, geometry, shader_type);
                }
            }
        }
    }
    for uses_clip_mask in [false, true] {
        shapes.get(
            geometry,
            ShapeShaderType::Solid,
            StencilAction::Decrement,
            uses_clip_mask,
        );
    }
}

fn validate_blend_modes(resources: &RendererPipelineResources, placement: TexturePlacement) {
    for (mode, requires_destination) in BLEND_MODES {
        for uses_clip_mask in [false, true] {
            resources
                .blending
                .get(mode, placement, true, uses_clip_mask);
            if !requires_destination {
                resources
                    .blending
                    .get(mode, placement, false, uses_clip_mask);
            }
        }
    }
}

fn validate_render_pipelines(context: &WgpuContext, failures: &mut Vec<String>) {
    let device = &context.device;
    for format in [TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba16Float] {
        for samples in [1, 4] {
            let scope = device.push_error_scope(ErrorFilter::Validation);
            let resources = RendererPipelineResources::new(context, format, (8, 8), 1.0, samples);
            RetainedOutput::new(
                device,
                &context.retained_output_resources,
                (8, 8),
                format,
                samples,
            );
            collect_validation_error(
                scope,
                &format!("built-in pipelines {format:?}, samples={samples}"),
                failures,
            );
            let scope = device.push_error_scope(ErrorFilter::Validation);
            for geometry in [
                ShapeGeometryType::Tessellated,
                ShapeGeometryType::CoverageInterior,
                ShapeGeometryType::CoverageBoundary,
            ] {
                validate_shape_geometry(&resources.shapes, geometry);
            }
            collect_validation_error(
                scope,
                &format!("shape pipelines {format:?}, samples={samples}"),
                failures,
            );
            let scope = device.push_error_scope(ErrorFilter::Validation);
            validate_blend_modes(&resources, TexturePlacement::Target);
            validate_blend_modes(
                &resources,
                TexturePlacement::Local {
                    transform: InstanceTransform::identity(),
                    sampling: TextureUvTransform::IDENTITY,
                },
            );
            collect_validation_error(
                scope,
                &format!("blend pipelines {format:?}, samples={samples}"),
                failures,
            );
        }
    }
}

fn validate_surface_pipelines(context: &WgpuContext, failures: &mut Vec<String>) {
    let formats = [
        (SurfaceTextureFormat::Bgra8Unorm, SurfaceColorSpace::Srgb),
        (
            SurfaceTextureFormat::Bgra8UnormSrgb,
            SurfaceColorSpace::Srgb,
        ),
        (SurfaceTextureFormat::Rgba8Unorm, SurfaceColorSpace::Srgb),
        (
            SurfaceTextureFormat::Rgba8UnormSrgb,
            SurfaceColorSpace::Srgb,
        ),
        (
            SurfaceTextureFormat::Bgra8Unorm,
            SurfaceColorSpace::DisplayP3,
        ),
        (SurfaceTextureFormat::Rgba16Float, SurfaceColorSpace::Srgb),
        (
            SurfaceTextureFormat::Rgba16Float,
            SurfaceColorSpace::ExtendedSrgbLinear,
        ),
        (
            SurfaceTextureFormat::Rgba16Float,
            SurfaceColorSpace::ExtendedSrgb,
        ),
        (
            SurfaceTextureFormat::Rgba16Float,
            SurfaceColorSpace::ExtendedDisplayP3,
        ),
        (
            SurfaceTextureFormat::Rgb10a2Unorm,
            SurfaceColorSpace::Bt2100Pq {
                reference_white_nits: 203.0,
            },
        ),
        (
            SurfaceTextureFormat::Rgb10a2Unorm,
            SurfaceColorSpace::Bt2100Hlg {
                reference_white_nits: 203.0,
            },
        ),
    ];
    let scope = context.device.push_error_scope(ErrorFilter::Validation);
    for (texture_format, color_space) in formats {
        for alpha_mode in [
            CompositeAlphaMode::Opaque,
            CompositeAlphaMode::PreMultiplied,
            CompositeAlphaMode::PostMultiplied,
        ] {
            for curve in [
                None,
                Some(CompressionCurve::Reinhard),
                Some(CompressionCurve::KhronosPbrNeutral),
            ] {
                let format = OutputColorFormat::for_surface(
                    SurfaceFormat {
                        texture_format,
                        color_space,
                    },
                    alpha_mode,
                    Backend::Noop,
                    curve,
                    false,
                );
                SurfacePresentation::new(
                    &context.device,
                    &context.retained_output_resources,
                    format,
                    curve.map(|_| 4.0),
                    1.0,
                );
            }
        }
    }
    collect_validation_error(scope, "surface presentation pipelines", failures);
}

fn validate_effect_pipelines(device: &Device, failures: &mut Vec<String>) {
    let mut registry = EffectRegistry::new(device);
    for format in [TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba16Float] {
        let scope = device.push_error_scope(ErrorFilter::Validation);
        registry
            .load(
                device,
                format,
                0,
                &[EffectPass {
                    source: PASSTHROUGH_FRAGMENT,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Source,
                    }],
                }],
            )
            .unwrap();
        registry
            .load(
                device,
                format,
                1,
                &[
                    EffectPass {
                        source: PROCEDURAL_FRAGMENT,
                        inputs: &[],
                    },
                    EffectPass {
                        source: MULTI_INPUT_FRAGMENT,
                        inputs: &[
                            EffectInput {
                                name: "image",
                                source: EffectInputSource::Source,
                            },
                            EffectInput {
                                name: "tint",
                                source: EffectInputSource::Texture(0),
                            },
                            EffectInput {
                                name: "combined",
                                source: EffectInputSource::PassOutput(0),
                            },
                            EffectInput {
                                name: "repeated",
                                source: EffectInputSource::PassOutput(0),
                            },
                        ],
                    },
                ],
            )
            .unwrap();
        for (source, names) in [
            (DISSOLVE_MAP_WGSL, &["thresholds"][..]),
            (DISSOLVE_WGSL, &["original", "transition", "destination"]),
            (REFRACTION_WGSL, &["backdrop", "displacement"]),
            (BOKEH_WGSL, &["mask", "aperture"]),
        ] {
            let inputs: Vec<_> = names
                .iter()
                .map(|name| EffectInput {
                    name,
                    source: EffectInputSource::Source,
                })
                .collect();
            registry
                .load(
                    device,
                    format,
                    2,
                    &[EffectPass {
                        source,
                        inputs: &inputs,
                    }],
                )
                .unwrap();
        }
        registry.recreate_pipelines(device, format);
        collect_validation_error(scope, &format!("effect pipelines {format:?}"), failures);
    }
}

fn validate_mipmap_pipelines(context: &WgpuContext, failures: &mut Vec<String>) {
    for format in [
        TextureStorageFormat::Rgba8Srgb,
        TextureStorageFormat::Rgba16Float,
    ] {
        let scope = context.device.push_error_scope(ErrorFilter::Validation);
        context
            .texture_manager
            .allocate_texture_with_pixels(
                0,
                format,
                TextureMipmaps::Generate,
                TexturePixels::rgba8_srgb(&[255; 16], (2, 2), AlphaMode::Opaque),
            )
            .unwrap();
        collect_validation_error(scope, &format!("mipmap pipeline {format:?}"), failures);
    }
}

fn validate_shader_pipelines(requires_16_byte_bindings: bool) {
    let context = validation_context(requires_16_byte_bindings);
    let mut failures = Vec::new();
    validate_render_pipelines(&context, &mut failures);
    validate_surface_pipelines(&context, &mut failures);
    validate_effect_pipelines(&context.device, &mut failures);
    validate_mipmap_pipelines(&context, &mut failures);
    let scope = context.device.push_error_scope(ErrorFilter::Validation);
    pipeline::create_argb_row_packing_pipeline(&context.device);
    collect_validation_error(scope, "ARGB row packing compute pipeline", &mut failures);
    assert!(
        failures.is_empty(),
        "shader pipeline validation failed:\n{}",
        failures.join("\n\n")
    );
}

#[test]
fn shader_pipelines_validate() {
    validate_shader_pipelines(false);
}

#[test]
fn shader_pipelines_validate_with_16_byte_buffer_bindings() {
    validate_shader_pipelines(true);
}
