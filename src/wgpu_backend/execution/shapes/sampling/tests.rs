use super::super::pipelines::gradient_dither_range;
use super::TextureSamplingCoordinatesUniform;
use crate::wgpu_backend::gradient::GpuMaterialParams;
use crate::wgpu_backend::pipeline::{Uniforms, SHAPE_SHADER};
use naga::back::{pipeline_constants, PipelineConstants};
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Expression, Literal, Module, ShaderStage, Statement, TypeInner};
use std::mem;
use wgpu::TextureFormat;

fn assert_uniform_layout(module: &Module, name: &str, size: usize, offsets: &[(&str, usize)]) {
    let (_, declaration) = module
        .types
        .iter()
        .find(|(_, declaration)| declaration.name.as_deref() == Some(name))
        .unwrap();
    let TypeInner::Struct { members, span } = &declaration.inner else {
        panic!("{name} must be a uniform structure");
    };
    assert_eq!(*span as usize, size, "{name} uniform size");
    for (name, offset) in offsets {
        let member = members
            .iter()
            .find(|member| member.name.as_deref() == Some(name))
            .unwrap();
        assert_eq!(member.offset as usize, *offset, "{name} uniform offset");
    }
}

#[test]
fn shape_material_uniforms_match_shader_layout() {
    let shader = wgsl::parse_str(SHAPE_SHADER).unwrap();
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&shader)
        .unwrap();
    assert_uniform_layout(
        &shader,
        "Uniforms",
        mem::size_of::<Uniforms>(),
        &[
            ("canvas_size", mem::offset_of!(Uniforms, canvas_size)),
            ("scale_factor", mem::offset_of!(Uniforms, scale_factor)),
            ("target_origin", mem::offset_of!(Uniforms, target_origin)),
        ],
    );
    assert_uniform_layout(
        &shader,
        "TextureSamplingCoordinatesParams",
        mem::size_of::<TextureSamplingCoordinatesUniform>(),
        &[
            (
                "origin",
                mem::offset_of!(TextureSamplingCoordinatesUniform, origin),
            ),
            (
                "inverse_size",
                mem::offset_of!(TextureSamplingCoordinatesUniform, inverse_size),
            ),
            (
                "uses_target_coordinates",
                mem::offset_of!(TextureSamplingCoordinatesUniform, uses_target_coordinates),
            ),
            (
                "_padding0",
                mem::offset_of!(TextureSamplingCoordinatesUniform, padding),
            ),
        ],
    );
    assert_uniform_layout(
        &shader,
        "MaterialParams",
        mem::size_of::<GpuMaterialParams>(),
        &[
            ("gradient", mem::offset_of!(GpuMaterialParams, gradient)),
            (
                "texture_sampling_coordinates",
                mem::offset_of!(GpuMaterialParams, texture_sampling_coordinates),
            ),
        ],
    );
}

#[test]
fn gradient_dithering_specialization_bypasses_float_targets_and_keeps_unorm_dithering() {
    let shader = wgsl::parse_str(SHAPE_SHADER).unwrap();
    let information = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&shader)
        .unwrap();
    for (format, should_bypass) in [
        (TextureFormat::Rgba16Float, true),
        (TextureFormat::Rgba8Unorm, false),
        (TextureFormat::Bgra8Unorm, false),
        (TextureFormat::Rgba8UnormSrgb, false),
        (TextureFormat::Bgra8UnormSrgb, false),
        (TextureFormat::Rgb10a2Unorm, false),
    ] {
        for entry_point in ["fs_main_gradient", "fs_texture_material_gradient"] {
            let constants = PipelineConstants::from_iter([(
                "gradient_dither_range".into(),
                gradient_dither_range(format),
            )]);
            let (specialized, _) = pipeline_constants::process_overrides(
                &shader,
                &information,
                Some((ShaderStage::Fragment, entry_point)),
                &constants,
            )
            .unwrap();
            let (_, dither) = specialized
                .functions
                .iter()
                .find(|(_, function)| {
                    function.name.as_deref() == Some("apply_gradient_bayer_dither")
                })
                .unwrap();
            let (condition, bypass) = dither
                .body
                .iter()
                .find_map(|statement| match statement {
                    Statement::If {
                        condition, accept, ..
                    } => Some((*condition, accept)),
                    _ => None,
                })
                .unwrap();
            assert!(matches!(
                dither.expressions[condition],
                Expression::Literal(Literal::Bool(value)) if value == should_bypass
            ));
            let [Statement::Return { value: Some(color) }] = &bypass[..] else {
                panic!("disabled dithering must return the original color");
            };
            assert!(matches!(
                dither.expressions[*color],
                Expression::FunctionArgument(0)
            ));
        }
    }
}
