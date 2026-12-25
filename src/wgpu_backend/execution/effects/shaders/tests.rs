use super::{build_effect_wgsl, inputs, validate_effect_shader};
use crate::core::{EffectInput, EffectInputSource, EffectPass};
use crate::wgpu_backend::errors::{EffectResourceError, EffectShaderError};
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::fmt::Write;
use wgpu::BufferSize;

const PASSTHROUGH: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(image, s_input, uv);
}
"#;

const INPUTS: &[EffectInput<'_>] = &[EffectInput {
    name: "image",
    source: EffectInputSource::Content,
}];

#[test]
fn input_names_reject_invalid_identifiers_injection_duplicates_and_engine_collisions() {
    for name in [
        "",
        "0image",
        "image name",
        "var",
        "_",
        "__hidden",
        "image: u32 = 0u; const other",
    ] {
        let inputs = [EffectInput {
            name,
            source: EffectInputSource::Content,
        }];
        let error = inputs::validate_and_plan(&[EffectPass {
            source: "",
            inputs: &inputs,
        }])
        .unwrap_err();
        assert!(
            matches!(
                error,
                EffectResourceError::InvalidInputName {
                    pass_index: 0,
                    input_index: 0,
                    ..
                }
            ),
            "{name}: {error}"
        );
    }
    for name in ["s_input", "vs_triangle", "TriangleOutput", "effect_main"] {
        let inputs = [EffectInput {
            name,
            source: EffectInputSource::Content,
        }];
        assert!(matches!(
            inputs::validate_and_plan(&[EffectPass {
                source: "",
                inputs: &inputs
            }]),
            Err(EffectResourceError::ReservedInputName {
                pass_index: 0,
                input_index: 0,
                ..
            })
        ));
    }
    let inputs = [EffectInput {
        name: "image",
        source: EffectInputSource::Content,
    }; 2];
    assert!(matches!(
        inputs::validate_and_plan(&[EffectPass {
            source: "",
            inputs: &inputs
        }]),
        Err(EffectResourceError::DuplicateInputName {
            pass_index: 0,
            input_index: 1,
            ..
        })
    ));
}

#[test]
fn connections_release_outputs_after_their_last_consumer_and_allow_repeated_sources() {
    let passes = [
        EffectPass {
            source: "",
            inputs: &[
                EffectInput {
                    name: "image",
                    source: EffectInputSource::Content,
                },
                EffectInput {
                    name: "detail",
                    source: EffectInputSource::Texture(2),
                },
            ],
        },
        EffectPass {
            source: "",
            inputs: &[EffectInput {
                name: "image",
                source: EffectInputSource::PassOutput(0),
            }],
        },
        EffectPass {
            source: "",
            inputs: &[],
        },
        EffectPass {
            source: "",
            inputs: &[
                EffectInput {
                    name: "first",
                    source: EffectInputSource::PassOutput(0),
                },
                EffectInput {
                    name: "second",
                    source: EffectInputSource::PassOutput(1),
                },
                EffectInput {
                    name: "again",
                    source: EffectInputSource::PassOutput(0),
                },
                EffectInput {
                    name: "tint",
                    source: EffectInputSource::Texture(0),
                },
            ],
        },
        EffectPass {
            source: "",
            inputs: &[
                EffectInput {
                    name: "combined",
                    source: EffectInputSource::PassOutput(3),
                },
                EffectInput {
                    name: "original",
                    source: EffectInputSource::Content,
                },
                EffectInput {
                    name: "backdrop",
                    source: EffectInputSource::Backdrop,
                },
                EffectInput {
                    name: "duplicate_image",
                    source: EffectInputSource::Content,
                },
                EffectInput {
                    name: "coverage",
                    source: EffectInputSource::Texture(1),
                },
                EffectInput {
                    name: "detail",
                    source: EffectInputSource::Texture(2),
                },
                EffectInput {
                    name: "detail_copy",
                    source: EffectInputSource::Texture(2),
                },
            ],
        },
    ];
    let plan = inputs::validate_and_plan(&passes).unwrap();
    assert_eq!(plan.texture_input_count, 3);
    assert_eq!(
        plan.output_releases,
        vec![vec![], vec![], vec![2], vec![0, 1], vec![3]]
    );
    for referenced_pass in [0, 1, usize::MAX] {
        let inputs = [EffectInput {
            name: "image",
            source: EffectInputSource::PassOutput(referenced_pass),
        }];
        assert!(matches!(
            inputs::validate_and_plan(&[EffectPass { source: "", inputs: &inputs }]),
            Err(EffectResourceError::InvalidPassReference { pass_index: 0, input_index: 0, referenced_pass: index }) if index == referenced_pass
        ));
    }
}

#[test]
fn texture_indices_must_start_at_zero_and_have_no_gaps_across_passes() {
    for (first, second, missing) in [(1, 1, 0), (0, 2, 1), (usize::MAX, 0, 1)] {
        let inputs = [first, second].map(|index| {
            [EffectInput {
                name: "image",
                source: EffectInputSource::Texture(index),
            }]
        });
        let passes = inputs
            .each_ref()
            .map(|inputs| EffectPass { source: "", inputs });
        assert!(matches!(
            inputs::validate_and_plan(&passes),
            Err(EffectResourceError::MissingTextureIndex { index }) if index == missing
        ));
    }
}

fn validate_fragment(source: &str) -> Result<Option<BufferSize>, EffectShaderError> {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::default());
    validate_effect_shader(&build_effect_wgsl(source, INPUTS), INPUTS, &mut validator)
}

#[test]
fn generated_bindings_validate_for_different_input_counts_with_and_without_parameters() {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::default());
    for input_count in [0, 1, 3] {
        let names = ["image", "coverage", "detail"];
        let inputs: Vec<_> = names[..input_count]
            .iter()
            .zip([
                EffectInputSource::Content,
                EffectInputSource::Texture(0),
                EffectInputSource::Backdrop,
            ])
            .map(|(name, source)| EffectInput { name, source })
            .collect();
        for has_params in [false, true] {
            let mut source = String::new();
            if has_params {
                source.push_str("@group(1) @binding(0) var<uniform> params: vec4<f32>;\n");
            }
            source.push_str(
                "@fragment\nfn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n",
            );
            source.push_str(if has_params {
                "var color = params;\n"
            } else {
                "var color = vec4<f32>(0.0);\n"
            });
            for name in names.iter().take(input_count) {
                writeln!(source, "color += textureSample({name}, s_input, uv);").unwrap();
            }
            source.push_str("return color;\n}");
            assert_eq!(
                validate_effect_shader(
                    &build_effect_wgsl(&source, &inputs),
                    &inputs,
                    &mut validator,
                )
                .unwrap(),
                if has_params {
                    BufferSize::new(16)
                } else {
                    None
                },
                "input_count={input_count}, has_params={has_params}",
            );
        }
    }
}

#[test]
fn parameter_detection_ignores_nested_comments() {
    let source = format!("/* outer /* inner */ @group(1) */\n{PASSTHROUGH}");
    assert_eq!(validate_fragment(&source).unwrap(), None);
}

#[test]
fn parameter_detection_preserves_bindings_between_line_comments() {
    let source = format!(
        "// /*\n@group(1) @binding(0) var<uniform> params: vec4<f32>;\n// */\n{PASSTHROUGH}"
    );
    assert_eq!(validate_fragment(&source).unwrap(), BufferSize::new(16));
}

#[test]
fn parameter_detection_accepts_constant_expressions() {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::default());
    for group in ["1u", "0x1", "1i", "PARAMS_GROUP", "0 + 1"] {
        let source = format!(
            "const PARAMS_GROUP = 1u;\n@group({group}) @binding(0) var<uniform> params: vec4<f32>;\n{PASSTHROUGH}"
        );
        assert_eq!(
            validate_effect_shader(&build_effect_wgsl(&source, INPUTS), INPUTS, &mut validator)
                .unwrap(),
            BufferSize::new(16),
            "missed group {group}"
        );
    }
}

#[test]
fn invalid_wgsl_reports_the_parse_error() {
    let error =
        validate_fragment("@fragment fn effect_main(").expect_err("invalid WGSL must be rejected");
    assert!(matches!(error, EffectShaderError::Parse(error) if error.labels().len() > 0));
}

#[test]
fn semantic_errors_are_rejected_after_parsing() {
    let source = r#"
@fragment
fn effect_main() -> @location(0) vec4<f32> {
    return vec3<f32>(1.0);
}
"#;
    assert!(wgsl::parse_str(&build_effect_wgsl(source, INPUTS)).is_ok());
    let error = validate_fragment(source).expect_err("invalid return type must be rejected");
    assert!(matches!(error, EffectShaderError::Validation(_)));
}

#[test]
fn effect_main_must_be_a_fragment_entry_point() {
    for source in [
        "",
        "fn effect_main() {}",
        "@compute @workgroup_size(1) fn effect_main() {}",
    ] {
        assert!(matches!(
            validate_fragment(source),
            Err(EffectShaderError::MissingFragmentEntryPoint)
        ));
    }
}

#[test]
fn unsupported_resource_bindings_are_rejected() {
    for (expected_group, expected_binding, declaration) in [
        (
            1,
            1,
            "@group(1) @binding(1) var<uniform> params: vec4<f32>;",
        ),
        (
            2,
            0,
            "@group(2) @binding(0) var<uniform> params: vec4<f32>;",
        ),
        (
            0,
            2,
            "@group(0) @binding(2) var<uniform> params: vec4<f32>;",
        ),
        (
            0,
            0,
            "@group(0) @binding(0) var<uniform> params: vec4<f32>;",
        ),
        (
            1,
            0,
            "@group(1) @binding(0) var<storage, read> params: vec4<f32>;",
        ),
        (1, 0, "@group(1) @binding(0) var params: texture_2d<f32>;"),
        (
            0,
            2,
            "@group(0) @binding(2) var extra_image: texture_2d<f32>;",
        ),
        (
            0,
            0,
            "@group(0) @binding(0) var image_copy: texture_2d<f32>;",
        ),
        (0, 1, "@group(0) @binding(1) var extra_sampler: sampler;"),
    ] {
        let source = format!("{declaration}\n{PASSTHROUGH}");
        assert!(
            matches!(validate_fragment(&source),
                Err(EffectShaderError::UnsupportedBinding { group, binding })
                if group == expected_group && binding == expected_binding),
            "incorrect rejection reason for {declaration}"
        );
    }
    let source = format!(
        "@group(1) @binding(0) var<uniform> first: vec4<f32>;\n@group(1) @binding(0) var<uniform> second: vec4<f32>;\n{PASSTHROUGH}"
    );
    assert!(matches!(
        validate_fragment(&source),
        Err(EffectShaderError::DuplicateParameterBinding)
    ));
}
