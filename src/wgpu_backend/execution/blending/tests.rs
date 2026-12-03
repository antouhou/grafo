use super::{build_blend_shader, fixed_blend_state};
use crate::core::BlendMode;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Expression, Literal, Statement};
use std::array;
use wgpu::{BlendComponent, BlendFactor, BlendOperation};

const BLEND_SHADER: &str = include_str!("../../../shaders/texture_blend.wgsl");

fn blend_helper_body(name: &str) -> &str {
    let signature = format!("fn {name}(");
    BLEND_SHADER
        .split_once(&signature)
        .unwrap_or_else(|| panic!("missing blend helper {name}"))
        .1
        .split_once('{')
        .unwrap()
        .1
        .split_once('}')
        .unwrap()
        .0
}

// Constant-fold actual WGSL arithmetic, including operands of unselected expressions.
fn evaluate_blend_helper(name: &str, arguments: &str) -> [f32; 3] {
    let luminosity = blend_helper_body("luminosity")
        .trim()
        .strip_prefix("return ")
        .unwrap()
        .strip_suffix(';')
        .unwrap();
    let body = blend_helper_body(name).replace("luminosity(color)", &format!("({luminosity})"));
    assert!(
        !body.contains("if "),
        "{name} must use arithmetic selection"
    );
    let source = format!(
        "{arguments}\n{}",
        body.replace("let ", "const ")
            .replace("return ", "const evaluated_output = ")
    );
    let module = wgsl::parse_str(&source)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap();
    let output = module
        .constants
        .iter()
        .find(|(_, constant)| constant.name.as_deref() == Some("evaluated_output"))
        .unwrap()
        .1;
    let Expression::Compose { components, .. } = &module.global_expressions[output.init] else {
        panic!("expected constant RGB from {name}");
    };
    array::from_fn(|index| {
        let Expression::Literal(Literal::F32(value)) = module.global_expressions[components[index]]
        else {
            panic!("expected constant float from {name}");
        };
        value
    })
}

fn evaluate_overlap(name: &str, destination: [f32; 4], source: [f32; 4]) -> [f32; 3] {
    evaluate_blend_helper(
        name,
        &format!(
            "const destination = vec4<f32>({}, {}, {}, {});\n\
             const source = vec4<f32>({}, {}, {}, {});",
            destination[0],
            destination[1],
            destination[2],
            destination[3],
            source[0],
            source[1],
            source[2],
            source[3],
        ),
    )
}

fn assert_rgb_close(actual: [f32; 3], expected: [f32; 3]) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(actual.is_finite(), "non-finite channel {actual}");
        let tolerance = 0.00002 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }
}

#[test]
fn advanced_overlap_preserves_hdr_and_signed_operator_results() {
    for (name, destination, source, expected) in [
        (
            "soft_light_overlap",
            [4.0, 2.0, -1.0, 1.0],
            [0.25, 0.25, 0.25, 0.5],
            [2.0, 1.0, -0.5],
        ),
        (
            "soft_light_overlap",
            [4.0, 2.0, -1.0, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [4.0, 2.0, -1.0],
        ),
        (
            "color_burn_overlap",
            [2.0, 4.0, -1.0, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [3.0, 7.0, 0.0],
        ),
        (
            "color_dodge_overlap",
            [0.5, 2.0, -1.0, 1.0],
            [2.0, 0.5, 0.5, 1.0],
            [-0.5, 1.0, -2.0],
        ),
    ] {
        assert_rgb_close(evaluate_overlap(name, destination, source), expected);
    }
}

#[test]
fn advanced_overlap_handles_zero_alpha_and_singular_channels() {
    for name in [
        "color_dodge_overlap",
        "color_burn_overlap",
        "soft_light_overlap",
    ] {
        for (destination, source) in [
            ([0.0; 4], [2.0, -1.0, 0.5, 1.0]),
            ([2.0, -1.0, 0.5, 1.0], [0.0; 4]),
            ([0.0; 4], [0.0; 4]),
        ] {
            assert_rgb_close(evaluate_overlap(name, destination, source), [0.0; 3]);
        }
    }
    assert_rgb_close(
        evaluate_overlap(
            "color_dodge_overlap",
            [0.0, 0.25, 2.0, 0.5],
            [0.5, 0.5, 0.5, 0.5],
        ),
        [0.0, 0.25, 0.25],
    );
    assert_rgb_close(
        evaluate_overlap(
            "color_burn_overlap",
            [0.5, 0.25, 2.0, 0.5],
            [0.0, 0.0, 0.0, 0.5],
        ),
        [0.25, 0.0, 0.0],
    );
}

// Skia's artistic equations in straight RGB, independent of the premultiplied WGSL.
fn reference_advanced_overlap(mode: BlendMode, destination: f64, source: f64) -> f64 {
    match mode {
        BlendMode::ColorDodge if destination == 0.0 => 0.0,
        BlendMode::ColorDodge if source == 1.0 => 1.0,
        BlendMode::ColorDodge => (destination / (1.0 - source)).min(1.0),
        BlendMode::ColorBurn if destination == 1.0 => 1.0,
        BlendMode::ColorBurn if source == 0.0 => 0.0,
        BlendMode::ColorBurn => 1.0 - ((1.0 - destination) / source).min(1.0),
        BlendMode::SoftLight if source <= 0.5 => {
            destination - (1.0 - 2.0 * source) * destination * (1.0 - destination)
        }
        BlendMode::SoftLight => {
            let curve = if destination <= 0.25 {
                ((16.0 * destination - 12.0) * destination + 4.0) * destination
            } else {
                destination.sqrt()
            };
            destination + (2.0 * source - 1.0) * (curve - destination)
        }
        _ => panic!("unexpected advanced mode {mode:?}"),
    }
}

#[test]
fn separable_overlap_matches_skia_equations_with_partial_alpha() {
    let colors = [[-1.0, 0.25, 4.0], [0.0, 0.5, 1.0], [0.125, 0.75, 2.0]];
    for (mode, name) in [
        (BlendMode::ColorDodge, "color_dodge_overlap"),
        (BlendMode::ColorBurn, "color_burn_overlap"),
        (BlendMode::SoftLight, "soft_light_overlap"),
    ] {
        for source_alpha in [0.0, 0.25, 0.75, 1.0] {
            for destination_alpha in [0.0, 0.125, 0.5, 1.0] {
                for source_color in colors {
                    for destination_color in colors {
                        let source = [
                            source_color[0] * source_alpha,
                            source_color[1] * source_alpha,
                            source_color[2] * source_alpha,
                            source_alpha,
                        ];
                        let destination = [
                            destination_color[0] * destination_alpha,
                            destination_color[1] * destination_alpha,
                            destination_color[2] * destination_alpha,
                            destination_alpha,
                        ];
                        let expected = array::from_fn(|channel| {
                            if source_alpha == 0.0 || destination_alpha == 0.0 {
                                0.0
                            } else {
                                (reference_advanced_overlap(
                                    mode,
                                    f64::from(destination_color[channel]),
                                    f64::from(source_color[channel]),
                                ) * f64::from(source_alpha)
                                    * f64::from(destination_alpha))
                                    as f32
                            }
                        });
                        assert_rgb_close(evaluate_overlap(name, destination, source), expected);
                    }
                }
            }
        }
    }
}

#[test]
fn luminosity_clipping_preserves_achromatic_hdr_and_handles_zero_denominators() {
    for (color, brightness, overlap_alpha, expected) in [
        ([2.0; 3], 2.0, 1.0, [2.0; 3]),
        ([-2.0; 3], -2.0, 1.0, [-2.0; 3]),
        ([0.0; 3], 0.0, 0.0, [0.0; 3]),
        ([1.0; 3], 1.0, 0.125, [1.0; 3]),
        ([-0.5, 0.5, 0.5], 0.2, 1.0, [0.0, 0.2857143, 0.2857143]),
        ([2.0, 0.5, 0.5], 0.95, 1.0, [1.0, 0.9285714, 0.9285714]),
    ] {
        assert_rgb_close(
            evaluate_blend_helper("set_luminosity", &format!(
                "const color = vec3<f32>({}, {}, {});\nconst brightness: f32 = {brightness};\nconst overlap_alpha: f32 = {overlap_alpha};",
                color[0], color[1], color[2],
            )),
            expected,
        );
    }
}

#[test]
fn luminosity_clipping_preserves_gray_when_the_weighted_sum_rounds() {
    for gray in [
        1.012_695_3_f32,
        2.025_390_6,
        65504.0,
        -1.012_695_3,
        -65504.0,
    ] {
        assert_rgb_close(
            evaluate_blend_helper("set_luminosity", &format!(
                "const color = vec3<f32>({gray});\nconst brightness = dot(color, vec3<f32>(0.3, 0.59, 0.11));\nconst overlap_alpha: f32 = 1.0;"
            )),
            [gray; 3],
        );
    }
}

#[test]
fn luminosity_preserves_small_gray_targets_after_large_hdr_inputs() {
    for gray in [60000.0, 65504.0, -65504.0] {
        for brightness in [1.0 / 1024.0, -1.0 / 1024.0, 0.0, 1.0] {
            assert_rgb_close(
                evaluate_blend_helper("set_luminosity", &format!(
                    "const color = vec3<f32>({gray});\nconst brightness: f32 = {brightness};\nconst overlap_alpha: f32 = 1.0;"
                )),
                [brightness; 3],
            );
        }
    }
}

#[test]
fn saturation_keeps_tiny_chroma_with_large_target_saturation() {
    assert_rgb_close(
        evaluate_blend_helper(
            "set_saturation",
            "const color = vec3<f32>(0.0, 5e-40, 1e-39);\nconst amount: f32 = 60000.0;",
        ),
        [0.0, 30000.0, 60000.0],
    );
}

#[test]
fn soft_light_inactive_curves_remain_finite_at_half_float_storage_limits() {
    for destination_alpha in [1.0 / 16_777_216.0, 1.0] {
        let actual = evaluate_overlap(
            "soft_light_overlap",
            [65504.0, 4.0, 0.0, destination_alpha],
            [1.0; 4],
        );
        assert!(actual.iter().all(|channel| channel.is_finite()));
    }
}

#[test]
fn blend_math_has_no_pixel_dependent_control_flow() {
    let module = wgsl::parse_str(&build_blend_shader(1)).unwrap();
    for (_, function) in module.functions.iter() {
        if matches!(
            function.name.as_deref(),
            Some(
                "luminosity"
                    | "saturation"
                    | "set_luminosity"
                    | "set_saturation"
                    | "color_dodge_overlap"
                    | "color_burn_overlap"
                    | "soft_light_overlap"
                    | "hard_light_overlap"
            )
        ) {
            assert!(
                function.body.iter().all(|statement| matches!(
                    statement,
                    Statement::Emit(_) | Statement::Return { .. } | Statement::Call { .. }
                )),
                "control flow in {:?}",
                function.name
            );
        }
    }
}

#[test]
fn blend_shader_entry_points_validate() {
    for sample_count in [1, 4] {
        let module = wgsl::parse_str(&build_blend_shader(sample_count)).unwrap();
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
    }
}

fn factor_value(
    factor: BlendFactor,
    channel: usize,
    source: [f32; 4],
    destination: [f32; 4],
) -> f32 {
    match factor {
        BlendFactor::Zero => 0.0,
        BlendFactor::One => 1.0,
        BlendFactor::Src => source[channel],
        BlendFactor::OneMinusSrc => 1.0 - source[channel],
        BlendFactor::SrcAlpha => source[3],
        BlendFactor::OneMinusSrcAlpha => 1.0 - source[3],
        BlendFactor::Dst => destination[channel],
        BlendFactor::OneMinusDst => 1.0 - destination[channel],
        BlendFactor::DstAlpha => destination[3],
        BlendFactor::OneMinusDstAlpha => 1.0 - destination[3],
        _ => panic!("unexpected blend factor {factor:?}"),
    }
}

fn blend_channel(
    component: BlendComponent,
    channel: usize,
    source: [f32; 4],
    destination: [f32; 4],
) -> f32 {
    assert_eq!(component.operation, BlendOperation::Add);
    (source[channel] * factor_value(component.src_factor, channel, source, destination)
        + destination[channel] * factor_value(component.dst_factor, channel, source, destination))
    .clamp(0.0, 1.0)
}

fn reference_composite(mode: BlendMode, source: [f32; 4], destination: [f32; 4]) -> [f32; 4] {
    let source_alpha = source[3];
    let destination_alpha = destination[3];
    array::from_fn(|channel| {
        let source_channel = source[channel];
        let destination_channel = destination[channel];
        match mode {
            BlendMode::Clear => 0.0,
            BlendMode::Source => source_channel,
            BlendMode::Destination => destination_channel,
            BlendMode::SourceOver => source_channel + destination_channel * (1.0 - source_alpha),
            BlendMode::DestinationOver => {
                destination_channel + source_channel * (1.0 - destination_alpha)
            }
            BlendMode::SourceIn => source_channel * destination_alpha,
            BlendMode::DestinationIn => destination_channel * source_alpha,
            BlendMode::SourceOut => source_channel * (1.0 - destination_alpha),
            BlendMode::DestinationOut => destination_channel * (1.0 - source_alpha),
            BlendMode::SourceAtop => {
                source_channel * destination_alpha + destination_channel * (1.0 - source_alpha)
            }
            BlendMode::DestinationAtop => {
                destination_channel * source_alpha + source_channel * (1.0 - destination_alpha)
            }
            BlendMode::Xor => {
                source_channel * (1.0 - destination_alpha)
                    + destination_channel * (1.0 - source_alpha)
            }
            BlendMode::Plus => (source_channel + destination_channel).min(1.0),
            BlendMode::Screen | BlendMode::Exclusion if channel == 3 => {
                source_alpha + destination_alpha - source_alpha * destination_alpha
            }
            BlendMode::Screen | BlendMode::Exclusion => {
                let source_color = if source_alpha == 0.0 {
                    0.0
                } else {
                    source_channel / source_alpha
                };
                let destination_color = if destination_alpha == 0.0 {
                    0.0
                } else {
                    destination_channel / destination_alpha
                };
                let overlap_color = if mode == BlendMode::Screen {
                    source_color + destination_color - source_color * destination_color
                } else {
                    source_color + destination_color - 2.0 * source_color * destination_color
                };
                source_channel * (1.0 - destination_alpha)
                    + destination_channel * (1.0 - source_alpha)
                    + source_alpha * destination_alpha * overlap_color
            }
            _ => panic!("reference only covers fixed-function modes"),
        }
    })
}

#[test]
fn fixed_function_factors_match_compositing_equations_with_partial_alpha() {
    for mode in [
        BlendMode::Clear,
        BlendMode::Source,
        BlendMode::Destination,
        BlendMode::SourceOver,
        BlendMode::DestinationOver,
        BlendMode::SourceIn,
        BlendMode::DestinationIn,
        BlendMode::SourceOut,
        BlendMode::DestinationOut,
        BlendMode::SourceAtop,
        BlendMode::DestinationAtop,
        BlendMode::Xor,
        BlendMode::Plus,
        BlendMode::Screen,
        BlendMode::Exclusion,
    ] {
        let state = fixed_blend_state(mode).unwrap();
        for source_alpha in [0.0, 0.15, 0.65, 1.0] {
            for destination_alpha in [0.0, 0.25, 0.8, 1.0] {
                for (source_color, destination_color) in [
                    ([0.2, 0.7, 0.4], [0.6, 0.3, 0.9]),
                    ([1.0, 0.0, 0.5], [0.0, 1.0, 0.5]),
                ] {
                    let source = [
                        source_color[0] * source_alpha,
                        source_color[1] * source_alpha,
                        source_color[2] * source_alpha,
                        source_alpha,
                    ];
                    let destination = [
                        destination_color[0] * destination_alpha,
                        destination_color[1] * destination_alpha,
                        destination_color[2] * destination_alpha,
                        destination_alpha,
                    ];
                    let actual: [f32; 4] = array::from_fn(|channel| {
                        blend_channel(
                            if channel == 3 {
                                state.alpha
                            } else {
                                state.color
                            },
                            channel,
                            source,
                            destination,
                        )
                    });
                    let expected = reference_composite(mode, source, destination);
                    for (actual, expected) in actual.into_iter().zip(expected) {
                        assert!((actual - expected).abs() < 1e-6, "{mode:?}, source {source:?}, destination {destination:?}: {actual} != {expected}");
                    }
                }
            }
        }
    }
}
