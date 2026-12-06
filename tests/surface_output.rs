use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Expression, Literal, Statement};
use std::array;

const OUTPUT_SHADER: &str = concat!(
    include_str!("../src/shaders/tone_mapping.wgsl"),
    "\n",
    include_str!("../src/shaders/retained_output.wgsl"),
);

fn evaluate_shader_constants<const CHANNELS: usize>(
    declarations: &str,
    reference_white_nits: f32,
) -> [f32; CHANNELS] {
    let source = format!(
        "{}\n{declarations}",
        OUTPUT_SHADER.replace("override ", "const ").replace(
            "const reference_white_nits: f32 = 203.0;",
            &format!("const reference_white_nits: f32 = {reference_white_nits:?};"),
        )
    );
    let module = wgsl::parse_str(&source).unwrap_or_else(|error| {
        panic!("{}", error.emit_to_string(&source));
    });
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
        panic!("expected a constant RGB vector");
    };
    array::from_fn(|index| {
        let Expression::Literal(Literal::F32(value)) = module.global_expressions[components[index]]
        else {
            panic!("expected a constant float channel");
        };
        value
    })
}

// Evaluate the actual branchless WGSL transfer body as module constants.
fn evaluate_transfer(
    function_name: &str,
    linear_rgb: [f32; 3],
    reference_white_nits: f32,
) -> [f32; 3] {
    let signature = format!("fn {function_name}(");
    let function = OUTPUT_SHADER.split_once(&signature).unwrap().1;
    let parameter = function.split_once(':').unwrap().0.trim();
    let body = function
        .split_once('{')
        .unwrap()
        .1
        .split_once('}')
        .unwrap()
        .0;
    assert!(!body.contains("if "), "HDR transfer must be branchless");
    let declarations = format!(
        "const {parameter} = vec3<f32>({:?}, {:?}, {:?});\n{}",
        linear_rgb[0],
        linear_rgb[1],
        linear_rgb[2],
        body.replace("let ", "const ")
            .replace("return ", "const evaluated_output = ")
    );
    evaluate_shader_constants(&declarations, reference_white_nits)
}

fn evaluate_compression(function_name: &str, color: [f32; 3]) -> [f32; 3] {
    let signature = format!("fn {function_name}(");
    let function_body = OUTPUT_SHADER
        .split_once(&signature)
        .unwrap()
        .1
        .split_once('{')
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0
        .replace("let ", "const ");
    let input = format!(
        "const color = vec3<f32>({:?}, {:?}, {:?});\n",
        color[0], color[1], color[2],
    );
    let statements = if let Some((prefix, branches)) =
        function_body.split_once("    if peak < start_compression {")
    {
        let [peak, start_compression, _] = evaluate_shader_constants(
            &format!(
                "{input}{prefix}\nconst evaluated_output = vec3<f32>(peak, start_compression, 0.0);"
            ),
            203.0,
        );
        let (unchanged, compressed) = branches.split_once("    }").unwrap();
        let branch = if peak < start_compression {
            unchanged
        } else {
            compressed
        };
        format!("{prefix}{branch}")
    } else {
        function_body
    };
    // Naga does not evaluate mix as a constant expression.
    let statements = statements.replace(
        "mix(compressed, vec3<f32>(compressed_peak), desaturation_amount)",
        "(compressed * (1.0 - desaturation_amount) + vec3<f32>(compressed_peak) * desaturation_amount)",
    );
    evaluate_shader_constants(
        &format!(
            "{input}{}",
            statements.replace("return ", "const evaluated_output = "),
        ),
        203.0,
    )
}

fn assert_rgb_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(actual.is_finite(), "non-finite output channel: {actual}");
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }
}

#[test]
fn compression_curves_match_reference_colors() {
    for (input, expected) in [
        ([0.0; 3], [0.0; 3]),
        ([0.5, 1.0, 4.0], [1.0 / 3.0, 0.5, 0.8]),
        ([8.0, 2.0, 1.0], [8.0 / 9.0, 2.0 / 3.0, 0.5]),
    ] {
        assert_rgb_close(
            evaluate_compression("reinhard_compression", input),
            expected,
            0.000001,
        );
    }
    for (input, expected) in [
        ([0.0; 3], [0.0; 3]),
        ([0.02; 3], [0.0025; 3]),
        ([0.5; 3], [0.46; 3]),
        ([1.0; 3], [0.8690909; 3]),
        ([2.0; 3], [0.96; 3]),
        ([4.0, 2.0, 0.5], [0.9832558, 0.6399514, 0.3824731]),
        ([8.0, 0.0, 0.0], [0.9922995, 0.5085235, 0.5085235]),
    ] {
        assert_rgb_close(
            evaluate_compression("khronos_pbr_neutral_compression", input),
            expected,
            0.000001,
        );
    }
}

#[test]
fn surface_brightness_conversion_precedes_encoding_and_preserves_alpha() {
    let module = wgsl::parse_str(OUTPUT_SHADER).unwrap();
    let function = module
        .functions
        .iter()
        .find(|(_, function)| function.name.as_deref() == Some("surface_color"))
        .unwrap()
        .1;
    let scaling_position = function
        .body
        .iter()
        .position(|statement| {
            let Statement::If { condition, .. } = statement else {
                return false;
            };
            matches!(function.expressions[*condition], Expression::Override(handle)
            if module.overrides[handle].name.as_deref() == Some("needs_linear_output_scale"))
        })
        .unwrap();
    for (position, statement) in function.body.iter().enumerate() {
        let Statement::If {
            condition, accept, ..
        } = statement
        else {
            continue;
        };
        let returns_output = matches!(accept.last(), Some(Statement::Return { .. }));
        let encodes_output = matches!(function.expressions[*condition], Expression::Override(handle)
            if module.overrides[handle].name.as_deref() == Some("output_is_pq"));
        if returns_output || encodes_output {
            assert!(
                scaling_position < position,
                "brightness conversion must precede output returns and encoding"
            );
        }
    }
    let scaling = OUTPUT_SHADER
        .split_once("if needs_linear_output_scale {")
        .unwrap()
        .1
        .split_once('}')
        .unwrap()
        .0
        .replace("rgb = ", "const converted_rgb = ")
        .replace("presentation.linear_output_scale", "output_scale");
    let output = OUTPUT_SHADER
        .split_once("if linear_output {")
        .unwrap()
        .1
        .split_once('}')
        .unwrap()
        .0
        .trim()
        .strip_prefix("return ")
        .unwrap()
        .trim_end_matches(';')
        .replace("(rgb,", "(converted_rgb,");
    for (should_scale, scale, expected, encoded_white) in [
        (false, 2.5, [0.25, 1.0, 5.0, 0.5], 1.0),
        (true, 2.5, [0.625, 2.5, 12.5, 0.5], 1.4904708),
        (true, 1.25, [0.3125, 1.25, 6.25, 0.5], 1.1027949),
    ] {
        let statements = if should_scale {
            scaling.as_str()
        } else {
            "const converted_rgb = rgb;"
        };
        let actual = evaluate_shader_constants::<4>(
            &format!("const rgb = vec3<f32>(0.25, 1.0, 5.0);\nconst color = vec4<f32>(rgb, 0.5);\nconst output_scale = {scale:?};\n{statements}\nconst converted = {output};\nconst evaluated_output = vec4<f32>(converted.r, converted.g, converted.b, converted.a);"),
            203.0,
        );
        assert_eq!(actual, expected);
        assert_rgb_close(
            evaluate_transfer("linear_to_srgb", [actual[1]; 3], 203.0),
            [encoded_white; 3],
            0.000001,
        );
    }
}

#[test]
fn pq_output_preserves_reference_white_and_distinct_hdr_highlights() {
    for reference_white_nits in [80.0, 100.0, 203.0, 400.0] {
        for (nits, encoded) in [
            (0.0, 0.0),
            (80.0, 0.48585677),
            (203.0, 0.5806889),
            (400.0, 0.6525786),
            (1000.0, 0.7518271),
            (10000.0, 1.0),
            (20000.0, 1.0),
        ] {
            assert_rgb_close(
                evaluate_transfer(
                    "linear_to_pq",
                    [nits / reference_white_nits; 3],
                    reference_white_nits,
                ),
                [encoded; 3],
                0.00003,
            );
        }
    }
    assert_rgb_close(
        evaluate_transfer("linear_to_pq", [-1.0, 1.0, 1000.0 / 203.0], 203.0),
        [0.0, 0.5806889, 0.7518271],
        0.00003,
    );
}

#[test]
fn hlg_output_applies_system_gamma_and_handles_black_without_branches() {
    for reference_white_nits in [80.0, 100.0, 203.0, 400.0] {
        for (nits, encoded) in [
            (0.0, 0.0),
            (80.0, 0.5891779),
            (203.0, 0.7498774),
            (400.0, 0.8583974),
            (812.0, 0.9681389),
            (1000.0, 1.0),
            (2000.0, 1.0),
        ] {
            assert_rgb_close(
                evaluate_transfer(
                    "linear_to_hlg",
                    [nits / reference_white_nits; 3],
                    reference_white_nits,
                ),
                [encoded; 3],
                0.00001,
            );
        }
    }
    assert_rgb_close(
        evaluate_transfer("linear_to_hlg", [-1.0; 3], 203.0),
        [0.0; 3],
        0.00001,
    );
    assert_rgb_close(
        evaluate_transfer("linear_to_hlg", [1.0, 0.25, 4.0], 203.0),
        [0.7629756, 0.4608011, 1.0],
        0.00001,
    );
}

#[test]
fn output_gamut_matrices_preserve_white_and_convert_srgb_primaries() {
    for (matrix, expected_red, expected_green, expected_blue) in [
        (
            "SRGB_TO_DISPLAY_P3",
            [0.8224621, 0.0331942, 0.0170826],
            [0.177_538, 0.9668058, 0.0723974],
            [0.0, 0.0, 0.9105199],
        ),
        (
            "SRGB_TO_BT2020",
            [0.627402, 0.069095, 0.016394],
            [0.329292, 0.919544, 0.088028],
            [0.043306, 0.011360, 0.895578],
        ),
    ] {
        for (input, expected) in [
            ([1.0, 1.0, 1.0], [1.0; 3]),
            ([1.0, 0.0, 0.0], expected_red),
            ([0.0, 1.0, 0.0], expected_green),
            ([0.0, 0.0, 1.0], expected_blue),
        ] {
            assert_rgb_close(
                evaluate_shader_constants(
                    &format!(
                        "const evaluated_output = {matrix} * vec3<f32>({:?}, {:?}, {:?});",
                        input[0], input[1], input[2],
                    ),
                    203.0,
                ),
                expected,
                0.000002,
            );
        }
    }
}
