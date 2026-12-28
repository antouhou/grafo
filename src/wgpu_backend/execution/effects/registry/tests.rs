use super::EffectRegistry;
use crate::core::{
    EffectArguments, EffectId, EffectInput, EffectInputSource, EffectPass, TextureId,
};
use crate::wgpu_backend::errors::EffectResourceError;
use wgpu::{
    Backend, BackendOptions, Backends, Device, DeviceDescriptor, Instance, InstanceDescriptor,
    NoopBackendOptions, RequestAdapterOptions, TextureFormat,
};

fn create_noop_device() -> Device {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::NOOP,
        backend_options: BackendOptions {
            noop: NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default())).unwrap();
    assert_eq!(adapter.get_info().backend, Backend::Noop);
    pollster::block_on(adapter.request_device(&DeviceDescriptor::default()))
        .unwrap()
        .0
}

#[test]
fn effect_loading_compares_names_connections_and_order_and_preserves_failed_replacements() {
    let device = create_noop_device();
    let mut registry = EffectRegistry::new(&device);
    let fragment =
        "@fragment fn effect_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
    let mut inputs = [
        EffectInput {
            name: "original",
            source: EffectInputSource::Content,
        },
        EffectInput {
            name: "processed",
            source: EffectInputSource::PassOutput(0),
        },
    ];
    let load = |registry: &mut EffectRegistry, inputs: &[EffectInput<'_>]| {
        registry.load(
            &device,
            TextureFormat::Rgba8Unorm,
            EffectId(7),
            &[
                EffectPass {
                    source: fragment,
                    inputs: &[],
                },
                EffectPass {
                    source: fragment,
                    inputs,
                },
            ],
        )
    };
    assert!(load(&mut registry, &inputs).unwrap());
    assert_eq!(registry.loaded[&EffectId(7)].texture_input_count, 0);
    registry
        .validate_arguments(EffectArguments::new(EffectId(7)))
        .unwrap();
    assert!(matches!(
        registry.validate_arguments(EffectArguments::new(EffectId(7)).textures(&[TextureId(42)])),
        Err(EffectResourceError::InvalidTextureInputCount {
            expected: 0,
            provided: 1,
            ..
        })
    ));
    assert!(!load(&mut registry, &inputs).unwrap());
    for source in [
        EffectInputSource::Mask,
        EffectInputSource::Backdrop,
        EffectInputSource::Content,
    ] {
        inputs[0].source = source;
        assert!(load(&mut registry, &inputs).unwrap());
        assert!(!load(&mut registry, &inputs).unwrap());
    }
    inputs[0].name = "source";
    assert!(load(&mut registry, &inputs).unwrap());
    assert!(!load(&mut registry, &inputs).unwrap());
    inputs[0].source = EffectInputSource::PassOutput(0);
    inputs[1].source = EffectInputSource::Content;
    assert!(load(&mut registry, &inputs).unwrap());
    inputs.reverse();
    assert!(load(&mut registry, &inputs).unwrap());
    let valid = inputs;
    inputs[1].name = inputs[0].name;
    assert!(matches!(
        load(&mut registry, &inputs),
        Err(EffectResourceError::DuplicateInputName { pass_index: 1, .. })
    ));
    assert!(!load(&mut registry, &valid).unwrap());
    inputs = valid;
    inputs[0].source = EffectInputSource::PassOutput(1);
    assert!(matches!(
        load(&mut registry, &inputs),
        Err(EffectResourceError::InvalidPassReference { pass_index: 1, .. })
    ));
    assert!(!load(&mut registry, &valid).unwrap());

    inputs[0].source = EffectInputSource::Texture(0);
    inputs[1].source = EffectInputSource::Texture(1);
    assert!(load(&mut registry, &inputs).unwrap());
    assert_eq!(registry.loaded[&EffectId(7)].texture_input_count, 2);
    inputs[0].source = EffectInputSource::Texture(1);
    inputs[1].source = EffectInputSource::Texture(0);
    assert!(load(&mut registry, &inputs).unwrap());
    let valid = inputs;
    inputs[1].source = EffectInputSource::Texture(1);
    assert!(matches!(
        load(&mut registry, &inputs),
        Err(EffectResourceError::MissingTextureIndex { index: 0 })
    ));
    assert!(!load(&mut registry, &valid).unwrap());
    assert_eq!(registry.loaded[&EffectId(7)].texture_input_count, 2);
    registry
        .validate_arguments(
            EffectArguments::new(EffectId(7)).textures(&[TextureId(42), TextureId(42)]),
        )
        .unwrap();
    for ids in [
        &[TextureId(42)][..],
        &[TextureId(42), TextureId(43), TextureId(44)],
    ] {
        assert!(matches!(
            registry.validate_arguments(EffectArguments::new(EffectId(7)).textures(ids)),
            Err(EffectResourceError::InvalidTextureInputCount {
                effect_id: EffectId(7),
                expected: 2,
                provided,
            }) if provided == ids.len()
        ));
    }
    assert!(matches!(
        registry.validate_arguments(
            EffectArguments::new(EffectId(7))
                .params(&[1, 2, 3, 4])
                .textures(&[TextureId(42), TextureId(43)])
        ),
        Err(EffectResourceError::InvalidParams(_))
    ));
}

#[test]
fn layouts_are_shared_by_count_and_reject_unsupported_input_counts() {
    let device = create_noop_device();
    let mut registry = EffectRegistry::new(&device);
    for input_count in [0, 1, 3] {
        let layout = registry
            .prepare_input_bind_group_layout(&device, input_count)
            .unwrap()
            .clone();
        assert_eq!(
            registry
                .prepare_input_bind_group_layout(&device, input_count)
                .unwrap(),
            &layout,
        );
    }
    let maximum = device
        .limits()
        .max_sampled_textures_per_shader_stage
        .min(device.limits().max_bindings_per_bind_group - 1);
    assert!(matches!(
        registry.prepare_input_bind_group_layout(&device, maximum as usize + 1),
        Err(EffectResourceError::TooManyInputs { requested, maximum: limit })
            if requested == maximum as usize + 1 && limit == maximum
    ));
}

#[test]
fn attachments_require_the_largest_padded_uniform_across_passes() {
    let device = create_noop_device();
    let mut registry = EffectRegistry::new(&device);
    let passes = [
        EffectPass {
            source: "@fragment fn effect_main() -> @location(0) vec4f { return vec4f(1.0); }",
            inputs: &[],
        },
        EffectPass {
            source: "
                struct Parameters { amount: f32, color: vec3f }
                @group(1) @binding(0) var<uniform> params: Parameters;
                @fragment fn effect_main() -> @location(0) vec4f {
                    return vec4f(params.color, params.amount);
                }",
            inputs: &[],
        },
        EffectPass {
            source: "
                @group(1) @binding(0) var<uniform> amount: f32;
                @fragment fn effect_main() -> @location(0) vec4f { return vec4f(amount); }",
            inputs: &[],
        },
    ];
    let load = |registry: &mut EffectRegistry, passes: &[EffectPass<'_>]| {
        registry.load(&device, TextureFormat::Rgba8Unorm, EffectId(7), passes)
    };
    assert!(load(&mut registry, &passes).unwrap());
    let loaded = &registry.loaded[&EffectId(7)].passes;
    assert!(!loaded[0].has_params);
    assert!(loaded[1].has_params && loaded[2].has_params);
    registry
        .validate_arguments(EffectArguments::new(EffectId(7)).params(&[0; 32]))
        .unwrap();
    for size in [0, 4, 16, 28, 31, 33, 36] {
        assert!(
            matches!(
                registry
                    .validate_arguments(EffectArguments::new(EffectId(7)).params(&[0; 36][..size])),
                Err(EffectResourceError::InvalidParams(_))
            ),
            "accepted {size} bytes"
        );
    }

    assert!(load(&mut registry, &passes[2..]).unwrap());
    registry
        .validate_arguments(EffectArguments::new(EffectId(7)).params(&[0; 4]))
        .unwrap();
    assert!(registry
        .validate_arguments(EffectArguments::new(EffectId(7)).params(&[0; 32]))
        .is_err());
}

#[test]
fn oversized_parameter_uniform_preserves_previous_registration() {
    let device = create_noop_device();
    let mut registry = EffectRegistry::new(&device);
    let maximum = device.limits().max_uniform_buffer_binding_size;
    let load = |registry: &mut EffectRegistry, count| {
        let source = format!(
            "
            @group(1) @binding(0) var<uniform> colors: array<vec4f, {count}>;
            @fragment fn effect_main() -> @location(0) vec4f {{ return colors[0]; }}"
        );
        registry.load(
            &device,
            TextureFormat::Rgba8Unorm,
            EffectId(7),
            &[EffectPass {
                source: &source,
                inputs: &[],
            }],
        )
    };
    assert!(load(&mut registry, maximum / 16).unwrap());
    assert!(matches!(
        load(&mut registry, maximum / 16 + 1),
        Err(EffectResourceError::InvalidParams(_))
    ));
    assert!(!load(&mut registry, maximum / 16).unwrap());
    registry
        .validate_arguments(EffectArguments::new(EffectId(7)).params(&vec![0; maximum as usize]))
        .unwrap();
}
