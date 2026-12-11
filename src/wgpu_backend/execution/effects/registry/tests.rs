use super::EffectRegistry;
use crate::core::{EffectInput, EffectInputSource, EffectPass};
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
    let first_inputs = [EffectInput {
        name: "image",
        source: EffectInputSource::Source,
    }];
    let mut inputs = [
        EffectInput {
            name: "original",
            source: EffectInputSource::Source,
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
            7,
            &[
                EffectPass {
                    source: fragment,
                    inputs: &first_inputs,
                },
                EffectPass {
                    source: fragment,
                    inputs,
                },
            ],
        )
    };
    assert!(load(&mut registry, &inputs).unwrap());
    assert!(!load(&mut registry, &inputs).unwrap());
    inputs[0].name = "source";
    assert!(load(&mut registry, &inputs).unwrap());
    assert!(!load(&mut registry, &inputs).unwrap());
    inputs[0].source = EffectInputSource::PassOutput(0);
    inputs[1].source = EffectInputSource::Source;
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
