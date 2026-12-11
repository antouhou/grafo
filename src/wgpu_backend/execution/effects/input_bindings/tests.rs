use super::super::registry::EffectRegistry;
use super::EffectInputBindings;
use crate::core::{EffectInput, EffectInputSource, EffectPass};
use crate::wgpu_backend::errors::EffectResourceError;
use pollster::block_on;
use wgpu::{
    Backend, BackendOptions, Backends, Device, DeviceDescriptor, Extent3d, Instance,
    InstanceDescriptor, NoopBackendOptions, RequestAdapterOptions, SamplerDescriptor, Texture,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};

fn device() -> Device {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::NOOP,
        backend_options: BackendOptions {
            noop: NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..InstanceDescriptor::new_without_display_handle()
    });
    let adapter = block_on(instance.request_adapter(&RequestAdapterOptions::default())).unwrap();
    assert_eq!(adapter.get_info().backend, Backend::Noop);
    block_on(adapter.request_device(&DeviceDescriptor::default()))
        .unwrap()
        .0
}

fn texture(device: &Device) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

#[test]
fn effect_loading_compares_names_connections_and_order_and_preserves_failed_replacements() {
    let device = device();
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
    let device = device();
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
        let textures: Vec<_> = (0..input_count).map(|_| texture(&device)).collect();
        let views: Vec<_> = textures
            .iter()
            .map(|texture| texture.create_view(&TextureViewDescriptor::default()))
            .collect();
        let sampler = device.create_sampler(&SamplerDescriptor::default());
        let mut bindings = EffectInputBindings::default();
        bindings.prepare(&device, &layout, &sampler, textures.iter().zip(&views));
        bindings.finish_render();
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
fn reordered_bindings_reuse_resources_and_unused_combinations_expire() {
    let device = device();
    let mut registry = EffectRegistry::new(&device);
    let layout = registry
        .prepare_input_bind_group_layout(&device, 3)
        .unwrap();
    let sampler = device.create_sampler(&SamplerDescriptor::default());
    let other_sampler = device.create_sampler(&SamplerDescriptor {
        lod_max_clamp: 1.0,
        ..Default::default()
    });
    let textures = [texture(&device), texture(&device), texture(&device)];
    let views = textures
        .each_ref()
        .map(|texture| texture.create_view(&TextureViewDescriptor::default()));
    let mut bindings = EffectInputBindings::default();
    let first = bindings.prepare(&device, layout, &sampler, textures.iter().zip(&views));
    let reordered = bindings.prepare(
        &device,
        layout,
        &sampler,
        [
            (&textures[1], &views[1]),
            (&textures[0], &views[0]),
            (&textures[2], &views[2]),
        ]
        .into_iter(),
    );
    let different_sampler =
        bindings.prepare(&device, layout, &other_sampler, textures.iter().zip(&views));
    assert_ne!(first, reordered);
    assert_ne!(first, different_sampler);
    let lookup_pointer = bindings.lookup_key.as_ref().unwrap().textures.as_ptr();
    bindings.finish_render();

    assert_eq!(
        bindings.prepare(
            &device,
            layout,
            &sampler,
            [
                (&textures[1], &views[1]),
                (&textures[0], &views[0]),
                (&textures[2], &views[2]),
            ]
            .into_iter(),
        ),
        reordered,
    );
    for _ in 0..8 {
        assert_eq!(
            bindings.prepare(&device, layout, &sampler, textures.iter().zip(&views)),
            first,
        );
        let lookup = bindings.lookup_key.as_ref().unwrap();
        assert!(lookup.textures.is_empty());
        assert_eq!(lookup.textures.as_ptr(), lookup_pointer);
    }
    bindings.finish_render();
    assert_ne!(
        bindings.prepare(&device, layout, &other_sampler, textures.iter().zip(&views)),
        different_sampler,
        "unused combinations must expire even while every input texture remains alive",
    );
    bindings.finish_render();
    bindings.finish_render();
    assert_ne!(
        bindings.prepare(&device, layout, &sampler, textures.iter().zip(&views)),
        first,
        "an unused render cycle must release previously used combinations",
    );
}

#[test]
fn changing_input_sets_reuse_evicted_key_buffers_without_retaining_texture_handles() {
    let device = device();
    let mut registry = EffectRegistry::new(&device);
    let layout = registry
        .prepare_input_bind_group_layout(&device, 3)
        .unwrap();
    let sampler = device.create_sampler(&SamplerDescriptor::default());
    let textures: Vec<_> = (0..6).map(|_| texture(&device)).collect();
    let views: Vec<_> = textures
        .iter()
        .map(|texture| texture.create_view(&TextureViewDescriptor::default()))
        .collect();
    let mut bindings = EffectInputBindings::default();
    bindings.prepare(
        &device,
        layout,
        &sampler,
        textures[..3].iter().zip(&views[..3]),
    );
    bindings.finish_render();
    bindings.prepare(
        &device,
        layout,
        &sampler,
        textures[3..].iter().zip(&views[3..]),
    );
    bindings.finish_render();
    assert_eq!(bindings.key_buffers.len(), 1);
    let first_key_pointer = bindings.key_buffers[0].as_ptr();
    let key_capacity = bindings.key_buffers[0].capacity();
    let lookup_pointer = bindings.lookup_key.as_ref().unwrap().textures.as_ptr();
    bindings.prepare(
        &device,
        layout,
        &sampler,
        textures[..3].iter().zip(&views[..3]),
    );
    bindings.finish_render();
    let second_key_pointer = bindings.key_buffers[0].as_ptr();
    assert_ne!(first_key_pointer, second_key_pointer);
    for (inputs, input_views) in textures
        .as_chunks::<3>()
        .0
        .iter()
        .zip(views.as_chunks::<3>().0)
        .cycle()
        .skip(1)
        .take(16)
    {
        bindings.prepare(&device, layout, &sampler, inputs.iter().zip(input_views));
        assert!(bindings.key_buffers.is_empty());
        bindings.finish_render();
        assert_eq!(bindings.key_buffers.len(), 1);
        let recycled = &bindings.key_buffers[0];
        assert!(recycled.is_empty());
        assert!([first_key_pointer, second_key_pointer].contains(&recycled.as_ptr()));
        assert_eq!(recycled.capacity(), key_capacity);
        let lookup = bindings.lookup_key.as_ref().unwrap();
        assert!(lookup.textures.is_empty());
        assert_eq!(lookup.textures.as_ptr(), lookup_pointer);
    }
    bindings.finish_render();
    assert_eq!(bindings.key_buffers.len(), 2);
    assert!(bindings.key_buffers.iter().all(Vec::is_empty));
}
