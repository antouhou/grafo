use super::EffectPassTextures;
use crate::core::{EffectInputSource, TextureId};
use crate::render_backend::texture_manager::{
    TextureManager, TextureMipmaps, TextureUpdatePublisher,
};
use crate::wgpu_backend::execution::effects::{EffectCaptureTextures, OffscreenTexturePool};
use crate::wgpu_backend::texture_manager::WgpuTextureManager;
use std::sync::{atomic::AtomicBool, Arc};
use wgpu::{
    BackendOptions, Backends, Device, DeviceDescriptor, Instance, InstanceDescriptor,
    NoopBackendOptions, Queue, RequestAdapterOptions, TextureFormat,
};

fn device_and_queue() -> (Device, Queue) {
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
    pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap()
}

#[test]
fn branching_outputs_stay_live_and_scratch_is_reused_only_within_the_invocation() {
    let (device, queue) = device_and_queue();
    let manager = WgpuTextureManager::new(
        Arc::new(device.clone()),
        Arc::new(queue),
        TextureUpdatePublisher::default(),
        Arc::new(AtomicBool::new(false)),
    );
    manager
        .allocate_texture(TextureId(42), (8, 2), TextureMipmaps::None)
        .unwrap();
    let managed_view = manager.texture_view(TextureId(42)).unwrap();
    let mut pool = OffscreenTexturePool::new();
    let content = pool.acquire_color_only(&device, 4, 4, TextureFormat::Rgba8Unorm, 4);
    let backdrop = pool.acquire_color_only(&device, 4, 4, TextureFormat::Rgba8Unorm, 1);
    let captures = EffectCaptureTextures {
        mask: None,
        backdrop: Some(&backdrop),
        content: Some(&content),
    };
    let mut textures = EffectPassTextures::default();
    textures.begin(5, &manager, &[TextureId(99), TextureId(42)]);
    let (transparent, _) = manager.transparent_texture_and_sampler();
    assert_eq!(
        textures.input(EffectInputSource::Texture(0), captures),
        transparent
    );
    let view = textures.input(EffectInputSource::Texture(1), captures);
    assert_eq!(view, &managed_view);
    assert_eq!((view.texture().width(), view.texture().height()), (8, 2));
    manager
        .allocate_texture(TextureId(42), (2, 1), TextureMipmaps::None)
        .unwrap();
    let first = pool.acquire_color_only(&device, 4, 4, TextureFormat::Rgba8Unorm, 1);
    let first_view = first.color_view.clone();
    textures.store(0, first);
    let second = pool.acquire_color_only(&device, 4, 4, TextureFormat::Rgba8Unorm, 1);
    let second_view = second.color_view.clone();
    textures.store(1, second);
    let unused = pool.acquire_color_only(&device, 4, 4, TextureFormat::Rgba8Unorm, 1);
    let unused_id = unused.texture_id;
    textures.store(2, unused);
    textures.release(&[2]);
    let output = textures.take_reusable().unwrap();
    assert_eq!(output.texture_id, unused_id);
    assert_eq!(
        textures.input(EffectInputSource::Content, captures),
        content.resolve_view.as_ref().unwrap()
    );
    assert_eq!(
        textures.input(EffectInputSource::Backdrop, captures),
        &backdrop.color_view
    );
    assert_eq!(
        textures.input(EffectInputSource::PassOutput(0), captures),
        &first_view
    );
    assert_eq!(
        textures.input(EffectInputSource::PassOutput(1), captures),
        &second_view
    );
    assert_eq!(
        textures.input(EffectInputSource::Texture(1), captures),
        &managed_view
    );
    textures.store(3, output);
    textures.release(&[0, 1]);
    let output = textures.take_reusable().unwrap();
    assert_ne!(output.texture_id, unused_id);
    textures.store(4, output);
    textures.release(&[3]);
    let result = textures.finish();
    assert!(textures.texture_inputs.is_empty());
    assert_eq!(textures.retained.len(), 2);
    assert!(textures
        .retained
        .iter()
        .all(|texture| texture.texture_id != result.texture_id));

    let mask = pool.acquire_color_only(&device, 8, 8, TextureFormat::Rgba8Unorm, 1);
    let captures = EffectCaptureTextures {
        mask: Some(&mask),
        backdrop: None,
        content: None,
    };
    textures.begin(1, &manager, &[TextureId(42)]);
    assert_eq!(
        textures.input(EffectInputSource::Mask, captures),
        &mask.color_view
    );
    let view = textures.input(EffectInputSource::Texture(0), captures);
    assert_eq!(view, &manager.texture_view(TextureId(42)).unwrap());
    assert_ne!(view, &managed_view);
    assert!(textures.take_reusable().is_none());
    let next_output = pool.acquire_color_only(&device, 8, 8, TextureFormat::Rgba8Unorm, 1);
    textures.store(0, next_output);
    let next_result = textures.finish();
    let mut submitted = Vec::new();
    textures.recycle_submitted(&mut submitted);
    assert_eq!(submitted.len(), 2);
    assert!(submitted
        .iter()
        .all(|texture| texture.texture_id != next_result.texture_id));
    assert!(textures.retained.is_empty());
}
