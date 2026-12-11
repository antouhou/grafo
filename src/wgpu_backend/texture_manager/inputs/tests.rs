use super::WgpuTextureManager;
use crate::render_backend::texture_manager::{
    TextureManager, TextureMipmaps, TextureStorageFormat, TextureUpdatePublisher,
};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use wgpu::{
    Backend, BackendOptions, Backends, DeviceDescriptor, Instance, InstanceDescriptor,
    NoopBackendOptions, RequestAdapterOptions, TextureFormat,
};

fn texture_manager() -> WgpuTextureManager {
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
    let (device, queue) =
        pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap();
    WgpuTextureManager::new(
        Arc::new(device),
        Arc::new(queue),
        TextureUpdatePublisher::default(),
        Arc::new(AtomicBool::new(false)),
    )
}

#[test]
fn batches_reuse_storage_and_follow_shared_texture_lifetimes() {
    let manager = texture_manager();
    let shared = manager.clone();
    let mut output = Vec::with_capacity(5);
    shared.resolve_texture_inputs(&[], &mut output);
    assert!(manager.resources.transparent_texture.get().is_none());
    manager
        .allocate_texture(42, (8, 4), TextureMipmaps::Generate)
        .unwrap();
    manager
        .allocate_texture_with_format(
            u64::MAX,
            (4, 2),
            TextureStorageFormat::Rgba16Float,
            TextureMipmaps::None,
        )
        .unwrap();
    let mut changes = manager.updates.subscribe();
    let mut changed_ids = Vec::new();
    let pointer = output.as_ptr();
    let capacity = output.capacity();
    let transparent = shared.transparent_texture_and_sampler().0.clone();

    manager.resolve_texture_inputs(&[42, 99, u64::MAX, 42, 100], &mut output);
    assert_eq!(output.len(), 5);
    let original = output[0].clone();
    let other = output[2].clone();
    assert_eq!(output[1].texture, transparent.texture);
    assert_eq!(output[1].view, transparent.view);
    assert_eq!(original.texture, manager.texture(42).unwrap());
    assert_eq!(original.texture.mip_level_count(), 4);
    assert_eq!(other.texture, manager.texture(u64::MAX).unwrap());
    assert_eq!(other.texture.format(), TextureFormat::Rgba16Float);
    assert_eq!(output[3].texture, original.texture);
    assert_eq!(output[3].view, original.view);
    assert_eq!(output[4].texture, transparent.texture);
    assert_eq!(output[4].view, transparent.view);
    assert_eq!(transparent.texture.width(), 1);
    assert_eq!(transparent.texture.height(), 1);
    assert_eq!(transparent.texture.format(), TextureFormat::Rgba8UnormSrgb);
    assert!(!manager.is_texture_loaded(99));
    assert!(!manager.is_texture_loaded(100));
    assert_eq!(manager.size(), (2, 0));
    changes.drain_into(&mut changed_ids);
    assert!(changed_ids.is_empty());

    shared.resolve_texture_inputs(&[u64::MAX, 42], &mut output);
    assert_eq!(output.len(), 2);
    assert_eq!(output[0].texture, other.texture);
    assert_eq!(output[0].view, other.view);
    assert_eq!(output[1].texture, original.texture);
    assert_eq!(output[1].view, original.view);

    shared
        .allocate_texture(42, (2, 2), TextureMipmaps::None)
        .unwrap();
    manager.resolve_texture_inputs(&[42], &mut output);
    assert_ne!(output[0].texture, original.texture);
    assert_ne!(output[0].view, original.view);
    assert_eq!(original.texture.width(), 8);
    assert_eq!(output[0].texture.width(), 2);
    shared.remove_texture(42);
    manager.resolve_texture_inputs(&[42], &mut output);
    assert_eq!(output[0].texture, transparent.texture);
    assert_eq!(output[0].view, transparent.view);

    shared.clear_caches();
    manager.resolve_texture_inputs(&[u64::MAX], &mut output);
    assert_eq!(output[0].texture, other.texture);
    assert_ne!(output[0].view, other.view);
    manager.clear();
    shared.resolve_texture_inputs(&[42, u64::MAX], &mut output);
    assert!(output.iter().all(|sampled| {
        sampled.texture == transparent.texture && sampled.view == transparent.view
    }));
    shared.resolve_texture_inputs(&[], &mut output);
    assert!(output.is_empty());
    assert_eq!(output.as_ptr(), pointer);
    assert_eq!(output.capacity(), capacity);
}
