use super::{TextureManagerError, WgpuBackendError, WgpuTextureManager};
use crate::core::TextureId;
use crate::render_backend::texture_manager::{
    TextureManager, TextureMipmaps, TextureStorageFormat, TextureUpdatePublisher,
};
use crate::wgpu_backend::pipeline;
use crate::wgpu_backend::texture_manager::TextureTransferError;
use crate::wgpu_backend::texture_sampling::TextureSamplerKey;
use crate::{AlphaMode, TexturePixels, TextureStreamError};
use futures::stream;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use wgpu::{
    Backend, BackendOptions, Backends, DeviceDescriptor, Extent3d, Instance, InstanceDescriptor,
    NoopBackendOptions, RequestAdapterOptions, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureViewDescriptor, TextureViewDimension,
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
        .allocate_texture(TextureId(42), (8, 4), TextureMipmaps::Generate)
        .unwrap();
    manager
        .allocate_texture_with_format(
            TextureId(u64::MAX),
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

    manager.resolve_texture_inputs(
        &[
            TextureId(42),
            TextureId(99),
            TextureId(u64::MAX),
            TextureId(42),
            TextureId(100),
        ],
        &mut output,
    );
    assert_eq!(output.len(), 5);
    let original = output[0].clone();
    let other = output[2].clone();
    assert_eq!(output[1], transparent);
    assert_eq!(original, manager.texture_view(TextureId(42)).unwrap());
    assert_eq!(original.texture().mip_level_count(), 4);
    assert_eq!(other, manager.texture_view(TextureId(u64::MAX)).unwrap());
    assert_eq!(other.texture().format(), TextureFormat::Rgba16Float);
    assert_eq!(output[3], original);
    assert_eq!(output[4], transparent);
    assert_eq!(transparent.texture().width(), 1);
    assert_eq!(transparent.texture().height(), 1);
    assert_eq!(
        transparent.texture().format(),
        TextureFormat::Rgba8UnormSrgb
    );
    assert!(!manager.is_texture_loaded(TextureId(99)));
    assert!(!manager.is_texture_loaded(TextureId(100)));
    let counts = manager.resource_counts();
    assert_eq!(counts.texture_count, 2);
    assert_eq!(counts.cached_bind_group_count, 0);
    changes.drain_into(&mut changed_ids);
    assert!(changed_ids.is_empty());

    shared.resolve_texture_inputs(&[TextureId(u64::MAX), TextureId(42)], &mut output);
    assert_eq!(output.len(), 2);
    assert_eq!(output[0], other);
    assert_eq!(output[1], original);

    shared
        .allocate_texture(TextureId(42), (2, 2), TextureMipmaps::None)
        .unwrap();
    manager.resolve_texture_inputs(&[TextureId(42)], &mut output);
    assert_ne!(output[0].texture(), original.texture());
    assert_ne!(output[0], original);
    assert_eq!(original.texture().width(), 8);
    assert_eq!(output[0].texture().width(), 2);
    shared.remove_texture(TextureId(42));
    manager.resolve_texture_inputs(&[TextureId(42)], &mut output);
    assert_eq!(output[0], transparent);

    shared.clear_caches();
    manager.resolve_texture_inputs(&[TextureId(u64::MAX)], &mut output);
    assert_eq!(output[0].texture(), other.texture());
    assert_ne!(output[0], other);
    manager.remove_texture(TextureId(u64::MAX));
    shared.resolve_texture_inputs(&[TextureId(42), TextureId(u64::MAX)], &mut output);
    assert!(output.iter().all(|sampled| { *sampled == transparent }));
    shared.resolve_texture_inputs(&[], &mut output);
    assert!(output.is_empty());
    assert_eq!(output.as_ptr(), pointer);
    assert_eq!(output.capacity(), capacity);
}

fn input_descriptor() -> TextureDescriptor<'static> {
    TextureDescriptor {
        label: None,
        size: Extent3d {
            width: 8,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Bgra8Unorm,
        usage: TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    }
}

#[test]
fn external_views_survive_cache_clears_and_replace_internal_bindings() {
    let manager = texture_manager();
    let layout = pipeline::create_shape_texture_bind_group_layout(&manager.device, "registration");
    let binding = || {
        manager
            .get_or_create_shape_bind_group(&layout, TextureId(42), TextureSamplerKey::default())
            .unwrap()
    };
    manager
        .allocate_texture(TextureId(42), (1, 1), TextureMipmaps::None)
        .unwrap();
    let internal = binding();
    let mut descriptor = input_descriptor();
    descriptor.size.depth_or_array_layers = 2;
    descriptor.mip_level_count = 3;
    let texture = manager.device.create_texture(&descriptor);
    let view = texture.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        base_array_layer: 1,
        array_layer_count: Some(1),
        base_mip_level: 1,
        ..Default::default()
    });
    let mut changes = manager.updates.subscribe();
    let mut ids = Vec::new();
    manager
        .register_texture_view(TextureId(42), &view, (4, 2))
        .unwrap();
    changes.drain_into(&mut ids);
    assert_eq!(ids, [TextureId(42)]);
    let external = binding();
    assert!(!Arc::ptr_eq(&internal, &external));
    assert_eq!(manager.texture_dimensions(TextureId(42)), Some((4, 2)));
    let shared = manager.clone();
    shared.mark_texture_changed(TextureId(42)).unwrap();
    shared.mark_texture_changed(TextureId(42)).unwrap();
    changes.drain_into(&mut ids);
    assert_eq!(ids, [TextureId(42)]);
    assert!(Arc::ptr_eq(&external, &binding()));
    shared.clear_caches();
    let mut inputs = Vec::new();
    manager.resolve_texture_inputs(&[TextureId(42)], &mut inputs);
    assert_eq!(inputs, [view]);
    assert!(!Arc::ptr_eq(&external, &binding()));
    manager
        .allocate_texture(TextureId(42), (2, 2), TextureMipmaps::None)
        .unwrap();
    assert_ne!(manager.texture_view(TextureId(42)).unwrap(), inputs[0]);
    assert_eq!(manager.texture_dimensions(TextureId(42)), Some((2, 2)));
}

#[test]
fn invalid_replacements_and_pixel_uploads_preserve_external_textures() {
    let manager = texture_manager();
    let texture = manager.device.create_texture(&input_descriptor());
    manager.register_texture(TextureId(42), &texture).unwrap();
    let view = manager.texture_view(TextureId(42)).unwrap();
    assert_eq!(view.texture(), &texture);
    let mut changes = manager.updates.subscribe();
    let mut ids = Vec::new();

    let pixels = TexturePixels::rgba8_srgb(&[255; 4], (1, 1), AlphaMode::Opaque);
    assert!(matches!(
        manager.load_data_into_texture(TextureId(42), (0, 0), pixels),
        Err(WgpuBackendError::Texture(
            TextureManagerError::ExternalTexture(TextureId(42))
        ))
    ));
    let source = stream::empty::<Result<[u8; 4], ()>>();
    assert!(matches!(
        pollster::block_on(manager.stream_data_into_texture(
            TextureId(42),
            (0, 0),
            pixels.layout,
            source
        )),
        Err(TextureStreamError::Backend(WgpuBackendError::Texture(
            TextureManagerError::ExternalTexture(TextureId(42))
        )))
    ));

    let mut array = input_descriptor();
    array.size.depth_or_array_layers = 2;
    for descriptor in [
        array,
        TextureDescriptor {
            usage: TextureUsages::COPY_DST,
            ..input_descriptor()
        },
        TextureDescriptor {
            format: TextureFormat::Rgba8Uint,
            ..input_descriptor()
        },
        TextureDescriptor {
            sample_count: 4,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
            ..input_descriptor()
        },
    ] {
        let invalid = manager.device.create_texture(&descriptor);
        assert!(manager.register_texture(TextureId(42), &invalid).is_err());
    }
    assert!(manager
        .register_texture_view(TextureId(42), &view, (4, 2))
        .is_err());
    let pending = manager.operations.begin(TextureId(42)).unwrap();
    assert!(matches!(
        manager.register_texture(TextureId(42), &texture),
        Err(WgpuBackendError::Texture(TextureManagerError::TextureBusy(
            TextureId(42)
        )))
    ));
    drop(pending);
    changes.drain_into(&mut ids);
    assert!(ids.is_empty());
    assert_eq!(manager.texture_view(TextureId(42)).unwrap(), view);
    manager.remove_texture(TextureId(42));
    assert!(!manager.is_texture_loaded(TextureId(42)));
    assert!(manager.mark_texture_changed(TextureId(42)).is_err());
    changes.drain_into(&mut ids);
    assert_eq!(ids, [TextureId(42)]);
}

#[test]
fn external_registrations_remain_available_after_upload_worker_failure() {
    let manager = texture_manager();
    let texture = manager.device.create_texture(&input_descriptor());
    let view = texture.create_view(&TextureViewDescriptor::default());
    let mut changes = manager.updates.subscribe();
    let mut ids = Vec::new();
    manager
        .operations
        .failure_signal()
        .set(TextureTransferError::WorkerStopped)
        .unwrap();

    manager.register_texture(TextureId(1), &texture).unwrap();
    manager
        .register_texture_view(TextureId(2), &view, (8, 4))
        .unwrap();
    changes.drain_into(&mut ids);
    ids.sort_unstable();
    assert_eq!(ids, [TextureId(1), TextureId(2)]);

    assert!(matches!(
        manager.allocate_texture_with_pixels(
            TextureId(2),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            TexturePixels::rgba8_srgb(&[255; 4], (1, 1), AlphaMode::Opaque),
        ),
        Err(WgpuBackendError::Texture(TextureManagerError::Transfer(
            TextureTransferError::WorkerStopped
        )))
    ));
    assert_eq!(manager.texture_view(TextureId(2)).unwrap(), view);
    let notify_loss = manager.device_loss_notifier();
    notify_loss();
    assert!(matches!(
        manager.register_texture(TextureId(1), &texture),
        Err(WgpuBackendError::DeviceLost)
    ));
    assert!(matches!(
        manager.mark_texture_changed(TextureId(2)),
        Err(WgpuBackendError::DeviceLost)
    ));
    changes.drain_into(&mut ids);
    assert!(ids.is_empty());
}
