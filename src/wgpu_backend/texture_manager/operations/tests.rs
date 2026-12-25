use super::{TextureTransferError, TextureUploadOperations, WgpuTextureManager};
use crate::core::{TextureId, TextureMipmapMode, TextureSampling};
use crate::render_backend::texture_manager::{
    AlphaMode, TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat,
    TextureStreamError, TextureUpdatePublisher, TextureUploadLayout,
};
use crate::render_backend::PixelBufferError;
use crate::wgpu_backend::pipeline;
use crate::wgpu_backend::texture_manager::{TextureManagerError, TextureSource};
use crate::wgpu_backend::texture_sampling::TextureSamplerKey;
use crate::wgpu_backend::WgpuBackendError;
use futures::channel::oneshot;
use futures::executor::block_on;
use futures::stream;
use futures::StreamExt;
use std::collections::HashSet;
use std::future::{self, Future};
use std::iter;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::Duration;
use wgpu::{
    Backend, BackendOptions, Backends, DeviceDescriptor, Instance, InstanceDescriptor,
    NoopBackendOptions, RequestAdapterOptions, Texture, TextureUsages, TextureView,
};

struct CancellationWake(mpsc::Sender<()>);

impl Wake for CancellationWake {
    fn wake(self: Arc<Self>) {
        self.0.send(()).unwrap();
    }
}

fn texture_manager() -> WgpuTextureManager {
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
    let (device, queue) = block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap();
    WgpuTextureManager::new(
        Arc::new(device),
        Arc::new(queue),
        TextureUpdatePublisher::default(),
        Arc::new(AtomicBool::new(false)),
    )
}

fn internal_texture(manager: &WgpuTextureManager, id: TextureId) -> Texture {
    let storage = manager.texture_storage.read().unwrap();
    let TextureSource::Internal { texture, .. } = &storage[&id].source else {
        panic!("expected internal texture");
    };
    texture.clone()
}

fn cached_view(manager: &WgpuTextureManager, id: TextureId) -> Option<TextureView> {
    let storage = manager.texture_storage.read().unwrap();
    let TextureSource::Internal { sampling_view, .. } = &storage[&id].source else {
        panic!("expected internal texture");
    };
    sampling_view.get().cloned()
}

#[test]
fn sampler_bindings_follow_texture_replacement_removal_and_pixel_updates() {
    let manager = texture_manager();
    let layout = pipeline::create_shape_texture_bind_group_layout(&manager.device, "sampling_test");
    let mut sampler_keys = Vec::new();
    for mipmap in [
        TextureMipmapMode::None,
        TextureMipmapMode::Nearest,
        TextureMipmapMode::Linear,
    ] {
        sampler_keys.push(TextureSamplerKey::Nearest { mipmap });
        sampler_keys.push(TextureSamplerKey::Linear { mipmap });
    }
    for max_anisotropy in 2..=16 {
        sampler_keys.push(TextureSamplerKey::Anisotropic { max_anisotropy });
    }
    for storage_format in [
        TextureStorageFormat::Rgba8Srgb,
        TextureStorageFormat::Rgba16Float,
    ] {
        manager
            .allocate_texture_with_format(
                TextureId(43),
                (1, 1),
                storage_format,
                TextureMipmaps::None,
            )
            .unwrap();
        let other_binding = manager
            .get_or_create_shape_bind_group(&layout, TextureId(43), TextureSamplerKey::default())
            .unwrap();
        for mipmaps in [TextureMipmaps::None, TextureMipmaps::Generate] {
            manager
                .allocate_texture_with_format(TextureId(42), (4, 4), storage_format, mipmaps)
                .unwrap();
            assert!(cached_view(&manager, TextureId(42)).is_none());
            let bindings: Vec<_> = sampler_keys
                .iter()
                .map(|&sampler| {
                    manager
                        .get_or_create_shape_bind_group(&layout, TextureId(42), sampler)
                        .unwrap()
                })
                .collect();
            let sampling_view = cached_view(&manager, TextureId(42)).unwrap();
            let counts = manager.resource_counts();
            assert_eq!(counts.texture_count, 2);
            assert_eq!(counts.cached_bind_group_count, 22);
            let unique_bindings: HashSet<_> = bindings.iter().map(Arc::as_ptr).collect();
            assert_eq!(unique_bindings.len(), bindings.len());
            assert!(manager
                .allocate_texture(TextureId(42), (0, 1), TextureMipmaps::None)
                .is_err());
            manager
                .load_data_into_texture(
                    TextureId(42),
                    (1, 1),
                    TexturePixels::rgba8_srgb(&[255; 4], (1, 1), AlphaMode::Opaque),
                )
                .unwrap();
            assert_eq!(
                cached_view(&manager, TextureId(42)),
                Some(sampling_view.clone())
            );
            for (&sampler, binding) in sampler_keys.iter().zip(&bindings) {
                assert!(Arc::ptr_eq(
                    binding,
                    &manager
                        .get_or_create_shape_bind_group(&layout, TextureId(42), sampler)
                        .unwrap()
                ));
            }
            let linear_mips = manager
                .get_or_create_shape_bind_group(
                    &layout,
                    TextureId(42),
                    TextureSamplerKey::Linear {
                        mipmap: TextureMipmapMode::Linear,
                    },
                )
                .unwrap();
            assert!(Arc::ptr_eq(
                &linear_mips,
                &manager
                    .get_or_create_shape_bind_group(
                        &layout,
                        TextureId(42),
                        TextureSampling::Anisotropic { max_anisotropy: 1 }.into()
                    )
                    .unwrap()
            ));

            manager
                .allocate_texture_with_format(
                    TextureId(42),
                    (1, 1),
                    storage_format,
                    TextureMipmaps::None,
                )
                .unwrap();
            assert!(cached_view(&manager, TextureId(42)).is_none());
            let counts = manager.resource_counts();
            assert_eq!(counts.texture_count, 2);
            assert_eq!(counts.cached_bind_group_count, 1);
            for (&sampler, previous) in sampler_keys.iter().zip(&bindings) {
                let replacement = manager
                    .get_or_create_shape_bind_group(&layout, TextureId(42), sampler)
                    .unwrap();
                assert!(!Arc::ptr_eq(previous, &replacement));
            }
            assert_ne!(cached_view(&manager, TextureId(42)), Some(sampling_view));
            manager.remove_texture(TextureId(42));
            let counts = manager.resource_counts();
            assert_eq!(counts.texture_count, 1);
            assert_eq!(counts.cached_bind_group_count, 1);
            assert!(manager
                .get_or_create_shape_bind_group(
                    &layout,
                    TextureId(42),
                    TextureSamplerKey::default()
                )
                .is_err());
            assert!(Arc::ptr_eq(
                &other_binding,
                &manager
                    .get_or_create_shape_bind_group(
                        &layout,
                        TextureId(43),
                        TextureSamplerKey::default()
                    )
                    .unwrap()
            ));
        }
    }
    let texture = internal_texture(&manager, TextureId(43));
    let sampling_view = cached_view(&manager, TextureId(43)).unwrap();
    manager.clear_caches();
    let counts = manager.resource_counts();
    assert_eq!(counts.texture_count, 1);
    assert_eq!(counts.cached_bind_group_count, 0);
    assert_eq!(internal_texture(&manager, TextureId(43)), texture);
    assert!(cached_view(&manager, TextureId(43)).is_none());
    manager
        .get_or_create_shape_bind_group(&layout, TextureId(43), TextureSamplerKey::default())
        .unwrap();
    assert_ne!(cached_view(&manager, TextureId(43)), Some(sampling_view));
    manager.clear();
    let counts = manager.resource_counts();
    assert_eq!(counts.texture_count, 0);
    assert_eq!(counts.cached_bind_group_count, 0);
}

#[test]
fn cancelled_streams_do_not_publish_changes_or_release_reused_ids() {
    for should_clear in [false, true] {
        let manager = texture_manager();
        manager
            .allocate_texture(TextureId(42), (2, 2), TextureMipmaps::Generate)
            .unwrap();
        let layout = TextureUploadLayout::rgba8_srgb((1, 1), AlphaMode::Opaque);
        let (resume, resumed) = oneshot::channel();
        let source = stream::once(async {
            resumed.await.unwrap();
            Ok::<_, ()>([255_u8; 4])
        });
        let mut upload =
            pin!(manager.stream_data_into_texture(TextureId(42), (0, 0), layout, source));
        let (sender, receiver) = mpsc::channel();
        let waker = Waker::from(Arc::new(CancellationWake(sender)));
        assert!(upload
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());

        if should_clear {
            manager.clear();
        } else {
            manager.remove_texture(TextureId(42));
        }
        receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        manager
            .allocate_texture(TextureId(42), (1, 1), TextureMipmaps::None)
            .unwrap();
        let replacement_operation = manager.operations.begin(TextureId(42)).unwrap();
        let mut changes = manager.updates.subscribe();
        resume.send(()).unwrap();
        assert!(matches!(
            block_on(upload),
            Err(TextureStreamError::Backend(WgpuBackendError::Texture(
                TextureManagerError::UploadCancelled
            )))
        ));

        let mut changed_ids = Vec::new();
        changes.drain_into(&mut changed_ids);
        assert!(changed_ids.is_empty());
        assert!(manager.is_texture_loaded(TextureId(42)));
        assert!(matches!(
            manager.operations.begin(TextureId(42)),
            Err(TextureManagerError::TextureBusy(TextureId(42)))
        ));
        drop(replacement_operation);
        assert!(manager.operations.begin(TextureId(42)).is_ok());
    }
}

#[test]
fn submission_callbacks_can_remove_and_reallocate_the_destination() {
    let (finished_sender, finished) = mpsc::channel();
    let worker = thread::spawn(move || {
        let manager = texture_manager();
        manager
            .allocate_texture(TextureId(42), (2, 2), TextureMipmaps::Generate)
            .unwrap();
        let operation = manager.operations.begin(TextureId(42)).unwrap();
        let patch = manager
            .create_texture(
                (1, 1),
                TextureStorageFormat::Rgba8Srgb,
                TextureMipmaps::None,
                TextureUsages::COPY_SRC,
            )
            .unwrap();
        let callback_manager = manager.clone();
        let replacement_operation = Arc::new(Mutex::new(None));
        let callback_operation = Arc::clone(&replacement_operation);
        let is_committing = Arc::new(AtomicBool::new(false));
        let callback_is_committing = Arc::clone(&is_committing);
        manager.queue.on_submitted_work_done(move || {
            assert!(callback_is_committing.load(Ordering::Acquire));
            callback_manager.remove_texture(TextureId(42));
            callback_manager
                .allocate_texture(TextureId(42), (1, 1), TextureMipmaps::None)
                .unwrap();
            *callback_operation.lock().unwrap() =
                Some(callback_manager.operations.begin(TextureId(42)).unwrap());
        });

        is_committing.store(true, Ordering::Release);
        let result = operation.commit_update(&manager, &patch, (0, 0));
        assert!(replacement_operation.lock().unwrap().is_some());
        assert!(matches!(
            result,
            Err(WgpuBackendError::Texture(
                TextureManagerError::UploadCancelled
            ))
        ));
        assert!(matches!(
            manager.operations.begin(TextureId(42)),
            Err(TextureManagerError::TextureBusy(TextureId(42)))
        ));
        assert!(manager.is_texture_loaded(TextureId(42)));
        finished_sender.send(()).unwrap();
    });
    finished.recv_timeout(Duration::from_secs(5)).unwrap();
    worker.join().unwrap();
}

#[test]
fn failure_notification_wakes_work_waiting_for_input() {
    let operations = TextureUploadOperations::default();
    let operation = operations.begin(TextureId(42)).unwrap();
    let (sender, receiver) = mpsc::channel();
    let waker = Waker::from(Arc::new(CancellationWake(sender)));
    let mut context = Context::from_waker(&waker);
    let mut waiting = pin!(operation.wait(future::pending::<()>()));
    assert!(waiting.as_mut().poll(&mut context).is_pending());
    operations
        .failure
        .set(TextureTransferError::DeviceLost)
        .unwrap();
    receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(
        waiting.as_mut().poll(&mut context),
        Poll::Ready(Err(WgpuBackendError::DeviceLost))
    ));
}

#[test]
fn invalid_uploads_preserve_the_texture_and_leave_streams_unread() {
    let manager = texture_manager();
    let id = TextureId(42);
    manager
        .allocate_texture(id, (2, 2), TextureMipmaps::None)
        .unwrap();
    let original = internal_texture(&manager, id);
    let mut changes = manager.updates.subscribe();
    let layout = TextureUploadLayout::rgba8_srgb((2, 2), AlphaMode::Opaque);
    let short = layout.pixels(&[0; 15]);
    for result in [
        manager.allocate_texture_with_pixels(
            id,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            short,
        ),
        manager.load_data_into_texture(id, (0, 0), short),
    ] {
        assert!(matches!(
            result,
            Err(WgpuBackendError::Texture(
                TextureManagerError::InvalidPixels(PixelBufferError::StorageTooSmall {
                    required: 16,
                    provided: 15
                })
            ))
        ));
    }
    let invalid = TextureUploadLayout {
        bytes_per_row: 7,
        ..layout
    };
    let source = || {
        stream::iter(iter::from_fn(|| -> Option<Result<[u8; 8], ()>> {
            panic!("invalid layout must fail before reading the stream")
        }))
    };
    for result in [
        block_on(manager.allocate_texture_with_stream(
            id,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            invalid,
            source(),
        )),
        block_on(manager.stream_data_into_texture(id, (0, 0), invalid, source())),
    ] {
        assert!(matches!(
            result,
            Err(TextureStreamError::Backend(WgpuBackendError::Texture(
                TextureManagerError::InvalidPixels(PixelBufferError::InvalidStride {
                    required: 8,
                    provided: 7
                })
            )))
        ));
    }
    assert_eq!(internal_texture(&manager, id), original);
    let mut changed_ids = Vec::new();
    changes.drain_into(&mut changed_ids);
    assert!(changed_ids.is_empty());
}

#[test]
fn mipmapped_uploads_and_partial_updates_keep_the_allocation_policy() {
    let manager = texture_manager();
    let mut changes = manager.updates.subscribe();
    let mut changed_ids = Vec::new();
    let bytes = [255_u8; 7 * 3 * 4];
    let pixels = TexturePixels::rgba8_srgb(&bytes, (7, 3), AlphaMode::Straight);
    for storage_format in [
        TextureStorageFormat::Rgba8Srgb,
        TextureStorageFormat::Rgba16Float,
    ] {
        for mipmaps in [TextureMipmaps::None, TextureMipmaps::Generate] {
            manager
                .allocate_texture_with_pixels(TextureId(42), storage_format, mipmaps, pixels)
                .unwrap();
            let texture = internal_texture(&manager, TextureId(42));
            assert_eq!(
                texture.mip_level_count(),
                if mipmaps == TextureMipmaps::Generate {
                    3
                } else {
                    1
                }
            );
            changes.drain_into(&mut changed_ids);
            assert_eq!(changed_ids, [TextureId(42)]);

            let patch = TexturePixels::rgba8_srgb(&[0, 255, 0, 128], (1, 1), AlphaMode::Straight);
            manager
                .load_data_into_texture(TextureId(42), (6, 2), patch)
                .unwrap();
            assert_eq!(internal_texture(&manager, TextureId(42)), texture);
            changes.drain_into(&mut changed_ids);
            assert_eq!(changed_ids, [TextureId(42)]);

            let source = stream::iter(patch.bytes.chunks(1).map(Ok::<_, ()>));
            block_on(manager.stream_data_into_texture(TextureId(42), (0, 0), patch.layout, source))
                .unwrap();
            assert_eq!(internal_texture(&manager, TextureId(42)), texture);
            changes.drain_into(&mut changed_ids);
            assert_eq!(changed_ids, [TextureId(42)]);

            assert!(manager
                .load_data_into_texture(TextureId(42), (7, 2), patch)
                .is_err());
            assert_eq!(internal_texture(&manager, TextureId(42)), texture);
            changes.drain_into(&mut changed_ids);
            assert!(changed_ids.is_empty());
        }
    }
}

#[test]
fn streamed_mipmapped_replacement_preserves_old_texture_until_complete() {
    let manager = texture_manager();
    manager
        .allocate_texture(TextureId(42), (4, 4), TextureMipmaps::Generate)
        .unwrap();
    let original = internal_texture(&manager, TextureId(42));
    let mut changes = manager.updates.subscribe();
    let mut changed_ids = Vec::new();
    let layout = TextureUploadLayout::rgba8_srgb((512, 513), AlphaMode::Opaque);
    let bytes = vec![255_u8; 512 * 512 * 4];
    let source = stream::iter([Ok(bytes.as_slice()), Err(())]);
    assert!(matches!(
        block_on(manager.allocate_texture_with_stream(
            TextureId(42),
            TextureStorageFormat::Rgba16Float,
            TextureMipmaps::Generate,
            layout,
            source
        )),
        Err(TextureStreamError::Source(()))
    ));
    assert_eq!(internal_texture(&manager, TextureId(42)), original);
    changes.drain_into(&mut changed_ids);
    assert!(changed_ids.is_empty());

    let layout = TextureUploadLayout::rgba8_srgb((9, 1), AlphaMode::Opaque);
    let bytes = [255_u8; 36];
    let source = stream::iter(bytes.chunks(3).map(Ok::<_, ()>)).chain(stream::pending());
    block_on(manager.allocate_texture_with_stream(
        TextureId(42),
        TextureStorageFormat::Rgba16Float,
        TextureMipmaps::Generate,
        layout,
        source,
    ))
    .unwrap();
    assert_ne!(internal_texture(&manager, TextureId(42)), original);
    assert_eq!(
        internal_texture(&manager, TextureId(42)).mip_level_count(),
        4
    );
    changes.drain_into(&mut changed_ids);
    assert_eq!(changed_ids, [TextureId(42)]);

    manager
        .allocate_texture_with_data(TextureId(42), (1, 9), TextureMipmaps::None, &bytes)
        .unwrap();
    assert_eq!(
        internal_texture(&manager, TextureId(42)).mip_level_count(),
        1
    );
    manager
        .allocate_texture_with_data(TextureId(42), (1, 9), TextureMipmaps::Generate, &bytes)
        .unwrap();
    assert_eq!(
        internal_texture(&manager, TextureId(42)).mip_level_count(),
        4
    );
    manager
        .allocate_texture(TextureId(42), (1, 1), TextureMipmaps::Generate)
        .unwrap();
    manager
        .load_data_into_texture(
            TextureId(42),
            (0, 0),
            TexturePixels::rgba8_srgb(&bytes[..4], (1, 1), AlphaMode::Opaque),
        )
        .unwrap();
    assert_eq!(
        internal_texture(&manager, TextureId(42)).mip_level_count(),
        1
    );
}
