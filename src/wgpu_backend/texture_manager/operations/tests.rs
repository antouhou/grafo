use super::{TextureTransferError, TextureUploadOperations, WgpuTextureManager};
use crate::render_backend::texture_manager::{
    AlphaMode, TextureManager, TextureMipmaps, TexturePixelLayout, TexturePixels,
    TextureStorageFormat, TextureStreamError, TextureUpdatePublisher,
};
use crate::wgpu_backend::texture_manager::TextureManagerError;
use crate::wgpu_backend::WgpuBackendError;
use futures::channel::oneshot;
use futures::executor::block_on;
use futures::stream;
use futures::StreamExt;
use std::future::{self, Future};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::Duration;
use wgpu::{
    Backend, BackendOptions, Backends, DeviceDescriptor, Instance, InstanceDescriptor,
    NoopBackendOptions, RequestAdapterOptions, TextureUsages,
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

#[test]
fn cancelled_streams_do_not_publish_changes_or_release_reused_ids() {
    for should_clear in [false, true] {
        let manager = texture_manager();
        manager
            .allocate_texture(42, (2, 2), TextureMipmaps::Generate)
            .unwrap();
        let layout = TexturePixelLayout::rgba8_srgb((1, 1), AlphaMode::Opaque);
        let (resume, resumed) = oneshot::channel();
        let source = stream::once(async {
            resumed.await.unwrap();
            Ok::<_, ()>([255_u8; 4])
        });
        let mut upload = pin!(manager.stream_data_into_texture(42, (0, 0), layout, source));
        let (sender, receiver) = mpsc::channel();
        let waker = Waker::from(Arc::new(CancellationWake(sender)));
        assert!(upload
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());

        if should_clear {
            manager.clear();
        } else {
            manager.remove_texture(42);
        }
        receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        manager
            .allocate_texture(42, (1, 1), TextureMipmaps::None)
            .unwrap();
        let replacement_operation = manager.operations.begin(42).unwrap();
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
        assert!(manager.is_texture_loaded(42));
        assert!(matches!(
            manager.operations.begin(42),
            Err(TextureManagerError::TextureBusy(42))
        ));
        drop(replacement_operation);
        assert!(manager.operations.begin(42).is_ok());
    }
}

#[test]
fn submission_callbacks_can_remove_and_reallocate_the_destination() {
    let (finished_sender, finished) = mpsc::channel();
    let worker = thread::spawn(move || {
        let manager = texture_manager();
        manager
            .allocate_texture(42, (2, 2), TextureMipmaps::Generate)
            .unwrap();
        let operation = manager.operations.begin(42).unwrap();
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
            callback_manager.remove_texture(42);
            callback_manager
                .allocate_texture(42, (1, 1), TextureMipmaps::None)
                .unwrap();
            *callback_operation.lock().unwrap() =
                Some(callback_manager.operations.begin(42).unwrap());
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
            manager.operations.begin(42),
            Err(TextureManagerError::TextureBusy(42))
        ));
        assert!(manager.is_texture_loaded(42));
        finished_sender.send(()).unwrap();
    });
    finished.recv_timeout(Duration::from_secs(5)).unwrap();
    worker.join().unwrap();
}

#[test]
fn failure_notification_wakes_work_waiting_for_input() {
    let operations = TextureUploadOperations::default();
    let operation = operations.begin(42).unwrap();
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
                .allocate_texture_with_pixels(42, storage_format, mipmaps, pixels)
                .unwrap();
            let texture = manager.texture(42).unwrap();
            assert_eq!(
                texture.mip_level_count(),
                if mipmaps == TextureMipmaps::Generate {
                    3
                } else {
                    1
                }
            );
            changes.drain_into(&mut changed_ids);
            assert_eq!(changed_ids, [42]);

            let patch = TexturePixels::rgba8_srgb(&[0, 255, 0, 128], (1, 1), AlphaMode::Straight);
            manager.load_data_into_texture(42, (6, 2), patch).unwrap();
            assert_eq!(manager.texture(42).unwrap(), texture);
            changes.drain_into(&mut changed_ids);
            assert_eq!(changed_ids, [42]);

            let source = stream::iter(patch.bytes.chunks(1).map(Ok::<_, ()>));
            block_on(manager.stream_data_into_texture(42, (0, 0), patch.layout, source)).unwrap();
            assert_eq!(manager.texture(42).unwrap(), texture);
            changes.drain_into(&mut changed_ids);
            assert_eq!(changed_ids, [42]);

            assert!(manager.load_data_into_texture(42, (7, 2), patch).is_err());
            assert_eq!(manager.texture(42).unwrap(), texture);
            changes.drain_into(&mut changed_ids);
            assert!(changed_ids.is_empty());
        }
    }
}

#[test]
fn streamed_mipmapped_replacement_preserves_old_texture_until_complete() {
    let manager = texture_manager();
    manager
        .allocate_texture(42, (4, 4), TextureMipmaps::Generate)
        .unwrap();
    let original = manager.texture(42).unwrap();
    let mut changes = manager.updates.subscribe();
    let mut changed_ids = Vec::new();
    let layout = TexturePixelLayout::rgba8_srgb((512, 513), AlphaMode::Opaque);
    let bytes = vec![255_u8; 512 * 512 * 4];
    let source = stream::iter([Ok(bytes.as_slice()), Err(())]);
    assert!(matches!(
        block_on(manager.allocate_texture_with_stream(
            42,
            TextureStorageFormat::Rgba16Float,
            TextureMipmaps::Generate,
            layout,
            source
        )),
        Err(TextureStreamError::Source(()))
    ));
    assert_eq!(manager.texture(42).unwrap(), original);
    changes.drain_into(&mut changed_ids);
    assert!(changed_ids.is_empty());

    let layout = TexturePixelLayout::rgba8_srgb((9, 1), AlphaMode::Opaque);
    let bytes = [255_u8; 36];
    let source = stream::iter(bytes.chunks(3).map(Ok::<_, ()>)).chain(stream::pending());
    block_on(manager.allocate_texture_with_stream(
        42,
        TextureStorageFormat::Rgba16Float,
        TextureMipmaps::Generate,
        layout,
        source,
    ))
    .unwrap();
    assert_ne!(manager.texture(42).unwrap(), original);
    assert_eq!(manager.texture(42).unwrap().mip_level_count(), 4);
    changes.drain_into(&mut changed_ids);
    assert_eq!(changed_ids, [42]);

    manager
        .allocate_texture_with_data(42, (1, 9), TextureMipmaps::None, &bytes)
        .unwrap();
    assert_eq!(manager.texture(42).unwrap().mip_level_count(), 1);
    manager
        .allocate_texture_with_data(42, (1, 9), TextureMipmaps::Generate, &bytes)
        .unwrap();
    assert_eq!(manager.texture(42).unwrap().mip_level_count(), 4);
    manager
        .allocate_texture(42, (1, 1), TextureMipmaps::Generate)
        .unwrap();
    manager
        .load_data_into_texture(
            42,
            (0, 0),
            TexturePixels::rgba8_srgb(&bytes[..4], (1, 1), AlphaMode::Opaque),
        )
        .unwrap();
    assert_eq!(manager.texture(42).unwrap().mip_level_count(), 1);
}
