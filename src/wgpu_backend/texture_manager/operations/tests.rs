use super::{TextureTransferError, TextureUploadOperations, WgpuTextureManager};
use crate::render_backend::texture_manager::{
    AlphaMode, TextureManager, TexturePixelLayout, TextureStorageFormat, TextureStreamError,
    TextureUpdatePublisher,
};
use crate::wgpu_backend::texture_manager::TextureManagerError;
use crate::wgpu_backend::WgpuBackendError;
use futures::channel::oneshot;
use futures::executor::block_on;
use futures::stream;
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
        manager.allocate_texture(42, (2, 2)).unwrap();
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
        manager.allocate_texture(42, (1, 1)).unwrap();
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
        manager.allocate_texture(42, (2, 2)).unwrap();
        let operation = manager.operations.begin(42).unwrap();
        let patch = manager
            .create_texture(
                (1, 1),
                TextureStorageFormat::Rgba8Srgb,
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
            callback_manager.allocate_texture(42, (1, 1)).unwrap();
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
