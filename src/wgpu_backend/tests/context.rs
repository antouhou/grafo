use super::{device_descriptor, noop_device, noop_instance_descriptor};
use crate::core::TextureId;
use crate::{
    AlphaMode, HdrHeadroomConfig, Msaa, Pixmap, PixmapFormat, RenderTargetError, Scene,
    SceneContext, SceneCreationError, Surface, SurfaceOptions, TextureManager, TextureMipmaps,
    TextureStreamError, TextureUploadLayout, WgpuBackendError,
};
use futures::{stream, FutureExt};
use std::pin::pin;
use std::sync::{mpsc, Arc};
use wgpu::rwh::{DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle};
use wgpu::{
    BufferDescriptor, BufferUsages, DeviceDescriptor, DeviceLostReason, Error, Instance,
    InstanceFlags, PollType, RequestAdapterOptions,
};

#[derive(Debug)]
struct UnavailableWindow;

impl HasDisplayHandle for UnavailableWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Err(HandleError::Unavailable)
    }
}

impl HasWindowHandle for UnavailableWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        Err(HandleError::Unavailable)
    }
}

#[test]
fn surface_constructors_reject_invalid_explicit_hdr_headroom() {
    let (instance, adapter, device, queue) = noop_device(&device_descriptor());
    let context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    for targeted_hdr_headroom in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let options =
            SurfaceOptions::default().with_hdr_headroom_config(HdrHeadroomConfig::Explicit {
                targeted_hdr_headroom,
            });
        let first_surface = pollster::block_on(SceneContext::try_new_with_surface(
            UnavailableWindow,
            UnavailableWindow,
            (1, 1),
            options,
        ));
        let additional_surface = Surface::new(&context, UnavailableWindow, (1, 1), options);
        for error in [first_surface.err(), additional_surface.err()] {
            assert!(
                matches!(
                    error,
                    Some(SceneCreationError::InvalidHdrHeadroom(value))
                        if value.to_bits() == targeted_hdr_headroom.to_bits()
                ),
                "unexpected error for {targeted_hdr_headroom}: {error:?}"
            );
        }
    }
}

#[test]
fn valid_hdr_headroom_allows_display_access() {
    for config in [
        HdrHeadroomConfig::None,
        HdrHeadroomConfig::Auto,
        HdrHeadroomConfig::Explicit {
            targeted_hdr_headroom: 0.5,
        },
    ] {
        let result = pollster::block_on(SceneContext::try_new_with_surface(
            UnavailableWindow,
            UnavailableWindow,
            (1, 1),
            SurfaceOptions::default().with_hdr_headroom_config(config),
        ));
        assert!(matches!(
            result,
            Err(SceneCreationError::DisplayHandle(HandleError::Unavailable))
        ));
    }
}

#[test]
fn supplied_device_can_reduce_unused_texture_limits() {
    let mut descriptor = DeviceDescriptor::default();
    // Grafo samples 1D ramps and 2D images, so 3D texture capacity is irrelevant.
    descriptor.required_limits.max_texture_dimension_3d = 256;
    let (instance, adapter, device, queue) = noop_device(&descriptor);
    SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
}

#[test]
fn supplied_device_limits_apply_to_the_render_target_size() {
    let mut descriptor = device_descriptor();
    descriptor.required_limits.max_texture_dimension_2d = 1;
    let (instance, adapter, device, queue) = noop_device(&descriptor);
    let context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    let mut scene = Scene::try_new(context, (2, 1), 1.0, Msaa::Disabled).unwrap();
    let mut pixels = Pixmap::new((2, 1), PixmapFormat::Bgra8).unwrap();
    assert!(matches!(
        scene.render(&mut pixels),
        Err(WgpuBackendError::Output(RenderTargetError::SizeLimit {
            size: (2, 1),
            maximum: 1,
        }))
    ));
    pixels.resize((1, 1)).unwrap();
    scene.render(&mut pixels).unwrap();
}

#[test]
fn supplied_device_must_support_the_last_shape_varying() {
    let mut descriptor = device_descriptor();
    // Nine slots leave vertex-to-fragment location 9 unavailable.
    descriptor.required_limits.max_inter_stage_shader_variables = 9;
    let (instance, adapter, device, queue) = noop_device(&descriptor);
    assert!(matches!(
        SceneContext::try_from_device(&instance, &adapter, &device, &queue),
        Err(SceneCreationError::InsufficientDeviceLimit {
            name: "max_inter_stage_shader_variables",
            required: 10,
            available: 9,
        })
    ));
}

#[test]
fn supplied_device_keeps_application_callbacks() {
    let (instance, adapter, device, queue) = noop_device(&device_descriptor());
    let (device_loss_sender, device_loss_receiver) = mpsc::channel();
    device.set_device_lost_callback(move |reason, _| device_loss_sender.send(reason).unwrap());
    let (error_sender, error_receiver) = mpsc::channel();
    device.on_uncaptured_error(Arc::new(move |cause| error_sender.send(cause).unwrap()));

    let _context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();

    // Trigger an uncaptured validation error after Grafo has initialized.
    let _ = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 4,
        usage: BufferUsages::empty(),
        mapped_at_creation: false,
    });
    assert!(matches!(
        error_receiver.try_recv(),
        Ok(Error::Validation { .. })
    ));
    device.destroy();
    device.poll(PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        device_loss_receiver.try_recv().unwrap(),
        DeviceLostReason::Destroyed
    );
}

#[test]
fn forwarded_device_loss_reaches_shared_scenes_and_pending_uploads() {
    let (instance, adapter, device, queue) = noop_device(&device_descriptor());
    let context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    let notify_loss = context.device_loss_notifier();
    device.set_device_lost_callback(move |_, _| notify_loss());
    let mut first = Scene::try_new(context.clone(), (8, 8), 1.0, Msaa::Disabled).unwrap();
    let mut second = Scene::try_new(context, (8, 8), 1.0, Msaa::Disabled).unwrap();
    first
        .texture_manager()
        .allocate_texture(TextureId(1), (1, 1), TextureMipmaps::None)
        .unwrap();
    let textures = second.texture_manager().clone();
    let mut upload = pin!(textures.stream_data_into_texture(
        TextureId(1),
        (0, 0),
        TextureUploadLayout::rgba8_srgb((1, 1), AlphaMode::Opaque),
        stream::pending::<Result<[u8; 4], ()>>(),
    ));
    assert!(upload.as_mut().now_or_never().is_none());

    device.destroy();
    device.poll(PollType::wait_indefinitely()).unwrap();
    assert!(matches!(
        upload.now_or_never(),
        Some(Err(TextureStreamError::Backend(
            WgpuBackendError::DeviceLost
        )))
    ));
    let mut pixels = Pixmap::new((8, 8), PixmapFormat::Rgba8).unwrap();
    for scene in [&mut first, &mut second] {
        assert!(matches!(
            scene.render(&mut pixels),
            Err(WgpuBackendError::DeviceLost)
        ));
    }
    assert!(matches!(
        textures.allocate_texture(TextureId(3), (1, 1), TextureMipmaps::None),
        Err(WgpuBackendError::DeviceLost)
    ));
}

#[test]
fn omitted_native_limits_are_valid_only_when_the_adapter_hides_them() {
    let mut descriptor = noop_instance_descriptor();
    descriptor.flags |= InstanceFlags::STRICT_WEBGPU_COMPLIANCE;
    let instance = Instance::new(descriptor);
    let adapter =
        pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor())).unwrap();
    let context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    let mut scene = Scene::try_new(context, (8, 8), 1.0, Msaa::Disabled).unwrap();
    let mut pixels = Pixmap::new((8, 8), PixmapFormat::Rgba8).unwrap();
    scene.render(&mut pixels).unwrap();

    // Request the same limits on a native adapter that enforces them.
    let (instance, adapter, device, queue) = noop_device(&DeviceDescriptor {
        required_limits: device.limits(),
        ..device_descriptor()
    });
    assert!(matches!(
        SceneContext::try_from_device(&instance, &adapter, &device, &queue),
        Err(SceneCreationError::InsufficientDeviceLimit { .. })
    ));
}
