use crate::render_backend::texture_manager::TextureUpdatePublisher;
use crate::scene_state::SceneStateContext;
use crate::wgpu_backend::retained_output::RetainedOutput;
use crate::wgpu_backend::WgpuContext;
use crate::{
    RenderBackend, Scene, SceneContext, Shape, ShapeDrawOptions, SurfaceFormatConfig,
    UnsignedPhysicalRect, Viewport, WgpuBackend, WgpuBackendError,
};
use pollster::block_on;
use std::sync::{mpsc, Arc};
use wgpu::{
    BackendOptions, Backends, ErrorFilter, Extent3d, Instance, InstanceDescriptor,
    NoopBackendOptions, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};

fn noop_context() -> SceneContext {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::NOOP,
        backend_options: BackendOptions {
            noop: NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..InstanceDescriptor::new_without_display_handle()
    });
    let updates = TextureUpdatePublisher::default();
    let backend = block_on(WgpuContext::try_new(
        updates.clone(),
        instance,
        None,
        SurfaceFormatConfig::AutoSdr,
    ))
    .unwrap();
    SceneContext {
        backend: Arc::new(backend),
        state: SceneStateContext::new(updates),
    }
}

fn texture_descriptor(format: TextureFormat) -> TextureDescriptor<'static> {
    TextureDescriptor {
        label: None,
        size: Extent3d {
            width: 16,
            height: 8,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    }
}

#[test]
fn switching_view_format_waits_for_the_target_size_before_allocating_msaa() {
    let context = noop_context();
    let mut backend = WgpuBackend::new(context.backend, (128, 64), 1.0, 4).unwrap();
    let view = backend
        .device
        .create_texture(&texture_descriptor(TextureFormat::Rgba16Float))
        .create_view(&Default::default());
    assert!(backend.prepare_target(&mut (&view).into()).unwrap());
    assert!(backend.msaa_color_texture.is_none());
    assert!(backend.msaa_color_texture_view.is_none());
    backend.resize(Viewport {
        physical_size: (16, 8),
        ..backend.viewport()
    });
    let texture = backend.msaa_color_texture.as_ref().unwrap();
    assert_eq!((texture.width(), texture.height()), (16, 8));
    assert_eq!(texture.format(), TextureFormat::Rgba16Float);
}

#[test]
fn view_damage_is_partial_only_for_consecutive_renders_to_the_same_view() {
    let context = noop_context().backend;
    let format = TextureFormat::Rgba8Unorm;
    let mut retained = RetainedOutput::new(
        &context.device,
        &context.retained_output_resources,
        (16, 8),
        format,
        1,
    );
    let texture = context.device.create_texture(&texture_descriptor(format));
    let first = texture.create_view(&Default::default());
    let second = texture.create_view(&Default::default());
    let full = UnsignedPhysicalRect::from_size((16, 8).into());
    let damage = Some(UnsignedPhysicalRect::new((4, 2).into(), (8, 5).into()));
    assert_eq!(
        retained.view_update(Some(&first), damage),
        Some((&first, full))
    );
    assert_eq!(
        retained.view_update(Some(&first), damage),
        Some(&first).zip(damage)
    );
    assert_eq!(
        retained.view_update(Some(&second), damage),
        Some((&second, full))
    );
    assert_eq!(retained.view_update(None, damage), None);
    assert_eq!(
        retained.view_update(Some(&second), None),
        Some((&second, full))
    );
}

#[test]
fn unchanged_view_skips_submission_until_damage_or_a_view_switch() {
    let mut scene = Scene::try_new(noop_context(), (16, 8), 1.0, 1).unwrap();
    let backend = scene.backend();
    let queue = Arc::clone(&backend.queue);
    let texture = backend
        .device
        .create_texture(&texture_descriptor(TextureFormat::Rgba8Unorm));
    let view = texture.create_view(&Default::default());
    scene.render(&view).unwrap();

    // The NOOP queue runs work-done callbacks on the next submit or poll.
    let (sent, received) = mpsc::channel();
    queue.on_submitted_work_done(move || sent.send(()).unwrap());
    scene.render(&view.clone()).unwrap();
    assert_eq!(received.try_recv(), Err(mpsc::TryRecvError::Empty));
    scene
        .add_shape(
            Shape::rect([(1.0, 1.0), (3.0, 3.0)]),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    scene.render(&view).unwrap();
    received.try_recv().unwrap();

    let (sent, received) = mpsc::channel();
    queue.on_submitted_work_done(move || sent.send(()).unwrap());
    scene.render(&view).unwrap();
    assert_eq!(received.try_recv(), Err(mpsc::TryRecvError::Empty));
    scene
        .render(&texture.create_view(&Default::default()))
        .unwrap();
    received.try_recv().unwrap();
}

#[test]
fn fresh_texture_views_reuse_the_retained_image_for_unchanged_frames() {
    let mut scene = Scene::try_new(noop_context(), (8, 8), 1.0, 1).unwrap();
    let device = Arc::clone(&scene.backend().device);
    let validation = device.push_error_scope(ErrorFilter::Validation);
    scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (4.0, 4.0)]),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    for (format, samples) in [
        (TextureFormat::Rgba8UnormSrgb, 1),
        (TextureFormat::Bgra8UnormSrgb, 4),
        (TextureFormat::Rgba8Unorm, 4),
        (TextureFormat::Bgra8Unorm, 1),
        (TextureFormat::Rgba16Float, 4),
    ] {
        scene.set_msaa_samples(samples);
        let view = || {
            device
                .create_texture(&texture_descriptor(format))
                .create_view(&Default::default())
        };
        scene.render(&view()).unwrap();
        let retained = scene
            .backend()
            .retained_output
            .as_ref()
            .unwrap()
            .texture
            .clone();
        scene.render(&view()).unwrap();
        assert_eq!(
            scene.backend().retained_output.as_ref().unwrap().texture,
            retained
        );
    }
    assert_eq!(
        block_on(validation.pop()).map(|error| error.to_string()),
        None
    );
}

#[test]
fn invalid_texture_targets_preserve_the_scene_size() {
    let mut scene = Scene::try_new(noop_context(), (8, 8), 1.0, 1).unwrap();
    let device = Arc::clone(&scene.backend().device);
    let validation = device.push_error_scope(ErrorFilter::Validation);
    let mut descriptor = texture_descriptor(TextureFormat::Rgba8Unorm);
    let view = |descriptor: &TextureDescriptor<'_>| {
        device
            .create_texture(descriptor)
            .create_view(&Default::default())
    };
    for usage in [
        TextureUsages::TEXTURE_BINDING,
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::TRANSIENT_ATTACHMENT,
    ] {
        let invalid = view(&TextureDescriptor {
            usage,
            ..descriptor
        });
        assert!(matches!(
            scene.render(&invalid),
            Err(WgpuBackendError::InvalidTextureTarget)
        ));
        assert_eq!(scene.size(), (8, 8));
    }
    descriptor.sample_count = 4;
    assert!(matches!(
        scene.render(&view(&descriptor)),
        Err(WgpuBackendError::InvalidTextureTarget)
    ));
    assert_eq!(scene.size(), (8, 8));
    descriptor.sample_count = 1;
    descriptor.format = TextureFormat::R32Uint;
    assert!(matches!(
        scene.render(&view(&descriptor)),
        Err(WgpuBackendError::UnsupportedTextureTargetFormat(
            TextureFormat::R32Uint
        ))
    ));
    assert_eq!(scene.size(), (8, 8));
    descriptor.format = TextureFormat::Rgba8Unorm;
    scene.render(&view(&descriptor)).unwrap();
    assert_eq!(scene.size(), (16, 8));
    assert_eq!(
        block_on(validation.pop()).map(|error| error.to_string()),
        None
    );
}
