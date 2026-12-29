use super::{device_descriptor, noop_device, noop_instance};
use crate::core::{GeometryKey, NodeId};
use crate::render_backend::texture_manager::TextureUpdatePublisher;
use crate::scene_state::SceneStateContext;
use crate::wgpu_backend::execution::shapes::coverage::PathCoverage;
use crate::wgpu_backend::gradient::GradientCache;
use crate::wgpu_backend::retained_output::RetainedOutput;
use crate::wgpu_backend::WgpuContext;
use crate::{
    Color, Gradient, GradientStop, LinearGradientDesc, LinearGradientLine, Msaa, Pixmap,
    PixmapFormat, ReadbackError, RenderBackend, Scene, SceneContext, Shape, ShapeDrawOptions,
    SurfaceFormatConfig, TransformInstance, UnsignedPhysicalRect, Viewport, WgpuBackend,
    WgpuBackendError,
};
use std::iter;
use std::sync::mpsc::{self, TryRecvError};
use std::sync::Arc;
use wgpu::{
    ErrorFilter, Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    COPY_BYTES_PER_ROW_ALIGNMENT,
};

fn noop_context() -> SceneContext {
    let updates = TextureUpdatePublisher::default();
    let backend = pollster::block_on(WgpuContext::try_new(
        updates.clone(),
        noop_instance(),
        None,
        SurfaceFormatConfig::AutoSdr,
    ))
    .unwrap();
    SceneContext {
        backend: Arc::new(backend),
        state: SceneStateContext::new(updates),
    }
}

pub(super) fn texture_descriptor(format: TextureFormat) -> TextureDescriptor<'static> {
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
fn scene_attachments_use_the_render_target_size_on_a_supplied_device() {
    let (instance, adapter, device, queue) = noop_device(&device_descriptor());
    let context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    let view = device
        .create_texture(&texture_descriptor(TextureFormat::Bgra8UnormSrgb))
        .create_view(&Default::default());
    let oversized = (device.limits().max_texture_dimension_2d + 1, 8);
    let mut scene = Scene::try_new(context, (0, 0), 1.0, Msaa::Disabled).unwrap();
    scene.render(&view).unwrap();
    scene.resize(oversized);
    scene.set_msaa(Msaa::X4).unwrap();
    assert!(scene.backend().retained_output.is_none());
    assert!(scene.backend().depth_stencil_view.is_none());
    assert!(scene.backend().msaa_color_texture_view.is_none());

    scene.render(&view).unwrap();
    let backend = scene.backend();
    let depth = backend.depth_stencil_texture.clone().unwrap();
    let color = backend.msaa_color_texture.clone().unwrap();
    assert_eq!(depth.size(), view.texture().size());
    assert_eq!(color.size(), view.texture().size());
    assert_eq!(depth.sample_count(), 4);
    assert_eq!(color.sample_count(), 4);

    scene.change_scale_factor(2.0).unwrap();
    scene.render(&view).unwrap();
    assert_eq!(scene.backend().depth_stencil_texture.as_ref(), Some(&depth));
    assert_eq!(scene.backend().msaa_color_texture.as_ref(), Some(&color));
}

#[test]
fn switching_view_format_waits_for_the_target_size_before_allocating_msaa() {
    let context = noop_context();
    let mut backend = WgpuBackend::new(context.backend, (128, 64), 1.0, Msaa::X4).unwrap();
    let draw = |backend: &mut WgpuBackend| {
        let region = UnsignedPhysicalRect::from_size(backend.viewport().physical_size.into());
        backend.update_retained_output(Some(region), iter::empty(), None);
    };
    draw(&mut backend);
    assert!(backend.msaa_color_texture.is_some());
    let depth = backend.depth_stencil_texture.clone().unwrap();
    let view = backend
        .device
        .create_texture(&texture_descriptor(TextureFormat::Rgba16Float))
        .create_view(&Default::default());
    assert!(backend.prepare_target(&mut (&view).into()).unwrap());
    assert!(backend.msaa_color_texture.is_none());
    assert!(backend.msaa_color_texture_view.is_none());
    assert_eq!(backend.depth_stencil_texture.as_ref(), Some(&depth));
    backend.resize(Viewport {
        physical_size: (16, 8),
        ..backend.viewport()
    });
    assert!(backend.msaa_color_texture.is_none());
    assert!(backend.depth_stencil_texture.is_none());
    draw(&mut backend);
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
        retained.plan_view_update(Some(&first), damage),
        Some((&first, full))
    );
    assert_eq!(
        retained.plan_view_update(Some(&first), damage),
        Some(&first).zip(damage)
    );
    assert_eq!(
        retained.plan_view_update(Some(&second), damage),
        Some((&second, full))
    );
    assert_eq!(retained.plan_view_update(None, damage), None);
    assert_eq!(
        retained.plan_view_update(Some(&second), None),
        Some((&second, full))
    );
}

#[test]
fn unchanged_view_skips_submission_on_the_supplied_queue_until_damage_or_a_view_switch() {
    let (instance, adapter, device, queue) = noop_device(&device_descriptor());
    let validation = device.push_error_scope(ErrorFilter::Validation);
    let context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    let mut scene = Scene::try_new(context, (16, 8), 1.0, Msaa::Disabled).unwrap();
    let texture = device.create_texture(&texture_descriptor(TextureFormat::Rgba8Unorm));
    let view = texture.create_view(&Default::default());
    scene.render(&view).unwrap();

    // The NOOP queue runs work-done callbacks on the next submit or poll.
    let (completion_sender, completion_receiver) = mpsc::channel();
    queue.on_submitted_work_done(move || completion_sender.send(()).unwrap());
    scene.render(&view.clone()).unwrap();
    assert_eq!(completion_receiver.try_recv(), Err(TryRecvError::Empty));
    #[cfg(feature = "render_metrics")]
    assert_eq!(scene.successful_render_count(), 2);
    scene
        .load_geometry(Shape::rect([(1.0, 1.0), (3.0, 3.0)]), GeometryKey(1))
        .unwrap();
    scene
        .add_shape(GeometryKey(1), None, ShapeDrawOptions::new())
        .unwrap();
    scene.render(&view).unwrap();
    completion_receiver.try_recv().unwrap();

    let (completion_sender, completion_receiver) = mpsc::channel();
    queue.on_submitted_work_done(move || completion_sender.send(()).unwrap());
    scene.render(&view).unwrap();
    assert_eq!(completion_receiver.try_recv(), Err(TryRecvError::Empty));
    scene
        .render(&texture.create_view(&Default::default()))
        .unwrap();
    completion_receiver.try_recv().unwrap();
    assert!(pollster::block_on(validation.pop()).is_none());
}

fn path_coverage(scene: &Scene, id: NodeId) -> &PathCoverage {
    scene.backend().resources.shape_execution.draws[&id.0]
        .path_coverage
        .as_ref()
        .unwrap()
}

#[test]
fn offscreen_replacements_release_coverage_without_submitting_work() {
    let mut scene = Scene::try_new(noop_context(), (16, 8), 1.0, Msaa::Disabled).unwrap();
    let device = Arc::clone(&scene.backend().device);
    let view = device
        .create_texture(&texture_descriptor(TextureFormat::Rgba8Unorm))
        .create_view(&Default::default());
    scene.render(&view).unwrap();
    let (completion_sender, completion_receiver) = mpsc::channel();
    scene.backend().queue.on_submitted_work_done(move || {
        let _ = completion_sender.send(());
    });

    let rectangle = |left| Shape::rect([(left, 1.0), (left + 4.0, 7.0)]);
    scene
        .load_geometry(rectangle(20.0), GeometryKey(1))
        .unwrap();
    let id = scene
        .add_shape(GeometryKey(1), None, ShapeDrawOptions::new())
        .unwrap();
    for left in 21..=52 {
        let previous = path_coverage(&scene, id);
        let tessellation = Arc::downgrade(&previous.tessellation);
        let allocation = Arc::downgrade(&previous.allocation);
        scene
            .load_geometry(rectangle(left as f32), GeometryKey(1))
            .unwrap();
        scene.render(&view).unwrap();
        assert!(allocation.upgrade().is_none());
        assert!(tessellation.upgrade().is_none());
    }
    assert_eq!(completion_receiver.try_recv(), Err(TryRecvError::Empty));
    scene.load_geometry(rectangle(1.0), GeometryKey(1)).unwrap();
    scene.render(&view).unwrap();
    completion_receiver.try_recv().unwrap();
}

#[test]
fn repeated_clears_without_rendering_keep_one_release_per_coverage_key() {
    let mut scene = Scene::try_new(noop_context(), (16, 8), 1.0, Msaa::Disabled).unwrap();
    let view = scene
        .backend()
        .device
        .create_texture(&texture_descriptor(TextureFormat::Rgba8Unorm))
        .create_view(&Default::default());
    scene.render(&view).unwrap();
    scene
        .load_geometry(Shape::rect([(20.0, 1.0), (24.0, 7.0)]), GeometryKey(1))
        .unwrap();

    let queue_and_clear = |scene: &mut Scene, x| {
        let options = ShapeDrawOptions::new().transform(TransformInstance::translation(x, 0.0));
        let id = scene.add_shape(GeometryKey(1), None, options).unwrap();
        let coverage = path_coverage(scene, id);
        let tessellation = Arc::downgrade(&coverage.tessellation);
        let allocation = Arc::downgrade(&coverage.allocation);
        scene.clear();
        (tessellation, allocation)
    };
    let (tessellation, first) = queue_and_clear(&mut scene, 0.0);
    let (_, second) = queue_and_clear(&mut scene, 0.5);
    let initial_owners = tessellation.strong_count();
    for _ in 0..32 {
        queue_and_clear(&mut scene, 0.0);
        queue_and_clear(&mut scene, 0.5);
    }
    assert_eq!(tessellation.strong_count(), initial_owners);
    scene.render(&view).unwrap();
    assert!(first.upgrade().is_none());
    assert!(second.upgrade().is_none());
}

#[test]
fn shared_offscreen_coverage_survives_until_the_last_draw_is_removed() {
    let mut scene = Scene::try_new(noop_context(), (16, 8), 1.0, Msaa::Disabled).unwrap();
    let view = scene
        .backend()
        .device
        .create_texture(&texture_descriptor(TextureFormat::Rgba8Unorm))
        .create_view(&Default::default());
    scene
        .load_geometry(Shape::rect([(20.0, 1.0), (24.0, 7.0)]), GeometryKey(1))
        .unwrap();
    let add_draw = |scene: &mut Scene| {
        scene
            .add_shape(GeometryKey(1), None, ShapeDrawOptions::new())
            .unwrap()
    };
    let first = add_draw(&mut scene);
    scene.clear_caches();
    scene.render(&view).unwrap();
    scene
        .replace_with_shape(first, GeometryKey(1), ShapeDrawOptions::new())
        .unwrap();
    scene.render(&view).unwrap();
    let second = add_draw(&mut scene);
    let shared = Arc::downgrade(&path_coverage(&scene, first).allocation);
    assert!(Arc::ptr_eq(
        &shared.upgrade().unwrap(),
        &path_coverage(&scene, second).allocation
    ));
    scene.remove_subtrees([second], |_| {});
    scene.render(&view).unwrap();

    let third = add_draw(&mut scene);
    assert!(Arc::ptr_eq(
        &shared.upgrade().unwrap(),
        &path_coverage(&scene, third).allocation
    ));
    scene.clear();
    let requeued = add_draw(&mut scene);
    scene.render(&view).unwrap();
    assert!(Arc::ptr_eq(
        &shared.upgrade().unwrap(),
        &path_coverage(&scene, requeued).allocation
    ));
    scene.clear();
    scene.render(&view).unwrap();
    assert!(shared.upgrade().is_none());
}

fn gradient_cache(scene: &Scene) -> &GradientCache {
    &scene.backend().resources.shape_execution.gradient_cache
}

#[test]
fn offscreen_gradient_replacements_upload_only_the_first_visible_material() {
    let mut scene = Scene::try_new(noop_context(), (16, 8), 1.0, Msaa::Disabled).unwrap();
    let device = Arc::clone(&scene.backend().device);
    let mut descriptor = texture_descriptor(TextureFormat::Rgba8Unorm);
    let view = device
        .create_texture(&descriptor)
        .create_view(&Default::default());
    let shape = Shape::rect([(20.0, 1.0), (28.0, 7.0)]);
    scene.load_geometry(&shape, GeometryKey(1)).unwrap();
    let id = scene
        .add_shape(GeometryKey(1), None, ShapeDrawOptions::new())
        .unwrap();
    scene.render(&view).unwrap();

    let (completion_sender, completion_receiver) = mpsc::channel();
    scene.backend().queue.on_submitted_work_done(move || {
        let _ = completion_sender.send(());
    });
    let gradient = |red| {
        Gradient::linear(LinearGradientDesc::new(
            LinearGradientLine {
                start: [20.0, 0.0],
                end: [28.0, 0.0],
            },
            [
                GradientStop::auto(Color::rgb(red, 0, 0)),
                GradientStop::auto(Color::WHITE),
            ],
        ))
        .unwrap()
    };
    for red in 1..=32 {
        scene
            .replace_with_shape(
                id,
                GeometryKey(1),
                ShapeDrawOptions::new().fill(gradient(red).into()),
            )
            .unwrap();
        scene.render(&view).unwrap();
    }
    assert_eq!(completion_receiver.try_recv(), Err(TryRecvError::Empty));
    gradient_cache(&scene).assert_no_uploads();

    // Reveal the retained shape without replacing its paint.
    descriptor.size.width = 32;
    let wider_view = device
        .create_texture(&descriptor)
        .create_view(&Default::default());
    scene.render(&wider_view).unwrap();
    completion_receiver.try_recv().unwrap();
    let material = Arc::downgrade(gradient_cache(&scene).only_material(&gradient(32)));

    scene.clear_caches();
    scene.render(&wider_view).unwrap();
    assert!(material.upgrade().is_some());
    gradient_cache(&scene).assert_no_uploads();
}

#[test]
fn fresh_texture_views_reuse_the_retained_image_for_unchanged_frames() {
    let mut scene = Scene::try_new(noop_context(), (8, 8), 1.0, Msaa::Disabled).unwrap();
    let device = Arc::clone(&scene.backend().device);
    let validation = device.push_error_scope(ErrorFilter::Validation);
    scene
        .load_geometry(Shape::rect([(0.0, 0.0), (4.0, 4.0)]), GeometryKey(1))
        .unwrap();
    scene
        .add_shape(GeometryKey(1), None, ShapeDrawOptions::new())
        .unwrap();
    for (format, msaa) in [
        (TextureFormat::Rgba8UnormSrgb, Msaa::Disabled),
        (TextureFormat::Bgra8UnormSrgb, Msaa::X4),
        (TextureFormat::Rgba8Unorm, Msaa::X4),
        (TextureFormat::Bgra8Unorm, Msaa::Disabled),
        (TextureFormat::Rgba16Float, Msaa::X4),
    ] {
        scene.set_msaa(msaa).unwrap();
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
        pollster::block_on(validation.pop()).map(|error| error.to_string()),
        None
    );
}

#[test]
fn oversized_pixmap_readback_preserves_the_scene_and_pixels() {
    // One pixel per row keeps the CPU buffer small while GPU row padding exceeds the limit.
    let mut descriptor = device_descriptor();
    let maximum = descriptor.required_limits.max_buffer_size;
    let height = u32::try_from(maximum / u64::from(COPY_BYTES_PER_ROW_ALIGNMENT) + 1).unwrap();
    descriptor.required_limits.max_texture_dimension_2d = height;
    let (instance, adapter, device, queue) = noop_device(&descriptor);
    let context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    let mut scene = Scene::try_new(context, (8, 8), 1.0, Msaa::Disabled).unwrap();
    let original_format = scene.backend().render_format;
    let mut pixels = Pixmap::new((1, height), PixmapFormat::Rgba8).unwrap();
    pixels.pixels_mut().fill(42);

    assert!(matches!(
        scene.render(&mut pixels),
        Err(WgpuBackendError::Readback(
            ReadbackError::BufferSizeLimit { .. }
        ))
    ));
    assert_eq!(scene.size(), (8, 8));
    assert_eq!(scene.backend().render_format, original_format);
    assert!(pixels.pixels().iter().all(|&byte| byte == 42));
}

#[test]
fn invalid_texture_targets_preserve_the_scene_size() {
    let mut scene = Scene::try_new(noop_context(), (8, 8), 1.0, Msaa::Disabled).unwrap();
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
        pollster::block_on(validation.pop()).map(|error| error.to_string()),
        None
    );
}
