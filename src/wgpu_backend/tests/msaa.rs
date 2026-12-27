use super::render_target::texture_descriptor;
use super::{device_descriptor, noop_device};
use crate::wgpu_backend::msaa::MsaaCapabilities;
use crate::{Msaa, Scene, SceneContext, SceneCreationError, UnsupportedMsaa};
use std::sync::Arc;
use wgpu::{ErrorFilter, TextureFormat, TextureFormatFeatureFlags};

const X2: TextureFormatFeatureFlags = TextureFormatFeatureFlags::MULTISAMPLE_X2;
const X4: TextureFormatFeatureFlags = TextureFormatFeatureFlags::MULTISAMPLE_X4;
const X8: TextureFormatFeatureFlags = TextureFormatFeatureFlags::MULTISAMPLE_X8;
const X16: TextureFormatFeatureFlags = TextureFormatFeatureFlags::MULTISAMPLE_X16;
const RESOLVE: TextureFormatFeatureFlags = TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE;

#[test]
fn modes_require_depth_support_and_a_resolvable_color_format() {
    let capabilities = MsaaCapabilities::from_format_flags(|format| match format {
        TextureFormat::Depth24PlusStencil8 => X2 | X4 | X8,
        TextureFormat::Rgba8Unorm => X8 | RESOLVE,
        TextureFormat::Bgra8UnormSrgb => X4 | X16 | RESOLVE,
        _ => X2,
    });
    assert_eq!(
        capabilities.supported_modes(),
        &[Msaa::Disabled, Msaa::X4, Msaa::X8]
    );
    for (format, requested, expected) in [
        (TextureFormat::Bgra8UnormSrgb, Msaa::X8, Msaa::X4),
        (TextureFormat::Rgba8Unorm, Msaa::X4, Msaa::Disabled),
        (TextureFormat::Rgba8Unorm, Msaa::X8, Msaa::X8),
    ] {
        assert_eq!(capabilities.effective_mode(format, requested), expected);
    }
}

#[test]
fn sparse_modes_fall_back_to_the_highest_available_count_below_the_request() {
    let capabilities = MsaaCapabilities::from_format_flags(|format| match format {
        TextureFormat::Depth24PlusStencil8 => X2 | X16,
        TextureFormat::Rgba16Float => X2 | RESOLVE,
        _ => X16 | RESOLVE,
    });
    assert_eq!(
        capabilities.supported_modes(),
        &[Msaa::Disabled, Msaa::X2, Msaa::X16]
    );
    let effective = |format| capabilities.effective_mode(format, Msaa::X16);
    assert_eq!(effective(TextureFormat::Rgba16Float), Msaa::X2);
    assert_eq!(effective(TextureFormat::Bgra8Unorm), Msaa::X16);
}

#[test]
fn unsupported_msaa_preserves_the_current_request_and_render_targets() {
    let (instance, adapter, device, queue) = noop_device(&device_descriptor());
    let context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    assert_eq!(context.supported_msaa_modes(), &[Msaa::Disabled, Msaa::X4]);
    assert!(matches!(
        Scene::try_new(context.clone(), (8, 8), 1.0, Msaa::X2),
        Err(SceneCreationError::UnsupportedMsaa(UnsupportedMsaa(
            Msaa::X2
        )))
    ));
    let mut scene = Scene::try_new(context, (8, 8), 1.0, Msaa::X4).unwrap();
    let view = device
        .create_texture(&texture_descriptor(TextureFormat::Rgba8Unorm))
        .create_view(&Default::default());
    scene.render(&view).unwrap();
    let color = scene.backend().msaa_color_texture.clone().unwrap();
    assert_eq!(scene.set_msaa(Msaa::X8), Err(UnsupportedMsaa(Msaa::X8)));
    assert_eq!(scene.requested_msaa(), Msaa::X4);
    assert_eq!(scene.effective_msaa(), Msaa::X4);
    assert_eq!(scene.backend().msaa_color_texture.as_ref(), Some(&color));
}

#[test]
fn changing_format_restores_the_latest_request_and_matches_depth_samples() {
    let (instance, adapter, device, queue) = noop_device(&device_descriptor());
    let mut context = SceneContext::try_from_device(&instance, &adapter, &device, &queue).unwrap();
    let validation = device.push_error_scope(ErrorFilter::Validation);
    Arc::get_mut(&mut context.backend).unwrap().msaa =
        MsaaCapabilities::from_format_flags(|format| match format {
            TextureFormat::Depth24PlusStencil8 => X4,
            TextureFormat::Rgba8Unorm => X4 | RESOLVE,
            _ => TextureFormatFeatureFlags::empty(),
        });
    let view = |format| {
        device
            .create_texture(&texture_descriptor(format))
            .create_view(&Default::default())
    };
    let sdr = view(TextureFormat::Rgba8Unorm);
    let hdr = view(TextureFormat::Rgba16Float);
    let mut scene = Scene::try_new(context, (8, 8), 1.0, Msaa::X4).unwrap();
    assert_eq!(scene.effective_msaa(), Msaa::Disabled);
    for (target, expected) in [(&sdr, Msaa::X4), (&hdr, Msaa::Disabled), (&sdr, Msaa::X4)] {
        scene.render(target).unwrap();
        assert_eq!(scene.requested_msaa(), Msaa::X4);
        assert_eq!(scene.effective_msaa(), expected);
        let backend = scene.backend();
        let depth = backend.depth_stencil_texture.as_ref().unwrap();
        assert_eq!(depth.sample_count(), expected.sample_count());
        assert_eq!(backend.msaa_color_texture.is_some(), expected == Msaa::X4);
    }
    scene.render(&hdr).unwrap();
    scene.set_msaa(Msaa::Disabled).unwrap();
    scene.render(&sdr).unwrap();
    assert_eq!(scene.effective_msaa(), Msaa::Disabled);
    assert!(pollster::block_on(validation.pop()).is_none());
}
