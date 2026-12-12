use super::super::{Scene, TestBackend, TestSurface, TestTextureManager};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    BackdropCaptureArea, BackdropEffectConfig, Shape, ShapeDrawOptions, ShapeMaskEffectConfig,
    UnsignedPhysicalRect,
};
use crate::render_backend::render_target::Surface;
use crate::render_backend::texture_manager::{
    AlphaMode, TextureManager, TextureMipmaps, TexturePixels,
};
use crate::render_backend::MaskEffectCacheKey;
use crate::scene_state::SceneStateContext;

const WHITE_PIXEL: TexturePixels<'static> =
    TexturePixels::rgba8_srgb(&[255; 4], (1, 1), AlphaMode::Opaque);
const TRANSPARENT_PIXEL: TexturePixels<'static> =
    TexturePixels::rgba8_srgb(&[0; 4], (1, 1), AlphaMode::PremultipliedInLinearSpace);

fn scene(texture_manager: TestTextureManager) -> (Scene<TestBackend>, Surface<TestSurface>) {
    let size = (128, 96);
    let context = SceneStateContext::new(texture_manager.updates.clone());
    let mut scene = Scene::from_parts(
        TestBackend {
            texture_manager,
            size: Some(size),
            ..TestBackend::default()
        },
        context,
    );
    scene
        .add_clipping_rect(
            [(0.0, 0.0), (128.0, 96.0)],
            None,
            None::<InstanceTransform>,
            false,
        )
        .unwrap();
    for (bounds, options) in [
        (
            [(8.0, 8.0), (16.0, 16.0)],
            ShapeDrawOptions::new().background_texture_id(11),
        ),
        (
            [(40.0, 16.0), (48.0, 24.0)],
            ShapeDrawOptions::new().foreground_texture_id(11),
        ),
        (
            [(100.0, 64.0), (108.0, 72.0)],
            ShapeDrawOptions::new().background_texture_id(12),
        ),
    ] {
        scene
            .add_shape(Shape::rect(bounds), Some(0), None, options)
            .unwrap();
    }
    let surface = Surface::from_resource(TestSurface::default(), size, true);
    (scene, surface)
}

fn rect(min: (u32, u32), max: (u32, u32)) -> Option<UnsignedPhysicalRect> {
    Some(UnsignedPhysicalRect::new(min.into(), max.into()))
}

#[test]
fn texture_mutations_damage_current_users_and_survive_failed_rendering() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[255; 4])
        .unwrap();
    manager
        .allocate_texture(12, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();

    manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[0; 4])
        .unwrap();
    manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[255; 4])
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    assert!(manager
        .allocate_texture(12, (1, 0), TextureMipmaps::None)
        .is_err());
    assert!(manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[0; 3])
        .is_err());
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);

    manager
        .load_data_into_texture(11, (0, 0), TRANSPARENT_PIXEL)
        .unwrap();
    manager
        .load_data_into_texture(12, (0, 0), TRANSPARENT_PIXEL)
        .unwrap();
    scene.backend.should_fail = true;
    assert!(scene.render(&mut surface).is_err());
    assert_eq!(scene.dirty_bounds, rect((8, 8), (108, 72)));
    scene.backend.should_fail = false;
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (108, 72)));

    manager.remove_texture(11);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    assert!(manager
        .load_data_into_texture(11, (0, 0), TRANSPARENT_PIXEL)
        .is_err());
    manager.remove_texture(11);
    manager
        .allocate_texture(99, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);

    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    manager.clear();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (108, 72)));
    manager.clear();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

fn attach_mask(
    scene: &mut Scene<TestBackend>,
    node_id: usize,
    texture_ids: &[u64],
) -> MaskEffectCacheKey {
    scene
        .set_shape_mask_effect(
            node_id,
            7,
            &[1, 2, 3, 4],
            texture_ids,
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    MaskEffectCacheKey {
        effect_id: 7,
        texture_ids_hash: scene
            .state
            .shape_mask_effect(node_id)
            .unwrap()
            .textures
            .hash,
    }
}

#[test]
fn texture_updates_invalidate_matching_mask_inputs_in_one_batch() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    let first = attach_mask(&mut scene, 1, &[42, 9, 42]);
    let second = attach_mask(&mut scene, 2, &[9, 42, 42]);
    attach_mask(&mut scene, 3, &[99]);
    scene.render(&mut surface).unwrap();
    assert_ne!(first, second);

    for id in [42, 11, 42, 9] {
        manager
            .allocate_texture(id, (1, 1), TextureMipmaps::None)
            .unwrap();
    }
    scene.backend.should_fail = true;
    assert!(scene.render(&mut surface).is_err());
    let mut expected = [first, second];
    expected.sort_unstable();
    assert_eq!(scene.backend.mask_invalidation_calls, 1);
    assert_eq!(scene.backend.invalidated_mask_results, expected);
    assert_eq!(scene.backend.refreshed_uvs.len(), 2);

    scene.backend.invalidated_mask_results.clear();
    scene.backend.should_fail = false;
    scene.backend.texture_upload_during_render = Some(42);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 1);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 2);
    assert_eq!(scene.backend.invalidated_mask_results, expected);
}

#[test]
fn detached_mask_inputs_are_evicted_only_after_the_last_user_leaves() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    let shared = attach_mask(&mut scene, 1, &[42]);
    attach_mask(&mut scene, 2, &[42]);
    scene.render(&mut surface).unwrap();

    scene.remove_shape_mask_effect(1);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 0);

    let replacement = attach_mask(&mut scene, 2, &[9]);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.invalidated_mask_results, [shared]);

    scene.backend.invalidated_mask_results.clear();
    manager
        .allocate_texture(42, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 1);
    scene.clear();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.invalidated_mask_results, [replacement]);
}

#[test]
fn shared_texture_updates_are_consumed_independently_by_scenes() {
    let manager = TestTextureManager::default();
    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    let (mut first, mut first_surface) = scene(manager.clone());
    let (mut second, mut second_surface) = scene(manager.clone());
    first.render(&mut first_surface).unwrap();
    second.render(&mut second_surface).unwrap();

    manager
        .load_data_into_texture(11, (0, 0), WHITE_PIXEL)
        .unwrap();
    first.render(&mut first_surface).unwrap();
    assert_eq!(first.backend.root_scissor, rect((8, 8), (48, 24)));
    first.render(&mut first_surface).unwrap();
    assert_eq!(first.backend.root_scissor, None);
    second.render(&mut second_surface).unwrap();
    assert_eq!(second.backend.root_scissor, rect((8, 8), (48, 24)));
}

#[test]
fn texture_damage_is_expanded_through_chained_backdrop_captures() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    for (output, input) in [
        ([(48.0, 8.0), (56.0, 16.0)], [(0.0, 0.0), (24.0, 24.0)]),
        ([(80.0, 8.0), (88.0, 16.0)], [(48.0, 0.0), (64.0, 32.0)]),
    ] {
        let node = scene
            .add_shape(Shape::rect(output), Some(0), None, ShapeDrawOptions::new())
            .unwrap();
        scene
            .set_backdrop_effect(
                node,
                7,
                &[1, 2, 3, 4],
                &[],
                BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect(input)),
            )
            .unwrap();
    }
    scene.render(&mut surface).unwrap();
    manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[255; 4])
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((0, 0), (88, 32)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

#[test]
fn texture_damage_uses_current_associations_after_node_slot_reuse() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    scene.render(&mut surface).unwrap();
    scene.remove_subtrees([1, 2], |_| {});
    let reused = scene
        .add_shape(
            Shape::rect([(80.0, 80.0), (88.0, 88.0)]),
            Some(0),
            None,
            ShapeDrawOptions::new().background_texture_id(12),
        )
        .unwrap();
    assert!([1, 2].contains(&reused));
    scene.render(&mut surface).unwrap();

    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
    manager
        .allocate_texture(12, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((80, 64), (108, 88)));
}

#[test]
fn updates_during_rendering_remain_pending_for_the_next_render() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    scene.backend.texture_upload_during_render = Some(11);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

#[test]
fn texture_damage_respects_transforms_scale_and_viewport_clipping() {
    let manager = TestTextureManager::default();
    let size = (64, 48);
    let mut scene = Scene::from_parts(
        TestBackend {
            texture_manager: manager.clone(),
            size: Some(size),
            ..TestBackend::default()
        },
        SceneStateContext::new(manager.updates.clone()),
    );
    scene.change_scale_factor(2.0).unwrap();
    scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (16.0, 8.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(11)
                .transform(InstanceTransform::translation(24.0, 8.0)),
        )
        .unwrap();
    let mut surface = Surface::from_resource(TestSurface::default(), size, true);
    scene.render(&mut surface).unwrap();
    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((48, 16), (64, 32)));
}
