use super::{
    attach_effects, load_fixture_effects, surface, DrawCommandError, Scene, TestBackend,
    TestBackendError,
};
use crate::core::{
    ClipRectOptions, Color, DrawMode, Fill, GeometryKey, Shape, ShapeDrawOptions,
    StrokeGeometryOptions, TextureId, TransformInstance,
};
use crate::scene_state::{SceneError, SceneStateContext};
use std::sync::Arc;

fn square(side: f32) -> Shape {
    Shape::rect([(0.0, 0.0), (side, side)]).with_stroke(StrokeGeometryOptions::new(2.0))
}

#[test]
fn shared_reload_updates_live_draws_after_unload_and_preserves_placement_and_effects() {
    let context = SceneStateContext::default();
    let mut first = Scene::from_parts(TestBackend::default(), context.clone());
    let mut second = Scene::from_parts(TestBackend::default(), context);
    load_fixture_effects(&mut first);
    let key = GeometryKey(1);
    first.load_geometry(square(6.0), key).unwrap();
    let options = ShapeDrawOptions::new()
        .color(Color::WHITE)
        .transform(TransformInstance::translation(3.0, 2.0))
        .clips_children(false);
    let fill = first.add_shape(key, None, options.clone()).unwrap();
    attach_effects(&mut first, fill);
    let stroke = first
        .add_shape(
            key,
            Some(fill),
            ShapeDrawOptions::new().draw_mode(DrawMode::Stroke),
        )
        .unwrap();
    let other = second.add_shape(key, None, options.clone()).unwrap();
    first.render(&mut surface()).unwrap();
    second.unload_geometry(key);
    assert!(
        matches!(first.add_shape(key, None, options), Err(DrawCommandError::Scene(SceneError::GeometryNotLoaded(k))) if k == key)
    );
    second.render(&mut surface()).unwrap();
    assert_eq!(
        second.state.shape(other.0).unwrap().local_bounds()[1],
        (6.0, 6.0)
    );
    assert!(matches!(
        second.load_geometry(Shape::rect([(0.0, 0.0), (4.0, 4.0)]), key),
        Err(SceneError::MissingStrokeGeometry)
    ));
    second.load_geometry(square(9.0), key).unwrap();
    first.load_geometry(square(12.0), key).unwrap();
    first.unload_geometry(key);
    first.clear_caches();
    second.render(&mut surface()).unwrap();
    first.render(&mut surface()).unwrap();

    let draw = first.state.shape(fill.0).unwrap();
    assert_eq!(draw.local_bounds()[1], (12.0, 12.0));
    assert!(matches!(draw.fill, Some(Fill::Solid(Color::WHITE))));
    assert!(Arc::ptr_eq(
        draw.tessellation().unwrap(),
        second.state.shape(other.0).unwrap().tessellation().unwrap()
    ));
    let node = first.state.draw_tree.get_unchecked(fill.0);
    assert_eq!(node.logical_screen_bounds().min, (3.0, 2.0).into());
    assert!(!node.clips_children());
    assert_eq!(first.state.draw_tree.children(fill.0), &[stroke.0]);
    assert_eq!(
        first.state.shape(stroke.0).unwrap().local_bounds()[1],
        (13.0, 13.0)
    );
    assert_eq!(
        first
            .state
            .shape_mask_effect(fill.0)
            .unwrap()
            .bounds
            .local_bounds[1],
        (13.0, 13.0)
    );
    assert!(first.state.backdrop_effects.contains_key(&fill.0));
    assert!(first.state.content_captures.contains_key(&fill.0));
}

#[test]
fn reload_retries_failed_uploads_and_skips_replaced_and_reused_nodes() {
    let mut scene = super::scene();
    let key = GeometryKey(1);
    let other = GeometryKey(2);
    scene.load_geometry(square(4.0), key).unwrap();
    scene.load_geometry(square(9.0), other).unwrap();
    let [replaced, live, removed, clip] =
        [(); 4].map(|_| scene.add_shape(key, None, ShapeDrawOptions::new()).unwrap());
    scene.render(&mut surface()).unwrap();
    scene.load_geometry(square(12.0), key).unwrap();
    scene
        .replace_with_shape(replaced, other, ShapeDrawOptions::new())
        .unwrap();
    scene
        .replace_with_clipping_rect(clip, [(0.0, 0.0), (2.0, 2.0)], ClipRectOptions::new())
        .unwrap();
    scene.remove_subtrees([removed], |_| {});
    let reused = scene
        .add_shape(other, None, ShapeDrawOptions::new())
        .unwrap();
    assert_eq!(removed, reused);
    scene.backend.registration_failure = Some(live);
    assert_eq!(scene.render(&mut surface()), Err(TestBackendError));
    assert_eq!(
        scene.state.shape(live.0).unwrap().local_bounds()[1],
        (4.0, 4.0)
    );
    scene.backend.registration_failure = Some(reused);
    scene.render(&mut surface()).unwrap();
    assert_eq!(
        scene.state.shape(live.0).unwrap().local_bounds()[1],
        (12.0, 12.0)
    );
    for id in [reused, replaced] {
        assert_eq!(
            scene.state.shape(id.0).unwrap().local_bounds()[1],
            (9.0, 9.0)
        );
    }
    scene.clear();
    scene.load_geometry(square(18.0), key).unwrap();
    scene.render(&mut surface()).unwrap();
    assert!(scene.state.is_empty());
}

#[test]
fn handle_edits_refresh_only_changed_resources_and_follow_the_new_key() {
    let mut scene = super::scene();
    let key = GeometryKey(1);
    let other = GeometryKey(2);
    scene.load_geometry(square(4.0), key).unwrap();
    scene.load_geometry(square(8.0), other).unwrap();
    let id = scene.add_shape(key, None, ShapeDrawOptions::new()).unwrap();
    attach_effects(&mut scene, id);
    scene.render(&mut surface()).unwrap();
    scene.unload_geometry(key);
    scene
        .get_node(id)
        .unwrap()
        .shape()
        .unwrap()
        .apply()
        .unwrap();
    assert!(scene.dirty_bounds.is_none());

    let mut shape = scene.get_node(id).unwrap().shape().unwrap();
    shape.options().paint.fill = Some(Fill::Solid(Color::WHITE));
    shape.apply().unwrap();
    assert_eq!(scene.backend.refreshed_paints, [id]);
    assert!(scene.backend.refreshed_textures.is_empty());
    assert!(scene.backend.refreshed_transforms.is_empty());

    let mut shape = scene.get_node(id).unwrap().shape().unwrap();
    shape.options().paint.background_texture.texture_id = Some(TextureId(9));
    shape.apply().unwrap();
    assert_eq!(scene.backend.refreshed_textures, [id]);
    assert!(scene.backend.refreshed_transforms.is_empty());

    let mut shape = scene.get_node(id).unwrap().shape().unwrap();
    shape.options().compositing.transform = Some(TransformInstance::translation(8.0, 2.0));
    shape.apply().unwrap();
    assert_eq!(scene.backend.refreshed_transforms, [id]);
    assert_eq!(scene.backend.refreshed_paints, [id]);
    assert_eq!(scene.backend.refreshed_textures, [id]);
    assert_eq!(scene.backend.registrations, 1);
    assert_eq!(
        scene.state.shape_draw(id.0).logical_screen_bounds.min,
        (8.0, 2.0).into()
    );
    assert_eq!(
        scene
            .state
            .shape_mask_effect(id.0)
            .unwrap()
            .bounds
            .logical_screen_bounds
            .min,
        (7.0, 1.0).into()
    );

    let mut shape = scene
        .get_node(id)
        .unwrap()
        .shape()
        .unwrap()
        .set_geometry(other);
    shape.options().draw_mode = DrawMode::Stroke;
    shape.apply().unwrap();
    assert_eq!(scene.backend.registrations, 2);
    scene.load_geometry(square(12.0), other).unwrap();
    scene.render(&mut surface()).unwrap();
    let instance = scene.state.shape(id.0).unwrap();
    assert_eq!(instance.local_bounds()[1], (13.0, 13.0));
    assert!(matches!(instance.fill, Some(Fill::Solid(Color::WHITE))));
    assert_eq!(instance.textures[0].texture_id, Some(TextureId(9)));
}
