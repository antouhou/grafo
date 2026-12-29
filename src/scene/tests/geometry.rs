use super::{
    attach_effects, load_fixture_effects, surface, DrawCommandError, Scene, TestBackend,
    TestBackendError,
};
use crate::core::{
    ClipRectOptions, Color, DrawMode, Fill, GeometryKey, Shape, ShapeDrawOptions,
    StrokeGeometryOptions, TransformInstance,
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
