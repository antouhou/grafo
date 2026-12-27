use super::{glyph_ids, options, scene, surface, Glyphs};
use crate::core::cache::CachedTessellationData;
use crate::core::{GeometryId, NodeId, Shape, ShapeKey, TransformInstance};
use crate::scene::tests::TestBackend;
use crate::scene::Scene;
use crate::scene_state::SceneStateContext;
use std::sync::{Arc, Weak};

fn geometry(
    scene: &Scene<TestBackend>,
    text: NodeId,
) -> Vec<(GeometryId, Weak<CachedTessellationData>)> {
    glyph_ids(scene, text)
        .into_iter()
        .map(|id| {
            let shape_handle = &scene.state.shape(id.0).unwrap().cached_shape;
            (
                shape_handle.geometry_id.unwrap(),
                Arc::downgrade(&shape_handle.fill_tessellation),
            )
        })
        .collect()
}

#[test]
fn discarded_glyphs_unload_at_frame_end_without_unloading_explicit_shapes() {
    let mut scene = scene();
    let mut surface = surface();
    scene
        .load_shape(Shape::rect([(0.0, 0.0), (8.0, 8.0)]), ShapeKey(1), None)
        .unwrap();

    for batch in 0..3 {
        let keys: Vec<_> = (1..=64).map(|key| key + batch * 64).collect();
        let text = scene.add_text(Glyphs::new(&keys), None, options()).unwrap();
        let discarded = geometry(&scene, text);
        assert_eq!(discarded.len(), 64);
        scene.render(&mut surface).unwrap();
        scene.clear();
        assert!(discarded.iter().all(|(_, glyph)| glyph.upgrade().is_some()));

        scene.render(&mut surface).unwrap();
        scene.render(&mut surface).unwrap();
        assert!(discarded.iter().all(|(_, glyph)| glyph.upgrade().is_none()));
    }

    scene
        .add_cached_shape(ShapeKey(1), None, Default::default())
        .unwrap();
}

#[test]
fn shared_glyph_unloads_only_after_the_last_node_is_removed_or_dropped() {
    let context = SceneStateContext::default();
    let mut idle = Scene::from_parts(TestBackend::default(), context.clone());
    let mut active = Scene::from_parts(TestBackend::default(), context);
    let text = idle
        .add_text(Glyphs::new(&[10, 10]), None, options())
        .unwrap();
    let retained = geometry(&idle, text);
    let mut surface = surface();
    let mut source = Glyphs::new(&[10]);
    let shared = active.add_text(&mut source, None, options()).unwrap();
    assert!(source.extractions.is_empty());
    assert!(Weak::ptr_eq(
        &retained[0].1,
        &geometry(&active, shared)[0].1
    ));
    idle.remove_subtrees([glyph_ids(&idle, text)[0]], |_| {});
    active.clear();

    for _ in 0..3 {
        active.render(&mut surface).unwrap();
        assert!(retained[0].1.upgrade().is_some());
    }

    let mut source = Glyphs::new(&[10]);
    let shared = active.add_text(&mut source, None, options()).unwrap();
    assert!(source.extractions.is_empty());
    active.remove_subtrees([shared], |_| {});
    drop(idle);
    active.render(&mut surface).unwrap();
    active.render(&mut surface).unwrap();
    assert!(retained.iter().all(|(_, glyph)| glyph.upgrade().is_none()));
}

#[test]
fn reinserting_a_glyph_before_frame_end_cancels_its_unload() {
    let mut scene = scene();
    let text = scene.add_text(Glyphs::new(&[10]), None, options()).unwrap();
    let original = geometry(&scene, text);
    scene.clear();
    let mut source = Glyphs::new(&[10]);
    let text = scene.add_text(&mut source, None, options()).unwrap();
    assert!(source.extractions.is_empty());
    assert!(Weak::ptr_eq(&original[0].1, &geometry(&scene, text)[0].1));
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    let mut source = Glyphs::new(&[10]);
    let shared = scene.add_text(&mut source, None, options()).unwrap();
    assert!(source.extractions.is_empty());
    scene.remove_subtrees([shared], |_| {});

    let mut source = Glyphs::new(&[11]);
    scene
        .replace_with_text(text, &mut source, options())
        .unwrap();
    let replacement = geometry(&scene, text);
    scene.render(&mut surface).unwrap();
    scene.render(&mut surface).unwrap();
    assert!(original[0].1.upgrade().is_none());
    scene
        .replace_with_shape(
            text,
            Shape::rect([(0.0, 0.0), (8.0, 8.0)]),
            None,
            Default::default(),
        )
        .unwrap();
    scene.render(&mut surface).unwrap();
    scene.render(&mut surface).unwrap();
    assert!(replacement[0].1.upgrade().is_none());
}

#[test]
fn dropping_an_unrelated_scene_preserves_glyphs_for_reinsertion() {
    let context = SceneStateContext::default();
    let mut active = Scene::from_parts(TestBackend::default(), context.clone());
    let idle = Scene::from_parts(TestBackend::default(), context);
    active
        .add_text(Glyphs::new(&[10]), None, options())
        .unwrap();
    active.clear();

    drop(idle);

    let mut source = Glyphs::new(&[10]);
    active.add_text(&mut source, None, options()).unwrap();
    assert!(source.extractions.is_empty());
}

#[test]
fn failed_text_insertion_releases_partial_glyphs() {
    for failed_glyph in 0..2 {
        let mut scene = scene();
        let root = scene.add_group(None, Default::default()).unwrap();
        scene.backend.registration_failure =
            Some(NodeId(scene.state.next_node_id() + 1 + failed_glyph));
        assert!(scene
            .add_text(Glyphs::new(&[10, 11]), Some(root), options())
            .is_err());
        scene.backend.registration_failure = None;
        let text = scene
            .add_text(Glyphs::new(&[10, 11]), Some(root), options())
            .unwrap();
        let discarded = geometry(&scene, text);
        scene.clear();
        let mut surface = surface();
        scene.render(&mut surface).unwrap();
        scene.render(&mut surface).unwrap();
        assert!(discarded.iter().all(|(_, glyph)| glyph.upgrade().is_none()));
    }
}

#[test]
fn unused_glyphs_unload_at_frame_end_including_empty_outlines() {
    for is_outline_empty in [false, true] {
        let mut scene = scene();
        let mut source = Glyphs::new(&[10, 10]);
        if is_outline_empty {
            source.events.clear();
        }
        scene.add_text(&mut source, None, options()).unwrap();
        assert_eq!(source.extractions, [10]);
        scene.clear();
        let mut surface = surface();
        scene.render(&mut surface).unwrap();

        let mut source = Glyphs::new(&[10]);
        if is_outline_empty {
            source.events.clear();
        }
        scene.add_text(&mut source, None, options()).unwrap();
        assert_eq!(source.extractions, [10]);
    }
}

#[test]
fn explicit_shapes_and_glyphs_with_the_same_key_have_independent_lifetimes() {
    let mut scene = scene();
    let text = scene.add_text(Glyphs::new(&[10]), None, options()).unwrap();
    let retained = geometry(&scene, text);
    let (geometry_id, _) = retained[0];
    let cache_key = ShapeKey(geometry_id.0);
    let explicit_shape = Shape::rect([(0.0, 0.0), (8.0, 8.0)]);
    scene.load_shape(&explicit_shape, cache_key, None).unwrap();

    for should_unload_shape in [false, true] {
        if should_unload_shape {
            scene.unload_shape(cache_key);
        }
        let mut source = Glyphs::new(&[10]);
        let text = scene.add_text(&mut source, None, options()).unwrap();
        assert!(source.extractions.is_empty());
        let shape_instance = scene.state.shape(glyph_ids(&scene, text)[0].0).unwrap();
        assert!(Weak::ptr_eq(
            &retained[0].1,
            &Arc::downgrade(&shape_instance.cached_shape.fill_tessellation)
        ));
    }

    scene.load_shape(explicit_shape, cache_key, None).unwrap();
    scene.clear();
    let mut target = surface();
    scene.render(&mut target).unwrap();
    scene.render(&mut target).unwrap();
    assert!(retained[0].1.upgrade().is_none());
    let explicit = scene
        .add_cached_shape(cache_key, None, Default::default())
        .unwrap();
    assert_eq!(
        scene.state.shape(explicit.0).unwrap().local_bounds(),
        [(0.0, 0.0), (8.0, 8.0)]
    );
}

#[test]
fn clearing_shared_caches_preserves_live_glyphs_and_releases_unused_data() {
    let context = SceneStateContext::default();
    let mut scene = Scene::from_parts(TestBackend::default(), context.clone());
    let text = scene
        .add_text(
            Glyphs::new(&[10]),
            None,
            options().transform(TransformInstance::scale(16.0, 16.0)),
        )
        .unwrap();
    let previous_mesh = Arc::downgrade(
        scene
            .state
            .shape(glyph_ids(&scene, text)[0].0)
            .unwrap()
            .tessellation()
            .unwrap(),
    );
    let options = options().transform(TransformInstance::scale(4.0, 4.0));
    scene
        .replace_with_text(text, Glyphs::new(&[10]), options.clone())
        .unwrap();
    let selected_mesh = Arc::clone(
        scene
            .state
            .shape(glyph_ids(&scene, text)[0].0)
            .unwrap()
            .tessellation()
            .unwrap(),
    );
    let discarded = scene
        .add_text(Glyphs::new(&[11]), None, options.clone())
        .unwrap();
    scene.remove_subtrees([discarded], |_| {});
    assert!(previous_mesh.upgrade().is_some());

    context.clear_caches();

    assert!(previous_mesh.upgrade().is_none());
    assert!(Arc::ptr_eq(
        &selected_mesh,
        scene
            .state
            .shape(glyph_ids(&scene, text)[0].0)
            .unwrap()
            .tessellation()
            .unwrap()
    ));
    let mut retained = Glyphs::new(&[10]);
    scene
        .replace_with_text(text, &mut retained, options.clone())
        .unwrap();
    assert!(retained.extractions.is_empty());
    let mut evicted = Glyphs::new(&[11]);
    scene.add_text(&mut evicted, None, options).unwrap();
    assert_eq!(evicted.extractions, [11]);
}
