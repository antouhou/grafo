use super::{path_with_nan_positions, scene, surface, Scene, TestBackend};
use crate::commands::RenderOperation;
use crate::core::{
    BlendMode, Bundle, BundleDrawOptions, BundleError, BundleRoot, CachedShapeHandle, Color,
    DrawMode, PaintOptions, Shape, ShapeDrawOptions, StrokeGeometryOptions, TransformInstance,
    UnsignedPhysicalRect,
};
use crate::scene::DrawCommandError;
use crate::scene_state::{SceneError, SceneStateContext};
use std::sync::{Arc, Barrier};
use std::thread;

fn square() -> Shape {
    Shape::rect([(0.0, 0.0), (4.0, 4.0)])
}

fn stroked_square() -> Shape {
    square().with_stroke(StrokeGeometryOptions::new(1.0))
}

fn stroke_options() -> ShapeDrawOptions {
    ShapeDrawOptions::new()
        .draw_mode(DrawMode::Stroke)
        .color(Color::BLACK)
}

fn two_squares() -> Bundle {
    let mut bundle = Bundle::new(
        Shape::rect([(0.0, 0.0), (9.0, 4.0)]),
        PaintOptions::new().color(Color::TRANSPARENT),
    );
    for x in [0.0, 5.0] {
        let options = ShapeDrawOptions::new().transform(TransformInstance::translation(x, 0.0));
        bundle
            .add_shape(square(), bundle.root(), None, options)
            .unwrap();
    }
    bundle
}

fn place_bundle(scene: &mut Scene<TestBackend>, key: u64) -> usize {
    scene
        .add_cached_bundle(
            key,
            None,
            BundleDrawOptions::new().default_color(Color::BLACK),
        )
        .unwrap()
}

fn render_draws<const COUNT: usize>(scene: &mut Scene<TestBackend>) -> [usize; COUNT] {
    let mut target = surface();
    scene.render(&mut target).unwrap();
    let draws = target.resource().draws.as_slice();
    assert_eq!(draws.len(), COUNT, "draws: {draws:?}");
    draws.try_into().unwrap()
}

fn cached_shape(scene: &Scene<TestBackend>, id: usize) -> &CachedShapeHandle {
    scene.state.shape(id).unwrap().cached_shape()
}

fn fill_color(scene: &Scene<TestBackend>, id: usize) -> Color {
    let node = scene.state.draw_tree.get_unchecked(id);
    node.solid_fill_color().unwrap()
}

fn assert_shared_fill_and_stroke(first: &CachedShapeHandle, second: &CachedShapeHandle) {
    assert!(Arc::ptr_eq(
        &first.fill_tessellation,
        &second.fill_tessellation
    ));
    let first_stroke = first.stroke_tessellation.as_ref().unwrap();
    let second_stroke = second.stroke_tessellation.as_ref().unwrap();
    assert!(Arc::ptr_eq(first_stroke, second_stroke));
}

fn add_square(scene: &mut Scene<TestBackend>, parent: Option<usize>) -> usize {
    let options = ShapeDrawOptions::new().color(Color::WHITE);
    scene.add_shape(square(), parent, None, options).unwrap()
}

fn set_effect(scene: &mut Scene<TestBackend>, root: usize, effect: u64) {
    scene
        .set_subtree_effect(root, effect, &[1, 2, 3, 4], &[], Default::default())
        .unwrap();
}

#[test]
fn concurrent_clones_share_unkeyed_geometry_but_keep_their_own_paint() {
    let mut icon = Bundle::new(stroked_square(), PaintOptions::new());
    let face = icon.root();
    icon.set_color(face, Color::BLACK).unwrap();
    let mut selected = icon.clone();
    selected.set_color(face, Color::WHITE).unwrap();
    selected
        .set_transform(face, Some(TransformInstance::translation(5.0, 0.0)))
        .unwrap();

    let start = Barrier::new(2);
    let load = |scene: &mut Scene<TestBackend>, bundle: Bundle, color, x| {
        start.wait();
        scene.load_bundle(bundle, 1).unwrap();
        place_bundle(scene, 1);
        scene.remove_bundle(1);
        let [id] = render_draws(scene);
        assert_eq!(fill_color(scene, id), color);
        let node = scene.state.draw_tree.get_unchecked(id);
        assert_eq!(node.logical_screen_bounds().min, (x, 0.0).into());
        cached_shape(scene, id).clone()
    };
    let mut original = scene();
    let geometry = thread::scope(|scope| {
        let worker = scope.spawn(|| load(&mut scene(), selected, Color::WHITE, 5.0));
        let first = load(&mut original, icon, Color::BLACK, 0.0);
        assert_shared_fill_and_stroke(&first, &worker.join().unwrap());
        Arc::downgrade(&first.fill_tessellation)
    });
    original.clear();
    assert!(geometry.upgrade().is_none());
}

#[test]
fn cloned_bundles_reuse_scene_geometry_or_the_original_prepared_shape() {
    let mut icon = Bundle::new(
        Shape::rect([(0.0, 0.0), (8.0, 8.0)]),
        PaintOptions::new().color(Color::TRANSPARENT),
    );
    let clip = icon
        .add_clipping_rect([(0.0, 0.0), (8.0, 8.0)], icon.root(), None, true)
        .unwrap();
    icon.add_shape(stroked_square(), clip, Some(100), Default::default())
        .unwrap();
    let mut loader = scene();
    loader.load_bundle(&icon, 1).unwrap();
    place_bundle(&mut loader, 1);
    let [original] = render_draws(&mut loader);

    let mut populated = scene();
    populated
        .load_shape(stroked_square(), 1, Some(100))
        .unwrap();
    let existing = populated.state.loaded_shape(1).unwrap();
    let load = |mut scene: Scene<TestBackend>, expected: &CachedShapeHandle| {
        let mut edited = icon.clone();
        // Visit one new shape before the original and one after it.
        for parent in [edited.root(), clip] {
            edited
                .add_shape(stroked_square(), parent, Some(100), Default::default())
                .unwrap();
        }
        scene.load_bundle(edited, 10).unwrap();
        for key in [10, 100] {
            assert!(matches!(
                scene.state.loaded_shape(key),
                Err(SceneError::ShapeNotLoaded(_))
            ));
        }
        place_bundle(&mut scene, 10);
        for id in render_draws::<3>(&mut scene) {
            assert_shared_fill_and_stroke(expected, cached_shape(&scene, id));
        }
    };
    thread::scope(|scope| {
        scope.spawn(|| load(populated, &existing));
        load(scene(), cached_shape(&loader, original));
    });
}

#[test]
fn concurrent_reloads_cannot_mix_dependencies_within_one_snapshot() {
    const COPIES: usize = 128;

    let context = SceneStateContext::default();
    let mut writer = Scene::from_parts(TestBackend::default(), context.clone());
    let mut reader = Scene::from_parts(TestBackend::default(), context);
    let icon = Bundle::new(
        BundleRoot::CachedShape { cache_key: 1 },
        PaintOptions::new(),
    );
    writer.load_shape(square(), 1, None).unwrap();
    writer.load_bundle(&icon, 1).unwrap();

    let mut row = Bundle::new(
        Shape::rect([(0.0, 0.0), (4.0, 4.0)]),
        PaintOptions::new().color(Color::TRANSPARENT),
    );
    for _ in 0..COPIES {
        row.add_cached_shape(1, row.root(), Default::default())
            .unwrap();
        row.add_cached_bundle(1, row.root(), Default::default())
            .unwrap();
    }
    let start = Barrier::new(2);
    thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for shape in [square(), stroked_square()] {
                for _ in 0..64 {
                    writer.load_shape(&shape, 1, None).unwrap();
                    writer.load_bundle(&icon, 1).unwrap();
                }
            }
        });
        start.wait();
        reader.load_bundle(row, 2).unwrap();
    });

    place_bundle(&mut reader, 2);
    let draws = render_draws::<{ COPIES * 2 }>(&mut reader);
    let [direct, nested, ..] = draws;
    let geometry = |id| &cached_shape(&reader, id).fill_tessellation;
    for pair in draws.as_chunks::<2>().0 {
        assert!(Arc::ptr_eq(geometry(direct), geometry(pair[0])));
        assert!(Arc::ptr_eq(geometry(nested), geometry(pair[1])));
    }
    // The writer always updates the shape before the icon.
    let has_stroke = |id| cached_shape(&reader, id).stroke_tessellation.is_some();
    assert!(!has_stroke(nested) || has_stroke(direct));
}

#[test]
fn deeply_nested_bundles_load_place_and_release() {
    let mut bundle = two_squares();
    for _ in 0..4096 {
        let mut parent = Bundle::new(
            Shape::rect([(0.0, 0.0), (9.0, 4.0)]),
            PaintOptions::new().color(Color::TRANSPARENT),
        );
        parent
            .add_bundle(bundle, parent.root(), Default::default())
            .unwrap();
        bundle = parent;
    }
    let mut scene = scene();
    scene.load_bundle(&bundle, 1).unwrap();
    drop(bundle.clone());
    drop(bundle);
    let root = place_bundle(&mut scene, 1);
    scene.remove_bundle(1);
    render_draws::<2>(&mut scene);
    scene.remove_subtrees([root], |_| {});
    assert!(scene.backend.registered_shapes.is_empty());
}

#[test]
fn failed_loads_preserve_the_previous_snapshot() {
    let mut scene = scene();
    scene.load_bundle(two_squares(), 1).unwrap();
    let snapshot = scene.state.loaded_bundle(1).unwrap();
    let mut reject = |bundle| {
        let error = scene.load_bundle(bundle, 1).unwrap_err();
        let retained = scene.state.loaded_bundle(1).unwrap();
        assert!(Arc::ptr_eq(&snapshot, &retained));
        error
    };
    let mut bundle = Bundle::new(
        Shape::rect([(0.0, 0.0), (4.0, 4.0)]),
        PaintOptions::new().color(Color::TRANSPARENT),
    );
    bundle
        .add_cached_bundle(2, bundle.root(), Default::default())
        .unwrap();
    assert!(matches!(reject(bundle), SceneError::BundleNotLoaded(2)));

    let bundle = Bundle::new(
        BundleRoot::CachedShape { cache_key: 3 },
        PaintOptions::new(),
    );
    assert!(matches!(reject(bundle), SceneError::ShapeNotLoaded(3)));

    let bundle = Bundle::new(Shape::path(path_with_nan_positions()), PaintOptions::new());
    assert!(matches!(reject(bundle), SceneError::Tessellation(_)));
    let mut bundle = Bundle::new(
        Shape::rect([(0.0, 0.0), (4.0, 4.0)]),
        PaintOptions::new().color(Color::TRANSPARENT),
    );
    bundle
        .add_clipping_rect(
            [(0.0, 0.0), (4.0, 4.0)],
            bundle.root(),
            Some(TransformInstance::rotation_z_deg(30.0)),
            true,
        )
        .unwrap();
    assert!(matches!(
        reject(bundle),
        SceneError::UnsupportedClipRectTransform
    ));
    assert!(scene.state.draw_tree.is_empty());
    assert!(scene.backend.registered_shapes.is_empty());
}

#[test]
fn nested_snapshots_retain_geometry_and_inherit_each_placements_fill() {
    let context = SceneStateContext::default();
    let mut loader = Scene::from_parts(TestBackend::default(), context.clone());
    let mut scene = Scene::from_parts(TestBackend::default(), context.clone());
    loader.load_shape(square(), 7, None).unwrap();
    let original = loader.state.loaded_shape(7).unwrap();
    let icon = Bundle::new(
        BundleRoot::CachedShape { cache_key: 7 },
        PaintOptions::new(),
    );
    loader.load_bundle(&icon, 7).unwrap();

    let mut row = Bundle::new(
        Shape::rect([(0.0, 0.0), (9.0, 4.0)]),
        PaintOptions::new().color(Color::TRANSPARENT),
    );
    row.add_cached_bundle(7, row.root(), Default::default())
        .unwrap();
    let offset = BundleDrawOptions::new().transform(TransformInstance::translation(5.0, 0.0));
    let highlighted = row.add_bundle(icon, row.root(), offset).unwrap();
    row.set_color(highlighted, Color::WHITE).unwrap();
    loader.load_bundle(row, 8).unwrap();
    loader.load_shape(stroked_square(), 7, None).unwrap();
    loader
        .load_bundle(
            Bundle::new(
                BundleRoot::CachedShape { cache_key: 7 },
                PaintOptions::new(),
            ),
            7,
        )
        .unwrap();
    loader.remove_bundle(7);
    loader.remove_shape(7);
    drop(loader);
    context.clear_caches();

    let blue = Color::rgb(0, 0, 255);
    for (y, color) in [(1.0, Color::BLACK), (12.0, blue)] {
        let transform =
            TransformInstance::scale(2.0, 2.0).then(&TransformInstance::translation(2.0, y));
        let options = BundleDrawOptions::new()
            .default_color(color)
            .transform(transform);
        scene.add_cached_bundle(8, None, options).unwrap();
    }
    scene.remove_bundle(8);
    let expected = [
        ((2.0, 1.0), Color::BLACK),
        ((12.0, 1.0), Color::WHITE),
        ((2.0, 12.0), blue),
        ((12.0, 12.0), Color::WHITE),
    ];
    for (id, (position, color)) in render_draws::<4>(&mut scene).into_iter().zip(expected) {
        let node = scene.state.draw_tree.get_unchecked(id);
        assert_eq!(node.logical_screen_bounds().min, position.into());
        assert_eq!(node.solid_fill_color(), Some(color));
        assert!(Arc::ptr_eq(
            &original.fill_tessellation,
            &cached_shape(&scene, id).fill_tessellation
        ));
    }
}

#[test]
fn bundles_reject_children_of_stroke_draws() {
    for root in [
        BundleRoot::Shape {
            shape: stroked_square(),
            geometry_id: None,
        },
        BundleRoot::CachedShape { cache_key: 1 },
    ] {
        let mut bundle = Bundle::new(root, stroke_options().paint);
        let stroke = bundle.root();
        assert!(matches!(
            bundle.add_cached_shape(3, stroke, Default::default()),
            Err(BundleError::StrokeDrawMustBeLeaf(id)) if id == stroke
        ));
    }
}

#[test]
fn placement_compositing_uses_the_root_and_preserves_child_compositing() {
    let mut bundle = Bundle::new(square(), PaintOptions::new().color(Color::WHITE));
    bundle
        .add_shape(
            Shape::rect([(1.0, 1.0), (3.0, 3.0)]),
            bundle.root(),
            None,
            ShapeDrawOptions::new()
                .blend_mode(BlendMode::Screen)
                .transform(TransformInstance::translation(0.5, 0.5)),
        )
        .unwrap();
    let mut scene = scene();
    scene.load_bundle(bundle, 1).unwrap();
    let blue = Color::rgb(0, 0, 255);
    let placement =
        TransformInstance::scale(2.0, 2.0).then(&TransformInstance::translation(5.0, 7.0));
    let group = scene
        .add_cached_bundle(
            1,
            None,
            BundleDrawOptions::new()
                .default_color(blue)
                .transform(placement)
                .blend_mode(BlendMode::Multiply)
                .clips_children(false),
        )
        .unwrap();
    let [root, child] = render_draws(&mut scene);
    assert_eq!(scene.state.draw_tree.children(group), &[root]);
    assert_eq!(scene.state.draw_tree.children(root), &[child]);
    assert_eq!(fill_color(&scene, root), Color::WHITE);
    assert_eq!(fill_color(&scene, child), blue);
    assert!(!scene.state.draw_tree.get_unchecked(root).clips_children());
    let node = scene.state.draw_tree.get_unchecked(child);
    assert!(node.clips_children());
    assert_eq!(node.logical_screen_bounds().min, (8.0, 10.0).into());
    let damage = UnsignedPhysicalRect::from_size(scene.state.viewport().physical_size.into());
    let blend_modes: Vec<_> = scene
        .planner
        .plan(&scene.state, 4096, Some(damage))
        .filter_map(|command| match command.operation {
            RenderOperation::CompositeTexture(composite) => Some(composite.blend_mode),
            _ => None,
        })
        .collect();
    assert_eq!(blend_modes, [BlendMode::Screen, BlendMode::Multiply]);
}

#[test]
fn stroke_replacement_only_rejects_children_that_would_survive() {
    let mut scene = scene();
    scene.load_bundle(two_squares(), 1).unwrap();
    let root = place_bundle(&mut scene, 1);
    let caller_child = add_square(&mut scene, Some(root));
    assert!(matches!(
        scene.replace_with_shape(root, stroked_square(), None, stroke_options()),
        Err(DrawCommandError::Scene(SceneError::StrokeDrawMustBeLeaf(id))) if id == root
    ));
    assert_eq!(scene.state.draw_tree.children(root).len(), 2);
    scene.remove_subtrees([caller_child], |_| {});
    scene
        .replace_with_shape(root, stroked_square(), None, stroke_options())
        .unwrap();
    assert!(scene.state.draw_tree.children(root).is_empty());
    assert_eq!(scene.backend.registered_shapes, [root]);
}

#[test]
fn edits_preserve_paint_order_when_slots_are_reused() {
    let add_member = |bundle: &mut Bundle, shape, color| {
        let options = ShapeDrawOptions::new().color(color);
        bundle
            .add_shape(shape, bundle.root(), None, options)
            .unwrap()
    };
    let mut bundle = Bundle::new(
        Shape::rect([(0.0, 0.0), (8.0, 8.0)]),
        PaintOptions::new().color(Color::TRANSPARENT),
    );
    let removed = add_member(&mut bundle, square(), Color::rgb(255, 0, 0));
    add_member(&mut bundle, square(), Color::WHITE);
    let mut scene = scene();
    scene.load_bundle(&bundle, 1).unwrap();
    assert!(matches!(
        bundle.remove_subtree(bundle.root()),
        Err(BundleError::CannotRemoveRoot)
    ));
    bundle.remove_subtree(removed).unwrap();
    let bounds = [(0.0, 0.0), (6.0, 3.0)];
    let replacement = add_member(&mut bundle, Shape::rect(bounds), Color::BLACK);
    assert_eq!(replacement, removed);
    scene.load_bundle(bundle, 1).unwrap();
    place_bundle(&mut scene, 1);
    let draws = render_draws::<2>(&mut scene);
    assert_eq!(
        draws.map(|id| fill_color(&scene, id)),
        [Color::WHITE, Color::BLACK]
    );
    assert_eq!(cached_shape(&scene, draws[1]).fill_local_bounds(), bounds);
}

#[test]
fn failed_placements_restore_scene_and_registration_state() {
    let mut scene = scene();
    let mut bundle = Bundle::new(square(), PaintOptions::new());
    bundle
        .add_shape(square(), bundle.root(), None, Default::default())
        .unwrap();
    bundle
        .add_clipping_rect([(0.0, 0.0), (8.0, 8.0)], bundle.root(), None, true)
        .unwrap();
    scene.load_bundle(bundle, 1).unwrap();
    let root = add_square(&mut scene, None);
    let child = add_square(&mut scene, Some(root));
    set_effect(&mut scene, root, 7);
    let mut target = surface();
    scene.render(&mut target).unwrap();
    scene.backend.registration_failure = Some(scene.state.next_node_id() + 1);
    assert!(matches!(
        scene.replace_with_cached_bundle(root, 1, Default::default()),
        Err(DrawCommandError::Backend(_))
    ));
    scene.backend.registration_failure = None;
    let rotated = BundleDrawOptions::new().transform(TransformInstance::rotation_z_deg(30.0));
    for result in [
        scene.add_cached_bundle(1, Some(root), rotated.clone()),
        scene.replace_with_cached_bundle(root, 1, rotated),
    ] {
        assert!(matches!(
            result,
            Err(DrawCommandError::Scene(
                SceneError::UnsupportedClipRectTransform
            ))
        ));
    }
    assert_eq!(scene.state.draw_tree.children(root), &[child]);
    assert_eq!(scene.backend.registered_shapes, [root, child]);
    assert!(scene.dirty_bounds.is_none());
    assert_eq!(scene.state.content_groups.len(), 1);
    scene.clear_caches();
    scene.render(&mut target).unwrap();
    assert_eq!(target.resource().effects, [7]);
    assert_eq!(target.resource().draws, [root, child]);
}

#[test]
fn replacement_retains_effects_and_only_discards_owned_members_on_conversion_to_clip() {
    let mut scene = scene();
    let ancestor = scene.add_group(None, Default::default()).unwrap();
    let root = scene
        .add_shape(stroked_square(), Some(ancestor), None, stroke_options())
        .unwrap();
    set_effect(&mut scene, ancestor, 7);
    set_effect(&mut scene, root, 8);
    let mut bundle = Bundle::new(
        Shape::rect([(0.0, 0.0), (9.0, 4.0)]),
        PaintOptions::new().color(Color::TRANSPARENT),
    );
    let options = BundleDrawOptions::new().default_color(Color::BLACK);
    bundle
        .add_bundle(two_squares(), bundle.root(), options)
        .unwrap();
    scene.load_bundle(bundle, 1).unwrap();
    let mut target = surface();
    for _ in 0..2 {
        let replacement = scene
            .replace_with_cached_bundle(root, 1, Default::default())
            .unwrap();
        assert_eq!(replacement, root);
        assert_eq!(
            scene.state.draw_tree.parent_index_unchecked(root),
            Some(ancestor)
        );
        scene.render(&mut target).unwrap();
        assert_eq!(target.resource().effects, [8]);
        assert_eq!(scene.backend.registered_shapes.len(), 4);
    }
    let caller_child = add_square(&mut scene, Some(root));
    let bounds = [(0.0, 0.0), (20.0, 20.0)];
    scene
        .replace_with_clipping_rect(root, bounds, None::<TransformInstance>, true)
        .unwrap();
    assert_eq!(scene.state.draw_tree.children(root), &[caller_child]);
    assert_eq!(scene.backend.registered_shapes, [caller_child]);
    scene.render(&mut target).unwrap();
    assert_eq!(target.resource().effects, [7]);
}
