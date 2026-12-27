use super::{path_with_nan_positions, scene, surface, Scene, TestBackend};
use crate::commands::RenderOperation;
use crate::core::{
    BackdropEffectConfig, BlendMode, Bundle, BundleDrawOptions, BundleError, BundleKey,
    BundleNodeId, CachedShapeHandle, Color, DrawMode, EffectId, GeometryId, NodeId, Shape,
    ShapeDrawOptions, ShapeKey, ShapeMaskEffectConfig, StrokeGeometryOptions, SubtreeEffectConfig,
    TransformInstance, UnsignedPhysicalRect,
};
use crate::scene::DrawCommandError;
use crate::scene_state::effects::EffectConfig;
use crate::scene_state::{SceneError, SceneStateContext};
use std::sync::{Arc, Barrier};
use std::thread;

enum ReplacedBundleNode {
    Shape,
    Group,
    Root,
}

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

fn bundle_with_shape(
    shape: Shape,
    geometry_id: Option<GeometryId>,
    options: ShapeDrawOptions,
) -> (Bundle, BundleNodeId) {
    let bounds = shape.local_bounds();
    let mut bundle = Bundle::new_with_bounds((bounds.max.x.max(0.0), bounds.max.y.max(0.0)));
    let member = bundle
        .add_shape(shape, bundle.root(), geometry_id, options)
        .unwrap();
    (bundle, member)
}

fn two_squares() -> Bundle {
    let mut bundle = Bundle::new_with_bounds((9.0, 4.0));
    for x in [0.0, 5.0] {
        let options = ShapeDrawOptions::new().transform(TransformInstance::translation(x, 0.0));
        bundle
            .add_shape(square(), bundle.root(), None, options)
            .unwrap();
    }
    bundle
}

fn place_bundle(scene: &mut Scene<TestBackend>, key: BundleKey) -> NodeId {
    scene
        .add_cached_bundle(
            key,
            None,
            BundleDrawOptions::new().default_color(Color::BLACK),
        )
        .unwrap()
}

fn render_draws<const COUNT: usize>(scene: &mut Scene<TestBackend>) -> [NodeId; COUNT] {
    let mut target = surface();
    scene.render(&mut target).unwrap();
    let draws = target.resource().draws.as_slice();
    assert_eq!(draws.len(), COUNT, "draws: {draws:?}");
    draws.try_into().unwrap()
}

fn cached_shape(scene: &Scene<TestBackend>, id: NodeId) -> &CachedShapeHandle {
    scene.state.shape(id.0).unwrap().cached_shape()
}

fn fill_color(scene: &Scene<TestBackend>, id: NodeId) -> Color {
    let node = scene.state.draw_tree.get_unchecked(id.0);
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

fn add_square(scene: &mut Scene<TestBackend>, parent: Option<NodeId>) -> NodeId {
    let options = ShapeDrawOptions::new().color(Color::WHITE);
    scene.add_shape(square(), parent, None, options).unwrap()
}

fn set_effect(scene: &mut Scene<TestBackend>, root: NodeId, effect: EffectId) {
    scene
        .set_subtree_effect(root, effect, &[1, 2, 3, 4], &[], Default::default())
        .unwrap();
}

#[test]
fn bundle_rejects_missing_stroke_geometry_before_insertion() {
    let mut bundle = Bundle::new_with_bounds((4.0, 4.0));
    let root = bundle.root();
    assert!(matches!(
        bundle.add_shape(square(), root, None, stroke_options()),
        Err(BundleError::MissingStrokeGeometry)
    ));
    assert!(bundle.tree.children(root.0).is_empty());
}

#[test]
fn concurrent_clones_share_unkeyed_geometry_but_keep_their_own_paint() {
    let (mut icon, face) = bundle_with_shape(stroked_square(), None, ShapeDrawOptions::new());
    icon.set_color(face, Color::BLACK).unwrap();
    let mut selected = icon.clone();
    selected.set_color(face, Color::WHITE).unwrap();
    selected
        .set_transform(face, Some(TransformInstance::translation(5.0, 0.0)))
        .unwrap();

    let start = Barrier::new(2);
    let load = |scene: &mut Scene<TestBackend>, bundle: Bundle, color, x| {
        start.wait();
        scene.load_bundle(bundle, BundleKey(1)).unwrap();
        place_bundle(scene, BundleKey(1));
        scene.unload_bundle(BundleKey(1));
        let [id] = render_draws(scene);
        assert_eq!(fill_color(scene, id), color);
        let node = scene.state.draw_tree.get_unchecked(id.0);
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
    let mut icon = Bundle::new_with_bounds((8.0, 8.0));
    let clip = icon
        .add_clipping_rect([(0.0, 0.0), (8.0, 8.0)], icon.root(), None, true)
        .unwrap();
    icon.add_shape(
        stroked_square(),
        clip,
        Some(GeometryId(100)),
        Default::default(),
    )
    .unwrap();
    let mut loader = scene();
    loader.load_bundle(&icon, BundleKey(1)).unwrap();
    place_bundle(&mut loader, BundleKey(1));
    let [original] = render_draws(&mut loader);

    let mut populated = scene();
    populated
        .load_shape(stroked_square(), ShapeKey(1), Some(GeometryId(100)))
        .unwrap();
    let existing = populated.state.loaded_shape(ShapeKey(1)).unwrap();
    let load = |mut scene: Scene<TestBackend>, expected: &CachedShapeHandle| {
        let mut edited = icon.clone();
        // Visit one new shape before the original and one after it.
        for parent in [edited.root(), clip] {
            edited
                .add_shape(
                    stroked_square(),
                    parent,
                    Some(GeometryId(100)),
                    Default::default(),
                )
                .unwrap();
        }
        scene.load_bundle(edited, BundleKey(10)).unwrap();
        for key in [ShapeKey(10), ShapeKey(100)] {
            assert!(matches!(
                scene.state.loaded_shape(key),
                Err(SceneError::ShapeNotLoaded(_))
            ));
        }
        place_bundle(&mut scene, BundleKey(10));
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
fn deeply_nested_bundles_load_place_and_release() {
    let mut bundle = two_squares();
    for _ in 0..4096 {
        let mut parent = Bundle::new_with_bounds((9.0, 4.0));
        parent
            .add_bundle(bundle, parent.root(), Default::default())
            .unwrap();
        bundle = parent;
    }
    let mut scene = scene();
    scene.load_bundle(&bundle, BundleKey(1)).unwrap();
    drop(bundle.clone());
    drop(bundle);
    let root = place_bundle(&mut scene, BundleKey(1));
    scene.unload_bundle(BundleKey(1));
    render_draws::<2>(&mut scene);
    scene.remove_subtrees([root], |_| {});
    assert!(scene.backend.registered_shapes.is_empty());
}

#[test]
fn failed_loads_preserve_the_previous_snapshot() {
    let mut scene = scene();
    scene.load_bundle(two_squares(), BundleKey(1)).unwrap();
    let snapshot = scene.state.loaded_bundle(BundleKey(1)).unwrap();
    let mut reject = |bundle| {
        let error = scene.load_bundle(bundle, BundleKey(1)).unwrap_err();
        let retained = scene.state.loaded_bundle(BundleKey(1)).unwrap();
        assert!(Arc::ptr_eq(&snapshot, &retained));
        error
    };
    let (bundle, _) = bundle_with_shape(
        Shape::path(path_with_nan_positions()),
        None,
        ShapeDrawOptions::new(),
    );
    assert!(matches!(reject(bundle), SceneError::Tessellation(_)));
    let mut bundle = Bundle::new_with_bounds((4.0, 4.0));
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
    assert!(scene.state.is_empty());
    assert!(scene.backend.registered_shapes.is_empty());
}

#[test]
fn nested_snapshots_retain_geometry_and_inherit_each_placements_fill() {
    let context = SceneStateContext::default();
    let mut loader = Scene::from_parts(TestBackend::default(), context.clone());
    let mut scene = Scene::from_parts(TestBackend::default(), context.clone());
    loader
        .load_shape(square(), ShapeKey(7), Some(GeometryId(100)))
        .unwrap();
    let original = loader.state.loaded_shape(ShapeKey(7)).unwrap();
    let (icon, _) = bundle_with_shape(square(), Some(GeometryId(100)), ShapeDrawOptions::new());
    loader.load_bundle(&icon, BundleKey(7)).unwrap();

    let mut row = Bundle::new_with_bounds((9.0, 4.0));
    row.add_bundle(icon.clone(), row.root(), Default::default())
        .unwrap();
    let offset = BundleDrawOptions::new().transform(TransformInstance::translation(5.0, 0.0));
    let highlighted = row.add_bundle(icon, row.root(), offset).unwrap();
    row.set_color(highlighted, Color::WHITE).unwrap();
    loader.load_bundle(row, BundleKey(8)).unwrap();
    loader
        .load_shape(stroked_square(), ShapeKey(7), None)
        .unwrap();
    loader
        .load_bundle(
            bundle_with_shape(stroked_square(), None, ShapeDrawOptions::new()).0,
            BundleKey(7),
        )
        .unwrap();
    loader.unload_bundle(BundleKey(7));
    loader.unload_shape(ShapeKey(7));
    drop(loader);
    context.clear_caches();

    let blue = Color::rgb(0, 0, 255);
    for (y, color) in [(1.0, Color::BLACK), (12.0, blue)] {
        let transform =
            TransformInstance::scale(2.0, 2.0).then(&TransformInstance::translation(2.0, y));
        let options = BundleDrawOptions::new()
            .default_color(color)
            .transform(transform);
        scene
            .add_cached_bundle(BundleKey(8), None, options)
            .unwrap();
    }
    scene.unload_bundle(BundleKey(8));
    let expected = [
        ((2.0, 1.0), Color::BLACK),
        ((12.0, 1.0), Color::WHITE),
        ((2.0, 12.0), blue),
        ((12.0, 12.0), Color::WHITE),
    ];
    for (id, (position, color)) in render_draws::<4>(&mut scene).into_iter().zip(expected) {
        let node = scene.state.draw_tree.get_unchecked(id.0);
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
    let (mut bundle, stroke) = bundle_with_shape(stroked_square(), None, stroke_options());
    assert!(matches!(
        bundle.add_shape(square(), stroke, None, Default::default()),
        Err(BundleError::StrokeDrawMustBeLeaf(id)) if id == stroke
    ));
}

#[test]
fn placement_compositing_uses_the_root_and_preserves_child_compositing() {
    let (mut bundle, face) =
        bundle_with_shape(square(), None, ShapeDrawOptions::new().color(Color::WHITE));
    bundle
        .add_shape(
            Shape::rect([(1.0, 1.0), (3.0, 3.0)]),
            face,
            None,
            ShapeDrawOptions::new()
                .blend_mode(BlendMode::Screen)
                .transform(TransformInstance::translation(0.5, 0.5)),
        )
        .unwrap();
    let mut scene = scene();
    scene.load_bundle(bundle, BundleKey(1)).unwrap();
    let blue = Color::rgb(0, 0, 255);
    let placement =
        TransformInstance::scale(2.0, 2.0).then(&TransformInstance::translation(5.0, 7.0));
    let bundle_root = scene
        .add_cached_bundle(
            BundleKey(1),
            None,
            BundleDrawOptions::new()
                .default_color(blue)
                .transform(placement)
                .blend_mode(BlendMode::Multiply)
                .clips_children(false),
        )
        .unwrap();
    let [rendered_bundle_root, rendered_face, child] = render_draws(&mut scene);
    assert_eq!(rendered_bundle_root, bundle_root);
    assert_eq!(
        scene.state.draw_tree.children(bundle_root.0),
        &[rendered_face.0]
    );
    assert_eq!(scene.state.draw_tree.children(rendered_face.0), &[child.0]);
    assert_eq!(fill_color(&scene, rendered_face), Color::WHITE);
    assert_eq!(fill_color(&scene, child), blue);
    assert!(!scene
        .state
        .draw_tree
        .get_unchecked(bundle_root.0)
        .clips_children());
    assert!(scene
        .state
        .draw_tree
        .get_unchecked(rendered_face.0)
        .clips_children());
    let node = scene.state.draw_tree.get_unchecked(child.0);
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
fn bundle_bounds_preserve_leading_space_and_capture_independent_subroots() {
    let mut bundle = Bundle::new_with_bounds((0.0, 0.0));
    for (bounds, color) in [
        ([(20.0, 10.0), (120.0, 40.0)], Color::WHITE),
        ([(40.0, 50.0), (80.0, 80.0)], Color::BLACK),
    ] {
        bundle
            .add_shape(
                Shape::rect(bounds),
                bundle.root(),
                None,
                ShapeDrawOptions::new().color(color),
            )
            .unwrap();
    }
    bundle.set_bounds((120.0, 80.0));
    let mut scene = scene();
    scene.load_bundle(&bundle, BundleKey(1)).unwrap();
    let bundle_root = scene
        .add_cached_bundle(
            BundleKey(1),
            None,
            BundleDrawOptions::new().transform(TransformInstance::translation(3.0, 4.0)),
        )
        .unwrap();
    let children = scene.state.draw_tree.children(bundle_root.0).to_vec();
    assert_eq!(children.len(), 2);
    assert_eq!(
        cached_shape(&scene, bundle_root).fill_local_bounds(),
        [(0.0, 0.0), (120.0, 80.0)]
    );
    assert_eq!(fill_color(&scene, bundle_root), Color::TRANSPARENT);
    assert_eq!(
        cached_shape(&scene, NodeId(children[0])).fill_local_bounds(),
        [(20.0, 10.0), (120.0, 40.0)]
    );
    assert_eq!(
        scene
            .state
            .draw_tree
            .get_unchecked(children[0])
            .logical_screen_bounds()
            .min,
        (23.0, 14.0).into()
    );
    set_effect(&mut scene, NodeId(children[0]), EffectId(8));
    set_effect(&mut scene, NodeId(children[1]), EffectId(9));
    set_effect(&mut scene, bundle_root, EffectId(7));
    let mut target = surface();
    target.resize((160, 100));
    scene.render(&mut target).unwrap();
    assert_eq!(
        target.resource().effects,
        [EffectId(8), EffectId(9), EffectId(7)]
    );
    let input = scene.state.content_captures[&bundle_root.0]
        .input_bounds
        .unwrap();
    assert_eq!(
        input,
        UnsignedPhysicalRect::new((3, 4).into(), (123, 84).into())
    );
    bundle.set_bounds((140.0, 90.0));
    scene.load_bundle(bundle, BundleKey(1)).unwrap();
    assert_eq!(
        cached_shape(&scene, bundle_root).fill_local_bounds(),
        [(0.0, 0.0), (120.0, 80.0)]
    );
}

#[test]
fn placement_clipping_controls_overflow_without_changing_artwork_coordinates() {
    let mut bundle = Bundle::new_with_bounds((12.0, 8.0));
    for bounds in [[(-4.0, 0.0), (-1.0, 3.0)], [(20.0, 0.0), (24.0, 3.0)]] {
        bundle
            .add_shape(
                Shape::rect(bounds),
                bundle.root(),
                None,
                ShapeDrawOptions::new().color(Color::WHITE),
            )
            .unwrap();
    }
    let mut scene = scene();
    scene.load_bundle(bundle, BundleKey(1)).unwrap();
    let placement = TransformInstance::translation(5.0, 5.0);
    let bundle_root = scene
        .add_cached_bundle(
            BundleKey(1),
            None,
            BundleDrawOptions::new().transform(placement),
        )
        .unwrap();
    assert!(!scene
        .state
        .draw_tree
        .get_unchecked(bundle_root.0)
        .clips_children());
    let [left, right] = render_draws(&mut scene);
    assert_eq!(
        cached_shape(&scene, left).fill_local_bounds(),
        [(-4.0, 0.0), (-1.0, 3.0)]
    );
    assert_eq!(
        cached_shape(&scene, right).fill_local_bounds(),
        [(20.0, 0.0), (24.0, 3.0)]
    );
    scene.clear();
    let bundle_root = scene
        .add_cached_bundle(
            BundleKey(1),
            None,
            BundleDrawOptions::new()
                .transform(placement)
                .clips_children(true),
        )
        .unwrap();
    assert!(scene
        .state
        .draw_tree
        .get_unchecked(bundle_root.0)
        .clips_children());
    let mut target = surface();
    scene.render(&mut target).unwrap();
    let damage = UnsignedPhysicalRect::from_size(scene.state.viewport().physical_size.into());
    let scissors: Vec<_> = scene
        .planner
        .plan(&scene.state, 4096, Some(damage))
        .filter_map(|command| {
            matches!(command.operation, RenderOperation::DrawShape(_))
                .then_some(command.clip.scissor)
        })
        .collect();
    assert_eq!(
        scissors,
        [UnsignedPhysicalRect::new((5, 5).into(), (17, 13).into()); 2]
    );
}

#[test]
fn removing_a_bundle_does_not_leave_its_default_fill_for_later_shapes() {
    let mut scene = scene();
    scene.load_bundle(two_squares(), BundleKey(1)).unwrap();
    let bundle_root = place_bundle(&mut scene, BundleKey(1));
    let sibling = add_square(&mut scene, None);
    scene.remove_subtrees([bundle_root, sibling], |_| {});
    let shape = scene
        .add_shape(square(), None, None, ShapeDrawOptions::new())
        .unwrap();
    render_draws::<0>(&mut scene);
    assert!(scene.state.shape(shape.0).unwrap().fill.is_none());
}

#[test]
fn bundle_replacement_keeps_the_rectangle_and_its_sibling_order() {
    let mut scene = scene();
    scene.load_bundle(two_squares(), BundleKey(1)).unwrap();
    let first = add_square(&mut scene, None);
    let root = scene
        .add_clipping_rect(
            [(0.0, 0.0), (8.0, 8.0)],
            None,
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let last = add_square(&mut scene, None);
    for color in [Color::BLACK, Color::WHITE] {
        let options = BundleDrawOptions::new().default_color(color);
        assert_eq!(
            scene
                .replace_with_cached_bundle(root, BundleKey(1), options)
                .unwrap(),
            root
        );
        assert_eq!(scene.state.draw_tree.children(0), [first.0, root.0, last.0]);
        assert_eq!(fill_color(&scene, root), Color::TRANSPARENT);
        let [before, left, right, after] = render_draws(&mut scene);
        assert_eq!([before, after], [first, last]);
        assert_eq!([left, right].map(|id| fill_color(&scene, id)), [color; 2]);
    }
    let mut removed = Vec::new();
    scene.remove_subtrees([root], |id| removed.push(id));
    assert_eq!(removed.len(), 3);
    assert!(removed.contains(&root));
    assert_eq!(render_draws(&mut scene), [first, last]);
}

#[test]
fn failed_replacements_preserve_the_bundle_root_and_its_effects() {
    for failed_offset in 0..3 {
        let mut scene = scene();
        scene.load_bundle(two_squares(), BundleKey(1)).unwrap();
        let bundle_root = place_bundle(&mut scene, BundleKey(1));
        let children = scene.state.draw_tree.children(bundle_root.0).to_vec();
        set_effect(&mut scene, NodeId(children[0]), EffectId(8));
        set_effect(&mut scene, bundle_root, EffectId(7));
        let mut target = surface();
        scene.render(&mut target).unwrap();
        let registrations = scene.backend.registered_shapes.clone();
        scene.backend.registration_failure = Some(match failed_offset {
            0 => bundle_root,
            _ => NodeId(scene.state.next_node_id() + failed_offset - 1),
        });
        assert!(matches!(
            scene.replace_with_cached_bundle(bundle_root, BundleKey(1), Default::default()),
            Err(DrawCommandError::Backend(_))
        ));
        assert_eq!(scene.state.draw_tree.children(bundle_root.0), children);
        assert_eq!(scene.backend.registered_shapes, registrations);
        assert!(scene.dirty_bounds.is_none());
        scene.backend.registration_failure = None;
        scene.clear_caches();
        scene.render(&mut target).unwrap();
        assert_eq!(target.resource().effects, [EffectId(8), EffectId(7)]);
        assert_eq!(fill_color(&scene, NodeId(children[0])), Color::BLACK);
        scene
            .replace_with_shape(bundle_root, square(), None, Default::default())
            .unwrap();
        scene.render(&mut target).unwrap();
        assert!(scene.state.shape(bundle_root.0).unwrap().fill.is_none());
    }
}

#[test]
fn replacing_a_bundle_with_a_stroke_discards_its_generated_members() {
    let mut scene = scene();
    scene.load_bundle(two_squares(), BundleKey(1)).unwrap();
    let root = place_bundle(&mut scene, BundleKey(1));
    scene
        .replace_with_shape(root, stroked_square(), None, stroke_options())
        .unwrap();
    assert!(scene.state.draw_tree.children(root.0).is_empty());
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
    let mut bundle = Bundle::new_with_bounds((8.0, 8.0));
    let removed = add_member(&mut bundle, square(), Color::rgb(255, 0, 0));
    add_member(&mut bundle, square(), Color::WHITE);
    let mut scene = scene();
    scene.load_bundle(&bundle, BundleKey(1)).unwrap();
    assert!(matches!(
        bundle.remove_subtree(bundle.root()),
        Err(BundleError::CannotRemoveRoot)
    ));
    bundle.remove_subtree(removed).unwrap();
    let bounds = [(0.0, 0.0), (6.0, 3.0)];
    let replacement = add_member(&mut bundle, Shape::rect(bounds), Color::BLACK);
    assert_eq!(replacement, removed);
    scene.load_bundle(bundle, BundleKey(1)).unwrap();
    place_bundle(&mut scene, BundleKey(1));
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
    let (mut bundle, _) = bundle_with_shape(square(), None, ShapeDrawOptions::new());
    bundle
        .add_shape(square(), bundle.root(), None, Default::default())
        .unwrap();
    bundle
        .add_clipping_rect([(0.0, 0.0), (8.0, 8.0)], bundle.root(), None, true)
        .unwrap();
    scene.load_bundle(bundle, BundleKey(1)).unwrap();
    let root = add_square(&mut scene, None);
    let child = add_square(&mut scene, Some(root));
    set_effect(&mut scene, root, EffectId(7));
    let mut target = surface();
    scene.render(&mut target).unwrap();
    scene.backend.registration_failure = Some(NodeId(scene.state.next_node_id() + 1));
    assert!(matches!(
        scene.replace_with_cached_bundle(root, BundleKey(1), Default::default()),
        Err(DrawCommandError::Backend(_))
    ));
    scene.backend.registration_failure = None;
    let rotated = BundleDrawOptions::new().transform(TransformInstance::rotation_z_deg(30.0));
    for result in [
        scene.add_cached_bundle(BundleKey(1), Some(root), rotated.clone()),
        scene.replace_with_cached_bundle(root, BundleKey(1), rotated),
    ] {
        assert!(matches!(
            result,
            Err(DrawCommandError::Scene(
                SceneError::UnsupportedClipRectTransform
            ))
        ));
    }
    assert_eq!(scene.state.draw_tree.children(root.0), &[child.0]);
    assert_eq!(scene.backend.registered_shapes, [root, child]);
    assert!(scene.dirty_bounds.is_none());
    assert_eq!(scene.state.content_captures.len(), 1);
    scene.clear_caches();
    scene.render(&mut target).unwrap();
    assert_eq!(target.resource().effects, [EffectId(7)]);
    assert_eq!(target.resource().draws, [root, child]);
}

#[test]
fn replacement_discards_old_effects_and_keeps_ancestor_effects() {
    let mut scene = scene();
    let ancestor = scene.add_group(None, Default::default()).unwrap();
    let root = scene
        .add_shape(stroked_square(), Some(ancestor), None, stroke_options())
        .unwrap();
    set_effect(&mut scene, ancestor, EffectId(7));
    set_effect(&mut scene, root, EffectId(8));
    let mut bundle = Bundle::new_with_bounds((9.0, 4.0));
    let options = BundleDrawOptions::new().default_color(Color::BLACK);
    bundle
        .add_bundle(two_squares(), bundle.root(), options)
        .unwrap();
    scene.load_bundle(bundle, BundleKey(1)).unwrap();
    let mut target = surface();
    for _ in 0..2 {
        let replacement = scene
            .replace_with_cached_bundle(root, BundleKey(1), Default::default())
            .unwrap();
        assert_eq!(replacement, root);
        assert_eq!(
            scene.state.draw_tree.parent_index_unchecked(root.0),
            Some(ancestor.0)
        );
        scene.render(&mut target).unwrap();
        assert_eq!(target.resource().effects, [EffectId(7)]);
        assert_eq!(scene.backend.registered_shapes.len(), 4);
    }
    let bounds = [(0.0, 0.0), (20.0, 20.0)];
    scene
        .replace_with_clipping_rect(root, bounds, None::<TransformInstance>, true)
        .unwrap();
    assert!(scene.state.draw_tree.children(root.0).is_empty());
    assert!(scene.backend.registered_shapes.is_empty());
}

#[test]
fn bundle_replacement_validates_only_the_inherited_mask_and_restores_its_source() {
    let mut scene = scene();
    scene.load_bundle(two_squares(), BundleKey(1)).unwrap();
    let ancestor = scene.add_group(None, Default::default()).unwrap();
    let root = add_square(&mut scene, Some(ancestor));
    let child = add_square(&mut scene, Some(root));
    let mask = EffectConfig::ShapeMask(ShapeMaskEffectConfig::default());
    let backdrop = EffectConfig::Backdrop(BackdropEffectConfig::default());
    for config in [mask, backdrop] {
        scene
            .set_effect(root, EffectId(8), &[1, 2, 3, 4], &[], config)
            .unwrap();
        scene
            .set_effect(ancestor, EffectId(7), &[1, 2, 3, 4], &[], config)
            .unwrap();
    }
    scene
        .set_shape_mask_effect(
            ancestor,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::new().outset(f32::MAX),
        )
        .unwrap();
    let mut target = surface();
    scene.render(&mut target).unwrap();
    assert!(matches!(
        scene.replace_with_cached_bundle(root, BundleKey(1), Default::default()),
        Err(DrawCommandError::Scene(SceneError::InvalidShapeMaskEffectBounds(id))) if id == root
    ));
    assert_eq!(scene.state.draw_tree.children(root.0), [child.0]);
    assert!(scene.dirty_bounds.is_none());
    for config in [mask, backdrop] {
        let effect = scene.state.node_effects(root.0).get(config.kind()).unwrap();
        assert_eq!(effect.instance.effect_id, EffectId(8));
        assert_eq!(effect.source_group_id, None);
    }
    scene
        .set_effect(ancestor, EffectId(7), &[1, 2, 3, 4], &[], mask)
        .unwrap();
    scene
        .replace_with_cached_bundle(root, BundleKey(1), Default::default())
        .unwrap();
    scene.render(&mut target).unwrap();
    for config in [mask, backdrop] {
        let effect = scene.state.node_effects(root.0).get(config.kind()).unwrap();
        assert_eq!(effect.instance.effect_id, EffectId(7));
        assert_eq!(effect.source_group_id, Some(ancestor.0));
        assert_eq!(scene.effect_parameters(&effect), &[1, 2, 3, 4]);
    }
    scene.remove_shape_mask_effect(ancestor);
    scene.remove_backdrop_effect(ancestor);
    assert!(scene.state.node_effects(root.0).iter().next().is_none());
}

#[test]
fn replacement_destroys_all_effect_attachments_on_removed_bundle_nodes() {
    for replaced_node in [
        ReplacedBundleNode::Shape,
        ReplacedBundleNode::Group,
        ReplacedBundleNode::Root,
    ] {
        let mut scene = scene();
        scene.load_bundle(two_squares(), BundleKey(1)).unwrap();
        let old_node = match replaced_node {
            ReplacedBundleNode::Shape => add_square(&mut scene, None),
            ReplacedBundleNode::Group => scene.add_group(None, Default::default()).unwrap(),
            ReplacedBundleNode::Root => place_bundle(&mut scene, BundleKey(1)),
        };
        let child = match replaced_node {
            ReplacedBundleNode::Root => NodeId(scene.state.draw_tree.children(old_node.0)[0]),
            _ => add_square(&mut scene, Some(old_node)),
        };
        for node in [old_node, child] {
            for config in [
                EffectConfig::Subtree(SubtreeEffectConfig::default()),
                EffectConfig::Backdrop(BackdropEffectConfig::default()),
                EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
            ] {
                scene
                    .set_effect(node, EffectId(7), &[1, 2, 3, 4], &[], config)
                    .unwrap();
            }
        }
        let replacement = scene
            .replace_with_cached_bundle(
                old_node,
                BundleKey(1),
                BundleDrawOptions::new().default_color(Color::BLACK),
            )
            .unwrap();
        assert!(scene.state.draw_tree.get(child.0).is_none());
        assert_eq!(replacement, old_node);
        for (node, _) in scene.state.draw_tree.iter() {
            assert!(scene.state.node_effects(node).iter().next().is_none());
        }
        assert!(scene
            .state
            .content_captures
            .values()
            .all(|capture| capture.effect.is_none()));
        assert!(scene.state.backdrop_effects.is_empty());
        assert!(scene.state.shape_mask_effects.is_empty());
        let mut target = surface();
        scene.render(&mut target).unwrap();
        assert_eq!(target.resource().draws.len(), 2);
        assert!(target.resource().effects.is_empty());
        assert_eq!(target.resource().shape_masks, 0);
    }
}
