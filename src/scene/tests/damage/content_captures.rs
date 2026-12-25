use super::super::{load_fixture_effects, Scene, TestBackend, TestSurface};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    BackdropCaptureArea, BackdropEffectConfig, EffectId, EffectInput, EffectInputSource,
    EffectPass, NodeId, Shape, ShapeDrawOptions, ShapeMaskEffectConfig, SubtreeEffectConfig,
    UnsignedPhysicalRect,
};
use crate::render_backend::render_target::Surface;
use crate::scene_state::SceneStateContext;

fn scene() -> (Scene<TestBackend>, Surface<TestSurface>) {
    let size = (128, 128);
    let mut scene = Scene::from_parts(
        TestBackend {
            size: Some(size),
            ..Default::default()
        },
        SceneStateContext::default(),
    );
    load_fixture_effects(&mut scene);
    let surface = Surface::from_resource(TestSurface::default(), size, true);
    (scene, surface)
}

fn shape(
    scene: &mut Scene<TestBackend>,
    parent: Option<NodeId>,
    bounds: [(f32, f32); 2],
) -> NodeId {
    scene
        .add_shape(
            Shape::rect(bounds),
            parent,
            None,
            ShapeDrawOptions::new().clips_children(false),
        )
        .unwrap()
}

fn attach_subtree_effect(scene: &mut Scene<TestBackend>, node: NodeId, outset: f32) {
    scene
        .set_subtree_effect(
            node,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::new().outset(outset),
        )
        .unwrap();
}

fn rect(min: (u32, u32), max: (u32, u32)) -> Option<UnsignedPhysicalRect> {
    Some(UnsignedPhysicalRect::new(min.into(), max.into()))
}

#[test]
fn child_damage_reaches_capture_output_backdrop_and_another_capture_on_the_same_node() {
    let (mut scene, mut surface) = scene();
    let first = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    let child = shape(&mut scene, Some(first), [(26.0, 26.0), (28.0, 28.0)]);
    attach_subtree_effect(&mut scene, first, 10.0);
    let second = shape(&mut scene, None, [(90.0, 20.0), (100.0, 30.0)]);
    scene
        .set_backdrop_effect(
            second,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect([
                (45.0, 20.0),
                (50.0, 30.0),
            ])),
        )
        .unwrap();
    attach_subtree_effect(&mut scene, second, 5.0);
    scene.render(&mut surface).unwrap();

    scene.remove_subtrees([child], |_| {});
    scene.backend.should_fail = true;
    assert!(scene.render(&mut surface).is_err());
    scene.backend.should_fail = false;
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((10, 10), (105, 50)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

#[test]
fn subtree_effect_updates_clear_old_outputs_and_rejected_updates_preserve_damage() {
    let (mut scene, mut surface) = scene();
    let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    scene.render(&mut surface).unwrap();
    attach_subtree_effect(&mut scene, node, 6.0);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((14, 14), (46, 46)));
    attach_subtree_effect(&mut scene, node, 2.0);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((14, 14), (46, 46)));
    attach_subtree_effect(&mut scene, node, 2.0);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((18, 18), (42, 42)));

    for (params, config) in [
        (&[1, 2, 3][..], SubtreeEffectConfig::default()),
        (&[1, 2, 3, 4][..], SubtreeEffectConfig::new().outset(-1.0)),
    ] {
        assert!(scene
            .set_subtree_effect(node, EffectId(8), params, &[], config)
            .is_err());
        assert_eq!(
            scene.state.content_captures[&node.0]
                .effect
                .unwrap()
                .config
                .left_outset,
            2.0
        );
        scene.render(&mut surface).unwrap();
        assert_eq!(scene.backend.root_scissor, None);
    }
    scene.remove_subtree_effect(node);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((18, 18), (42, 42)));
    scene.remove_subtree_effect(node);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

#[test]
fn shape_mask_effect_changes_clear_the_old_padded_capture_output() {
    for unload in [false, true] {
        let (mut scene, mut surface) = scene();
        let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
        attach_subtree_effect(&mut scene, node, 3.0);
        scene.render(&mut surface).unwrap();
        scene
            .set_shape_mask_effect(
                node,
                EffectId(7),
                &[1, 2, 3, 4],
                &[],
                ShapeMaskEffectConfig::new().outset(4.0),
            )
            .unwrap();
        scene.render(&mut surface).unwrap();
        assert_eq!(scene.backend.root_scissor, rect((12, 12), (48, 48)));
        scene
            .set_shape_mask_effect(
                node,
                EffectId(7),
                &[1, 2, 3, 4],
                &[],
                ShapeMaskEffectConfig::new().outset(1.0),
            )
            .unwrap();
        scene.render(&mut surface).unwrap();
        assert_eq!(scene.backend.root_scissor, rect((12, 12), (48, 48)));
        if unload {
            scene.unload_effect(EffectId(7));
        } else {
            scene.remove_shape_mask_effect(node);
        }
        scene.render(&mut surface).unwrap();
        assert_eq!(scene.backend.root_scissor, rect((15, 15), (45, 45)));
    }
}

#[test]
fn removing_nodes_with_subtree_effects_clears_outputs_and_removes_dependencies_before_id_reuse() {
    let (mut scene, mut surface) = scene();
    let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    attach_subtree_effect(&mut scene, node, 10.0);
    scene.render(&mut surface).unwrap();
    scene.remove_subtrees([node], |_| {});
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((10, 10), (50, 50)));
    assert_eq!(shape(&mut scene, None, [(80.0, 80.0), (90.0, 90.0)]), node);
    scene.render(&mut surface).unwrap();
    shape(&mut scene, None, [(26.0, 26.0), (28.0, 28.0)]);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((26, 26), (28, 28)));
}

#[test]
fn content_capture_transitions_damage_overflowing_descendant_outputs() {
    let (mut scene, mut surface) = scene();
    let parent = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    let child = shape(&mut scene, Some(parent), [(90.0, 90.0), (100.0, 100.0)]);
    attach_subtree_effect(&mut scene, child, 10.0);
    scene.render(&mut surface).unwrap();
    attach_subtree_effect(&mut scene, parent, 10.0);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((10, 10), (110, 110)));
    attach_subtree_effect(&mut scene, parent, 5_000.0);
    assert!(scene.state.content_captures[&parent.0]
        .output_bounds
        .is_none());
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((10, 10), (110, 110)));
    attach_subtree_effect(&mut scene, parent, 10.0);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((10, 10), (110, 110)));
    scene.remove_subtree_effect(parent);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((10, 10), (110, 110)));
}

#[test]
fn replacing_a_node_marks_old_new_and_removed_capture_outputs() {
    let (mut scene, mut surface) = scene();
    let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    let child = shape(&mut scene, Some(node), [(110.0, 110.0), (115.0, 115.0)]);
    attach_subtree_effect(&mut scene, child, 3.0);
    attach_subtree_effect(&mut scene, node, 10.0);
    scene.render(&mut surface).unwrap();
    scene
        .replace_with_shape(
            node,
            Shape::rect([(60.0, 60.0), (80.0, 80.0)]),
            None,
            ShapeDrawOptions::new().clips_children(false),
        )
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((10, 10), (90, 90)));
    scene
        .replace_with_clipping_rect(
            node,
            [(60.0, 60.0), (80.0, 80.0)],
            None::<InstanceTransform>,
            false,
        )
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((50, 50), (118, 118)));
    assert!(surface.resource().draws.contains(&child));
}

#[test]
fn subtree_shader_removal_damages_the_previous_output() {
    for unload in [false, true] {
        let (mut scene, mut surface) = scene();
        let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
        attach_subtree_effect(&mut scene, node, 10.0);
        scene.render(&mut surface).unwrap();
        if unload {
            scene.unload_effect(EffectId(8));
        } else {
            scene
                .load_effect(
                    EffectId(8),
                    &[EffectPass {
                        source: "changed subtree shader",
                        inputs: &[EffectInput {
                            name: "image",
                            source: EffectInputSource::Content,
                        }],
                    }],
                )
                .unwrap();
        }
        scene.render(&mut surface).unwrap();
        assert_eq!(scene.backend.root_scissor, rect((10, 10), (50, 50)));
    }
}

#[test]
fn redrawing_subtree_padding_restores_a_nested_backdrop_source() {
    let (mut scene, mut surface) = scene();
    let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    attach_subtree_effect(&mut scene, node, 10.0);
    let child = shape(&mut scene, Some(node), [(26.0, 26.0), (28.0, 28.0)]);
    scene
        .set_backdrop_effect(
            child,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect([
                (70.0, 70.0),
                (80.0, 80.0),
            ])),
        )
        .unwrap();
    let overlay = shape(&mut scene, None, [(12.0, 25.0), (13.0, 26.0)]);
    scene.render(&mut surface).unwrap();
    scene.remove_subtrees([overlay], |_| {});
    scene.render(&mut surface).unwrap();
    let damage = scene.backend.root_scissor.unwrap();
    assert!(damage.contains_box(&rect((70, 70), (80, 80)).unwrap()));
}

#[test]
fn viewport_changes_refresh_capture_input_and_full_resolution_output() {
    let (mut scene, mut surface) = scene();
    let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    scene
        .set_subtree_effect(
            node,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::new().outset(5.0).downsample(0.25),
        )
        .unwrap();
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((20, 20), (40, 40))
    );
    scene.render(&mut surface).unwrap();
    scene.change_scale_factor(1.5).unwrap();
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((30, 30), (60, 60))
    );
    surface.resize((192, 192));
    scene.render(&mut surface).unwrap();
    let child = shape(&mut scene, Some(node), [(30.0, 30.0), (32.0, 32.0)]);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((22, 22), (68, 68)));
    scene.remove_subtrees([child], |_| {});
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((22, 22), (68, 68)));
}

#[test]
fn cached_content_inputs_follow_masks_replacements_and_viewport_clipping() {
    let (mut scene, mut surface) = scene();
    let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    attach_subtree_effect(&mut scene, node, 2.0);
    scene
        .set_shape_mask_effect(
            node,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::new().outset(4.0),
        )
        .unwrap();
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((15, 15), (45, 45))
    );
    scene.render(&mut surface).unwrap();
    scene
        .replace_with_shape(
            node,
            Shape::rect([(30.0, 30.0), (50.0, 50.0)]),
            None,
            ShapeDrawOptions::new().clips_children(false),
        )
        .unwrap();
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((25, 25), (55, 55))
    );
    scene.resize((40, 40));
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((25, 25), (40, 40))
    );
    scene.change_scale_factor(2.0).unwrap();
    assert!(scene.state.content_captures[&node.0].input_bounds.is_none());
    assert!(scene.state.content_captures[&node.0]
        .output_bounds
        .is_some());
    scene.resize((128, 128));
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((51, 51), (109, 109))
    );
    scene.render(&mut surface).unwrap();
    scene.remove_shape_mask_effect(node);
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((60, 60), (100, 100))
    );
    scene.render(&mut surface).unwrap();
}

#[test]
fn offscreen_subtree_redraws_and_clears_its_visible_padding() {
    let (mut scene, mut surface) = scene();
    let node = shape(&mut scene, None, [(-8.0, 20.0), (-2.0, 30.0)]);
    scene.render(&mut surface).unwrap();
    attach_subtree_effect(&mut scene, node, 6.0);
    let visible_output = rect((0, 14), (4, 36));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, visible_output);
    shape(&mut scene, None, [(1.0, 24.0), (2.0, 25.0)]);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, visible_output);
    scene.remove_subtrees([node], |_| {});
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, visible_output);
}

#[test]
fn shape_mask_effect_changes_refresh_capture_damage_when_allocation_is_skipped_or_restored() {
    let (mut scene, mut surface) = scene();
    let node = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    scene
        .set_subtree_effect(
            node,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::new().outsets(0.0, 0.0, 240.0, 0.0),
        )
        .unwrap();
    scene.render(&mut surface).unwrap();
    scene
        .set_shape_mask_effect(
            node,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::new().outset(71.0),
        )
        .unwrap();
    assert!(scene.state.content_captures[&node.0]
        .output_bounds
        .is_none());
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((0, 0), (112, 112))
    );
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((0, 0), (128, 112)));
    scene.unload_effect(EffectId(7));
    assert!(scene.state.content_captures[&node.0]
        .output_bounds
        .is_some());
    assert_eq!(
        scene.state.content_captures[&node.0].input_bounds,
        rect((20, 20), (40, 40))
    );
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((0, 0), (128, 112)));
}

#[test]
fn changing_ancestor_clipping_damages_descendant_capture_outputs() {
    let (mut scene, mut surface) = scene();
    let parent = shape(&mut scene, None, [(20.0, 20.0), (40.0, 40.0)]);
    let child = shape(&mut scene, Some(parent), [(90.0, 90.0), (100.0, 100.0)]);
    attach_subtree_effect(&mut scene, child, 10.0);
    scene.render(&mut surface).unwrap();
    scene
        .replace_with_shape(
            parent,
            Shape::rect([(20.0, 20.0), (40.0, 40.0)]),
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((20, 20), (110, 110)));
}
