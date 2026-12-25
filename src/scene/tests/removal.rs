use super::{queue_shape, scene, surface, TestBackend};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    BackdropEffectConfig, BundleDrawOptions, BundleKey, Color, EffectId, GeometryId, NodeId, Shape,
    ShapeDrawOptions, ShapeKey, ShapeMaskEffectConfig, SubtreeEffectConfig,
};
use crate::scene::{DrawCommandError, EffectError, Scene};
use crate::scene_state::{SceneError, SCENE_ROOT};

fn attach_effects(scene: &mut Scene<TestBackend>, node: NodeId) {
    scene
        .set_subtree_effect(
            node,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            node,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            node,
            EffectId(9),
            &[1, 2, 3, 4],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
}

#[test]
fn overlapping_subtree_removals_keep_sibling_effects() {
    let mut scene = scene();
    let mut surface = surface();
    let root = queue_shape(&mut scene, false);
    let removed = queue_shape(&mut scene, true);
    let descendant = scene
        .add_cached_shape(
            ShapeKey(1),
            Some(removed),
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    attach_effects(&mut scene, descendant);
    let second_descendant = scene
        .add_cached_shape(
            ShapeKey(1),
            Some(removed),
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    attach_effects(&mut scene, second_descendant);
    let removed_clip = scene
        .add_clipping_rect(
            [(0.0, 0.0), (16.0, 16.0)],
            Some(root),
            None::<InstanceTransform>,
            true,
        )
        .unwrap();
    let clipped_descendant = scene
        .add_cached_shape(
            ShapeKey(1),
            Some(removed_clip),
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    attach_effects(&mut scene, clipped_descendant);
    let survivor = queue_shape(&mut scene, false);
    attach_effects(&mut scene, survivor);
    scene.render(&mut surface).unwrap();

    let mut removed_ids = Vec::new();
    let removed_roots = [
        descendant,
        removed,
        removed_clip,
        descendant,
        clipped_descendant,
        NodeId(usize::MAX),
        removed,
    ];
    scene.remove_subtrees(removed_roots.iter().copied(), |id| removed_ids.push(id));
    removed_ids.sort_unstable();
    let expected_removed_ids = [
        removed,
        descendant,
        second_descendant,
        removed_clip,
        clipped_descendant,
    ];
    assert_eq!(removed_ids, expected_removed_ids);
    assert_eq!(scene.backend.registered_shapes, [root, survivor]);
    for node in expected_removed_ids {
        assert!(scene.state.draw_tree.get(node.0).is_none());
        assert!(!scene.state.content_captures.contains_key(&node.0));
        assert!(!scene.state.backdrop_effects.contains_key(&node.0));
        assert!(!scene.state.shape_mask_effects.contains_key(&node.0));
    }
    assert_eq!(scene.state.draw_tree.children(0), [root.0, survivor.0]);
    assert!(matches!(
        scene.add_cached_shape(ShapeKey(1), Some(removed), ShapeDrawOptions::new()),
        Err(DrawCommandError::Scene(SceneError::InvalidNodeId(id))) if id == removed
    ));
    scene.remove_subtrees([removed], |_| panic!("removed ID triggered a callback"));
    scene.remove_subtrees([NodeId(usize::MAX)], |_| {
        panic!("missing ID triggered a callback")
    });
    scene.remove_subtrees([], |_| panic!("empty batch triggered a callback"));
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().shape_masks, 1);

    scene.backend.should_fail = true;
    assert!(matches!(
        scene.add_cached_shape(ShapeKey(1), None, ShapeDrawOptions::new()),
        Err(DrawCommandError::Backend(_))
    ));
    assert_eq!(scene.backend.registered_shapes, [root, survivor]);
    scene.backend.should_fail = false;
    let replacement = queue_shape(&mut scene, false);
    assert!(expected_removed_ids.contains(&replacement));
    assert!(!scene.state.content_captures.contains_key(&replacement.0));
    assert!(!scene.state.backdrop_effects.contains_key(&replacement.0));
    assert!(!scene.state.shape_mask_effects.contains_key(&replacement.0));
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().draws.contains(&replacement));
    assert_eq!(surface.resource().shape_masks, 1);

    scene.remove_subtrees([survivor, replacement], |_| {});
    assert!(scene.state.draw_tree.children(root.0).is_empty());
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().draws, [root]);
    assert!(surface.resource().effects.is_empty());
}

#[test]
fn removing_clip_subtrees_and_the_root_preserves_loaded_shapes() {
    let mut scene = scene();
    let mut surface = surface();
    let root = scene
        .add_clipping_rect(
            [(0.0, 0.0), (32.0, 32.0)],
            None,
            None::<InstanceTransform>,
            true,
        )
        .unwrap();
    let clip = scene
        .add_clipping_rect(
            [(0.0, 0.0), (16.0, 16.0)],
            Some(root),
            None::<InstanceTransform>,
            true,
        )
        .unwrap();
    scene
        .load_shape(
            Shape::rect([(0.0, 0.0), (16.0, 16.0)]),
            ShapeKey(1),
            Some(GeometryId(1)),
        )
        .unwrap();
    let child = scene
        .add_cached_shape(
            ShapeKey(1),
            Some(clip),
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    let mut removed_ids = Vec::new();
    scene.remove_subtrees([child], |id| removed_ids.push(id));
    assert_eq!(removed_ids, [child]);
    assert!(scene.state.draw_tree.children(clip.0).is_empty());
    let replacement_child = scene
        .add_cached_shape(
            ShapeKey(1),
            Some(clip),
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    removed_ids.clear();
    scene.remove_subtrees([clip], |id| removed_ids.push(id));
    removed_ids.sort_unstable();
    assert_eq!(removed_ids, [clip, replacement_child]);
    assert!(scene.state.draw_tree.children(root.0).is_empty());
    assert!(scene.backend.registered_shapes.is_empty());
    let remaining_shape = queue_shape(&mut scene, true);
    removed_ids.clear();
    scene.remove_subtrees([remaining_shape, root, remaining_shape, root], |id| {
        removed_ids.push(id)
    });
    removed_ids.sort_unstable();
    assert_eq!(removed_ids, [root, remaining_shape]);
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().draws.is_empty());
    assert!(surface.resource().effects.is_empty());
    assert!(scene.state.is_empty());
    assert!(scene.backend.registered_shapes.is_empty());
    scene.remove_subtrees([root], |_| panic!("empty queue triggered a callback"));
    let rebuilt = scene
        .add_cached_shape(
            ShapeKey(1),
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    assert_ne!(rebuilt, NodeId(SCENE_ROOT));
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().draws, [rebuilt]);
}

#[test]
fn removed_parents_are_rejected_before_resource_and_clip_preparation() {
    let mut scene = scene();
    let root = queue_shape(&mut scene, false);
    let removed = queue_shape(&mut scene, false);
    scene.remove_subtrees([removed], |_| {});
    let bounds = [(0.0, 0.0), (16.0, 16.0)];
    let transform = InstanceTransform::rotation_z_deg(45.0);
    let dirty = scene.dirty_bounds;
    let next_node = scene.state.next_node_id();
    scene.backend.should_fail = true;

    for result in [
        scene.add_shape(
            Shape::rect(bounds),
            Some(removed),
            None,
            ShapeDrawOptions::new(),
        ),
        scene.add_cached_shape(ShapeKey(999), Some(removed), ShapeDrawOptions::new()),
        scene.add_cached_bundle(BundleKey(999), Some(removed), BundleDrawOptions::new()),
        scene.add_clipping_rect(bounds, Some(removed), Some(transform), true),
    ] {
        assert!(matches!(
            result,
            Err(DrawCommandError::Scene(SceneError::InvalidNodeId(id))) if id == removed
        ));
    }

    assert!(matches!(
        scene.add_shape(
            Shape::rect(bounds),
            Some(root),
            None,
            ShapeDrawOptions::new(),
        ),
        Err(DrawCommandError::Backend(_))
    ));
    assert!(matches!(
        scene.add_cached_shape(ShapeKey(999), Some(root), ShapeDrawOptions::new()),
        Err(DrawCommandError::Scene(SceneError::ShapeNotLoaded(
            ShapeKey(999)
        )))
    ));
    assert!(matches!(
        scene.add_cached_bundle(BundleKey(999), Some(root), BundleDrawOptions::new()),
        Err(DrawCommandError::Scene(SceneError::BundleNotLoaded(
            BundleKey(999)
        )))
    ));
    assert!(matches!(
        scene.replace_with_cached_bundle(removed, BundleKey(999), BundleDrawOptions::new()),
        Err(DrawCommandError::Scene(SceneError::NodeNotFound(id))) if id == removed
    ));
    assert!(matches!(
        scene.add_clipping_rect(bounds, Some(root), Some(transform), true),
        Err(DrawCommandError::Scene(
            SceneError::UnsupportedClipRectTransform
        ))
    ));
    assert_eq!(scene.state.next_node_id(), next_node);
    assert!(scene.state.draw_tree.get(removed.0).is_none());
    assert!(scene.state.draw_tree.children(root.0).is_empty());
    assert_eq!(scene.backend.registered_shapes, [root]);
    assert_eq!(scene.dirty_bounds, dirty);
}

#[test]
fn replacements_and_subtree_removals_preserve_surviving_parameters() {
    let mut scene = scene();
    let mut surface = surface();
    queue_shape(&mut scene, false);
    let mut branch = queue_shape(&mut scene, false);
    attach_effects(&mut scene, branch);
    let survivor = queue_shape(&mut scene, false);
    attach_effects(&mut scene, survivor);
    for _ in 0..20 {
        let converted = queue_shape(&mut scene, false);
        attach_effects(&mut scene, converted);
        scene
            .set_subtree_effect(
                survivor,
                EffectId(8),
                &[5; 4],
                &[],
                SubtreeEffectConfig::default(),
            )
            .unwrap();
        scene
            .set_backdrop_effect(
                survivor,
                EffectId(9),
                &[6; 4],
                &[],
                BackdropEffectConfig::default(),
            )
            .unwrap();
        scene
            .set_shape_mask_effect(
                survivor,
                EffectId(7),
                &[7; 4],
                &[],
                ShapeMaskEffectConfig::default(),
            )
            .unwrap();
        scene.remove_subtrees([branch], |_| {});
        scene
            .replace_with_clipping_rect(
                converted,
                [(0.0, 0.0), (16.0, 16.0)],
                None::<InstanceTransform>,
                true,
            )
            .unwrap();
        scene.remove_subtrees([converted], |_| {});
        scene.state.compact_effect_storage();
        let effects = scene.state.node_effects(survivor.0);
        assert_eq!(scene.effect_parameters(&effects.subtree.unwrap()), &[5; 4]);
        assert_eq!(scene.effect_parameters(&effects.backdrop.unwrap()), &[6; 4]);
        assert_eq!(
            scene.effect_parameters(&effects.shape_mask.unwrap()),
            &[7; 4]
        );
        attach_effects(&mut scene, survivor);
        scene.render(&mut surface).unwrap();
        branch = queue_shape(&mut scene, false);
        attach_effects(&mut scene, branch);
        scene.render(&mut surface).unwrap();
        assert_eq!(surface.resource().shape_masks, 2);
    }
}

#[test]
fn reserved_root_rejects_mutation_and_survives_clear_and_cache_release() {
    let mut scene = scene();
    let first = queue_shape(&mut scene, true);
    let second = queue_shape(&mut scene, false);
    for result in [
        scene.add_cached_shape(
            ShapeKey(1),
            Some(NodeId(SCENE_ROOT)),
            ShapeDrawOptions::new(),
        ),
        scene.replace_with_cached_shape(NodeId(SCENE_ROOT), ShapeKey(1), ShapeDrawOptions::new()),
        scene.replace_with_cached_bundle(
            NodeId(SCENE_ROOT),
            BundleKey(999),
            BundleDrawOptions::new(),
        ),
    ] {
        assert!(matches!(
            result,
            Err(DrawCommandError::Scene(SceneError::InvalidNodeId(NodeId(
                SCENE_ROOT
            ))))
        ));
    }
    for result in [
        scene.set_subtree_effect(
            NodeId(SCENE_ROOT),
            EffectId(8),
            &[1; 4],
            &[],
            Default::default(),
        ),
        scene.set_backdrop_effect(
            NodeId(SCENE_ROOT),
            EffectId(9),
            &[1; 4],
            &[],
            Default::default(),
        ),
        scene.set_shape_mask_effect(
            NodeId(SCENE_ROOT),
            EffectId(7),
            &[1; 4],
            &[],
            Default::default(),
        ),
    ] {
        assert!(matches!(
            result,
            Err(EffectError::Scene(SceneError::InvalidNodeId(NodeId(
                SCENE_ROOT
            ))))
        ));
    }
    scene.remove_subtree_effect(NodeId(SCENE_ROOT));
    scene.remove_backdrop_effect(NodeId(SCENE_ROOT));
    scene.remove_shape_mask_effect(NodeId(SCENE_ROOT));
    let mut removed = Vec::new();
    scene.remove_subtrees([NodeId(SCENE_ROOT), second], |id| removed.push(id));
    assert_eq!(removed, [second]);
    let mut target = surface();
    scene.render(&mut target).unwrap();
    assert_eq!(target.resource().draws, [first]);
    assert_eq!(target.resource().effects, [EffectId(7), EffectId(8)]);

    queue_shape(&mut scene, false);
    scene.clear();
    scene.clear_caches();
    assert!(scene.state.is_empty());
    assert!(scene.backend.registered_shapes.is_empty());
    let rebuilt = queue_shape(&mut scene, false);
    assert_ne!(rebuilt, NodeId(SCENE_ROOT));
    scene.render(&mut target).unwrap();
    assert_eq!(target.resource().draws, [rebuilt]);
    assert!(target.resource().effects.is_empty());
}
