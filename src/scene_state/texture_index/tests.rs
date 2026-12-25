use super::{TextureIndex, TextureUpdateTarget};
use crate::core::{
    BackdropEffectConfig, EffectId, GeometryId, Shape, ShapeDrawOptions, ShapeMaskEffectConfig,
    TextureId, Viewport,
};
use crate::scene_state::effects::EffectAttachmentKind;
use crate::scene_state::types::{CachedShapeDrawData, DrawTreeNode};
use crate::scene_state::{SceneState, SceneStateContext};
use ahash::HashSet;

impl SceneState {
    pub(crate) fn assert_effect_texture_users(
        &self,
        texture_id: TextureId,
        kind: EffectAttachmentKind,
        nodes: &[usize],
    ) {
        let expected = nodes
            .iter()
            .map(|&node_id| TextureUpdateTarget::EffectOutput { node_id, kind });
        let actual = self
            .texture_index
            .uses(texture_id)
            .filter(|usage| matches!(usage, TextureUpdateTarget::EffectOutput { .. }));
        assert_eq!(actual.collect::<HashSet<_>>(), expected.collect());
    }
}

fn scene() -> SceneState {
    SceneState::new(
        SceneStateContext::default(),
        Viewport {
            physical_size: (32, 32),
            scale_factor: 1.0,
        },
    )
}

fn shape(scene: &mut SceneState, options: ShapeDrawOptions) -> DrawTreeNode {
    let cached_shape = scene
        .tessellate(
            &Shape::rect([(0.0, 0.0), (16.0, 16.0)]),
            Some(GeometryId(1)),
        )
        .unwrap();
    DrawTreeNode::CachedShape(CachedShapeDrawData::new(cached_shape, options))
}

fn assert_texture_uses(
    scene: &SceneState,
    texture_id: TextureId,
    expected: &[TextureUpdateTarget],
) {
    let mut missing = expected.iter().copied().collect::<HashSet<_>>();
    for target in scene.texture_index.uses(texture_id) {
        assert!(
            missing.remove(&target),
            "unexpected texture {texture_id} user {target:?}"
        );
    }
    assert!(
        missing.is_empty(),
        "missing texture {texture_id} users {missing:?}"
    );
}

fn assert_paint_texture_users(scene: &SceneState, texture_id: TextureId, expected: &[usize]) {
    let mut shapes: Vec<_> = scene
        .texture_index
        .uses(texture_id)
        .filter_map(|usage| match usage {
            TextureUpdateTarget::ShapePaint(shape_id) => Some(shape_id),
            TextureUpdateTarget::EffectOutput { .. } => None,
        })
        .collect();
    shapes.sort_unstable();
    assert_eq!(shapes, expected);
}

#[test]
fn paint_and_each_effect_track_shared_inputs_independently() {
    let mut scene = scene();
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new()
            .background_texture_id(TextureId(11))
            .foreground_texture_id(TextureId(11)),
    );
    let node_id = scene.insert_node(node, None, 4096);
    let inputs = &[TextureId(11), TextureId(12), TextureId(11)];
    scene
        .set_subtree_effect(
            node_id,
            EffectId(7),
            &[],
            inputs,
            Default::default(),
            false,
            4096,
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            node_id,
            EffectId(7),
            &[],
            inputs,
            BackdropEffectConfig::new(),
            4096,
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            node_id,
            EffectId(7),
            &[],
            inputs,
            ShapeMaskEffectConfig::new(),
            4096,
        )
        .unwrap();
    let content = TextureUpdateTarget::EffectOutput {
        node_id,
        kind: EffectAttachmentKind::Content,
    };
    let backdrop = TextureUpdateTarget::EffectOutput {
        node_id,
        kind: EffectAttachmentKind::Backdrop,
    };
    let mask = TextureUpdateTarget::EffectOutput {
        node_id,
        kind: EffectAttachmentKind::ShapeMask,
    };
    let paint = TextureUpdateTarget::ShapePaint(node_id);
    assert_texture_uses(&scene, TextureId(11), &[paint, content, backdrop, mask]);
    assert_texture_uses(&scene, TextureId(12), &[content, backdrop, mask]);

    scene
        .set_subtree_effect(
            node_id,
            EffectId(8),
            &[],
            &[TextureId(13)],
            Default::default(),
            false,
            4096,
        )
        .unwrap();
    scene.remove_backdrop_effect(node_id);
    scene.compact_effect_storage();
    assert_texture_uses(&scene, TextureId(11), &[paint, mask]);
    assert_texture_uses(&scene, TextureId(12), &[mask]);
    assert_texture_uses(&scene, TextureId(13), &[content]);

    scene.remove_effect_attachments(EffectId(7), 4096, |_| {});
    scene.compact_effect_storage();
    assert_texture_uses(&scene, TextureId(11), &[paint]);
    assert_texture_uses(&scene, TextureId(12), &[]);
    assert_texture_uses(&scene, TextureId(13), &[content]);
}

#[test]
fn reordered_and_repeated_effect_inputs_track_each_user_once() {
    let mut index = TextureIndex::default();
    let kind = EffectAttachmentKind::Content;
    let target = TextureUpdateTarget::EffectOutput { node_id: 0, kind };
    index.replace_effect(0, kind, &[], &[TextureId(11), TextureId(12), TextureId(11)]);

    assert!(index.replace_effect(
        0,
        kind,
        &[TextureId(11), TextureId(12), TextureId(11)],
        &[TextureId(12), TextureId(11), TextureId(11)]
    ));
    assert!(index.uses(TextureId(11)).eq([target]));
    assert!(index.uses(TextureId(12)).eq([target]));

    index.replace_effect(
        0,
        kind,
        &[TextureId(12), TextureId(11), TextureId(11)],
        &[TextureId(11), TextureId(13), TextureId(11)],
    );
    assert!(index.uses(TextureId(11)).eq([target]));
    assert!(index.uses(TextureId(12)).next().is_none());
    assert!(index.uses(TextureId(13)).eq([target]));
}

#[test]
fn insertion_indexes_shared_textures_and_deduplicates_layers_per_instance() {
    let mut scene = scene();
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new()
            .background_texture_id(TextureId(0))
            .foreground_texture_id(TextureId(2)),
    );
    let first = scene.insert_node(node, None, 4096);
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new()
            .background_texture_id(TextureId(2))
            .foreground_texture_id(TextureId(2)),
    );
    let second = scene.insert_node(node, Some(first), 4096);
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new().foreground_texture_id(TextureId(u64::MAX)),
    );
    let foreground_only = scene.insert_node(node, Some(first), 4096);
    let node = shape(&mut scene, ShapeDrawOptions::new());
    scene.insert_node(node, Some(first), 4096);
    let clip = SceneState::prepare_clipping_rect([(0.0, 0.0), (16.0, 16.0)], None, true).unwrap();
    scene.insert_node(clip, Some(first), 4096);

    assert_paint_texture_users(&scene, TextureId(0), &[first]);
    assert_paint_texture_users(&scene, TextureId(2), &[first, second]);
    assert_paint_texture_users(&scene, TextureId(u64::MAX), &[foreground_only]);
    assert_paint_texture_users(&scene, TextureId(99), &[]);
}

#[test]
fn replacements_update_only_the_shapes_texture_associations() {
    let mut scene = scene();
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new()
            .background_texture_id(TextureId(1))
            .foreground_texture_id(TextureId(2)),
    );
    let parent = scene.insert_node(node, None, 4096);
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new().background_texture_id(TextureId(1)),
    );
    let child = scene.insert_node(node, Some(parent), 4096);
    for options in [
        ShapeDrawOptions::new()
            .background_texture_id(TextureId(2))
            .foreground_texture_id(TextureId(3)),
        ShapeDrawOptions::new()
            .background_texture_id(TextureId(3))
            .foreground_texture_id(TextureId(2)),
        ShapeDrawOptions::new()
            .background_texture_id(TextureId(3))
            .foreground_texture_id(TextureId(2)),
    ] {
        let node = shape(&mut scene, options);
        scene.replace_node(parent, node, None, 4096);
        assert_paint_texture_users(&scene, TextureId(1), &[child]);
        assert_paint_texture_users(&scene, TextureId(2), &[parent]);
        assert_paint_texture_users(&scene, TextureId(3), &[parent]);
    }

    let clip = SceneState::prepare_clipping_rect([(0.0, 0.0), (16.0, 16.0)], None, true).unwrap();
    scene.replace_node(parent, clip, None, 4096);
    assert_paint_texture_users(&scene, TextureId(1), &[child]);
    assert_paint_texture_users(&scene, TextureId(2), &[]);
    assert_paint_texture_users(&scene, TextureId(3), &[]);
    assert_eq!(scene.draw_tree.children(parent), &[child]);

    let node = shape(
        &mut scene,
        ShapeDrawOptions::new().background_texture_id(TextureId(4)),
    );
    scene.replace_node(parent, node, None, 4096);
    assert_paint_texture_users(&scene, TextureId(4), &[parent]);
    let node = shape(&mut scene, ShapeDrawOptions::new());
    scene.replace_node(parent, node, None, 4096);
    assert_paint_texture_users(&scene, TextureId(1), &[child]);
    assert_paint_texture_users(&scene, TextureId(4), &[]);
}

#[test]
fn subtree_removal_clears_descendants_and_keeps_reused_ids_free_of_old_textures() {
    let mut scene = scene();
    let root = SceneState::prepare_clipping_rect([(0.0, 0.0), (32.0, 32.0)], None, true).unwrap();
    let root = scene.insert_node(root, None, 4096);
    let branch = SceneState::prepare_clipping_rect([(0.0, 0.0), (16.0, 16.0)], None, true).unwrap();
    let branch = scene.insert_node(branch, Some(root), 4096);
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new()
            .background_texture_id(TextureId(1))
            .foreground_texture_id(TextureId(2)),
    );
    let child = scene.insert_node(node, Some(branch), 4096);
    scene
        .set_subtree_effect(
            child,
            EffectId(8),
            &[],
            &[TextureId(1), TextureId(4)],
            Default::default(),
            false,
            4096,
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            child,
            EffectId(7),
            &[],
            &[TextureId(2), TextureId(4)],
            BackdropEffectConfig::default(),
            4096,
        )
        .unwrap();
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new().background_texture_id(TextureId(2)),
    );
    let descendant = scene.insert_node(node, Some(child), 4096);
    scene
        .set_shape_mask_effect(
            descendant,
            EffectId(7),
            &[],
            &[TextureId(4)],
            ShapeMaskEffectConfig::default(),
            4096,
        )
        .unwrap();
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new().background_texture_id(TextureId(1)),
    );
    let sibling = scene.insert_node(node, Some(root), 4096);
    scene.remove_subtrees_with([child, branch, child, usize::MAX], |_, _, _, _| {});

    assert_texture_uses(
        &scene,
        TextureId(1),
        &[TextureUpdateTarget::ShapePaint(sibling)],
    );
    assert_texture_uses(&scene, TextureId(2), &[]);
    assert_texture_uses(&scene, TextureId(4), &[]);

    let node = shape(
        &mut scene,
        ShapeDrawOptions::new().foreground_texture_id(TextureId(3)),
    );
    let reused = scene.insert_node(node, Some(root), 4096);
    assert!([branch, child, descendant].contains(&reused));
    assert_texture_uses(
        &scene,
        TextureId(1),
        &[TextureUpdateTarget::ShapePaint(sibling)],
    );
    assert_texture_uses(&scene, TextureId(2), &[]);
    assert_texture_uses(
        &scene,
        TextureId(3),
        &[TextureUpdateTarget::ShapePaint(reused)],
    );
    assert_texture_uses(&scene, TextureId(4), &[]);
    scene.remove_subtrees_with([root, reused, root], |_, _, _, _| {});
    for texture_id in (1..=4).map(TextureId) {
        assert_texture_uses(&scene, texture_id, &[]);
    }

    let node = shape(&mut scene, ShapeDrawOptions::new());
    let rebuilt = scene.insert_node(node, None, 4096);
    assert_ne!(rebuilt, 0);
    for texture_id in (1..=4).map(TextureId) {
        assert_texture_uses(&scene, texture_id, &[]);
    }
}
