use super::{TextureIndex, TextureUpdateTarget};
use crate::core::{
    BackdropEffectConfig, ContentEffectConfig, Shape, ShapeDrawOptions, ShapeMaskEffectConfig,
    Viewport,
};
use crate::scene_state::effects::EffectAttachmentKind;
use crate::scene_state::types::{CachedShapeDrawData, DrawTreeNode};
use crate::scene_state::{SceneState, SceneStateContext};
use ahash::HashSet;

impl SceneState {
    pub(crate) fn assert_effect_texture_users(
        &self,
        texture_id: u64,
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

impl TextureIndex {
    fn paint_textures_used_by(&self, shape_id: usize) -> &[u64] {
        self.paint_textures_by_shape
            .get(&shape_id)
            .map_or(&[], |textures| textures.as_slice())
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
        .tessellate(&Shape::rect([(0.0, 0.0), (16.0, 16.0)]), Some(1))
        .unwrap();
    DrawTreeNode::CachedShape(CachedShapeDrawData::new(cached_shape, options))
}

fn assert_texture_uses(scene: &SceneState, texture_id: u64, expected: &[TextureUpdateTarget]) {
    let actual = scene.texture_index.uses(texture_id).collect::<HashSet<_>>();
    assert_eq!(actual, expected.iter().copied().collect());
}

fn assert_paint_texture_users(scene: &SceneState, texture_id: u64, expected: &[usize]) {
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
            .background_texture_id(11)
            .foreground_texture_id(11),
    );
    let node_id = scene.insert_node(node, None, 4096);
    let inputs = &[11, 12, 11];
    scene
        .set_subtree_effect(node_id, 7, &[], inputs, ContentEffectConfig::new(), 4096)
        .unwrap();
    scene
        .set_backdrop_effect(node_id, 7, &[], inputs, BackdropEffectConfig::new(), 4096)
        .unwrap();
    scene
        .set_shape_mask_effect(node_id, 7, &[], inputs, ShapeMaskEffectConfig::new(), 4096)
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
    assert_texture_uses(&scene, 11, &[paint, content, backdrop, mask]);
    assert_texture_uses(&scene, 12, &[content, backdrop, mask]);

    scene
        .set_subtree_effect(node_id, 8, &[], &[13], ContentEffectConfig::new(), 4096)
        .unwrap();
    scene.remove_backdrop_effect(node_id);
    scene.compact_effect_storage();
    assert_texture_uses(&scene, 11, &[paint, mask]);
    assert_texture_uses(&scene, 12, &[mask]);
    assert_texture_uses(&scene, 13, &[content]);

    scene.remove_effect_attachments(7, 4096, |_| {});
    scene.compact_effect_storage();
    assert_texture_uses(&scene, 11, &[paint]);
    assert!(!scene.texture_index.uses_by_texture.contains_key(&12));
    assert_texture_uses(&scene, 13, &[content]);
}

#[test]
fn rebuilding_a_scene_keeps_texture_user_capacity_stable() {
    let mut scene = scene();
    let mut initial_capacity = None;
    for _ in 0..=16 {
        let root = shape(&mut scene, ShapeDrawOptions::new().background_texture_id(0));
        let root = scene.insert_node(root, None, 4096);
        // Reverse sibling removal releases the shared texture before the single-user textures.
        for texture_id in (1..=16).chain([0; 16]) {
            let child = shape(
                &mut scene,
                ShapeDrawOptions::new().background_texture_id(texture_id),
            );
            scene.insert_node(child, Some(root), 4096);
        }

        let users = &scene.texture_index.uses_by_texture;
        assert_eq!(users[&0].len(), 17);
        let capacity = users.values().map(HashSet::capacity).sum::<usize>();
        assert_eq!(capacity, *initial_capacity.get_or_insert(capacity));
        scene.remove_subtrees_with([root], |_, _, _, _| {});
        assert!(scene.texture_index.uses_by_texture.is_empty());
    }
}

#[test]
fn reordering_effect_inputs_reuses_texture_user_sets() {
    let mut index = TextureIndex::default();
    let kind = EffectAttachmentKind::Content;
    for node_id in 0..8 {
        index.replace_effect(node_id, kind, &[], &[11, 12]);
    }
    for node_id in 1..8 {
        index.remove_effect(node_id, kind, &[11, 12]);
    }

    index.replace_effect(0, kind, &[11, 12], &[12, 11]);
    for texture_id in [11, 12] {
        let users = &index.uses_by_texture[&texture_id];
        assert_eq!(users.len(), 1);
        assert!(users.contains(&TextureUpdateTarget::EffectOutput { node_id: 0, kind }));
        assert!(users.capacity() >= 8);
    }

    index.replace_effect(0, kind, &[12, 11], &[11, 13, 11]);
    assert!(!index.uses_by_texture.contains_key(&12));
    assert_eq!(index.uses(11).count(), 1);
    assert!(index.uses_by_texture[&11].capacity() >= 8);
    assert_eq!(index.uses(13).count(), 1);
}

#[test]
fn insertion_indexes_shared_textures_and_deduplicates_layers_per_instance() {
    let mut scene = scene();
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new()
            .background_texture_id(0)
            .foreground_texture_id(2),
    );
    let first = scene.insert_node(node, None, 4096);
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new()
            .background_texture_id(2)
            .foreground_texture_id(2),
    );
    let second = scene.insert_node(node, Some(first), 4096);
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new().foreground_texture_id(u64::MAX),
    );
    let foreground_only = scene.insert_node(node, Some(first), 4096);
    let node = shape(&mut scene, ShapeDrawOptions::new());
    let untextured = scene.insert_node(node, Some(first), 4096);
    let clip = SceneState::prepare_clipping_rect([(0.0, 0.0), (16.0, 16.0)], None, true).unwrap();
    let clip = scene.insert_node(clip, Some(first), 4096);

    assert_eq!(scene.texture_index.paint_textures_used_by(first), &[0, 2]);
    assert_eq!(scene.texture_index.paint_textures_used_by(second), &[2]);
    assert_eq!(
        scene.texture_index.paint_textures_used_by(foreground_only),
        &[u64::MAX]
    );
    assert!(scene
        .texture_index
        .paint_textures_used_by(untextured)
        .is_empty());
    assert!(scene.texture_index.paint_textures_used_by(clip).is_empty());
    assert!(scene
        .texture_index
        .paint_textures_used_by(usize::MAX)
        .is_empty());
    assert_paint_texture_users(&scene, 0, &[first]);
    assert_paint_texture_users(&scene, 2, &[first, second]);
    assert_paint_texture_users(&scene, u64::MAX, &[foreground_only]);
    assert_paint_texture_users(&scene, 99, &[]);
}

#[test]
fn replacements_update_only_the_shapes_texture_associations() {
    let mut scene = scene();
    let node = shape(
        &mut scene,
        ShapeDrawOptions::new()
            .background_texture_id(1)
            .foreground_texture_id(2),
    );
    let parent = scene.insert_node(node, None, 4096);
    let node = shape(&mut scene, ShapeDrawOptions::new().background_texture_id(1));
    let child = scene.insert_node(node, Some(parent), 4096);
    for options in [
        ShapeDrawOptions::new()
            .background_texture_id(2)
            .foreground_texture_id(3),
        ShapeDrawOptions::new()
            .background_texture_id(3)
            .foreground_texture_id(2),
        ShapeDrawOptions::new()
            .background_texture_id(3)
            .foreground_texture_id(2),
    ] {
        let node = shape(&mut scene, options);
        scene.replace_node(parent, node, None, 4096);
        assert_paint_texture_users(&scene, 1, &[child]);
        assert_paint_texture_users(&scene, 2, &[parent]);
        assert_paint_texture_users(&scene, 3, &[parent]);
        assert_eq!(scene.texture_index.paint_textures_used_by(child), &[1]);
    }

    let clip = SceneState::prepare_clipping_rect([(0.0, 0.0), (16.0, 16.0)], None, true).unwrap();
    scene.replace_node(parent, clip, None, 4096);
    assert!(scene
        .texture_index
        .paint_textures_used_by(parent)
        .is_empty());
    assert_paint_texture_users(&scene, 1, &[child]);
    assert_paint_texture_users(&scene, 2, &[]);
    assert_paint_texture_users(&scene, 3, &[]);
    assert_eq!(scene.draw_tree.children(parent), &[child]);

    let node = shape(&mut scene, ShapeDrawOptions::new().background_texture_id(4));
    scene.replace_node(parent, node, None, 4096);
    assert_eq!(scene.texture_index.paint_textures_used_by(parent), &[4]);
    assert_paint_texture_users(&scene, 4, &[parent]);
    let node = shape(&mut scene, ShapeDrawOptions::new());
    scene.replace_node(parent, node, None, 4096);
    assert!(scene
        .texture_index
        .paint_textures_used_by(parent)
        .is_empty());
    assert_paint_texture_users(&scene, 4, &[]);
    assert!(scene.texture_index.uses_by_texture.contains_key(&1));
    assert_eq!(scene.texture_index.uses_by_texture.len(), 1);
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
            .background_texture_id(1)
            .foreground_texture_id(2),
    );
    let child = scene.insert_node(node, Some(branch), 4096);
    scene
        .set_subtree_effect(child, 8, &[], &[1, 4], ContentEffectConfig::default(), 4096)
        .unwrap();
    scene
        .set_backdrop_effect(
            child,
            7,
            &[],
            &[2, 4],
            BackdropEffectConfig::default(),
            4096,
        )
        .unwrap();
    let node = shape(&mut scene, ShapeDrawOptions::new().background_texture_id(2));
    let descendant = scene.insert_node(node, Some(child), 4096);
    scene
        .set_shape_mask_effect(
            descendant,
            7,
            &[],
            &[4],
            ShapeMaskEffectConfig::default(),
            4096,
        )
        .unwrap();
    let node = shape(&mut scene, ShapeDrawOptions::new().background_texture_id(1));
    let sibling = scene.insert_node(node, Some(root), 4096);
    scene.remove_subtrees_with([child, branch, child, usize::MAX], |_, _, _, _| {});

    for removed in [branch, child, descendant] {
        assert!(scene
            .texture_index
            .paint_textures_used_by(removed)
            .is_empty());
    }
    assert_paint_texture_users(&scene, 1, &[sibling]);
    assert_paint_texture_users(&scene, 2, &[]);

    let node = shape(&mut scene, ShapeDrawOptions::new().foreground_texture_id(3));
    let reused = scene.insert_node(node, Some(root), 4096);
    assert!([branch, child, descendant].contains(&reused));
    assert_eq!(scene.texture_index.uses(1).count(), 1);
    assert_eq!(scene.texture_index.uses(2).count(), 0);
    assert_eq!(scene.texture_index.uses(4).count(), 0);
    assert_eq!(scene.texture_index.paint_textures_used_by(reused), &[3]);
    assert_paint_texture_users(&scene, 1, &[sibling]);
    assert_paint_texture_users(&scene, 3, &[reused]);
    scene.remove_subtrees_with([root, reused, root], |_, _, _, _| {});
    assert!(scene.texture_index.uses_by_texture.is_empty());
    assert!(scene.texture_index.paint_textures_by_shape.is_empty());

    let node = shape(&mut scene, ShapeDrawOptions::new());
    let rebuilt = scene.insert_node(node, None, 4096);
    assert_eq!(rebuilt, 0);
    assert!(scene
        .texture_index
        .paint_textures_used_by(rebuilt)
        .is_empty());
    assert!(scene.texture_index.uses_by_texture.is_empty());
}
