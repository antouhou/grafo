use super::{TextureIndex, TextureUse};
use crate::core::{
    BackdropEffectConfig, ContentEffectConfig, MathRect, Shape, ShapeDrawOptions,
    ShapeMaskEffectConfig, Viewport,
};
use crate::render_backend::texture_manager::TextureUpdatePublisher;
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
            .map(|&node_id| TextureUse::Effect { node_id, kind });
        let actual = self
            .texture_index
            .uses(texture_id)
            .filter(|usage| matches!(usage, TextureUse::Effect { .. }));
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

fn textured_scene(context: SceneStateContext, bounds: [(f32, f32); 2]) -> SceneState {
    let mut scene = SceneState::new(
        context,
        Viewport {
            physical_size: (32, 32),
            scale_factor: 1.0,
        },
    );
    let shape = scene.tessellate(&Shape::rect(bounds), None).unwrap();
    scene.insert_node(
        DrawTreeNode::CachedShape(CachedShapeDrawData::new(
            shape,
            ShapeDrawOptions::new()
                .background_texture_id(11)
                .foreground_texture_id(11),
        )),
        None,
        4096,
    );
    scene
}

fn assert_paint_texture_users(scene: &SceneState, texture_id: u64, expected: &[usize]) {
    let mut shapes: Vec<_> = scene
        .texture_index
        .uses(texture_id)
        .filter_map(|usage| match usage {
            TextureUse::Paint(shape_id) => Some(shape_id),
            TextureUse::Effect { .. } => None,
        })
        .collect();
    shapes.sort_unstable();
    assert_eq!(shapes, expected);
}

fn assert_updated_paint_bounds(scene: &mut SceneState, expected: Option<MathRect>) {
    scene.drain_texture_updates();
    let mut shapes = scene.shapes_with_updated_paint_textures();
    assert_eq!(
        shapes.next().map(|(id, shape)| {
            assert_eq!(id, 0);
            shape.logical_screen_bounds
        }),
        expected
    );
    assert!(shapes.next().is_none());
}

#[test]
fn paint_and_each_effect_track_shared_inputs_independently() {
    let updates = TextureUpdatePublisher::default();
    let mut scene = textured_scene(
        SceneStateContext::new(updates.clone()),
        [(0.0, 0.0), (16.0, 16.0)],
    );
    let inputs = &[11, 12, 11];
    scene
        .set_subtree_effect(0, 7, &[], inputs, ContentEffectConfig::default(), 4096)
        .unwrap();
    scene
        .set_backdrop_effect(0, 7, &[], inputs, BackdropEffectConfig::default(), 4096)
        .unwrap();
    scene
        .set_shape_mask_effect(0, 7, &[], inputs, ShapeMaskEffectConfig::default(), 4096)
        .unwrap();
    updates.publish(11);
    updates.publish(12);
    scene.drain_texture_updates();
    let content = TextureUse::Effect {
        node_id: 0,
        kind: EffectAttachmentKind::Content,
    };
    let backdrop = TextureUse::Effect {
        node_id: 0,
        kind: EffectAttachmentKind::Backdrop,
    };
    let mask = TextureUse::Effect {
        node_id: 0,
        kind: EffectAttachmentKind::ShapeMask,
    };
    let paint = TextureUse::Paint(0);
    assert_eq!(
        scene.updated_texture_uses,
        [paint, content, backdrop, mask].into_iter().collect()
    );
    assert_eq!(scene.shapes_with_updated_paint_textures().count(), 1);
    assert_eq!(scene.collect_mask_invalidations().len(), 1);

    scene
        .set_subtree_effect(0, 8, &[], &[13], ContentEffectConfig::default(), 4096)
        .unwrap();
    scene.remove_backdrop_effect(0);
    scene.compact_effect_storage();
    updates.publish(11);
    scene.drain_texture_updates();
    assert_eq!(
        scene.updated_texture_uses,
        [paint, mask].into_iter().collect()
    );
    scene.remove_effect_attachments(7, 4096, |_| {});
    scene.compact_effect_storage();
    updates.publish(12);
    updates.publish(13);
    scene.drain_texture_updates();
    assert_eq!(scene.updated_texture_uses, [content].into_iter().collect());
    assert!(!scene.texture_index.uses_by_texture.contains_key(&12));
    assert_eq!(scene.shapes_with_updated_paint_textures().count(), 0);
    assert_paint_texture_users(&scene, 11, &[0]);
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

#[test]
fn shared_context_scenes_consume_texture_dirty_shapes_independently() {
    let updates = TextureUpdatePublisher::default();
    let context = SceneStateContext::new(updates.clone());
    let mut first = textured_scene(context.clone(), [(8.0, 8.0), (16.0, 16.0)]);
    let mut second = textured_scene(context.clone(), [(20.0, 20.0), (28.0, 28.0)]);
    let first_bounds = Some(MathRect::new((8.0, 8.0).into(), (16.0, 16.0).into()));
    let second_bounds = Some(MathRect::new((20.0, 20.0).into(), (28.0, 28.0).into()));

    updates.publish(11);
    updates.publish(11);
    assert_updated_paint_bounds(&mut first, first_bounds);
    assert_updated_paint_bounds(&mut first, None);

    updates.publish(11);
    drop(first);
    let mut replacement = textured_scene(context, [(8.0, 8.0), (16.0, 16.0)]);
    assert_updated_paint_bounds(&mut replacement, None);
    assert_updated_paint_bounds(&mut second, second_bounds);
    assert_updated_paint_bounds(&mut second, None);

    updates.clone().publish(11);
    assert_updated_paint_bounds(&mut replacement, first_bounds);
    assert_updated_paint_bounds(&mut second, second_bounds);
}
