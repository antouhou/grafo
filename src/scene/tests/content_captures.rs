use super::{scene, surface, Scene, TestBackend};
use crate::commands::{RenderOperation, Target};
use crate::core::{
    BlendMode, Color, EffectArguments, EffectId, EffectInput, EffectInputSource, EffectPass,
    NodeId, PhysicalRect, Shape, ShapeDrawOptions, ShapeKey, ShapeMaskEffectConfig,
    SubtreeEffectConfig, TransformInstance, UnsignedPhysicalRect,
};
use crate::scene_state::types::DrawTreeNode;

#[derive(Clone, Copy)]
enum EffectRemoval {
    Direct,
    Unload,
    Reload,
}

fn remove_effect(scene: &mut Scene<TestBackend>, node_id: NodeId, removal: EffectRemoval) {
    match removal {
        EffectRemoval::Direct => scene.remove_subtree_effect(node_id),
        EffectRemoval::Unload => scene.unload_effect(EffectId(8)),
        EffectRemoval::Reload => scene
            .load_effect(
                EffectId(8),
                &[EffectPass {
                    source: "replacement",
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Content,
                    }],
                }],
            )
            .unwrap(),
    }
}

fn add_shape(
    scene: &mut Scene<TestBackend>,
    parent: Option<NodeId>,
    bounds: [(f32, f32); 2],
    blend_mode: BlendMode,
) -> NodeId {
    scene
        .add_shape(
            Shape::rect(bounds),
            parent,
            None,
            ShapeDrawOptions::new()
                .color(Color::WHITE)
                .blend_mode(blend_mode)
                .clips_children(false),
        )
        .unwrap()
}

fn assert_blend_mode(scene: &Scene<TestBackend>, node_id: NodeId, expected: BlendMode) {
    let DrawTreeNode::CachedShape(shape) = scene.state.draw_tree.get(node_id.0).unwrap() else {
        panic!("expected a shape node");
    };
    assert_eq!(shape.blend_mode, expected);
}

fn rect(min: (u32, u32), max: (u32, u32)) -> Option<UnsignedPhysicalRect> {
    Some(UnsignedPhysicalRect::new(min.into(), max.into()))
}

#[test]
fn blend_only_shapes_capture_without_running_an_effect() {
    let mut scene = scene();
    let parent = add_shape(
        &mut scene,
        None,
        [(4.0, 4.0), (12.0, 12.0)],
        BlendMode::Multiply,
    );
    let child = add_shape(
        &mut scene,
        Some(parent),
        [(20.0, 20.0), (24.0, 24.0)],
        BlendMode::SourceOver,
    );
    let sibling = add_shape(
        &mut scene,
        None,
        [(28.0, 28.0), (30.0, 30.0)],
        BlendMode::SourceOver,
    );
    let commands: Vec<_> = scene
        .planner
        .plan(&scene.state, 4096, rect((0, 0), (32, 32)))
        .collect();
    let captures: Vec<_> = commands
        .iter()
        .filter_map(|command| match command.operation {
            RenderOperation::BeginTarget(Target::Texture { texture, .. }) => Some(texture),
            _ => None,
        })
        .collect();
    let composites: Vec<_> = commands
        .iter()
        .filter_map(|command| match command.operation {
            RenderOperation::CompositeTexture(composite) => Some(composite.source),
            _ => None,
        })
        .collect();
    assert_eq!(captures.len(), 1);
    assert_eq!(composites, captures);
    assert!(commands
        .iter()
        .all(|command| !matches!(command.operation, RenderOperation::ApplyEffect(_))));
    for node_id in [parent, sibling] {
        assert!(commands.iter().any(|command| matches!(
            command.operation,
            RenderOperation::DrawShape(draw) if draw.id.0 == node_id.0
        )));
    }
    assert!(commands.iter().all(|command| !matches!(
        command.operation,
        RenderOperation::DrawShape(draw) if draw.id.0 == child.0
    )));

    let overflow_damage: Vec<_> = scene
        .planner
        .plan(&scene.state, 4096, rect((20, 20), (24, 24)))
        .collect();
    assert_eq!(overflow_damage.len(), 2);
    assert!(matches!(
        overflow_damage[0].operation,
        RenderOperation::BeginTarget(Target::Surface)
    ));
    assert!(matches!(
        overflow_damage[1].operation,
        RenderOperation::EndTarget
    ));

    scene
        .state
        .content_captures
        .get_mut(&parent.0)
        .unwrap()
        .output_bounds = None;
    let fallback: Vec<_> = scene
        .planner
        .plan(&scene.state, 4096, rect((20, 20), (24, 24)))
        .collect();
    assert!(fallback.iter().any(|command| matches!(
        command.operation,
        RenderOperation::DrawShape(draw) if draw.id.0 == child.0
    )));
    assert!(fallback.iter().all(|command| !matches!(
        command.operation,
        RenderOperation::BeginTarget(Target::Texture { .. })
    )));
}

#[test]
fn subtree_effect_removal_preserves_blending_and_surviving_parameters() {
    for mode in [BlendMode::SourceOver, BlendMode::Multiply] {
        for removal in [
            EffectRemoval::Direct,
            EffectRemoval::Unload,
            EffectRemoval::Reload,
        ] {
            let mut scene = scene();
            let mut surface = surface();
            let node = add_shape(&mut scene, None, [(10.0, 10.0), (18.0, 18.0)], mode);
            let survivor = add_shape(
                &mut scene,
                None,
                [(20.0, 20.0), (28.0, 28.0)],
                BlendMode::SourceOver,
            );
            scene
                .set_subtree_effect(
                    node,
                    EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
                    SubtreeEffectConfig::new().outset(3.0),
                )
                .unwrap();
            scene
                .set_subtree_effect(
                    survivor,
                    EffectArguments::new(EffectId(9)).params(&[1, 2, 3, 4]),
                    SubtreeEffectConfig::default(),
                )
                .unwrap();
            scene.render(&mut surface).unwrap();
            let previous_bounds = scene.state.content_captures[&node.0].output_bounds;

            for (parameters, config) in [
                (&[0; 3][..], SubtreeEffectConfig::default()),
                (&[0; 4][..], SubtreeEffectConfig::new().outset(-1.0)),
            ] {
                assert!(scene
                    .set_subtree_effect(
                        node,
                        EffectArguments::new(EffectId(8)).params(parameters),
                        config
                    )
                    .is_err());
                assert_eq!(
                    scene.state.content_captures[&node.0].output_bounds,
                    previous_bounds
                );
                let effect = scene.state.content_captures[&node.0].effect.unwrap();
                assert_eq!(
                    scene
                        .state
                        .effect_parameters_storage
                        .get(effect.parameters)
                        .bytes,
                    &[1, 2, 3, 4]
                );
                assert!(scene.dirty_bounds.is_none());
            }

            remove_effect(&mut scene, node, removal);

            if mode == BlendMode::SourceOver {
                assert!(!scene.state.content_captures.contains_key(&node.0));
            } else {
                let capture = scene.state.content_captures[&node.0];
                assert!(capture.effect.is_none());
                assert_eq!(capture.input_bounds, rect((10, 10), (18, 18)));
                assert_eq!(
                    capture.output_bounds,
                    Some(PhysicalRect::new((10, 10).into(), (18, 18).into()))
                );
            }
            assert_blend_mode(&scene, node, mode);
            scene.render(&mut surface).unwrap();
            let survivor_effect = scene.state.content_captures[&survivor.0].effect.unwrap();
            assert_eq!(survivor_effect.effect_id, EffectId(9));
            assert_eq!(
                scene
                    .state
                    .effect_parameters_storage
                    .get(survivor_effect.parameters)
                    .bytes,
                &[1, 2, 3, 4]
            );
            scene.remove_subtree_effect(node);
            assert!(scene.dirty_bounds.is_none());
            assert_eq!(
                scene.state.content_captures.contains_key(&node.0),
                mode != BlendMode::SourceOver
            );
        }
    }
}

#[test]
fn shared_effect_unload_and_replacement_refresh_content_captures() {
    let mut scene = scene();
    let mut surface = surface();
    scene
        .load_shape(Shape::rect([(10.0, 10.0), (18.0, 18.0)]), ShapeKey(1), None)
        .unwrap();
    let node = scene
        .add_cached_shape(
            ShapeKey(1),
            None,
            ShapeDrawOptions::new().blend_mode(BlendMode::Multiply),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            node,
            EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
            ShapeMaskEffectConfig::new().outset(2.0),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            node,
            EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
            SubtreeEffectConfig::new().outset(2.0),
        )
        .unwrap();
    scene.render(&mut surface).unwrap();

    scene.unload_effect(EffectId(8));

    assert!(!scene.state.shape_mask_effects.contains_key(&node.0));
    let capture = scene.state.content_captures[&node.0];
    assert!(capture.effect.is_none());
    assert_eq!(capture.input_bounds, rect((10, 10), (18, 18)));
    assert_eq!(
        capture.output_bounds,
        Some(PhysicalRect::new((10, 10).into(), (18, 18).into()))
    );
    assert_blend_mode(&scene, node, BlendMode::Multiply);
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().effects.is_empty());

    scene
        .replace_with_cached_shape(node, ShapeKey(1), ShapeDrawOptions::new())
        .unwrap();
    assert_blend_mode(&scene, node, BlendMode::SourceOver);
    assert!(!scene.state.content_captures.contains_key(&node.0));

    scene
        .set_subtree_effect(
            node,
            EffectArguments::new(EffectId(9)).params(&[1, 2, 3, 4]),
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .replace_with_cached_shape(
            node,
            ShapeKey(1),
            ShapeDrawOptions::new().blend_mode(BlendMode::Multiply),
        )
        .unwrap();
    assert_blend_mode(&scene, node, BlendMode::Multiply);
    assert_eq!(
        scene.state.content_captures[&node.0]
            .effect
            .unwrap()
            .effect_id,
        EffectId(9)
    );
    scene.remove_subtree_effect(node);
    assert!(scene.state.content_captures[&node.0].effect.is_none());
    scene
        .replace_with_clipping_rect(
            node,
            [(10.0, 10.0), (18.0, 18.0)],
            None::<TransformInstance>,
            false,
        )
        .unwrap();
    assert!(!scene.state.content_captures.contains_key(&node.0));
}

#[test]
fn removing_effects_restores_mask_and_overflow_damage() {
    for mode in [BlendMode::SourceOver, BlendMode::Multiply] {
        for removal in [
            EffectRemoval::Direct,
            EffectRemoval::Unload,
            EffectRemoval::Reload,
        ] {
            let mut scene = scene();
            let mut surface = surface();
            let node = add_shape(&mut scene, None, [(4.0, 4.0), (8.0, 8.0)], mode);
            scene
                .set_shape_mask_effect(
                    node,
                    EffectArguments::new(EffectId(7)).params(&[1, 2, 3, 4]),
                    ShapeMaskEffectConfig::new().outset(5.0),
                )
                .unwrap();
            scene
                .set_subtree_effect(
                    node,
                    EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
                    SubtreeEffectConfig::new().outsets(0.0, 0.0, 400.0, 0.0),
                )
                .unwrap();
            assert!(scene.state.content_captures[&node.0]
                .output_bounds
                .is_none());
            scene.render(&mut surface).unwrap();

            remove_effect(&mut scene, node, removal);
            scene.render(&mut surface).unwrap();

            if mode == BlendMode::Multiply {
                assert_eq!(scene.backend.root_scissor, rect((0, 0), (14, 14)));
                assert!(scene.state.content_captures[&node.0].effect.is_none());
            } else {
                assert!(!scene.state.content_captures.contains_key(&node.0));
            }
            let child = add_shape(
                &mut scene,
                Some(node),
                [(20.0, 20.0), (24.0, 24.0)],
                BlendMode::SourceOver,
            );
            scene
                .set_subtree_effect(
                    child,
                    EffectArguments::new(EffectId(9)).params(&[1, 2, 3, 4]),
                    SubtreeEffectConfig::new().outset(2.0),
                )
                .unwrap();
            scene.render(&mut surface).unwrap();
            if matches!(removal, EffectRemoval::Unload) {
                scene
                    .load_effect(
                        EffectId(8),
                        &[EffectPass {
                            source: "restored shader",
                            inputs: &[],
                        }],
                    )
                    .unwrap();
            }
            scene
                .set_subtree_effect(
                    node,
                    EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
                    SubtreeEffectConfig::default(),
                )
                .unwrap();
            scene.render(&mut surface).unwrap();
            let expected_damage = if mode == BlendMode::Multiply {
                rect((0, 0), (14, 14))
            } else {
                rect((0, 0), (26, 26))
            };
            assert_eq!(scene.backend.root_scissor, expected_damage);

            remove_effect(&mut scene, node, removal);
            scene.render(&mut surface).unwrap();

            if mode == BlendMode::SourceOver {
                assert_eq!(scene.backend.root_scissor, rect((0, 0), (26, 26)));
            }
            assert_eq!(
                surface.resource().draws.contains(&child),
                mode == BlendMode::SourceOver
            );
            assert!(!surface.resource().effects.contains(&EffectId(8)));
        }
    }
}
