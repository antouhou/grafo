use super::*;
use crate::core::effect::ContentEffectConfig;
use crate::planner::tests::RecordedCommands;
use crate::scene_state::effects::parameters::{EffectParameterRange, EffectParametersHandle};

#[test]
fn nested_targets_reset_clips_and_restore_each_parent_before_compositing() {
    for (outer_has_effect, inner_has_effect) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let mut scene = Scene::new();
        let root = scene.add(None, shape(true));
        let scissor = scene.add(Some(root), clip((10.0, 10.0), (60.0, 60.0)));
        let outer = scene.add(Some(scissor), shape(true));
        let inner = scene.add(Some(outer), shape(true));
        let inner_sibling = scene.add(Some(outer), shape(true));
        let outer_sibling = scene.add(Some(scissor), shape(true));
        let unclipped_sibling = scene.add(Some(root), shape(true));
        for (node, has_effect) in [(outer, outer_has_effect), (inner, inner_has_effect)] {
            scene.groups.insert(
                node,
                ContentGroup::new(
                    has_effect.then_some(ContentEffectInstance {
                        effect_id: 1,
                        parameters: EffectParametersHandle {
                            range: EffectParameterRange { start: 0, end: 0 },
                            hash: 0,
                        },
                        textures: EffectTextureRange { start: 0, end: 0 },
                        config: ContentEffectConfig::default(),
                    }),
                    scene.tree.get(node).unwrap(),
                    None,
                    Viewport {
                        physical_size: (100, 100),
                        scale_factor: 1.0,
                    },
                    4096,
                ),
            );
        }
        let viewport = rect((0, 0), (100, 100));
        let parent_scissor = rect((10, 10), (60, 60));
        let mut output = RecordedCommands::default();
        let mut planner = DrawPlanner::default();
        scene.plan(&mut planner, &mut output);
        assert!(output.instructions.iter().any(|command| matches!(
            command.operation,
            RenderOperation::DrawShapeAndIncrementStencil(ClipDraw {
                geometry: ClipGeometry::Shape(draw),
                ..
            }) if draw.id == ShapeDrawId(root)
        )));
        let inner_texture = if inner_has_effect { 2 } else { 1 };
        let outer_texture = if outer_has_effect {
            2 + usize::from(inner_has_effect)
        } else {
            0
        };
        assert_eq!(
            snapshot(&output),
            [
                (Operation::DrawAndIncrement(ShapeDrawId(root)), 0, viewport),
                (Operation::DrawAndIncrement(ShapeDrawId(outer)), 0, viewport),
                (Operation::Draw(ShapeDrawId(inner)), 0, viewport),
                (
                    Operation::Composite(IntermediateTextureId::Planned(inner_texture)),
                    1,
                    viewport
                ),
                (Operation::Draw(ShapeDrawId(inner_sibling)), 1, viewport),
                (Operation::Decrement(ShapeDrawId(outer)), 1, viewport),
                (
                    Operation::Composite(IntermediateTextureId::Planned(outer_texture)),
                    1,
                    parent_scissor
                ),
                (
                    Operation::Draw(ShapeDrawId(outer_sibling)),
                    1,
                    parent_scissor
                ),
                (Operation::Draw(ShapeDrawId(unclipped_sibling)), 1, viewport),
                (Operation::Decrement(ShapeDrawId(root)), 1, viewport),
            ]
        );
        assert_eq!(
            output
                .instructions
                .iter()
                .filter(|command| matches!(command.operation, RenderOperation::ApplyEffect(_)))
                .count(),
            usize::from(outer_has_effect) + usize::from(inner_has_effect)
        );
        let storage = (planner.parents.as_ptr(), output.instructions.as_ptr());
        scene.plan(&mut planner, &mut output);
        assert_eq!(
            storage,
            (planner.parents.as_ptr(), output.instructions.as_ptr())
        );
    }
}
