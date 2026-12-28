use super::{scene, TestBackend, TestBackendError};
use crate::commands::CaptureSource;
use crate::commands::RenderOperation::{ApplyEffect, Capture, EndTarget};
use crate::core::{
    BlendMode, EffectArguments, EffectId, EffectInput, EffectInputSource, EffectPass, NodeId,
    Shape, ShapeDrawOptions, Size, SubtreeEffectConfig, TextureId, UnsignedPhysicalRect,
};
use crate::scene::{EffectError, Scene};
use crate::scene_state::effects::EffectAttachmentKind;
use crate::scene_state::SceneError;

const EFFECT_ID: EffectId = EffectId(80);
const MISSING_EFFECT_ID: EffectId = EffectId(81);
const DETAIL_TEXTURE_ID: TextureId = TextureId(90);
const FRAGMENT: &str =
    "@fragment fn effect_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";

fn try_attach_effects(
    scene: &mut Scene<TestBackend>,
    node: NodeId,
    effect: EffectId,
    textures: &[TextureId],
) -> [Result<(), EffectError<TestBackendError>>; 3] {
    let arguments = EffectArguments::new(effect)
        .params(&[1; 4])
        .textures(textures);
    [
        scene.set_shape_mask_effect(node, arguments, Default::default()),
        scene.set_backdrop_effect(node, arguments, Default::default()),
        scene.set_subtree_effect(node, arguments, Default::default()),
    ]
}

fn add_shape(scene: &mut Scene<TestBackend>, parent: Option<NodeId>) -> NodeId {
    scene
        .add_shape(
            Shape::rect([(2.0, 2.0), (8.0, 8.0)]),
            parent,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap()
}

fn load_sources(
    scene: &mut Scene<TestBackend>,
    sources: &[EffectInputSource],
) -> Result<(), EffectError<TestBackendError>> {
    scene.backend.texture_input_counts = &[(EFFECT_ID, 1)];
    let inputs: Vec<_> = [EffectInputSource::Texture(0)]
        .into_iter()
        .chain(sources.iter().copied())
        .chain([EffectInputSource::PassOutput(0)])
        .map(|source| {
            [EffectInput {
                name: "image",
                source,
            }]
        })
        .collect();
    let passes: Vec<_> = inputs
        .iter()
        .map(|inputs| EffectPass {
            source: FRAGMENT,
            inputs,
        })
        .collect();
    scene.load_effect(EFFECT_ID, &passes)
}

#[test]
fn pass_inputs_determine_allowed_shape_attachments() {
    for (sources, allowed) in [
        (&[EffectInputSource::Mask][..], [true, false, false]),
        (&[EffectInputSource::Backdrop][..], [false, true, true]),
        (&[EffectInputSource::Content][..], [false, false, true]),
        (
            &[EffectInputSource::Backdrop, EffectInputSource::Content][..],
            [false, false, true],
        ),
        (
            &[EffectInputSource::Content, EffectInputSource::Backdrop][..],
            [false, false, true],
        ),
        (&[][..], [true, true, true]),
    ] {
        let mut scene = scene();
        let node = add_shape(&mut scene, None);
        load_sources(&mut scene, sources).unwrap();
        let results = try_attach_effects(&mut scene, node, EFFECT_ID, &[DETAIL_TEXTURE_ID]);
        for (result, is_allowed) in results.into_iter().zip(allowed) {
            if is_allowed {
                result.unwrap();
            } else {
                assert!(matches!(
                    result,
                    Err(EffectError::Scene(SceneError::EffectNotAllowed(EFFECT_ID)))
                ));
            }
        }
    }

    let mut scene = scene();
    let node = add_shape(&mut scene, None);
    scene
        .load_effect(
            EFFECT_ID,
            &[EffectPass {
                source: FRAGMENT,
                inputs: &[],
            }],
        )
        .unwrap();
    for result in try_attach_effects(&mut scene, node, EFFECT_ID, &[]) {
        result.unwrap();
    }
}

#[test]
fn nested_subtree_reads_the_parent_backdrop_after_its_content_target_closes() {
    let mut scene = scene();
    let parent = scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (32.0, 32.0)]),
            None,
            None,
            ShapeDrawOptions::new().blend_mode(BlendMode::Multiply),
        )
        .unwrap();
    let child = add_shape(&mut scene, Some(parent));
    load_sources(
        &mut scene,
        &[EffectInputSource::Content, EffectInputSource::Backdrop],
    )
    .unwrap();
    scene
        .set_subtree_effect(
            child,
            EffectArguments::new(EFFECT_ID)
                .params(&[1, 2, 3, 4])
                .textures(&[DETAIL_TEXTURE_ID]),
            SubtreeEffectConfig::new().outset(4.0).downsample(0.5),
        )
        .unwrap();

    let commands: Vec<_> = scene
        .planner
        .plan(&scene.state, 4096, scene.dirty_bounds)
        .map(|command| command.operation)
        .filter(|operation| matches!(operation, Capture(_) | EndTarget | ApplyEffect(_)))
        .collect();
    let [Capture(base), Capture(content), EndTarget, Capture(backdrop), ApplyEffect(effect), EndTarget, EndTarget] =
        commands[..]
    else {
        panic!("expected one backdrop capture between closing the child and applying its effect");
    };
    assert_eq!(effect.inputs.content, Some(content.output));
    assert_eq!(effect.inputs.backdrop, Some(backdrop.output));
    assert_eq!(base.source_rect, backdrop.source_rect);
    assert_eq!(
        backdrop.source,
        CaptureSource::Layered {
            base: base.output,
            origin: [0, 0]
        }
    );
    assert_eq!(backdrop.destination_bounds, content.destination_bounds);
    assert_eq!(backdrop.sampling_size, content.sampling_size);
    assert_eq!(backdrop.sampling_size, Size::new(7, 7));
    assert_eq!(
        backdrop.source_rect,
        Some(UnsignedPhysicalRect::new((0, 0).into(), (12, 12).into()))
    );
    assert_eq!(
        content.source_rect,
        Some(UnsignedPhysicalRect::new((2, 2).into(), (8, 8).into()))
    );
}

#[test]
fn rejected_loads_preserve_allowed_kinds_until_the_effect_is_unloaded() {
    let mut scene = scene();
    let node = add_shape(&mut scene, None);
    for result in try_attach_effects(&mut scene, node, MISSING_EFFECT_ID, &[]) {
        assert!(matches!(
            result,
            Err(EffectError::Scene(SceneError::EffectNotLoaded(
                MISSING_EFFECT_ID
            )))
        ));
    }
    load_sources(&mut scene, &[EffectInputSource::Content]).unwrap();
    scene
        .set_subtree_effect(
            node,
            EffectArguments::new(EFFECT_ID)
                .params(&[1; 4])
                .textures(&[DETAIL_TEXTURE_ID]),
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    for sources in [
        [EffectInputSource::Mask, EffectInputSource::Backdrop],
        [EffectInputSource::Mask, EffectInputSource::Content],
    ] {
        assert!(matches!(
            load_sources(&mut scene, &sources),
            Err(EffectError::Scene(SceneError::IncompatibleEffectInputs(
                EFFECT_ID
            )))
        ));
        assert!(scene.loaded_effects[&EFFECT_ID].is_allowed(EffectAttachmentKind::Subtree));
        assert!(!scene.loaded_effects[&EFFECT_ID].is_allowed(EffectAttachmentKind::ShapeMask));
        assert_eq!(
            scene.state.content_captures[&node.0]
                .effect
                .unwrap()
                .effect_id,
            EFFECT_ID
        );
    }
    scene.clear_caches();
    scene
        .set_subtree_effect(
            node,
            EffectArguments::new(EFFECT_ID)
                .params(&[1; 4])
                .textures(&[DETAIL_TEXTURE_ID]),
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene.clear();
    let node = add_shape(&mut scene, None);
    scene
        .set_subtree_effect(
            node,
            EffectArguments::new(EFFECT_ID)
                .params(&[1; 4])
                .textures(&[DETAIL_TEXTURE_ID]),
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene.unload_effect(EFFECT_ID);
    assert!(!scene.loaded_effects.contains_key(&EFFECT_ID));
    assert!(!scene.state.content_captures.contains_key(&node.0));
    assert!(matches!(
        scene.set_subtree_effect(
            node,
            EffectArguments::new(EFFECT_ID)
                .params(&[1; 4])
                .textures(&[DETAIL_TEXTURE_ID]),
            SubtreeEffectConfig::default(),
        ),
        Err(EffectError::Scene(SceneError::EffectNotLoaded(EFFECT_ID)))
    ));
}
