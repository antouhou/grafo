use super::{scene, TestBackend, TestBackendError};
use crate::core::{
    BackdropEffectConfig, ContentEffectConfig, EffectInput, EffectInputSource, EffectPass, Shape,
    ShapeDrawOptions, ShapeMaskEffectConfig,
};
use crate::scene::{EffectError, Scene};
use crate::scene_state::effects::{EffectAttachmentKind, EffectConfig};
use crate::scene_state::SceneError;

const EFFECT_ID: u64 = 80;
const MISSING_EFFECT_ID: u64 = 81;
const DETAIL_TEXTURE_ID: u64 = 90;
const FRAGMENT: &str =
    "@fragment fn effect_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";

fn attachment_configs() -> [EffectConfig; 3] {
    [
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::Content(ContentEffectConfig::default()),
    ]
}

fn add_shape(scene: &mut Scene<TestBackend>, parent: Option<usize>) -> usize {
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
fn pass_inputs_determine_allowed_shape_and_group_attachments() {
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
        let group = scene.add_group(None, Default::default()).unwrap();
        let shape = add_shape(&mut scene, Some(group));
        load_sources(&mut scene, sources).unwrap();
        for node in [group, shape] {
            for (config, is_allowed) in attachment_configs().into_iter().zip(allowed) {
                let result =
                    scene.set_effect(node, EFFECT_ID, &[1; 4], &[DETAIL_TEXTURE_ID], config);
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
    for config in attachment_configs() {
        scene
            .set_effect(node, EFFECT_ID, &[1; 4], &[], config)
            .unwrap();
    }
}

#[test]
fn rejected_loads_preserve_allowed_kinds_until_the_effect_is_unloaded() {
    let mut scene = scene();
    let group = scene.add_group(None, Default::default()).unwrap();
    let member = add_shape(&mut scene, Some(group));
    for config in attachment_configs() {
        assert!(matches!(
            scene.set_effect(group, MISSING_EFFECT_ID, &[1; 4], &[], config),
            Err(EffectError::Scene(SceneError::EffectNotLoaded(
                MISSING_EFFECT_ID
            )))
        ));
    }
    load_sources(&mut scene, &[EffectInputSource::Content]).unwrap();
    scene
        .set_subtree_effect(
            group,
            EFFECT_ID,
            &[1; 4],
            &[DETAIL_TEXTURE_ID],
            ContentEffectConfig::default(),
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
        assert!(scene.loaded_effects[&EFFECT_ID].is_allowed(EffectAttachmentKind::Content));
        assert!(!scene.loaded_effects[&EFFECT_ID].is_allowed(EffectAttachmentKind::ShapeMask));
        for node in [group, member] {
            assert_eq!(
                scene
                    .state
                    .node_effects(node)
                    .content
                    .unwrap()
                    .instance
                    .effect_id,
                EFFECT_ID
            );
        }
    }
    scene.clear_caches();
    scene
        .set_subtree_effect(
            member,
            EFFECT_ID,
            &[1; 4],
            &[DETAIL_TEXTURE_ID],
            ContentEffectConfig::default(),
        )
        .unwrap();
    scene.clear();
    let node = add_shape(&mut scene, None);
    scene
        .set_subtree_effect(
            node,
            EFFECT_ID,
            &[1; 4],
            &[DETAIL_TEXTURE_ID],
            ContentEffectConfig::default(),
        )
        .unwrap();
    scene.unload_effect(EFFECT_ID);
    assert!(!scene.loaded_effects.contains_key(&EFFECT_ID));
    assert!(scene.state.node_effects(node).content.is_none());
    assert!(matches!(
        scene.set_subtree_effect(
            node,
            EFFECT_ID,
            &[1; 4],
            &[DETAIL_TEXTURE_ID],
            ContentEffectConfig::default(),
        ),
        Err(EffectError::Scene(SceneError::EffectNotLoaded(EFFECT_ID)))
    ));
}
