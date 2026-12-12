use super::*;
use crate::core::PhysicalRect;
use crate::planner::content_effects::ContentCapture;

#[test]
fn content_composites_leave_destination_sampling_to_execution() {
    let node = DrawTreeNode::ClipRect(ClipRectDrawData::new(
        [(10.0, 20.0), (50.0, 60.0)],
        None,
        false,
    ));
    let viewport = Viewport {
        physical_size: (100, 100),
        scale_factor: 1.0,
    };
    let mut parameters_storage = EffectParameterStorage::default();
    let texture_ids_storage = EffectTextureIdsStorage::default();
    let effect = ContentEffectInstance {
        effect_id: 7,
        parameters: parameters_storage.store(&[1, 2, 3, 4]),
        textures: EffectTextureRange { start: 0, end: 0 },
        config: ContentEffectConfig::default(),
    };
    for (blend_mode, captures_destination) in [
        (BlendMode::Clear, false),
        (BlendMode::Source, false),
        (BlendMode::Destination, false),
        (BlendMode::SourceOver, false),
        (BlendMode::DestinationOver, false),
        (BlendMode::SourceIn, false),
        (BlendMode::DestinationIn, false),
        (BlendMode::SourceOut, false),
        (BlendMode::DestinationOut, false),
        (BlendMode::SourceAtop, false),
        (BlendMode::DestinationAtop, false),
        (BlendMode::Xor, false),
        (BlendMode::Plus, false),
        (BlendMode::Screen, false),
        (BlendMode::Overlay, true),
        (BlendMode::Darken, true),
        (BlendMode::Lighten, true),
        (BlendMode::ColorDodge, true),
        (BlendMode::ColorBurn, true),
        (BlendMode::HardLight, true),
        (BlendMode::SoftLight, true),
        (BlendMode::Difference, true),
        (BlendMode::Exclusion, false),
        (BlendMode::Multiply, true),
        (BlendMode::Hue, true),
        (BlendMode::Saturation, true),
        (BlendMode::Color, true),
        (BlendMode::Luminosity, true),
    ] {
        for (has_effect, has_clip) in [(false, false), (true, false), (false, true), (true, true)] {
            let captures_destination = captures_destination
                || has_clip
                    && matches!(
                        blend_mode,
                        BlendMode::Clear
                            | BlendMode::Source
                            | BlendMode::SourceIn
                            | BlendMode::DestinationIn
                            | BlendMode::SourceOut
                            | BlendMode::DestinationAtop
                            | BlendMode::Plus
                    );
            let group =
                ContentGroup::new(has_effect.then_some(effect), &node, None, viewport, 4096);
            let mut texture_ids = TextureIdAllocator::default();
            let capture = ContentCapture::new(group, 1.0, None, &mut texture_ids).unwrap();
            let mut commands = TraversalCommands::default();
            commands.push(RenderOperation::BeginTarget(Target::Surface));
            capture.append_begin(&mut commands);
            let texture = capture.append_end(&mut commands, &mut texture_ids);
            let composite = capture.prepare_composite(
                texture,
                blend_mode,
                &parameters_storage,
                &texture_ids_storage,
                &mut commands,
                &mut texture_ids,
            );
            commands.push_composite(composite, Default::default());
            commands.push(RenderOperation::EndTarget);
            let output = RecordedCommands {
                instructions: commands.into_iter().collect(),
            };
            validate_dependencies(&output);

            let source_index = usize::from(has_effect);
            let next_texture_index = source_index + 1;
            let mut expected = vec![Command::Begin(None), Command::Begin(Some(0)), Command::End];
            if has_effect {
                expected.push(Command::Effect(7, 0, source_index));
            }
            expected.extend([Command::Composite(source_index), Command::End]);
            assert_eq!(snapshot(&output), expected, "{blend_mode:?}, {has_effect}");
            assert_eq!(composite.blend_mode, blend_mode);
            assert_eq!(
                composite.source,
                IntermediateTextureId::Planned(source_index)
            );
            assert_eq!(
                composite.requires_destination_texture(has_clip),
                captures_destination
            );
            assert_eq!(
                texture_ids.allocate(),
                IntermediateTextureId::Planned(next_texture_index)
            );
            for command in &output.instructions {
                if let RenderOperation::ApplyEffect(effect) = command.operation {
                    assert_eq!(effect.parameters.bytes, &[1, 2, 3, 4]);
                }
            }
        }
    }
}

#[test]
fn padded_content_effects_do_not_capture_the_blend_destination() {
    let viewport = Viewport {
        physical_size: (100, 100),
        scale_factor: 1.0,
    };
    let mut parameters_storage = EffectParameterStorage::default();
    let texture_ids_storage = EffectTextureIdsStorage::default();
    let effect = ContentEffectInstance {
        effect_id: 9,
        parameters: parameters_storage.store(&[1, 2, 3, 4]),
        textures: EffectTextureRange { start: 0, end: 0 },
        config: ContentEffectConfig::new()
            .outsets(4.0, 2.0, 6.0, 8.0)
            .downsample(0.5),
    };
    for (input_bounds, output_bounds, source_rect) in [
        (
            [(-3.0, 20.0), (21.0, 44.0)],
            PhysicalRect::new((-7, 18).into(), (27, 52).into()),
            Some(UnsignedPhysicalRect::new((0, 20).into(), (21, 44).into())),
        ),
        (
            [(120.0, 20.0), (144.0, 44.0)],
            PhysicalRect::new((116, 18).into(), (150, 52).into()),
            None,
        ),
    ] {
        let node = DrawTreeNode::ClipRect(ClipRectDrawData::new(input_bounds, None, false));
        let group = ContentGroup::new(Some(effect), &node, None, viewport, 4096);
        assert_eq!(group.output_bounds, Some(output_bounds));
        assert_eq!(group.input_bounds, source_rect);
        let mut texture_ids = TextureIdAllocator::default();
        let capture = ContentCapture::new(group, 1.0, None, &mut texture_ids).unwrap();
        let mut commands = TraversalCommands::default();
        commands.push(RenderOperation::BeginTarget(Target::Surface));
        capture.append_begin(&mut commands);
        let texture = capture.append_end(&mut commands, &mut texture_ids);
        let composite = capture.prepare_composite(
            texture,
            BlendMode::Multiply,
            &parameters_storage,
            &texture_ids_storage,
            &mut commands,
            &mut texture_ids,
        );
        commands.push_composite(composite, Default::default());
        commands.push(RenderOperation::EndTarget);
        let output = RecordedCommands {
            instructions: commands.into_iter().collect(),
        };
        validate_dependencies(&output);
        assert_eq!(
            snapshot(&output),
            [
                Command::Begin(None),
                Command::Begin(Some(0)),
                Command::Capture(1),
                Command::End,
                Command::Effect(9, 1, 2),
                Command::Composite(2),
                Command::End,
            ]
        );
        let RenderOperation::Capture(source) = output.instructions[2].operation else {
            panic!("source content is downsampled before its target closes");
        };
        assert_eq!(source.source, CaptureSource::Target);
        assert_eq!(source.source_rect, source_rect);
        assert_eq!(source.destination_bounds, output_bounds);
        assert_eq!(source.sampling_size, Size::new(17, 17));
        assert_eq!(composite.source, IntermediateTextureId::Planned(2));
        assert_eq!(texture_ids.allocate(), IntermediateTextureId::Planned(3));
    }
}
