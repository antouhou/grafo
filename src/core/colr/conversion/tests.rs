use super::{BundleConversionError, Glyph, Paint, PaintCommand};
use crate::core::bundle::{BundleNode, ShapeSource};
use crate::core::shape::ShapeResources;
use crate::core::{
    BlendMode, Bundle, Color, Fill, Gradient, GradientStop, LinearGradientDesc, LinearGradientLine,
    TransformInstance,
};
use lyon::path::{FillRule, Path, PathEvent};
use std::sync::Arc;

fn rectangle() -> Vec<PathEvent> {
    let mut path = Path::builder();
    path.begin((1.0, 2.0).into());
    path.line_to((5.0, 2.0).into());
    path.line_to((5.0, 8.0).into());
    path.line_to((1.0, 8.0).into());
    path.close();
    path.build().iter().collect()
}

fn shapes(bundle: &Bundle) -> Vec<(&Arc<ShapeSource>, Option<&Fill>)> {
    let mut shapes = Vec::new();
    let mut pending = vec![bundle];
    while let Some(bundle) = pending.pop() {
        for (_, node) in bundle.tree.iter() {
            match node {
                BundleNode::Shape { source, options } => {
                    shapes.push((source, options.paint.fill.as_ref()));
                }
                BundleNode::Bundle(child, _) => pending.push(child),
                BundleNode::Root { .. } => {}
                _ => panic!("unexpected generated member"),
            }
        }
    }
    shapes
}

#[test]
fn repeated_paints_and_clips_share_unprepared_geometry() {
    let events = rectangle();
    let commands = [
        PaintCommand::PushLayer(BlendMode::Multiply),
        PaintCommand::PushClip {
            path_events: 0..events.len(),
            fill_rule: FillRule::NonZero,
        },
        PaintCommand::Fill(Paint::Intrinsic(Color::BLACK.into())),
        PaintCommand::PushClip {
            path_events: 0..events.len(),
            fill_rule: FillRule::NonZero,
        },
        PaintCommand::Fill(Paint::Intrinsic(Color::WHITE.into())),
        PaintCommand::PopClip,
        PaintCommand::Fill(Paint::TextFill { opacity: 1.0 }),
        PaintCommand::PopClip,
        PaintCommand::PopLayer,
    ];
    let bundle = Glyph {
        path_events: &events,
        commands: &commands,
    }
    .to_bundle()
    .unwrap();
    let shapes = shapes(&bundle);
    assert!(shapes
        .iter()
        .all(|(source, _)| source.prepared.lock().unwrap().is_none()));
    let paints: Vec<_> = shapes
        .iter()
        .filter(|(_, fill)| match fill {
            Some(Fill::Solid(color)) => *color != Color::TRANSPARENT,
            None => true,
            _ => false,
        })
        .collect();
    assert_eq!(paints.len(), 3);
    assert!(paints
        .iter()
        .all(|(source, _)| Arc::ptr_eq(source, paints[0].0)));
}

#[test]
fn invalid_paths_and_scope_sequences_return_errors() {
    let events = rectangle();
    let clip = PaintCommand::PushClip {
        path_events: 0..events.len(),
        fill_rule: FillRule::NonZero,
    };
    for commands in [
        vec![PaintCommand::PopLayer],
        vec![PaintCommand::PopTransform],
        vec![clip.clone()],
        vec![clip.clone(), PaintCommand::PopLayer],
        vec![
            PaintCommand::PushLayer(BlendMode::SourceOver),
            clip,
            PaintCommand::PopLayer,
            PaintCommand::PopClip,
        ],
    ] {
        assert!(matches!(
            Glyph {
                path_events: &events,
                commands: &commands
            }
            .to_bundle(),
            Err(BundleConversionError::UnbalancedCommands)
        ));
    }
    for range in [1..events.len(), 0..events.len() - 1, 0..events.len() + 1] {
        let commands = [
            PaintCommand::PushClip {
                path_events: range,
                fill_rule: FillRule::NonZero,
            },
            PaintCommand::PopClip,
        ];
        assert!(Glyph {
            path_events: &events,
            commands: &commands
        }
        .to_bundle()
        .is_err());
    }
    let fill = PaintCommand::Fill(Paint::Intrinsic(Color::BLACK.into()));
    for commands in [
        vec![fill.clone()],
        vec![
            fill.clone(),
            PaintCommand::PushLayer(BlendMode::DestinationIn),
            PaintCommand::PopLayer,
            fill,
        ],
    ] {
        assert!(matches!(
            Glyph {
                path_events: &events,
                commands: &commands
            }
            .to_bundle(),
            Err(BundleConversionError::UnboundedFill)
        ));
    }
    let commands = [
        PaintCommand::PushTransform(TransformInstance::scale(f32::INFINITY, 1.0)),
        PaintCommand::PopTransform,
    ];
    assert!(matches!(
        Glyph {
            path_events: &events,
            commands: &commands
        }
        .to_bundle(),
        Err(BundleConversionError::InvalidTransform)
    ));
}

#[test]
fn a_single_fill_keeps_its_clip_and_blend_beneath_the_implicit_root() {
    let events = rectangle();
    for blend_mode in [BlendMode::SourceOver, BlendMode::Multiply] {
        let commands = [
            PaintCommand::PushLayer(blend_mode),
            PaintCommand::PushClip {
                path_events: 0..events.len(),
                fill_rule: FillRule::NonZero,
            },
            PaintCommand::Fill(Paint::Intrinsic(Color::BLACK.into())),
            PaintCommand::PopClip,
            PaintCommand::PopLayer,
        ];
        let bundle = Glyph {
            path_events: &events,
            commands: &commands,
        }
        .to_bundle()
        .unwrap();
        assert_eq!(shapes(&bundle).len(), 1);
        let BundleNode::Root { bounds } = bundle.tree.get_unchecked(0) else {
            panic!("expected bundle dimensions");
        };
        assert_eq!(*bounds, (5.0, 8.0));
        let [clip] = bundle.tree.children(0) else {
            panic!("expected one clip");
        };
        let BundleNode::Shape { source, options } = bundle.tree.get_unchecked(*clip) else {
            panic!("expected a clip shape");
        };
        assert_eq!(source.shape.local_bounds().min, (1.0, 2.0).into());
        assert!(matches!(
            options.paint.fill,
            Some(Fill::Solid(Color::BLACK))
        ));
        assert_eq!(options.compositing.blend_mode, blend_mode);
        assert!(bundle.tree.children(*clip).is_empty());
    }
}

#[test]
fn empty_clip_discards_its_painted_descendants() {
    for points in [
        vec![],
        vec![(0.0, 0.0), (8.0, 8.0)],
        vec![(0.0, 0.0), (8.0, 8.0), (0.0, 0.0)],
        vec![(0.0, 0.0), (4.0, 4.0), (8.0, 8.0)],
    ] {
        let mut events = rectangle();
        let visible = 0..events.len();
        let start = events.len();
        if let Some(first) = points.first() {
            let mut path = Path::builder();
            path.begin((*first).into());
            for point in &points[1..] {
                path.line_to((*point).into());
            }
            path.close();
            events.extend(path.build().iter());
        }
        let clip = PaintCommand::PushClip {
            path_events: visible,
            fill_rule: FillRule::NonZero,
        };
        let commands = [
            clip.clone(),
            PaintCommand::Fill(Paint::Intrinsic(Color::BLACK.into())),
            PaintCommand::PushClip {
                path_events: start..events.len(),
                fill_rule: FillRule::NonZero,
            },
            clip,
            PaintCommand::Fill(Paint::Intrinsic(Color::WHITE.into())),
            PaintCommand::PopClip,
            PaintCommand::PopClip,
            PaintCommand::PopClip,
        ];
        let bundle = Glyph {
            path_events: &events,
            commands: &commands,
        }
        .to_bundle()
        .unwrap();
        assert!(!shapes(&bundle)
            .iter()
            .any(|(_, fill)| matches!(fill, Some(Fill::Solid(Color::WHITE)))));
    }
}

#[test]
fn a_blend_scope_reuses_its_enclosing_clip_shape() {
    let events = rectangle();
    let commands = [
        PaintCommand::PushClip {
            path_events: 0..events.len(),
            fill_rule: FillRule::NonZero,
        },
        PaintCommand::Fill(Paint::Intrinsic(Color::BLACK.into())),
        PaintCommand::PushLayer(BlendMode::DestinationIn),
        PaintCommand::PushTransform(TransformInstance::scale(0.5, 0.5)),
        PaintCommand::PushClip {
            path_events: 0..events.len(),
            fill_rule: FillRule::NonZero,
        },
        PaintCommand::Fill(Paint::Intrinsic(Color::WHITE.into())),
        PaintCommand::PopClip,
        PaintCommand::PopTransform,
        PaintCommand::PopLayer,
        PaintCommand::PopClip,
    ];
    let bundle = Glyph {
        path_events: &events,
        commands: &commands,
    }
    .to_bundle()
    .unwrap();
    let paints = shapes(&bundle);
    let (outer, _) = paints
        .iter()
        .find(|(_, fill)| matches!(fill, Some(Fill::Solid(Color::BLACK))))
        .unwrap();
    let mut pending = vec![&bundle];
    let mut matched = false;
    while let Some(bundle) = pending.pop() {
        for (_, node) in bundle.tree.iter() {
            match node {
                BundleNode::Shape { source, options }
                    if options.compositing.blend_mode == BlendMode::DestinationIn =>
                {
                    assert!(Arc::ptr_eq(source, outer));
                    matched = true;
                }
                BundleNode::Bundle(child, _) => pending.push(child),
                _ => {}
            }
        }
    }
    assert!(matched);
}

#[test]
fn transformed_gradients_respect_their_clip() {
    let events = rectangle();
    let gradient = Gradient::linear(LinearGradientDesc::new(
        LinearGradientLine {
            start: [0.0, 0.0],
            end: [10.0, 0.0],
        },
        [
            GradientStop::auto(Color::BLACK),
            GradientStop::auto(Color::WHITE),
        ],
    ))
    .unwrap();
    for (scale, translation_x, translation_y) in [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 33_554_432.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 0.0, 1.0),
        (1.0, 33_554_432.0, 0.0),
    ] {
        let commands = [
            PaintCommand::PushTransform(TransformInstance::scale(scale, 1.0)),
            PaintCommand::PushClip {
                path_events: 0..events.len(),
                fill_rule: FillRule::NonZero,
            },
            PaintCommand::PushTransform(TransformInstance::translation(
                translation_x,
                translation_y,
            )),
            PaintCommand::Fill(Paint::Intrinsic(gradient.clone().into())),
            PaintCommand::PopTransform,
            PaintCommand::PopClip,
            PaintCommand::PopTransform,
        ];
        let bundle = Glyph {
            path_events: &events,
            commands: &commands,
        }
        .to_bundle()
        .unwrap();
        assert!(bundle
            .tree
            .iter()
            .all(|(_, node)| !matches!(node, BundleNode::Bundle(_, _))));
        let gradients = bundle.tree.iter().filter_map(|(_, node)| match node {
            BundleNode::Shape { source, options }
                if matches!(options.paint.fill, Some(Fill::Gradient(_))) =>
            {
                Some((source, options))
            }
            _ => None,
        });
        let mut gradient_count = 0;
        for (source, options) in gradients {
            gradient_count += 1;
            let bounds = source
                .shape
                .transformed_bounds(options.compositing.transform.unwrap());
            assert!(bounds.min.x <= 1.0 && bounds.min.y <= 2.0);
            assert!(bounds.max.x >= 5.0 && bounds.max.y >= 8.0);
        }
        assert_eq!(gradient_count, usize::from(scale != 0.0));
    }
}

#[test]
fn an_empty_operand_bounds_an_unclipped_paint() {
    let clip = PaintCommand::PushClip {
        path_events: 0..0,
        fill_rule: FillRule::NonZero,
    };
    let fill = PaintCommand::Fill(Paint::Intrinsic(Color::WHITE.into()));
    for commands in [
        vec![],
        vec![
            clip.clone(),
            fill.clone(),
            PaintCommand::PopClip,
            PaintCommand::PushLayer(BlendMode::DestinationIn),
            fill.clone(),
            PaintCommand::PopLayer,
        ],
        vec![
            fill.clone(),
            PaintCommand::PushLayer(BlendMode::SourceIn),
            clip,
            fill.clone(),
            PaintCommand::PopClip,
            PaintCommand::PopLayer,
        ],
        vec![
            fill.clone(),
            PaintCommand::PushLayer(BlendMode::DestinationIn),
            PaintCommand::PopLayer,
        ],
        vec![
            PaintCommand::PushLayer(BlendMode::SourceIn),
            fill,
            PaintCommand::PopLayer,
        ],
    ] {
        let bundle = Glyph {
            path_events: &[],
            commands: &commands,
        }
        .to_bundle()
        .unwrap();
        assert!(bundle.tree.children(0).is_empty());
    }
}

#[test]
fn an_ordinary_layer_keeps_its_own_bounds() {
    let events = rectangle();
    let clip = PaintCommand::PushClip {
        path_events: 0..events.len(),
        fill_rule: FillRule::NonZero,
    };
    let fill = PaintCommand::Fill(Paint::Intrinsic(Color::BLACK.into()));
    let commands = [
        PaintCommand::PushLayer(BlendMode::Multiply),
        clip.clone(),
        fill.clone(),
        PaintCommand::PopClip,
        PaintCommand::PushTransform(TransformInstance::translation(10.0, 0.0)),
        clip.clone(),
        fill.clone(),
        PaintCommand::PopClip,
        PaintCommand::PopTransform,
        PaintCommand::PopLayer,
        PaintCommand::PushTransform(TransformInstance::translation(100.0, 0.0)),
        clip,
        fill,
        PaintCommand::PopClip,
        PaintCommand::PopTransform,
    ];
    let bundle = Glyph {
        path_events: &events,
        commands: &commands,
    }
    .to_bundle()
    .unwrap();
    let mut pending = vec![&bundle];
    let mut matched = false;
    while let Some(bundle) = pending.pop() {
        for (_, node) in bundle.tree.iter() {
            match node {
                BundleNode::Shape { source, options }
                    if options.compositing.blend_mode == BlendMode::Multiply =>
                {
                    let geometry = source
                        .shape
                        .tessellate_fill(0.1, &mut ShapeResources::new())
                        .unwrap();
                    assert_eq!(geometry.local_bounds, [(1.0, 2.0), (15.0, 8.0)]);
                    matched = true;
                }
                BundleNode::Bundle(child, _) => pending.push(child),
                _ => {}
            }
        }
    }
    assert!(matched);
}

#[test]
fn reused_curved_clips_keep_tight_bounds_after_shear() {
    let mut path = Path::builder();
    path.begin((0.0, 0.0).into());
    path.quadratic_bezier_to((5.0, 8.0).into(), (10.0, 0.0).into());
    path.close();
    let events: Vec<_> = path.build().iter().collect();
    let mut commands = Vec::new();
    for shear in [1.0, -1.0, 0.0] {
        commands.extend([
            PaintCommand::PushTransform(TransformInstance::affine_2d(
                1.0, 0.0, shear, 1.0, 0.0, 0.0,
            )),
            PaintCommand::PushClip {
                path_events: 0..events.len(),
                fill_rule: FillRule::NonZero,
            },
            PaintCommand::Fill(Paint::Intrinsic(Color::BLACK.into())),
            PaintCommand::PopClip,
            PaintCommand::PopTransform,
        ]);
    }
    let bundle = Glyph {
        path_events: &events,
        commands: &commands,
    }
    .to_bundle()
    .unwrap();
    let BundleNode::Root { bounds } = bundle.tree.get_unchecked(0) else {
        panic!("expected bundle dimensions");
    };
    assert_eq!(*bounds, (10.5625, 4.0));
    assert_eq!(bundle.tree.children(0).len(), 3);
    let paints = shapes(&bundle);
    assert_eq!(paints.len(), 3);
    assert!(paints
        .iter()
        .all(|(_, fill)| matches!(fill, Some(Fill::Solid(Color::BLACK)))));
    assert!(paints
        .iter()
        .all(|(source, _)| Arc::ptr_eq(source, paints[0].0)));
}

#[test]
fn nesting_limit_allows_reference_colr_depth() {
    let events = rectangle();
    for depth in [128, 129] {
        let mut commands = vec![PaintCommand::PushClip {
            path_events: 0..events.len(),
            fill_rule: FillRule::NonZero,
        }];
        commands.extend((1..depth).map(|_| PaintCommand::PushLayer(BlendMode::SourceOver)));
        commands.push(PaintCommand::Fill(Paint::Intrinsic(Color::BLACK.into())));
        commands.extend((1..depth).map(|_| PaintCommand::PopLayer));
        commands.push(PaintCommand::PopClip);
        let result = Glyph {
            path_events: &events,
            commands: &commands,
        }
        .to_bundle();
        if depth == 128 {
            assert!(result.is_ok());
        } else {
            assert!(matches!(
                result,
                Err(BundleConversionError::ExcessiveNesting)
            ));
        }
    }
}
