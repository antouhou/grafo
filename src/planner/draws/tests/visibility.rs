use crate::commands::{
    IntermediateTextureId, ShapeTextureLayer, ShapeTextureSource, TextureSamplingCoordinates,
};
use crate::core::effect::SubtreeEffectConfig;
use crate::core::gradient::types::{
    ColorInterpolation, Fill, Gradient, GradientStop, GradientStopOffset, LinearGradientDesc,
    LinearGradientLine,
};
use crate::core::shape::{CachedShapeHandle, ShapeResources};
use crate::core::{EffectId, TextureId};
use crate::planner::draws::{shape_material, should_skip_visible_draw};
use crate::scene_state::content_captures::ContentCaptureData;
use crate::scene_state::effects::argument_storage::{
    EffectParameterStorage, EffectTextureIdsStorage,
};
use crate::scene_state::effects::SubtreeEffectInstance;
use crate::scene_state::types::CachedShapeDrawData;
use crate::scene_state::types::DrawTreeNode;
use crate::{Color, Shape, ShapeDrawOptions, Viewport};
use ahash::{HashMap, HashMapExt};

fn create_test_gradient() -> Gradient {
    Gradient::linear(
        LinearGradientDesc::new(
            LinearGradientLine {
                start: [0.0, 5.0],
                end: [10.0, 5.0],
            },
            [
                GradientStop::at_position(
                    GradientStopOffset::linear_radial_normalized(0.0),
                    Color::rgb(255, 0, 0),
                ),
                GradientStop::at_position(
                    GradientStopOffset::linear_radial_normalized(1.0),
                    Color::rgb(0, 0, 255),
                ),
            ],
        )
        .with_interpolation(ColorInterpolation::Srgb),
    )
    .expect("valid test gradient")
}

fn rect_draw_tree_node_with_options(options: ShapeDrawOptions) -> DrawTreeNode {
    let mut shape_resources = ShapeResources::new();
    let shape_handle = CachedShapeHandle::new(
        &Shape::rect([(0.0, 0.0), (10.0, 10.0)]),
        &mut shape_resources,
        None,
    )
    .unwrap();
    DrawTreeNode::CachedShape(CachedShapeDrawData::new(shape_handle, options))
}

fn rect_draw_tree_node() -> DrawTreeNode {
    rect_draw_tree_node_with_options(ShapeDrawOptions::new())
}

fn should_skip(
    node_id: usize,
    node: &DrawTreeNode,
    captures: &HashMap<usize, ContentCaptureData>,
) -> bool {
    let material = match node {
        DrawTreeNode::CachedShape(description) => Some(shape_material(&description.instance)),
        _ => None,
    };
    should_skip_visible_draw(node_id, node, material, captures)
}

#[test]
fn skip_visible_draw_rejects_subtree_effect_nodes() {
    let draw_tree_node = rect_draw_tree_node();
    let node_id = 7usize;

    let mut content_captures = HashMap::new();
    content_captures.insert(
        node_id,
        ContentCaptureData::new(
            Some(SubtreeEffectInstance {
                needs_backdrop: false,
                effect_id: EffectId(1),
                parameters: EffectParameterStorage::default().store(&[]),
                textures: EffectTextureIdsStorage::default().store(&[]),
                config: SubtreeEffectConfig::default(),
            }),
            &draw_tree_node,
            None,
            Viewport {
                physical_size: (100, 100),
                scale_factor: 1.0,
            },
            4096,
        ),
    );

    assert!(!should_skip(node_id, &draw_tree_node, &content_captures,));
}

#[test]
fn skip_visible_draw_accepts_untextured_none_color_rect() {
    let draw_tree_node = rect_draw_tree_node();

    assert!(should_skip(1, &draw_tree_node, &HashMap::new(),));
}

#[test]
fn skip_visible_draw_respects_solid_fill_opacity_and_textures() {
    for alpha in [0, 1, 128, 255] {
        let draw_tree_node = rect_draw_tree_node_with_options(
            ShapeDrawOptions::new().color(Color::rgba(101, 81, 226, alpha)),
        );
        assert_eq!(should_skip(1, &draw_tree_node, &HashMap::new()), alpha == 0);
    }

    let textured_draw_tree_node = rect_draw_tree_node_with_options(
        ShapeDrawOptions::new().background_texture_id(TextureId(9)),
    );

    assert!(!should_skip(2, &textured_draw_tree_node, &HashMap::new(),));
}

#[test]
fn positive_float_alpha_keeps_the_rectangle_draw() {
    let draw_tree_node = rect_draw_tree_node_with_options(
        ShapeDrawOptions::new().color(Color::from_srgba_f32(1.0, 0.0, 0.0, 0.001)),
    );

    assert!(!should_skip(1, &draw_tree_node, &HashMap::new()));
}

#[test]
fn skip_visible_draw_rejects_gradient_rects() {
    let mut draw_tree_node = rect_draw_tree_node();

    match &mut draw_tree_node {
        DrawTreeNode::CachedShape(shape) => {
            shape.instance.fill = Some(Fill::Gradient(create_test_gradient()));
        }
        _ => unreachable!(),
    }

    assert!(!should_skip(3, &draw_tree_node, &HashMap::new(),));
}

#[test]
fn texture_below_transparent_fill_keeps_the_rectangle_draw() {
    let node = rect_draw_tree_node();
    let DrawTreeNode::CachedShape(description) = &node else {
        unreachable!()
    };
    let mut material = shape_material(&description.instance);
    material.under_fill_texture = Some(ShapeTextureLayer {
        source: ShapeTextureSource::Intermediate(IntermediateTextureId::Planned(0)),
        sampling_coordinates: TextureSamplingCoordinates::ShapeUv,
        sampling: Default::default(),
    });
    assert!(!should_skip_visible_draw(
        1,
        &node,
        Some(material),
        &HashMap::new()
    ));
}
