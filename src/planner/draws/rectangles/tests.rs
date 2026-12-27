use super::try_scissor_for_rect;
use crate::core::shape::{CachedShapeHandle, ShapeResources};
use crate::scene_state::types::{CachedShapeDrawData, DrawTreeNode};
use crate::{Shape, ShapeDrawOptions, Size, TransformInstance};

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

#[test]
fn scissor_rejects_non_axis_aligned_transform() {
    let draw_tree_node = rect_draw_tree_node_with_options(
        ShapeDrawOptions::new()
            .transform(TransformInstance::affine_2d(1.0, 0.0, 0.5, 1.0, 5.0, 5.0)),
    );

    assert!(try_scissor_for_rect(&draw_tree_node, None, 1.0, Size::new(100, 100)).is_none());
}
