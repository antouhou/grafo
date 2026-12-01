use crate::core::geometry;
use crate::core::{MathRect, Size, UnsignedPhysicalRect};
use crate::scene_state::types::DrawTreeNode;

/// Returns a scissor rect when the draw tree node's transform preserves axis alignment.
pub(super) fn try_scissor_for_rect(
    draw_tree_node: &DrawTreeNode,
    child_bounds: Option<MathRect>,
    scale_factor: f64,
    physical_size: Size,
) -> Option<UnsignedPhysicalRect> {
    if !draw_tree_node.is_axis_aligned_rect() {
        return None;
    }
    let bounds = draw_tree_node.logical_screen_bounds();
    for (axis, extent) in [(0, physical_size.width), (1, physical_size.height)] {
        for (edge, is_minimum) in [
            (bounds.min.to_array()[axis], true),
            (bounds.max.to_array()[axis], false),
        ] {
            let physical = f64::from(edge) * scale_factor;
            if !physical.is_finite() || physical.fract() == 0.0 {
                continue;
            }
            if (is_minimum && physical <= 0.0) || (!is_minimum && physical >= f64::from(extent)) {
                continue;
            }
            let children = child_bounds.filter(|bounds| bounds.is_finite())?;
            let has_margin = if is_minimum {
                f64::from(children.min.to_array()[axis]) * scale_factor >= physical + 1.0
            } else {
                f64::from(children.max.to_array()[axis]) * scale_factor <= physical - 1.0
            };
            if !has_margin {
                return None;
            }
        }
    }
    geometry::logical_rect_to_scissor_rect(
        draw_tree_node.logical_screen_bounds(),
        scale_factor,
        physical_size,
    )
}

#[cfg(test)]
mod tests;
