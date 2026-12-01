use super::{DrawPlanner, DrawPlanningInput};
use crate::core::geometry;
use crate::core::shape::boundary;
use crate::core::MathRect;
use crate::scene_state::types::DrawTreeNode;

fn path_fully_fits_rect(node: &DrawTreeNode, bounds: MathRect, scale_factor: f64) -> bool {
    if !bounds.is_finite() || !scale_factor.is_finite() || scale_factor <= 0.0 {
        return false;
    }
    if bounds.is_empty() {
        return true;
    }
    // Include every pixel touched by a child's antialiased edge.
    let margin = (1.0 / scale_factor) as f32;
    let antialiased_bounds = bounds.inflate(margin, margin);
    match node {
        DrawTreeNode::ClipRect(clip) => {
            clip.logical_screen_bounds.contains_box(&antialiased_bounds)
        }
        DrawTreeNode::CachedShape(shape) => {
            let Some(path) = shape.instance.tessellation() else {
                return false;
            };
            let Some(local_bounds) = geometry::logical_screen_rect_to_local_bounds(
                antialiased_bounds,
                shape.instance.transform,
            ) else {
                return false;
            };
            boundary::path_fully_fits_rect(path, local_bounds)
        }
        DrawTreeNode::Group(_) => false,
    }
}

impl DrawPlanner {
    pub(super) fn child_bounds(
        &self,
        node_id: usize,
        input: &DrawPlanningInput<'_, '_>,
    ) -> Option<MathRect> {
        let mut bounds = MathRect::zero();
        for child in input.tree.children(node_id) {
            bounds = bounds.union(&self.subtree_bounds.get(child).copied().flatten()?);
        }
        Some(bounds)
    }

    pub(super) fn parent_path_fully_fits_children(
        &self,
        parent_id: usize,
        parent: &DrawTreeNode,
        input: &DrawPlanningInput<'_, '_>,
    ) -> bool {
        self.child_bounds(parent_id, input)
            .is_some_and(|bounds| path_fully_fits_rect(parent, bounds, input.scale_factor))
    }

    /// Runs once a frame as a preparation step
    pub(super) fn resolve_subtree_bounds(&mut self, input: &DrawPlanningInput<'_, '_>) {
        self.subtree_bounds.clear();
        for &node_id in self.node_order.iter().rev() {
            let node = input
                .tree
                .get(node_id)
                .expect("traversal contains live nodes");
            let bounds = if input.shape_mask_effects.contains_key(&node_id) {
                None
            } else if let Some(group) = input.content_groups.get(&node_id) {
                group
                    .output_bounds
                    .map(|bounds| bounds.to_f32() / input.scale_factor as f32)
            } else {
                self.child_bounds(node_id, input).map(|children| {
                    let children =
                        if node.has_child_clip() && node.logical_screen_bounds().is_finite() {
                            children
                                .intersection(&node.logical_screen_bounds())
                                .unwrap_or_else(MathRect::zero)
                        } else {
                            children
                        };
                    let has_visible_paint = match node {
                        DrawTreeNode::CachedShape(shape) => {
                            shape.instance.has_gradient_fill()
                                || shape
                                    .instance
                                    .textures
                                    .iter()
                                    .any(|texture| texture.texture_id.is_some())
                                || node
                                    .solid_fill_color()
                                    .is_some_and(|color| color.to_srgba_f32()[3] > 0.0)
                                || input.backdrop_effects.contains_key(&node_id)
                        }
                        _ => false,
                    };
                    if has_visible_paint {
                        children.union(&node.logical_screen_bounds())
                    } else {
                        children
                    }
                })
            };
            self.subtree_bounds.insert(node_id, bounds);
        }
    }
}
