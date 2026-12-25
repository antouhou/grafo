use super::draws::{DrawPlanner, DrawPlanningInput};
use crate::core::{geometry, MathRect, UnsignedPhysicalRect};
use crate::scene_state::content_captures::ContentCaptureData;
use ahash::HashMap;
pub(crate) use capture::ContentCapture;

mod capture;

pub(super) fn content_intersects_damage(
    capture_data: Option<&ContentCaptureData>,
    damage: MathRect,
    scale_factor: f64,
) -> bool {
    capture_data
        .and_then(|capture| capture.output_bounds)
        .is_some_and(|bounds| (bounds.to_f32() / scale_factor as f32).intersects(&damage))
}

fn include_parent_backdrop(
    regions: &mut HashMap<usize, UnsignedPhysicalRect>,
    input: &DrawPlanningInput<'_, '_>,
    node_id: usize,
    region: UnsignedPhysicalRect,
) {
    if let Some(parent) = input.tree.parent_index_unchecked(node_id) {
        regions
            .entry(parent)
            .and_modify(|bounds| *bounds = bounds.union(&region))
            .or_insert(region);
    }
}

impl DrawPlanner {
    pub(super) fn resolve_backdrop_regions(&mut self, input: &DrawPlanningInput<'_, '_>) {
        let regions = &mut self.subtree_backdrop_regions;
        regions.clear();
        if input.content_captures.is_empty() {
            return;
        }
        let clip = |bounds| geometry::clip_physical_rect_to_viewport(bounds, input.physical_size);
        for (&node_id, effect) in input.backdrop_effects {
            if let Some(region) = effect.capture_bounds.and_then(clip) {
                regions.insert(node_id, region);
            }
        }
        // A subtree reads its backdrop from the parent after its own target closes.
        for (&node_id, capture_data) in input
            .content_captures
            .iter()
            .filter(|(_, capture_data)| capture_data.needs_backdrop())
        {
            if let Some(region) = capture_data.output_bounds.and_then(clip) {
                include_parent_backdrop(regions, input, node_id, region);
            }
        }
        if regions.is_empty() {
            return;
        }
        for &node_id in self.node_order.iter().rev() {
            if let Some(&region) = regions.get(&node_id) {
                include_parent_backdrop(regions, input, node_id, region);
            }
        }
    }
}

#[cfg(test)]
mod tests;
