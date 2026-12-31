use crate::core::effect::ShapeMaskEffectBounds;
use crate::core::geometry;
use crate::core::{MathRect, UnsignedPhysicalRect, Viewport};
use crate::scene_state::SceneState;
pub(super) use pending::PendingDamage;

mod pending;

pub(super) fn mark_physical_dirty(
    dirty_bounds: &mut Option<UnsignedPhysicalRect>,
    bounds: Option<UnsignedPhysicalRect>,
) {
    if let Some(bounds) = bounds {
        *dirty_bounds = Some(dirty_bounds.map_or(bounds, |dirty| dirty.union(&bounds)));
    }
}

pub(super) fn mark_dirty(
    dirty_bounds: &mut Option<UnsignedPhysicalRect>,
    logical_screen_bounds: MathRect,
    viewport: Viewport,
) {
    mark_physical_dirty(
        dirty_bounds,
        geometry::logical_bounds_to_viewport_rect(logical_screen_bounds, viewport),
    );
}

pub(super) fn mark_shape_mask_effect_dirty(
    dirty_bounds: &mut Option<UnsignedPhysicalRect>,
    bounds: ShapeMaskEffectBounds,
    viewport: Viewport,
) {
    // The cached raster rectangle already includes the mask filtering border.
    mark_dirty(dirty_bounds, bounds.logical_screen_bounds, viewport);
}

pub(super) fn mark_node_damage(
    dirty_bounds: &mut Option<UnsignedPhysicalRect>,
    state: &SceneState,
    node_id: usize,
) {
    let node = state.draw_tree.get_unchecked(node_id);
    mark_dirty(dirty_bounds, node.logical_screen_bounds(), state.viewport());
    if let Some(effect) = state.shape_mask_effects.get(&node_id) {
        mark_shape_mask_effect_dirty(dirty_bounds, effect.bounds, state.viewport());
    }
    mark_physical_dirty(dirty_bounds, state.content_capture_output(node_id));
}
